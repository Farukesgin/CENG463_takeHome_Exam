# %% [markdown]
# # Q3: Regression, regularization and generalization (California Housing)
#
# Stage 1 (F3.1): structural audit on the full data (dataset-level facts only).
# Stage 2 (F3.2): fixed split (K3) and distributional audit on the training partition.
# Stage 3 (F3.3): six models tuned with 5-fold KFold CV on the training partition
#                 (selection metric RMSE, rule R6).
# Stage 4 (F3.4): complexity curves (polynomial degree, tree depth) and [BONUS] B3
#                 learning curves.
# Stage 5 (F3.5): Ridge and Lasso in depth (CV curves, coefficient paths, sparsity on
#                 degree-2 features, bootstrap coefficient stability).
# Stage 6 (F3.6): training and validation metrics, residual analysis.
# Target unit: USD 100,000; MAE and RMSE are reported in USD. Residual = actual - predicted.
# The test partition is not used (final test evaluation happens in F5.9).

# %%
import json
import time
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from configs.grids import Q3_FIXED, Q3_GRIDS
from src import config
from src.data import load_partition, load_raw, make_splits
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.utils import timed_run

TARGET = config.CALIFORNIA_TARGET
USD = 100_000
CAP = 5.0
SEED = config.SEED
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
SLUG = {"Dummy": "dummy", "OLS": "ols", "Ridge": "ridge", "Lasso": "lasso",
        "Decision Tree": "dt", "Random Forest": "rf"}
FACTS_PATH = config.RESULTS / "q3_facts.json"

# From the scikit-learn dataset description (fetch_california_housing DESCR)
CA_DESCRIPTIONS = {
    "MedInc": "Median income in block group (unit not stated in the source description)",
    "HouseAge": "Median house age in block group (years)",
    "AveRooms": "Average number of rooms per household",
    "AveBedrms": "Average number of bedrooms per household",
    "Population": "Block group population",
    "AveOccup": "Average number of household members",
    "Latitude": "Block group latitude (degrees)",
    "Longitude": "Block group longitude (degrees)",
    "MedHouseVal": "Target: median house value (USD 100,000)",
}
FEATURES = list(CA_DESCRIPTIONS)[:-1]


def usd(x: float) -> float:
    return float(x) * USD


USD_K = FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k")

# Alpha grids for the degree-2 sparsity analysis (not a model-selection step)
POLY2_ALPHAS = {"Ridge": np.logspace(-3, 5, 33), "Lasso": np.logspace(-4, 0, 25)}


def _lasso_iterations(alpha: float, X: np.ndarray, y: np.ndarray) -> int:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return int(Lasso(alpha=alpha, max_iter=50000).fit(X, y).n_iter_)


def resolve(values):
    """Turn 'logspace(a, b, n)' from configs/grids.py into an array."""
    if isinstance(values, str) and values.startswith("logspace("):
        a, b, n = (float(v) for v in values[len("logspace("):-1].split(","))
        return np.logspace(a, b, int(n))
    return values


# %% [markdown]
# ## Stage 1 (F3.1): structural audit, full data

# %%
def run_structural_audit() -> dict:
    df = load_raw("california")
    assert list(df.columns) == list(CA_DESCRIPTIONS), "Unexpected column set/order"
    target_max = float(df[TARGET].max())
    age_max = float(df["HouseAge"].max())
    rows = [{"Column": c, "Description": CA_DESCRIPTIONS[c], "dtype": str(df[c].dtype),
             "Missing": int(df[c].isna().sum()), "Unique": int(df[c].nunique())}
            for c in df.columns]
    save_table(pd.DataFrame(rows), name="q3_structural_audit",
               caption="California Housing columns (full data, 20,640 block groups): "
               "description, type, missing values and number of distinct values.",
               label="tab:q3_structural_audit", resize=True)
    facts = {
        "rows": int(len(df)),
        "features": int(df.shape[1] - 1),
        "missing_cells": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(df.drop(columns=[TARGET]).duplicated().sum()),
        "target_max": target_max,
        "rows_at_target_max": int((df[TARGET] == target_max).sum()),
        "rows_target_ge_5": int((df[TARGET] >= CAP).sum()),
        "houseage_max": age_max,
        "rows_at_houseage_max": int((df["HouseAge"] == age_max).sum()),
    }
    facts["rows_target_ge_5_pct"] = round(100 * facts["rows_target_ge_5"] / len(df), 2)
    summary = pd.DataFrame([
        ("Rows (block groups)", f"{facts['rows']}"),
        ("Numeric features", f"{facts['features']}"),
        ("Missing cells", f"{facts['missing_cells']}"),
        ("Exact duplicate rows", f"{facts['exact_duplicate_rows']}"),
        ("Rows with duplicated feature values", f"{facts['duplicate_feature_rows']}"),
        ("Largest target value (USD 100,000)", f"{target_max:g}"),
        ("Rows at the largest target value", f"{facts['rows_at_target_max']}"),
        ("Rows with target >= 5.0", f"{facts['rows_target_ge_5']} "
                                    f"({facts['rows_target_ge_5_pct']:.2f}%)"),
        ("Largest HouseAge (years)", f"{age_max:g}"),
        ("Rows at the largest HouseAge", f"{facts['rows_at_houseage_max']}"),
    ], columns=["Property", "Value"])
    save_table(summary, name="q3_dataset_summary",
               caption="Dataset-level summary of California Housing (full data).",
               label="tab:q3_dataset_summary")
    return facts


# %% [markdown]
# ## Stage 2 (F3.2): split and training-only audit

# %%
def iqr_outliers(s: pd.Series) -> int:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


def vif_table(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each feature (standardized, training partition)."""
    Z = StandardScaler().fit_transform(X)
    out = {}
    for j, col in enumerate(X.columns):
        others = np.delete(Z, j, axis=1)
        r2 = LinearRegression().fit(others, Z[:, j]).score(others, Z[:, j])
        out[col] = 1.0 / (1.0 - r2)
    return pd.Series(out)


def run_split_and_audit() -> dict:
    summary = make_splits("reg")
    split_rows = []
    for part, label in [("train", "Train"), ("val", "Validation"), ("test", "Test"),
                        ("all", "All")]:
        dec = summary[part]["rows_per_target_decile"]
        split_rows.append({"Partition": label, "Rows": summary[part]["rows"],
                           "Share of rows (%)": round(100 * summary[part]["rows"]
                                                      / summary["all"]["rows"], 2),
                           "Rows per target decile (min to max)": f"{min(dec)} to {max(dec)}"})
    save_table(pd.DataFrame(split_rows), name="q3_split_sizes",
               caption="California Housing partitions: 60/20/20 split stratified by 10 "
               "quantile bins of the target, seed 42.", label="tab:q3_split_sizes",
               float_format="%.2f")

    X_tr, y_tr = load_partition("reg", "train")
    train = X_tr.assign(**{TARGET: y_tr})
    vif = vif_table(X_tr)
    rows = []
    for col in train.columns:
        s = train[col]
        out = iqr_outliers(s)
        rows.append({"Column": col, "Mean": s.mean(), "Std": s.std(), "Min": s.min(),
                     "Median": s.median(), "Max": s.max(), "Skewness": s.skew(),
                     "IQR outliers": out, "Outlier share (%)": 100 * out / len(s),
                     "VIF": vif.get(col, np.nan)})
    audit = pd.DataFrame(rows)
    save_table(audit, name="q3_audit",
               caption="Training partition (12,384 rows): summary statistics, skewness, IQR "
               "outlier counts (1.5 x IQR rule) and variance inflation factors (VIF) of the "
               "standardized features.", label="tab:q3_audit", float_format="%.3f",
               resize=True)

    corr = train.corr()
    corr.round(4).to_csv(config.TABLES / "q3_corr_train.csv")
    pairs = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(corr.loc[a, b]) > 0.7:
                pairs.append({"Column A": a, "Column B": b, "Pearson r": corr.loc[a, b]})
    pairs = pd.DataFrame(pairs, columns=["Column A", "Column B", "Pearson r"])
    save_table(pairs, name="q3_corr_pairs_train",
               caption="Pairs with |Pearson r| > 0.7 on the training partition.",
               label="tab:q3_corr_pairs_train", float_format="%.3f")

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.hist(y_tr, bins=60, color=PALETTE[0])
    ax.axvline(CAP, color=PALETTE[3], linestyle="--", linewidth=1.2, label="cap (5.0)")
    ax.set(xlabel="MedHouseVal (USD 100,000)", ylabel="Block groups",
           title="Target distribution, training partition")
    ax.legend(frameon=False)
    save_fig(fig, "q3_target_hist_train")

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title("Correlations, training partition")
    save_fig(fig, "q3_corr_heatmap_train")

    return {
        "split": summary,
        "train_rows": int(len(y_tr)),
        "train_target_ge_5": int((y_tr >= CAP).sum()),
        "train_target_skew": float(y_tr.skew()),
        "audit": audit.round(4).to_dict(orient="records"),
        "pairs_abs_r_gt_0.7": pairs.round(4).to_dict(orient="records"),
    }


# %% [markdown]
# ## Stage 3 (F3.3): models

# %%
def build(name: str, params: dict | None = None) -> Pipeline:
    est = {
        "Dummy": DummyRegressor(),
        "OLS": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(max_iter=50000),
        "Decision Tree": DecisionTreeRegressor(random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1),
    }[name]
    steps = ([("scale", StandardScaler())] if Q3_GRIDS[name]["scaled"] else [])
    pipe = Pipeline(steps + [("model", est)])
    if params:
        pipe.set_params(**params)
    return pipe


def fmt_params(params: dict) -> str:
    out = []
    for k, v in params.items():
        out.append(f"{k.split('__')[-1]}={v:.4g}" if isinstance(v, float) else
                   f"{k.split('__')[-1]}={v}")
    return ", ".join(out) if out else "-"


def tune_all(X: pd.DataFrame, y: pd.Series) -> dict:
    res = {}
    for name, spec in Q3_GRIDS.items():
        grid = {k: resolve(v) for k, v in spec["grid"].items()}
        start = time.perf_counter()
        gs = GridSearchCV(build(name), grid, scoring=SCORING, refit="rmse", cv=CV, n_jobs=-1,
                          return_train_score=True)
        gs.fit(X, y)
        seconds = time.perf_counter() - start
        cv = pd.DataFrame(gs.cv_results_).drop(columns=["params"])
        cv.to_csv(config.TABLES / f"q3_cv_results_{SLUG[name]}.csv", index=False)
        i = gs.best_index_
        best = {k: (v.item() if hasattr(v, "item") else v) for k, v in gs.best_params_.items()}
        res[name] = {
            "best_params": best,
            "n_configs": int(len(cv)),
            "search_seconds": round(seconds, 1),
            "cv_rmse_usd": usd(-cv.loc[i, "mean_test_rmse"]),
            "cv_rmse_std_usd": usd(cv.loc[i, "std_test_rmse"]),
            "cv_mae_usd": usd(-cv.loc[i, "mean_test_mae"]),
            "cv_r2": float(cv.loc[i, "mean_test_r2"]),
            "train_rmse_usd": usd(-cv.loc[i, "mean_train_rmse"]),
        }
        print(f"  {name:14s} CV RMSE {res[name]['cv_rmse_usd']:9,.0f} USD  "
              f"{fmt_params(best)}  ({seconds:.0f} s)")
    best_model = min(Q3_GRIDS, key=lambda n: res[n]["cv_rmse_usd"])
    res["_selection"] = {"R6_final_regression_model": best_model}

    rows = [{
        "Model": n,
        "Best parameters": fmt_params(res[n]["best_params"]),
        "Configs": res[n]["n_configs"],
        "CV RMSE (USD)": f"{res[n]['cv_rmse_usd']:,.0f} +/- {res[n]['cv_rmse_std_usd']:,.0f}",
        "CV MAE (USD)": f"{res[n]['cv_mae_usd']:,.0f}",
        "CV R2": f"{res[n]['cv_r2']:.4f}",
        "Train-fold RMSE (USD)": f"{res[n]['train_rmse_usd']:,.0f}",
        "R6": "selected" if n == best_model else "",
    } for n in Q3_GRIDS]
    save_table(pd.DataFrame(rows), name="q3_cv_summary",
               caption="Q3 tuning summary: best configuration per model by mean 5-fold CV RMSE "
               "on the training partition (mean +/- std over folds, USD). Train-fold RMSE is "
               "the mean error on the training folds.", label="tab:q3_cv_summary", resize=True)
    grid_rows = [{"Model": n, "Search space": "; ".join(f"{k.split('__')[-1]} in {v}"
                                                        for k, v in s["grid"].items()) or "-",
                  "Pipeline / fixed settings": Q3_FIXED[n]} for n, s in Q3_GRIDS.items()]
    save_table(pd.DataFrame(grid_rows), name="q3_grids",
               caption="Q3 search spaces (configs/grids.py). All models use the same 5-fold "
               "KFold CV (shuffle, seed 42) on the training partition and RMSE as the "
               "selection metric.", label="tab:q3_grids", resize=True)
    return res


# %% [markdown]
# ## Stage 4 (F3.4): complexity curves and [BONUS] B3 learning curves

# %%
def run_complexity(res: dict) -> dict:
    X_tr, y_tr = load_partition("reg", "train")
    X_va, y_va = load_partition("reg", "val")
    rows = []

    def record(family, value, pipe, n_features=None):
        cv = cross_validate(pipe, X_tr, y_tr, cv=CV, scoring="neg_root_mean_squared_error",
                            n_jobs=-1)
        fitted = clone(pipe).fit(X_tr, y_tr)
        p_tr, p_va = fitted.predict(X_tr), fitted.predict(X_va)
        rows.append({
            "Curve": family, "Complexity": value, "Features": n_features,
            "Train RMSE (USD)": usd(root_mean_squared_error(y_tr, p_tr)),
            "CV RMSE (USD)": usd(-cv["test_score"].mean()),
            "CV RMSE std (USD)": usd(cv["test_score"].std()),
            "Validation RMSE (USD)": usd(root_mean_squared_error(y_va, p_va)),
            "Extreme validation predictions": int(((p_va < 0) | (p_va > 2 * CAP)).sum()),
        })

    for d in range(1, 5):
        pipe = Pipeline([("poly", PolynomialFeatures(d, include_bias=False)),
                         ("scale", StandardScaler()), ("model", LinearRegression())])
        n_feat = PolynomialFeatures(d, include_bias=False).fit(X_tr.iloc[:5]).n_output_features_
        record("Polynomial degree (OLS)", d, pipe, n_feat)
    for depth in range(1, 26):
        record("Tree max_depth", depth, Pipeline([("model", DecisionTreeRegressor(
            max_depth=depth, random_state=SEED))]))
    df = pd.DataFrame(rows)
    save_table(df, name="q3_complexity",
               caption="Complexity curves: training RMSE (model fitted on the full training "
               "partition), 5-fold CV RMSE (training partition) and validation RMSE, in USD. "
               "Extreme predictions: validation predictions below 0 or above 10 (USD 1,000,000).",
               label="tab:q3_complexity", float_format="%.0f", resize=True)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.9))
    for ax, fam, xlab in [(a1, "Polynomial degree (OLS)", "Polynomial degree"),
                          (a2, "Tree max_depth", "max_depth")]:
        g = df[df["Curve"] == fam]
        ax.plot(g["Complexity"], g["Train RMSE (USD)"], "o-", color=PALETTE[0], label="train")
        ax.plot(g["Complexity"], g["CV RMSE (USD)"], "s-", color=PALETTE[1], label="5-fold CV")
        top = g[["CV RMSE (USD)", "Validation RMSE (USD)"]].to_numpy().max()
        log_scale = top / g["Train RMSE (USD)"].min() > 10
        if not log_scale:  # a +/- std band is not meaningful on a log axis
            ax.fill_between(g["Complexity"], g["CV RMSE (USD)"] - g["CV RMSE std (USD)"],
                            g["CV RMSE (USD)"] + g["CV RMSE std (USD)"], color=PALETTE[1],
                            alpha=0.2, label="CV +/- std")
        ax.plot(g["Complexity"], g["Validation RMSE (USD)"], "^-", color=PALETTE[2],
                label="validation")
        ax.set(xlabel=xlab, ylabel="RMSE (USD)", title=fam + (" (log scale)" if log_scale else ""))
        if log_scale:
            ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=8)
    a1.set_xticks(range(1, 5))
    fig.suptitle("Complexity curves (California Housing)")
    fig.tight_layout()
    save_fig(fig, "q3_complexity_curves")

    # [BONUS] B3 learning curves
    sizes = np.array([0.1, 0.25, 0.5, 0.75, 1.0])
    lc_rows = []
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for k, name in enumerate(["OLS", "Random Forest"]):
        est = build(name, res[name]["best_params"])
        n_abs, tr, te = learning_curve(est, X_tr, y_tr, train_sizes=sizes, cv=CV,
                                       scoring="neg_root_mean_squared_error", shuffle=True,
                                       random_state=SEED, n_jobs=-1)
        tr_m, te_m, te_s = -tr.mean(axis=1) * USD, -te.mean(axis=1) * USD, te.std(axis=1) * USD
        ax.plot(n_abs, tr_m, "o--", color=PALETTE[2 * k], label=f"{name}, training folds")
        ax.plot(n_abs, te_m, "s-", color=PALETTE[2 * k], label=f"{name}, CV")
        ax.fill_between(n_abs, te_m - te_s, te_m + te_s, color=PALETTE[2 * k], alpha=0.15)
        for n, a, b in zip(n_abs, tr_m, te_m):
            lc_rows.append({"Model": name, "Training rows": int(n), "Train RMSE (USD)": a,
                            "CV RMSE (USD)": b})
    ax.set(xlabel="Training rows", ylabel="RMSE (USD)",
           title="[BONUS B3] Learning curves (5-fold CV, training partition)")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "q3_learning_curves")
    lc = pd.DataFrame(lc_rows)
    save_table(lc, name="q3_learning_curves",
               caption="[BONUS B3] Learning curves: RMSE (USD) on the training folds and on the "
               "CV folds for increasing training-set size.", label="tab:q3_learning_curves",
               float_format="%.0f")
    return {"complexity": df.round(1).to_dict(orient="records"),
            "learning_curves_B3": lc.round(1).to_dict(orient="records")}


# %% [markdown]
# ## Stage 5 (F3.5): Ridge and Lasso in depth

# %%
def run_ridge_lasso(res: dict) -> dict:
    X_tr, y_tr = load_partition("reg", "train")
    out = {}

    # CV RMSE against alpha
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for ax, name in zip(axes, ["Ridge", "Lasso"]):
        cv = pd.read_csv(config.TABLES / f"q3_cv_results_{SLUG[name]}.csv")
        a = cv["param_model__alpha"].to_numpy(dtype=float)
        m, s = -cv["mean_test_rmse"].to_numpy() * USD, cv["std_test_rmse"].to_numpy() * USD
        ax.plot(a, m, "o-", color=PALETTE[0], markersize=3)
        ax.fill_between(a, m - s, m + s, color=PALETTE[0], alpha=0.2, label="mean +/- std")
        best = res[name]["best_params"]["model__alpha"]
        ax.axvline(best, color=PALETTE[3], linestyle="--", label=f"best alpha = {best:.3g}")
        ax.set_xscale("log")
        ax.set(xlabel="alpha", ylabel="CV RMSE (USD)", title=f"{name}: 5-fold CV RMSE")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "q3_ridge_lasso_cv")

    # Coefficient paths on standardized features
    paths = {}
    for name, model in [("Ridge", Ridge), ("Lasso", lambda alpha: Lasso(alpha=alpha,
                                                                        max_iter=50000))]:
        alphas = resolve(Q3_GRIDS[name]["grid"]["model__alpha"])
        coefs = []
        for a in alphas:
            pipe = Pipeline([("scale", StandardScaler()), ("model", model(alpha=a))])
            coefs.append(pipe.fit(X_tr, y_tr).named_steps["model"].coef_)
        paths[name] = (alphas, np.array(coefs))
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    for ax, name in zip(axes[:2], ["Ridge", "Lasso"]):
        alphas, coefs = paths[name]
        for j, f in enumerate(FEATURES):
            ax.plot(alphas, coefs[:, j], color=PALETTE[j % len(PALETTE)], label=f)
        ax.axvline(res[name]["best_params"]["model__alpha"], color="grey", linestyle="--")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xscale("log")
        ax.set(xlabel="alpha", ylabel="Coefficient (standardized features)",
               title=f"{name} coefficient paths")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(FEATURES), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.06))
    alphas, coefs = paths["Lasso"]
    nonzero = (np.abs(coefs) > 0).sum(axis=1)
    axes[2].plot(alphas, nonzero, "o-", color=PALETTE[3], markersize=3)
    axes[2].set_xscale("log")
    axes[2].set(xlabel="alpha", ylabel="Non-zero coefficients", title="Lasso sparsity",
                ylim=(-0.3, len(FEATURES) + 0.3))
    fig.tight_layout()
    save_fig(fig, "q3_coef_paths")
    out["lasso_nonzero_by_alpha"] = [[float(a), int(n)] for a, n in zip(alphas, nonzero)]
    pd.DataFrame({"alpha": alphas, "lasso_nonzero": nonzero}).to_csv(
        config.TABLES / "q3_lasso_nonzero.csv", index=False)

    # Sparsity on degree-2 polynomial features (analysis only; D028 for the alpha grids)
    Xp = Pipeline([("poly", PolynomialFeatures(2, include_bias=False)),
                   ("scale", StandardScaler())]).fit_transform(X_tr)
    sp_rows = []
    for name in ["Ridge", "Lasso"]:
        est = Ridge() if name == "Ridge" else Lasso(max_iter=50000)
        pipe = Pipeline([("poly", PolynomialFeatures(2, include_bias=False)),
                         ("scale", StandardScaler()), ("model", est)])
        alphas = POLY2_ALPHAS[name]
        gs = GridSearchCV(pipe, {"model__alpha": alphas}, scoring="neg_root_mean_squared_error",
                          cv=CV, n_jobs=-1).fit(X_tr, y_tr)
        coef = gs.best_estimator_.named_steps["model"].coef_
        if name == "Lasso":
            iters = Parallel(n_jobs=-1)(delayed(_lasso_iterations)(a, Xp, y_tr.to_numpy())
                                        for a in alphas)
            conv = f"{sum(i >= 50000 for i in iters)} of {len(alphas)}"
        else:
            conv = "n/a (closed-form solver)"
        sp_rows.append({"Model": f"{name} on degree-2 features", "Features": int(coef.size),
                        "Alpha grid": f"logspace({np.log10(alphas[0]):g}, "
                                      f"{np.log10(alphas[-1]):g}, {len(alphas)})",
                        "Best alpha (CV)": float(gs.best_params_["model__alpha"]),
                        "CV RMSE (USD)": usd(-gs.best_score_),
                        "Non-zero coefficients": int((np.abs(coef) > 0).sum()),
                        "Exactly zero coefficients": int((coef == 0).sum()),
                        "Alphas whose training fit hit max_iter": conv})
    sp = pd.DataFrame(sp_rows)
    save_table(sp, name="q3_poly2_sparsity",
               caption="Ridge vs Lasso on the 44 degree-2 polynomial features (standardized): "
               "alpha chosen by 5-fold CV on the training partition, the number of "
               "coefficients that are exactly zero, and how many alphas of the grid did not "
               "converge within max_iter=50000 when fitted on the full training partition.",
               label="tab:q3_poly2_sparsity",
               float_format="%.4g", resize=True)
    out["poly2_sparsity"] = sp.to_dict(orient="records")

    # Bootstrap coefficient stability (200 resamples of training rows)
    models = {
        "OLS": lambda: LinearRegression(),
        f"Ridge (CV alpha={res['Ridge']['best_params']['model__alpha']:.3g})":
            lambda: Ridge(alpha=res["Ridge"]["best_params"]["model__alpha"]),
        f"Lasso (CV alpha={res['Lasso']['best_params']['model__alpha']:.3g})":
            lambda: Lasso(alpha=res["Lasso"]["best_params"]["model__alpha"], max_iter=50000),
        "Ridge (alpha=1000, illustration)": lambda: Ridge(alpha=1000.0),
    }
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(X_tr), len(X_tr)) for _ in range(200)]
    stab = pd.DataFrame({"Feature": FEATURES})
    for label, make in models.items():
        full = Pipeline([("scale", StandardScaler()), ("model", make())]).fit(X_tr, y_tr)
        draws = np.array([Pipeline([("scale", StandardScaler()), ("model", make())])
                          .fit(X_tr.iloc[b], y_tr.iloc[b]).named_steps["model"].coef_
                          for b in boots])
        stab[f"{label}: coef"] = full.named_steps["model"].coef_
        stab[f"{label}: bootstrap std"] = draws.std(axis=0)
    save_table(stab, name="q3_coef_stability",
               caption="Coefficients on standardized features (fitted on the training partition) "
               "and their standard deviation over 200 bootstrap resamples of the training rows "
               "(seed 42). Correlated pairs: AveRooms-AveBedrms and Latitude-Longitude.",
               label="tab:q3_coef_stability", float_format="%.4f", resize=True)
    out["coef_stability"] = stab.round(5).to_dict(orient="records")
    return out


# %% [markdown]
# ## Stage 6 (F3.6): evaluation and residual analysis (validation partition)

# %%
def run_evaluation(res: dict) -> dict:
    X_tr, y_tr = load_partition("reg", "train")
    X_va, y_va = load_partition("reg", "val")
    best_name = res["_selection"]["R6_final_regression_model"]
    rows, preds = [], {}
    for name in Q3_GRIDS:
        model = build(name, res[name]["best_params"]).fit(X_tr, y_tr)
        p_tr, p_va = model.predict(X_tr), model.predict(X_va)
        preds[name] = p_va
        for part, y, p in [("train", y_tr, p_tr), ("validation", y_va, p_va)]:
            rows.append({"Model": name, "Partition": part,
                         "MAE (USD)": usd(mean_absolute_error(y, p)),
                         "RMSE (USD)": usd(root_mean_squared_error(y, p)),
                         "R2": r2_score(y, p)})
    met = pd.DataFrame(rows)
    wide = met.pivot(index="Model", columns="Partition").reindex(list(Q3_GRIDS))
    wide.columns = [f"{m} {p}" for m, p in wide.columns]
    wide = wide[[f"{m} {p}" for p in ["train", "validation"] for m in ["MAE (USD)", "RMSE (USD)", "R2"]]]
    save_table(wide.reset_index(), name="q3_metrics",
               caption="Training and validation metrics of the six tuned regression models "
               "(refitted on the full training partition). MAE and RMSE in USD.",
               label="tab:q3_metrics", float_format="%.4g", resize=True)
    pd.DataFrame({"y_true": y_va} | {f"pred_{SLUG[n]}": p for n, p in preds.items()}).to_csv(
        config.RESULTS / "q3_val_predictions.csv")

    # Residual plots: OLS and the R6 model
    show = ["OLS", best_name] if best_name != "OLS" else ["OLS"]
    fig, axes = plt.subplots(len(show), 3, figsize=(12.0, 3.6 * len(show)), squeeze=False)
    for r, name in enumerate(show):
        p = preds[name]
        resid = (y_va.to_numpy() - p) * USD
        capped = y_va.to_numpy() >= CAP
        ax = axes[r, 0]
        ax.scatter(y_va[~capped] * USD, p[~capped] * USD, s=3, alpha=0.3, color=PALETTE[0],
                   label="target < 5.0")
        ax.scatter(y_va[capped] * USD, p[capped] * USD, s=3, alpha=0.5, color=PALETTE[3],
                   label="target >= 5.0 (capped)")
        lim = [min(y_va.min(), p.min()) * USD, max(y_va.max(), p.max()) * USD]
        ax.plot(lim, lim, "k--", linewidth=0.8, label="y = x")
        ax.set(xlabel="Actual (USD)", ylabel="Predicted (USD)", title=f"{name}: predicted vs actual")
        ax.legend(frameon=False, fontsize=7, markerscale=3)
        ax = axes[r, 1]
        ax.scatter(p[~capped] * USD, resid[~capped], s=3, alpha=0.3, color=PALETTE[0])
        ax.scatter(p[capped] * USD, resid[capped], s=3, alpha=0.5, color=PALETTE[3])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(xlabel="Predicted (USD)", ylabel="Residual = actual - predicted (USD)",
               title=f"{name}: residuals vs predicted")
        ax = axes[r, 2]
        ax.hist(resid, bins=60, color=PALETTE[0])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(xlabel="Residual (USD)", ylabel="Block groups", title=f"{name}: residual histogram")
    for ax in axes.ravel():
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(USD_K)
        if ax.get_ylabel() != "Block groups":
            ax.yaxis.set_major_formatter(USD_K)
    fig.tight_layout()
    save_fig(fig, "q3_residual_plots")

    # Largest residuals of the R6 model
    p = pd.Series(preds[best_name], index=X_va.index)
    resid = y_va - p
    top = resid.abs().sort_values(ascending=False).index[:8]
    tab = X_va.loc[top].copy()
    tab.insert(0, "Row", top)
    tab["Actual (USD)"] = y_va[top] * USD
    tab["Predicted (USD)"] = p[top] * USD
    tab["Residual (USD)"] = resid[top] * USD
    tab["Capped target"] = np.where(y_va[top] >= CAP, "yes", "no")
    save_table(tab, name="q3_top_residuals",
               caption=f"Eight validation block groups with the largest absolute residuals of "
               f"the {best_name} model (rule R6). Residual = actual - predicted.",
               label="tab:q3_top_residuals", float_format="%.4g", resize=True)

    capped = y_va >= CAP
    summ = []
    for label, m in [("target < 5.0", ~capped), ("target >= 5.0 (capped)", capped)]:
        summ.append({"Group": label, "Rows": int(m.sum()),
                     "Mean residual (USD)": usd(resid[m].mean()),
                     "MAE (USD)": usd(resid[m].abs().mean())})
    dec = pd.qcut(p, 10, labels=[f"D{i}" for i in range(1, 11)])
    for d in dec.cat.categories:
        m = dec == d
        summ.append({"Group": f"prediction decile {d} ({usd(p[m].min()):,.0f} to "
                              f"{usd(p[m].max()):,.0f})",
                     "Rows": int(m.sum()), "Mean residual (USD)": usd(resid[m].mean()),
                     "MAE (USD)": usd(resid[m].abs().mean())})
    summ = pd.DataFrame(summ)
    save_table(summ, name="q3_residual_summary",
               caption=f"Validation residuals of the {best_name} model: capped vs uncapped "
               "targets and by decile of the prediction. Residual = actual - predicted (USD).",
               label="tab:q3_residual_summary", float_format="%.0f")
    return {"metrics": met.round(4).to_dict(orient="records"),
            "top_residuals": tab.round(4).to_dict(orient="records"),
            "residual_summary": summ.round(1).to_dict(orient="records"),
            "val_rows": int(len(y_va)), "val_capped": int(capped.sum())}


# %%
if __name__ == "__main__":
    with timed_run("q3_regression"):
        facts = {"structural": run_structural_audit()}
        print("F3.2 split and training-only audit")
        facts["audit"] = run_split_and_audit()
        X_tr, y_tr = load_partition("reg", "train")
        print("F3.3 tuning (5-fold KFold CV on train)")
        res = tune_all(X_tr, y_tr)
        facts["tuning"] = res
        print("F3.4 complexity curves and B3")
        facts |= run_complexity(res)
        print("F3.5 Ridge and Lasso")
        facts |= run_ridge_lasso(res)
        print("F3.6 evaluation")
        facts |= run_evaluation(res)
        FACTS_PATH.write_text(json.dumps(facts, indent=2, default=float), encoding="utf-8")
        print(json.dumps(res["_selection"]))
