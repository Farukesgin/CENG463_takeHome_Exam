# %% [markdown]
# # Q5: Robustness, statistical comparison and model selection
#
# F5.2  repeated stratified CV (5 folds x 3 repeats, seed 42) of the seven frozen candidates
#       on the training partition, identical folds for all models; out-of-fold predictions.
# F5.4  robustness on the validation partition: MCAR missing cells (0-50%) in all inputs,
#       five corruption seeds per rate, identical masks for every model (decision K5b).
# F5.5  paired bootstrap of the Macro-F1 difference for the R4 pair (B = 10,000, sampling
#       unit = validation example), plus the class-stratified variant ([BONUS] B4) and the
#       same analysis on training out-of-fold predictions.
# F5.6  cost table (fit and inference time) and the raw multi-criteria table.
# Hyperparameters are frozen (results/q2_best_params.json, results/q4_best_params.json).
# The test partition is not used here.

# %%
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, cross_validate

from src import config
from src.data import load_partition
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.q2_classifiers import BEST_PARAMS_PATH as Q2_BEST
from src.q2_classifiers import CV as CV5
from src.q2_classifiers import build_pipeline as q2_pipeline
from src.q4_ensembles import boosting_pipeline, rf_pipeline
from src.q4_trees import BEST_PATH as Q4_BEST
from src.q4_trees import tree_pipeline
from src.utils import timed_run

SEED = config.SEED
RCV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
SEVERITIES = [0.0, 0.1, 0.2, 0.3, 0.5]
CORRUPTION_SEEDS = [0, 1, 2, 3, 4]
B = 10_000
LINEAR_PROBABILISTIC = ["Logistic Regression", "Gaussian NB"]
ENSEMBLES = ["Random Forest", "AdaBoost", "Gradient Boosting"]
FACTS_PATH = config.RESULTS / "q5_facts.json"


def candidates(n_jobs: int = 1) -> dict:
    """The seven frozen candidates (decision K5a), unfitted."""
    q2 = json.loads(Q2_BEST.read_text(encoding="utf-8"))
    q4 = json.loads(Q4_BEST.read_text(encoding="utf-8"))
    return {
        "Logistic Regression": q2_pipeline("Logistic Regression",
                                           q2["Logistic Regression"]["best_params"]),
        "Gaussian NB": q2_pipeline("Gaussian NB", q2["Gaussian NB"]["best_params"]),
        "kNN": q2_pipeline("kNN", q2["kNN"]["best_params"]),
        "Decision Tree": tree_pipeline(q4["Decision Tree"]["best_params"]),
        "Random Forest": rf_pipeline(q4["Random Forest"]["best_params"], n_jobs=n_jobs),
        "AdaBoost": boosting_pipeline("AdaBoost", q4["AdaBoost"]["best_config"],
                                      q4["AdaBoost"]["best_n_estimators"]),
        "Gradient Boosting": boosting_pipeline("Gradient Boosting",
                                               q4["Gradient Boosting"]["best_config"],
                                               q4["Gradient Boosting"]["best_n_estimators"]),
    }


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Binary Macro-F1 from counts (fast, identical to sklearn's f1_score average='macro')."""
    t, p = y_true.astype(bool), y_pred.astype(bool)
    tp1, fp1, fn1 = np.sum(t & p), np.sum(~t & p), np.sum(t & ~p)
    tp0, fp0, fn0 = np.sum(~t & ~p), fn1, fp1
    f1_1 = 2 * tp1 / (2 * tp1 + fp1 + fn1) if (2 * tp1 + fp1 + fn1) else 0.0
    f1_0 = 2 * tp0 / (2 * tp0 + fp0 + fn0) if (2 * tp0 + fp0 + fn0) else 0.0
    return (f1_0 + f1_1) / 2


# %% [markdown]
# ## F5.2 Repeated cross-validation with frozen hyperparameters

# %%
def run_repeated_cv() -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    rows, folds, oof = [], [], pd.DataFrame({"y_true": y_tr})
    for name, est in candidates().items():
        res = cross_validate(est, X_tr, y_tr, cv=RCV, scoring={"f1": "f1_macro", "acc": "accuracy"},
                             n_jobs=-1)
        f1s, accs = res["test_f1"], res["test_acc"]
        for k, (f, a) in enumerate(zip(f1s, accs)):
            folds.append({"Model": name, "Repeat": k // 5 + 1, "Fold": k % 5 + 1,
                          "Macro-F1": f, "Accuracy": a})
        rows.append({"Model": name, "Macro-F1 mean": f1s.mean(), "Macro-F1 std": f1s.std(),
                     "Macro-F1 min": f1s.min(), "Macro-F1 max": f1s.max(),
                     "Accuracy mean": accs.mean(), "Accuracy std": accs.std()})
        oof[name] = cross_val_predict(est, X_tr, y_tr, cv=CV5, method="predict", n_jobs=-1)
        print(f"  {name:20s} Macro-F1 {f1s.mean():.4f} +/- {f1s.std():.4f}")
    cv = pd.DataFrame(rows)
    pd.DataFrame(folds).to_csv(config.TABLES / "q5_cv_folds.csv", index=False)
    oof.to_csv(config.RESULTS / "q5_oof_predictions.csv")
    save_table(cv, name="q5_cv",
               caption="Repeated stratified cross-validation (5 folds x 3 repeats, seed 42) of the "
               "seven frozen candidates on the training partition; all models use the same 15 "
               "folds.", label="tab:q5_cv", float_format="%.4f", resize=True)

    folds_df = pd.DataFrame(folds)
    order = cv.sort_values("Macro-F1 mean", ascending=False)["Model"].tolist()
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    data = [folds_df.loc[folds_df["Model"] == m, "Macro-F1"].to_numpy() for m in order]
    bp = ax.boxplot(data, patch_artist=True, medianprops={"color": "black"})
    for patch, k in zip(bp["boxes"], range(len(order))):
        patch.set_facecolor(PALETTE[k % len(PALETTE)])
        patch.set_alpha(0.6)
    for k, d in enumerate(data):
        ax.scatter(np.full(len(d), k + 1) + np.linspace(-0.12, 0.12, len(d)), d, s=8,
                   color="black", alpha=0.6, zorder=3)
    ax.set_xticks(range(1, len(order) + 1), order, rotation=20, ha="right")
    ax.set_ylabel("Macro-F1 (15 folds)")
    ax.set_title("Repeated stratified CV of the frozen candidates (training partition)")
    save_fig(fig, "q5_cv_boxplot")

    ens = cv[cv["Model"].isin(ENSEMBLES)].sort_values("Macro-F1 mean", ascending=False).iloc[0]
    lin = cv[cv["Model"].isin(LINEAR_PROBABILISTIC)].sort_values("Macro-F1 mean",
                                                                 ascending=False).iloc[0]
    return {"repeated_cv": cv.round(5).to_dict(orient="records"),
            "R4_pair": {"ensemble": ens["Model"], "linear_probabilistic": lin["Model"]}}


# %% [markdown]
# ## F5.4 Robustness: MCAR missing cells on the validation partition

# %%
def corrupted_copies(X: pd.DataFrame):
    """Yield (severity, seed, corrupted X, mask); the same copies are used for every model."""
    for sev in SEVERITIES:
        for k in CORRUPTION_SEEDS:
            rng = np.random.default_rng([SEED, k])
            mask = rng.random(X.shape) < sev
            Xc = X.copy()
            for j, col in enumerate(X.columns):
                Xc.loc[mask[:, j], col] = np.nan
            yield sev, k, Xc, mask


def run_robustness(fitted: dict) -> dict:
    X_va, y_va = load_partition("clf", "val")
    y = y_va.to_numpy()
    rows, masks = [], {}
    for sev, k, Xc, mask in corrupted_copies(X_va):
        masks[f"severity_{int(sev * 100):02d}_seed_{k}"] = mask
        for name, model in fitted.items():
            rows.append({"Model": name, "Severity": sev, "Seed": k,
                         "Macro-F1": macro_f1(y, model.predict(Xc)),
                         "Missing cells (%)": 100 * mask.mean()})
    np.savez_compressed(config.RESULTS / "q5_robustness_masks.npz", **masks)
    runs = pd.DataFrame(rows)
    runs.to_csv(config.TABLES / "q5_robustness_runs.csv", index=False)

    agg = runs.groupby(["Model", "Severity"])["Macro-F1"].agg(["mean", "std"]).reset_index()
    table = []
    for name in fitted:
        g = agg[agg["Model"] == name].set_index("Severity")
        clean = g.loc[0.0, "mean"]
        area = np.trapezoid(g["mean"].to_numpy(), g.index.to_numpy()) / (SEVERITIES[-1]
                                                                          - SEVERITIES[0])
        row = {"Model": name}
        for sev in SEVERITIES:
            row[f"{int(sev * 100)}%"] = f"{g.loc[sev, 'mean']:.4f} +/- {g.loc[sev, 'std']:.4f}"
        row["Relative drop at 50% (%)"] = 100 * (clean - g.loc[0.5, "mean"]) / clean
        row["Normalized AUC"] = area
        table.append(row)
    table = pd.DataFrame(table)
    save_table(table, name="q5_robustness",
               caption="Validation Macro-F1 (mean +/- std over five corruption seeds) when a share "
               "of all input cells is set missing completely at random; identical masks for every "
               "model, models fitted on the clean training partition. Normalized AUC = area under "
               "the mean curve divided by the severity range (0 to 0.5).",
               label="tab:q5_robustness", float_format="%.4f", resize=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for k, name in enumerate(fitted):
        g = agg[agg["Model"] == name]
        ax.errorbar(100 * g["Severity"], g["mean"], yerr=g["std"], marker="o", capsize=3,
                    color=PALETTE[k % len(PALETTE)], label=name)
    ax.set(xlabel="Missing input cells (%, MCAR)", ylabel="Validation Macro-F1",
           title="Robustness to missing inputs (5 corruption seeds, error bar = std)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save_fig(fig, "q5_robustness")
    return {"robustness": table.round(5).to_dict(orient="records"),
            "robustness_curve": agg.round(5).to_dict(orient="records")}


# %% [markdown]
# ## F5.5 Paired bootstrap of the Macro-F1 difference (R4 pair)

# %%
def bootstrap_deltas(y, pa, pb, rng, stratified: bool = False) -> np.ndarray:
    n = len(y)
    idx_pos, idx_neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = np.empty(B)
    for b in range(B):
        if stratified:
            idx = np.concatenate([rng.choice(idx_pos, len(idx_pos)),
                                  rng.choice(idx_neg, len(idx_neg))])
        else:
            idx = rng.integers(0, n, n)
        out[b] = macro_f1(y[idx], pa[idx]) - macro_f1(y[idx], pb[idx])
    return out


def run_bootstrap(fitted: dict, pair: dict) -> dict:
    X_va, y_va = load_partition("clf", "val")
    y = y_va.to_numpy()
    a, b = pair["ensemble"], pair["linear_probabilistic"]
    pa, pb = fitted[a].predict(X_va), fitted[b].predict(X_va)
    assert abs(macro_f1(y, pa) - f1_score(y, pa, average="macro")) < 1e-12
    oof = pd.read_csv(config.RESULTS / "q5_oof_predictions.csv", index_col=0)
    yo = oof["y_true"].to_numpy()

    settings = [
        ("Validation, ordinary bootstrap", y, pa, pb, False),
        ("Validation, class-stratified bootstrap [BONUS B4]", y, pa, pb, True),
        ("Training out-of-fold predictions, ordinary bootstrap", yo, oof[a].to_numpy(),
         oof[b].to_numpy(), False),
    ]
    rows, dists = [], {}
    for label, yy, xa, xb, strat in settings:
        rng = np.random.default_rng(SEED)
        d = bootstrap_deltas(yy, xa, xb, rng, stratified=strat)
        dists[label] = d
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"Setting": label, "Sampling unit": "example", "B": B, "n": len(yy),
                     "Observed difference": macro_f1(yy, xa) - macro_f1(yy, xb),
                     "Bootstrap mean": d.mean(), "95% CI low": lo, "95% CI high": hi,
                     "Share of resamples with difference <= 0": float((d <= 0).mean())})
    table = pd.DataFrame(rows)
    save_table(table, name="q5_bootstrap",
               caption=f"Paired bootstrap of the Macro-F1 difference {a} minus {b} (rule R4): "
               f"B = {B:,} resamples of examples with replacement (seed 42), the same resampled "
               "indices for both models, 95% percentile interval.",
               label="tab:q5_bootstrap", float_format="%.4f", resize=True)

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for k, (label, d) in enumerate(dists.items()):
        ax.hist(d, bins=60, alpha=0.45, color=PALETTE[k], label=label, density=True)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel=f"Macro-F1({a}) - Macro-F1({b})", ylabel="Density",
           title=f"Paired bootstrap distribution (B = {B:,})")
    ax.legend(frameon=False, fontsize=7)
    save_fig(fig, "q5_bootstrap")
    return {"bootstrap": table.round(6).to_dict(orient="records"), "R4_pair": pair}


# %% [markdown]
# ## F5.6 Cost table and raw multi-criteria inputs

# %%
def run_costs(cv_rows: list, robust_rows: list) -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    X_va, _ = load_partition("clf", "val")
    rows = []
    for name, est in candidates(n_jobs=1).items():
        fit_t = []
        for _ in range(3):
            model = clone(est)
            start = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_t.append(time.perf_counter() - start)
        pred_t = []
        for _ in range(5):
            start = time.perf_counter()
            model.predict_proba(X_va)
            pred_t.append(time.perf_counter() - start)
        rows.append({"Model": name, "Fit time (s)": float(np.median(fit_t)),
                     "Inference (ms / 1000 rows)": float(np.median(pred_t)) / len(X_va) * 1e6})
        print(f"  {name:20s} fit {rows[-1]['Fit time (s)']:.3f} s")
    cost = pd.DataFrame(rows)
    save_table(cost, name="q5_cost",
               caption="Training and inference cost of the seven candidates: fit on the full "
               "training partition with n_jobs = 1 (median of 3 runs); predict_proba on the "
               "validation partition (median of 5 runs, scaled to 1000 rows).",
               label="tab:q5_cost", float_format="%.4f")

    cv = pd.DataFrame(cv_rows).set_index("Model")
    rob = pd.DataFrame(robust_rows).set_index("Model")
    raw = pd.DataFrame({
        "Model": cost["Model"],
        "Predictive performance: CV Macro-F1 (higher better)":
            cv.loc[cost["Model"], "Macro-F1 mean"].to_numpy(),
        "Robustness: normalized AUC (higher better)":
            rob.loc[cost["Model"], "Normalized AUC"].to_numpy(),
        "Training cost: fit time in s (lower better)": cost["Fit time (s)"].to_numpy(),
        "Inference cost: ms per 1000 rows (lower better)":
            cost["Inference (ms / 1000 rows)"].to_numpy(),
    })
    raw.to_csv(config.TABLES / "q5_criteria_raw.csv", index=False)
    return {"cost": cost.round(5).to_dict(orient="records"),
            "criteria_raw": raw.round(5).to_dict(orient="records")}


# %%
if __name__ == "__main__":
    with timed_run("q5_selection"):
        print("F5.2 repeated CV")
        facts = run_repeated_cv()
        print("Fitting the frozen candidates on the training partition")
        X_tr, y_tr = load_partition("clf", "train")
        fitted = {n: clone(e).fit(X_tr, y_tr) for n, e in candidates(n_jobs=-1).items()}
        print("F5.4 robustness")
        facts |= run_robustness(fitted)
        print("F5.5 paired bootstrap, pair:", facts["R4_pair"])
        facts |= run_bootstrap(fitted, facts["R4_pair"])
        print("F5.6 cost table (timing, n_jobs = 1)")
        facts |= run_costs(facts["repeated_cv"], facts["robustness"])
        FACTS_PATH.write_text(json.dumps(facts, indent=2, default=float), encoding="utf-8")
        print(json.dumps(facts["bootstrap"], indent=2, default=float))
