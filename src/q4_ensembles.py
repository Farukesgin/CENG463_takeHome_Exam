# %% [markdown]
# # Q4: Random forest (F4.3) and boosting (F4.4)
#
# Tuning uses 5-fold stratified CV on the training partition (Macro-F1, rule R1).
# Boosting uses a staged CV: each configuration is fitted once per fold with the maximum
# number of estimators and every stage is scored with staged_predict. The validation
# partition is used only for descriptive curves (n_estimators, tree correlation).
# The test partition is not used.

# %%
import itertools
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from configs.grids import BOOSTING_MAX_ESTIMATORS, Q4_GRIDS, RF_N_ESTIMATORS
from src import config
from src.data import load_partition
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.preprocess import make_preprocessor
from src.q2_classifiers import CV, SCORING
from src.q4_trees import BEST_PATH, fmt_params, update_best
from src.utils import timed_run

SEED = config.SEED
N_CURVE = [1, 5, 10, 25, 50, 100, 200, 400, 800]


def rf_pipeline(params: dict | None = None, n_jobs: int = 1) -> Pipeline:
    pipe = Pipeline([("pre", make_preprocessor("tree")),
                     ("clf", RandomForestClassifier(n_estimators=RF_N_ESTIMATORS,
                                                    random_state=SEED, n_jobs=n_jobs))])
    if params:
        pipe.set_params(**params)
    return pipe


class ClassWeightedBooster(ClassifierMixin, BaseEstimator):
    """Wrap a boosting classifier and pass class weights as sample weights.

    AdaBoost and GradientBoosting have no class_weight argument. With
    class_weight="balanced", balanced sample weights are computed in fit() from the
    labels it receives (inside cross-validation: the training fold only).
    """

    def __init__(self, estimator=None, class_weight=None):
        self.estimator = estimator
        self.class_weight = class_weight

    def fit(self, X, y):
        y = np.asarray(y)
        weights = compute_sample_weight(self.class_weight, y) if self.class_weight else None
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=weights)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def staged_predict(self, X):
        return self.estimator_.staged_predict(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


def booster(model: str, cfg: dict, n_estimators: int = BOOSTING_MAX_ESTIMATORS):
    if model == "AdaBoost":
        base = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=cfg["base_max_depth"]),
            n_estimators=n_estimators, learning_rate=cfg["learning_rate"], random_state=SEED)
    else:
        base = GradientBoostingClassifier(n_estimators=n_estimators,
                                          learning_rate=cfg["learning_rate"],
                                          max_depth=cfg["max_depth"], random_state=SEED)
    return ClassWeightedBooster(base, class_weight=cfg.get("class_weight"))


def boosting_pipeline(model: str, cfg: dict, n_estimators: int) -> Pipeline:
    return Pipeline([("pre", make_preprocessor("tree")),
                     ("clf", booster(model, cfg, n_estimators))])


def cfg_label(cfg: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in cfg.items())


# %% [markdown]
# ## F4.3 Random forest

# %%
def run_rf() -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    X_va, y_va = load_partition("clf", "val")
    start = time.perf_counter()
    gs = GridSearchCV(rf_pipeline(), Q4_GRIDS["Random Forest"], scoring=SCORING,
                      refit=False, cv=CV, n_jobs=-1, return_train_score=True)
    gs.fit(X_tr, y_tr)
    seconds = time.perf_counter() - start
    cv = pd.DataFrame(gs.cv_results_).drop(columns=["params"])
    for c in ["param_clf__max_depth", "param_clf__class_weight", "param_clf__max_features"]:
        cv[c] = cv[c].astype(object).where(cv[c].notna(), "None").astype(str)
    cv.to_csv(config.TABLES / "q4_cv_results_rf.csv", index=False)
    i = int(cv["mean_test_f1_macro"].idxmax())
    best = gs.cv_results_["params"][i]
    info = {"best_params": best, "n_configs": int(len(cv)), "search_seconds": round(seconds, 1),
            "cv_f1_macro_mean": float(cv.loc[i, "mean_test_f1_macro"]),
            "cv_f1_macro_std": float(cv.loc[i, "std_test_f1_macro"]),
            "train_f1_macro_mean": float(cv.loc[i, "mean_train_f1_macro"]),
            "cv_roc_auc_mean": float(cv.loc[i, "mean_test_roc_auc"]),
            "cv_average_precision_mean": float(cv.loc[i, "mean_test_average_precision"])}
    update_best("Random Forest", info)
    print(f"  RF best CV Macro-F1 {info['cv_f1_macro_mean']:.4f} +/- {info['cv_f1_macro_std']:.4f}"
          f"  {fmt_params(best)}  ({seconds:.0f} s)")

    grid = pd.DataFrame({
        "max_depth": cv["param_clf__max_depth"], "max_features": cv["param_clf__max_features"],
        "class_weight": cv["param_clf__class_weight"],
        "CV Macro-F1": [f"{m:.4f} +/- {s:.4f}" for m, s in
                        zip(cv["mean_test_f1_macro"], cv["std_test_f1_macro"])],
        "Train Macro-F1": cv["mean_train_f1_macro"].map("{:.4f}".format),
        "Train - CV": (cv["mean_train_f1_macro"] - cv["mean_test_f1_macro"]).map("{:.4f}".format),
    })
    save_table(grid, name="q4_rf_grid",
               caption=f"Random forest grid ({RF_N_ESTIMATORS} trees): 5-fold stratified CV and "
               "training-fold Macro-F1 on the training partition.", label="tab:q4_rf_grid",
               resize=True)

    # n_estimators curve with warm start: OOB (training partition) and validation Macro-F1
    pre = make_preprocessor("tree").fit(X_tr)
    Xt_tr, Xt_va = pre.transform(X_tr), pre.transform(X_va)
    rf_params = {k.replace("clf__", ""): v for k, v in best.items()}
    rf = RandomForestClassifier(warm_start=True, oob_score=True, random_state=SEED, n_jobs=-1,
                                **rf_params)
    curve = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in N_CURVE:
            rf.set_params(n_estimators=n)
            rf.fit(Xt_tr, y_tr)
            oob = rf.oob_decision_function_
            ok = ~np.isnan(oob).any(axis=1)
            curve.append({"Trees": n,
                          "OOB Macro-F1": f1_score(y_tr[ok], oob[ok].argmax(axis=1),
                                                   average="macro"),
                          "OOB coverage (%)": 100 * ok.mean(),
                          "Validation Macro-F1": f1_score(y_va, rf.predict(Xt_va),
                                                          average="macro")})
    curve = pd.DataFrame(curve)
    save_table(curve, name="q4_rf_n_estimators",
               caption="Random forest (best configuration) with increasing number of trees: "
               "out-of-bag Macro-F1 on the training partition and validation Macro-F1. OOB "
               "coverage = share of training rows with at least one out-of-bag tree.",
               label="tab:q4_rf_n_estimators")

    # Tree correlation vs max_features
    rows = []
    for mf in ["sqrt", 0.3, 0.6, 1.0]:
        params = dict(rf_params, max_features=mf, n_estimators=RF_N_ESTIMATORS)
        forest = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params).fit(Xt_tr, y_tr)
        trees = forest.estimators_[:50]
        P = np.array([t.predict_proba(Xt_va)[:, 1] for t in trees])
        C = np.corrcoef(P)
        upper = C[np.triu_indices_from(C, k=1)]
        single = [f1_score(y_va, (p >= 0.5).astype(int), average="macro") for p in P]
        rows.append({"max_features": str(mf) + (" (= bagging)" if mf == 1.0 else ""),
                     "Mean pairwise correlation of tree P(yes)": float(np.nanmean(upper)),
                     "Mean single-tree Macro-F1": float(np.mean(single)),
                     "Forest Macro-F1": f1_score(y_va, forest.predict(Xt_va), average="macro")})
    corr = pd.DataFrame(rows)
    corr["Forest - single tree"] = corr["Forest Macro-F1"] - corr["Mean single-tree Macro-F1"]
    save_table(corr, name="q4_tree_corr",
               caption="Tree correlation study on the validation partition: mean pairwise Pearson "
               "correlation of the predicted P(yes) of 50 trees, their mean Macro-F1, and the "
               f"Macro-F1 of the {RF_N_ESTIMATORS}-tree forest, for different max_features "
               "(other settings as in the best configuration).", label="tab:q4_tree_corr",
               resize=True)

    plot_rf_curves(curve, corr)
    return {"rf": info, "rf_n_estimators": curve.round(4).to_dict(orient="records"),
            "tree_corr": corr.round(4).to_dict(orient="records")}


def plot_rf_curves(curve: pd.DataFrame, corr: pd.DataFrame) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    a1.plot(curve["Trees"], curve["OOB Macro-F1"], "o-", color=PALETTE[0], label="OOB (training)")
    a1.plot(curve["Trees"], curve["Validation Macro-F1"], "s-", color=PALETTE[1],
            label="validation")
    a1.set_xscale("log")
    a1.set(xlabel="Number of trees", ylabel="Macro-F1", title="Random forest: number of trees")
    a1.legend(frameon=False, fontsize=8)
    x = np.arange(len(corr))
    bars = a2.bar(x, corr["Mean pairwise correlation of tree P(yes)"], color=PALETTE[0],
                  alpha=0.8, label="mean pairwise tree correlation")
    for b, v in zip(bars, corr["Mean pairwise correlation of tree P(yes)"]):
        a2.text(b.get_x() + b.get_width() / 2, v / 2, f"{v:.3f}", ha="center", color="white",
                fontsize=8)
    a2.set_xticks(x, corr["max_features"], fontsize=8)
    a2.set(xlabel="max_features", ylabel="Mean pairwise tree correlation",
           title="Tree correlation vs max_features (validation)")
    a3 = a2.twinx()
    a3.plot(x, corr["Forest Macro-F1"], "o-", color=PALETTE[3], label="forest Macro-F1")
    a3.plot(x, corr["Mean single-tree Macro-F1"], "s--", color=PALETTE[2],
            label="mean single-tree Macro-F1")
    a3.set_ylabel("Validation Macro-F1")
    a3.grid(False)
    h1, l1 = a2.get_legend_handles_labels()
    h2, l2 = a3.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    save_fig(fig, "q4_rf_curves")


# %% [markdown]
# ## F4.4 Boosting with staged CV

# %%
def _staged_fold(model: str, cfg: dict, fold: int, tr_idx, va_idx, X, y) -> dict:
    pre = make_preprocessor("tree").fit(X.iloc[tr_idx])
    Xa, Xb = pre.transform(X.iloc[tr_idx]), pre.transform(X.iloc[va_idx])
    ya, yb = y.iloc[tr_idx].to_numpy(), y.iloc[va_idx].to_numpy()
    m = booster(model, cfg).fit(Xa, ya)
    tr = [f1_score(ya, p, average="macro") for p in m.staged_predict(Xa)]
    va = [f1_score(yb, p, average="macro") for p in m.staged_predict(Xb)]
    n = BOOSTING_MAX_ESTIMATORS
    pad = lambda a: np.array(a + [a[-1]] * (n - len(a)))  # noqa: E731 (early stop: repeat last)
    return {"model": model, "cfg": cfg_label(cfg), "fold": fold, "fitted_stages": len(va),
            "train": pad(tr), "val": pad(va)}


def plot_boosting_curves(long: pd.DataFrame, out: dict, rf_curve: pd.DataFrame) -> None:
    """CV (solid) and training-fold (dotted) Macro-F1 against the number of estimators for
    each learning rate, at the selected depth and class weighting of each boosting model."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    for ax, model, depth_key in [(axes[0], "AdaBoost", "base_max_depth"),
                                 (axes[1], "Gradient Boosting", "max_depth")]:
        best_cfg = out[model]["best_config"]
        for k, lr in enumerate(Q4_GRIDS[model]["learning_rate"]):
            cfg_s = cfg_label({**best_cfg, "learning_rate": lr})
            gg = long[(long["model"] == model) & (long["config"] == cfg_s)]
            oscillating = float(np.abs(np.diff(gg["cv_f1_mean"].to_numpy())).max()) > 0.1
            style = {"linewidth": 0.5, "alpha": 0.35} if oscillating else {"linewidth": 1.4}
            label = f"CV, learning_rate={lr}" + (" (oscillates)" if oscillating else "")
            ax.plot(gg["n_estimators"], gg["cv_f1_mean"], color=PALETTE[k], label=label, **style)
            ax.plot(gg["n_estimators"], gg["train_f1_mean"], color=PALETTE[k], linestyle=":",
                    linewidth=0.9, alpha=0.35 if oscillating else 0.9)
        ax.plot(rf_curve["Trees"], rf_curve["OOB Macro-F1"], "k--o", markersize=3,
                label="random forest, OOB (reference)")
        ax.set_xscale("log")
        ax.set(xlabel="Number of estimators",
               title=f"{model}\n({depth_key}={best_cfg[depth_key]}, "
                     f"class_weight={best_cfg.get('class_weight')}; dotted = training folds)")
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncol=2)
    axes[0].set_ylabel("Macro-F1")
    fig.tight_layout()
    save_fig(fig, "q4_boosting_curves")


def run_boosting(rf_curve: pd.DataFrame) -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    jobs = []
    for model in ["AdaBoost", "Gradient Boosting"]:
        keys = list(Q4_GRIDS[model])
        for values in itertools.product(*Q4_GRIDS[model].values()):
            cfg = dict(zip(keys, values))
            for fold, (a, b) in enumerate(CV.split(X_tr, y_tr)):
                jobs.append((model, cfg, fold, a, b))
    start = time.perf_counter()
    results = Parallel(n_jobs=-1, verbose=0)(
        delayed(_staged_fold)(m, c, f, a, b, X_tr, y_tr) for m, c, f, a, b in jobs)
    seconds = time.perf_counter() - start
    print(f"  staged CV: {len(jobs)} fits in {seconds:.0f} s")

    stages = np.arange(1, BOOSTING_MAX_ESTIMATORS + 1)
    long_rows = []
    for (model, cfg_s), grp in pd.DataFrame(results).groupby(["model", "cfg"], sort=False):
        tr = np.vstack(grp["train"].to_numpy())
        va = np.vstack(grp["val"].to_numpy())
        long_rows.append(pd.DataFrame({
            "model": model, "config": cfg_s, "n_estimators": stages,
            "train_f1_mean": tr.mean(axis=0), "cv_f1_mean": va.mean(axis=0),
            "cv_f1_std": va.std(axis=0), "min_fitted_stages": int(grp["fitted_stages"].min())}))
    long = pd.concat(long_rows, ignore_index=True)
    long.to_csv(config.TABLES / "q4_boosting_staged_cv.csv", index=False)

    out, summary_rows = {}, []
    for model in ["AdaBoost", "Gradient Boosting"]:
        g = long[long["model"] == model]
        top = g["cv_f1_mean"].max()
        cand = g[np.isclose(g["cv_f1_mean"], top, rtol=0, atol=1e-12)]
        b = cand.sort_values(["n_estimators"]).iloc[0]
        cfg = next(c for (m, c, *_rest) in jobs if m == model and cfg_label(c) == b["config"])
        out[model] = {"best_config": cfg, "best_n_estimators": int(b["n_estimators"]),
                      "cv_f1_macro_mean": float(b["cv_f1_mean"]),
                      "cv_f1_macro_std": float(b["cv_f1_std"]),
                      "train_f1_macro_mean": float(b["train_f1_mean"])}
        update_best(model, out[model])
        print(f"  {model}: best CV Macro-F1 {b['cv_f1_mean']:.4f} at n={int(b['n_estimators'])}, "
              f"{b['config']}")
        for cfg_s, gg in g.groupby("config", sort=False):
            j = gg["cv_f1_mean"].idxmax()
            last = gg.iloc[-1]
            summary_rows.append({
                "Model": model, "Configuration": cfg_s,
                "Best n_estimators": int(gg.loc[j, "n_estimators"]),
                "CV Macro-F1 at best n": f"{gg.loc[j, 'cv_f1_mean']:.4f} +/- "
                                         f"{gg.loc[j, 'cv_f1_std']:.4f}",
                "Train Macro-F1 at best n": f"{gg.loc[j, 'train_f1_mean']:.4f}",
                f"CV Macro-F1 at {BOOSTING_MAX_ESTIMATORS}": f"{last['cv_f1_mean']:.4f}",
                "Selected": "yes" if cfg_s == b["config"] else ""})
    save_table(pd.DataFrame(summary_rows), name="q4_boosting_summary",
               caption="Boosting staged CV (5-fold stratified, training partition): for each "
               f"configuration, the number of estimators (1 to {BOOSTING_MAX_ESTIMATORS}) with the "
               "highest mean CV Macro-F1.", label="tab:q4_boosting_summary", resize=True)

    # Sanity check: staged CV vs ordinary CV at fixed n_estimators
    checks = []
    for model in ["AdaBoost", "Gradient Boosting"]:
        g = long[long["model"] == model]
        best_cfg, best_n = out[model]["best_config"], out[model]["best_n_estimators"]
        other_cfg_s = [c for c in g["config"].unique() if c != cfg_label(best_cfg)][0]
        other_cfg = next(c for (m, c, *_r) in jobs if m == model and cfg_label(c) == other_cfg_s)
        for cfg, n in [(best_cfg, best_n), (other_cfg, 100)]:
            ref = cross_val_score(boosting_pipeline(model, cfg, n), X_tr, y_tr, cv=CV,
                                  scoring="f1_macro", n_jobs=-1).mean()
            staged = float(g[(g["config"] == cfg_label(cfg)) & (g["n_estimators"] == n)]
                           ["cv_f1_mean"].iloc[0])
            checks.append({"Model": model, "Configuration": cfg_label(cfg), "n_estimators": n,
                           "Staged CV Macro-F1": staged, "Ordinary CV Macro-F1": float(ref),
                           "Absolute difference": abs(staged - float(ref))})
    checks = pd.DataFrame(checks)
    save_table(checks, name="q4_staged_cv_check",
               caption="Sanity check: staged CV against ordinary cross-validation with a fixed "
               "number of estimators (same folds).", label="tab:q4_staged_cv_check",
               float_format="%.6f", resize=True)

    plot_boosting_curves(long, out, rf_curve)
    return {"boosting": out, "boosting_search_seconds": round(seconds, 1),
            "staged_cv_check": checks.round(6).to_dict(orient="records")}


# %%
if __name__ == "__main__":
    import sys

    with timed_run("q4_ensembles"):
        if "--rf-only" in sys.argv:
            # Re-run F4.3 only; boosting results (staged CV) are read back and the boosting
            # figure is redrawn with the new random forest reference curve.
            old = json.loads((config.RESULTS / "q4_ensembles_facts.json").read_text())
            print("F4.3 random forest")
            facts = run_rf()
            facts |= {k: old[k] for k in ("boosting", "boosting_search_seconds",
                                          "staged_cv_check")}
            long = pd.read_csv(config.TABLES / "q4_boosting_staged_cv.csv", keep_default_na=False)
            plot_boosting_curves(long, old["boosting"], pd.DataFrame(facts["rf_n_estimators"]))
            (config.RESULTS / "q4_ensembles_facts.json").write_text(
                json.dumps(facts, indent=2, default=str), encoding="utf-8")
            sys.exit(0)
        if "--boosting-only" in sys.argv:
            # Re-run F4.4 only; the random forest results (deterministic) are read back.
            facts = json.loads((config.RESULTS / "q4_ensembles_facts.json").read_text())
            facts = {k: facts[k] for k in ("rf", "rf_n_estimators", "tree_corr")}
        else:
            print("F4.3 random forest")
            facts = run_rf()
        print("F4.4 boosting (staged CV)")
        facts |= run_boosting(pd.DataFrame(facts["rf_n_estimators"]))
        (config.RESULTS / "q4_ensembles_facts.json").write_text(
            json.dumps(facts, indent=2, default=str), encoding="utf-8")
        print(json.dumps(facts["staged_cv_check"], indent=2))
