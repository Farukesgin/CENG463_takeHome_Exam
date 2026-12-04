# %% [markdown]
# # Q4: Model comparison (F4.5) and feature importance (F4.6)
#
# All tuned tree models and the Q2 reference model (rule R3) are refitted on the full
# training partition and compared on the validation partition. Timing: n_jobs=1,
# time.perf_counter, fit = median of 3 repetitions, predict = median of 5 repetitions.
# Permutation importance is computed on the validation partition (held-out data) by
# permuting raw columns through the whole pipeline. No result here changes any tuned
# setting. The test partition is not used.

# %%
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline

from configs.grids import RF_N_ESTIMATORS
from src import config
from src.data import load_partition
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.preprocess import make_preprocessor
from src.q2_classifiers import BEST_PARAMS_PATH as Q2_BEST
from src.q2_classifiers import build_pipeline as q2_pipeline
from src.q4_ensembles import boosting_pipeline, rf_pipeline
from src.q4_trees import BEST_PATH, clean_name, original_feature, tree_pipeline
from src.utils import timed_run

SEED = config.SEED
RAW_FEATURES = config.BANK_NUMERIC + config.BANK_CATEGORICAL
MACRO_GROUP = ["emp.var.rate", "euribor3m", "nr.employed"]


def finalized_models(n_jobs: int = 1) -> dict:
    best = json.loads(BEST_PATH.read_text(encoding="utf-8"))
    q2 = json.loads(Q2_BEST.read_text(encoding="utf-8"))
    ref = q2["_selection"]["R3_q4_reference_model"]
    rf = rf_pipeline(best["Random Forest"]["best_params"], n_jobs=n_jobs)
    return {
        "Decision Tree": tree_pipeline(best["Decision Tree"]["best_params"]),
        "Random Forest": rf,
        "AdaBoost": boosting_pipeline("AdaBoost", best["AdaBoost"]["best_config"],
                                      best["AdaBoost"]["best_n_estimators"]),
        "Gradient Boosting": boosting_pipeline("Gradient Boosting",
                                               best["Gradient Boosting"]["best_config"],
                                               best["Gradient Boosting"]["best_n_estimators"]),
        f"{ref} (Q2 reference, R3)": q2_pipeline(ref, q2[ref]["best_params"]),
    }


# %% [markdown]
# ## F4.5 Comparison on the validation partition, with timing

# %%
def run_comparison() -> tuple[dict, dict]:
    X_tr, y_tr = load_partition("clf", "train")
    X_va, y_va = load_partition("clf", "val")
    rows, fitted = [], {}
    for name, pipe in finalized_models(n_jobs=1).items():
        fit_times = []
        for _ in range(3):
            model = clone(pipe)
            start = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_times.append(time.perf_counter() - start)
        pred_times = []
        for _ in range(5):
            start = time.perf_counter()
            proba = model.predict_proba(X_va)[:, 1]
            pred_times.append(time.perf_counter() - start)
        pred = model.predict(X_va)
        fitted[name] = model
        rows.append({
            "Model": name,
            "Macro-F1": f1_score(y_va, pred, average="macro"),
            "Accuracy": accuracy_score(y_va, pred),
            "Recall (yes)": recall_score(y_va, pred),
            "ROC-AUC": roc_auc_score(y_va, proba),
            "PR-AUC": average_precision_score(y_va, proba),
            "Fit time (s)": float(np.median(fit_times)),
            "Inference (ms / 1000 rows)": float(np.median(pred_times)) / len(X_va) * 1e6,
        })
        print(f"  {name:40s} Macro-F1 {rows[-1]['Macro-F1']:.4f}  fit {rows[-1]['Fit time (s)']:.2f} s")
    df = pd.DataFrame(rows)
    save_table(df, name="q4_comparison",
               caption="Validation comparison of the tuned tree models and the Q2 reference model "
               "(threshold 0.5). Fit time: full training partition, n_jobs=1, median of 3 runs. "
               "Inference: predict_proba on the validation partition, median of 5 runs, scaled to "
               "1000 rows.", label="tab:q4_comparison", float_format="%.4f", resize=True)
    return {"comparison": df.round(5).to_dict(orient="records")}, fitted


# %% [markdown]
# ## F4.6 Built-in vs permutation importance, and misleading-importance evidence

# %%
def builtin_importance(model: Pipeline) -> pd.Series:
    names = [original_feature(clean_name(n)) for n in model["pre"].get_feature_names_out()]
    imp = pd.Series(model["clf"].feature_importances_, index=names)
    return imp.groupby(level=0).sum().reindex(RAW_FEATURES).fillna(0.0)


def run_importance(fitted: dict) -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    X_va, y_va = load_partition("clf", "val")
    tree_models = ["Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]
    ref_name = [n for n in fitted if "reference" in n][0]

    builtin = pd.DataFrame({m: builtin_importance(fitted[m]) for m in tree_models})
    builtin.index.name = "Feature"
    save_table(builtin.reset_index(), name="q4_importance_builtin",
               caption="Built-in (impurity-based) feature importance, one-hot columns summed back "
               "to the original feature; each column sums to 1.",
               label="tab:q4_importance_builtin", float_format="%.4f")

    perm = {}
    for m in ["Random Forest", "Gradient Boosting", ref_name]:
        r = permutation_importance(fitted[m], X_va, y_va, scoring="f1_macro", n_repeats=10,
                                   random_state=SEED, n_jobs=-1)
        perm[m] = pd.DataFrame({"mean": r.importances_mean, "std": r.importances_std},
                               index=X_va.columns).reindex(RAW_FEATURES)
    perm_tab = pd.DataFrame({"Feature": RAW_FEATURES})
    for m, d in perm.items():
        perm_tab[f"{m}: mean drop"] = d["mean"].to_numpy()
        perm_tab[f"{m}: std"] = d["std"].to_numpy()
    save_table(perm_tab, name="q4_importance_permutation",
               caption="Permutation importance on the validation partition: mean (and std over 10 "
               "repeats) decrease in Macro-F1 when a raw column is permuted, seed 42.",
               label="tab:q4_importance_permutation", float_format="%.4f", resize=True)

    rank = []
    for m in ["Random Forest", "Gradient Boosting"]:
        rho, p = spearmanr(builtin[m], perm[m]["mean"])
        top_b = builtin[m].nlargest(5).index.tolist()
        top_p = perm[m]["mean"].nlargest(5).index.tolist()
        rank.append({"Model": m, "Spearman rho (19 features)": rho, "p-value": p,
                     "Top 5 built-in": ", ".join(top_b), "Top 5 permutation": ", ".join(top_p)})
    rank = pd.DataFrame(rank)
    save_table(rank, name="q4_importance_rank_corr",
               caption="Agreement between built-in and validation permutation importance "
               "(Spearman rank correlation over the 19 original features).",
               label="tab:q4_importance_rank_corr", float_format="%.3f", resize=True)

    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.6))
    for ax, m in zip(axes, tree_models):
        s = builtin[m].nlargest(15)[::-1]
        ax.barh(s.index, s.values, color=PALETTE[0])
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("Impurity importance")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("Built-in importance (top 15, one-hot columns aggregated)")
    fig.tight_layout()
    save_fig(fig, "q4_importance_builtin")

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.6))
    for ax, (m, d) in zip(axes, perm.items()):
        s = d.sort_values("mean").tail(15)
        ax.barh(s.index, s["mean"], xerr=s["std"], color=PALETTE[1], capsize=2)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("Mean Macro-F1 drop (validation)")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("Permutation importance on the validation partition (top 15, error bar = std)")
    fig.tight_layout()
    save_fig(fig, "q4_importance_permutation")

    # M1: correlated macro group, individual vs joint permutation
    rng = np.random.default_rng(SEED)
    m1 = []
    for m in ["Random Forest", "Gradient Boosting", ref_name]:
        base = f1_score(y_va, fitted[m].predict(X_va), average="macro")
        joint = []
        for _ in range(10):
            idx = rng.permutation(len(X_va))
            Xp = X_va.copy()
            Xp[MACRO_GROUP] = X_va[MACRO_GROUP].to_numpy()[idx]
            joint.append(base - f1_score(y_va, fitted[m].predict(Xp), average="macro"))
        indiv = perm[m].loc[MACRO_GROUP, "mean"]
        m1.append({"Model": m, **{f"Drop: {f} alone": indiv[f] for f in MACRO_GROUP},
                   "Sum of individual drops": indiv.sum(),
                   "Drop: group permuted jointly": float(np.mean(joint)),
                   "Joint std": float(np.std(joint))})
    m1 = pd.DataFrame(m1)
    save_table(m1, name="q4_misleading_m1",
               caption="M1 (correlated features): Macro-F1 drop on the validation partition when "
               "each socio-economic variable is permuted alone versus when the three are permuted "
               "jointly with the same row permutation (10 repeats, seed 42).",
               label="tab:q4_misleading_m1", float_format="%.4f", resize=True)

    # M2: random continuous and high-cardinality noise features
    rng = np.random.default_rng(SEED)
    def add_noise(X):
        return X.assign(noise_continuous=rng.normal(size=len(X)),
                        noise_category=[f"c{k}" for k in rng.integers(0, 100, len(X))])
    X_trn, X_van = add_noise(X_tr), add_noise(X_va)
    best_rf = json.loads(BEST_PATH.read_text())["Random Forest"]["best_params"]
    rf_noise = Pipeline([("pre", make_preprocessor("tree",
                                                   numeric=config.BANK_NUMERIC + ["noise_continuous"],
                                                   categorical=config.BANK_CATEGORICAL
                                                   + ["noise_category"])),
                         ("clf", RandomForestClassifier(n_estimators=RF_N_ESTIMATORS,
                                                        random_state=SEED, n_jobs=-1))])
    rf_noise.set_params(**best_rf).fit(X_trn, y_tr)
    cats = config.BANK_CATEGORICAL + ["noise_category"]
    names = [original_feature(clean_name(n, cats))
             for n in rf_noise["pre"].get_feature_names_out()]
    b = pd.Series(rf_noise["clf"].feature_importances_, index=names).groupby(level=0).sum()
    b_rank = b.rank(ascending=False)
    r = permutation_importance(rf_noise, X_van, y_va, scoring="f1_macro", n_repeats=10,
                               random_state=SEED, n_jobs=-1)
    p = pd.Series(r.importances_mean, index=X_van.columns)
    p_std = pd.Series(r.importances_std, index=X_van.columns)
    m2 = pd.DataFrame([{"Feature": f, "Built-in importance": b[f],
                        "Built-in rank (of 21)": int(b_rank[f]),
                        "Permutation drop (validation)": p[f], "Permutation std": p_std[f]}
                       for f in ["noise_continuous", "noise_category"]
                       + b.drop(["noise_continuous", "noise_category"]).nlargest(3).index.tolist()])
    save_table(m2, name="q4_misleading_m2",
               caption="M2 (cardinality / continuous bias): random forest refitted with a random "
               "continuous feature and a random categorical feature with 100 levels; built-in "
               "importance vs validation permutation importance, compared with the three most "
               "important real features.", label="tab:q4_misleading_m2", float_format="%.4f",
               resize=True)

    # M3: permutation importance on training vs validation data (random forest)
    r_tr = permutation_importance(fitted["Random Forest"], X_tr, y_tr, scoring="f1_macro",
                                  n_repeats=10, random_state=SEED, n_jobs=-1)
    m3 = pd.DataFrame({"Feature": X_tr.columns, "Train drop": r_tr.importances_mean,
                       "Validation drop": perm["Random Forest"].reindex(X_tr.columns)["mean"]
                       .to_numpy()})
    m3["Train - validation"] = m3["Train drop"] - m3["Validation drop"]
    m3 = m3.sort_values("Train drop", ascending=False)
    save_table(m3, name="q4_misleading_m3",
               caption="M3 (overfitting): random forest permutation importance computed on the "
               "training partition vs on the validation partition (mean Macro-F1 drop, 10 "
               "repeats).", label="tab:q4_misleading_m3", float_format="%.4f")
    return {"builtin": builtin.round(5).reset_index().to_dict(orient="records"),
            "rank_corr": rank.round(4).to_dict(orient="records"),
            "m1": m1.round(5).to_dict(orient="records"),
            "m2": m2.round(5).to_dict(orient="records"),
            "m3": m3.round(5).to_dict(orient="records"),
            "permutation": {m: d.round(5).reset_index().to_dict(orient="records")
                            for m, d in perm.items()}}


# %%
if __name__ == "__main__":
    with timed_run("q4_importance"):
        print("F4.5 comparison and timing")
        facts, fitted = run_comparison()
        print("F4.6 importance")
        facts |= run_importance(fitted)
        (config.RESULTS / "q4_importance_facts.json").write_text(
            json.dumps(facts, indent=2, default=float), encoding="utf-8")
