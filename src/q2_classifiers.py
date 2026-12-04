# %% [markdown]
# # Q2: Classifiers
# F2.1: grid search with 5-fold stratified CV on the training partition only
#       (selection metric: Macro-F1, rule R1).
# F2.2: finalized candidates refitted on the full training partition and
#       evaluated on the validation partition. The test partition is not used.

# %%
import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from configs.grids import Q2_FIXED, Q2_GRIDS
from src import config
from src.data import load_partition
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.preprocess import make_preprocessor
from src.utils import timed_run

# Dummy "most_frequent" never predicts the positive class: precision is undefined (set to 0).
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

SEED = config.SEED
SCORING = {
    "f1_macro": "f1_macro",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SLUG = {"Dummy": "dummy", "Logistic Regression": "lr", "Bernoulli NB": "bnb",
        "Gaussian NB": "gnb", "kNN": "knn"}
BEST_PARAMS_PATH = config.RESULTS / "q2_best_params.json"


# %%
def base_estimator(name: str):
    return {
        "Dummy": DummyClassifier(),
        "Logistic Regression": LogisticRegression(solver="lbfgs", max_iter=5000,
                                                  random_state=SEED),
        "Bernoulli NB": BernoulliNB(),
        "Gaussian NB": GaussianNB(),
        "kNN": KNeighborsClassifier(),
    }[name]


def build_pipeline(name: str, params: dict | None = None) -> Pipeline:
    pipe = Pipeline([("pre", make_preprocessor(Q2_GRIDS[name]["preprocessor"])),
                     ("clf", base_estimator(name))])
    if params:
        pipe.set_params(**params)
    return pipe


def fmt_params(params: dict) -> str:
    return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items())


# %% [markdown]
# ## F2.1 Tuning

# %%
def tune_all(X: pd.DataFrame, y: pd.Series) -> dict:
    out = {}
    for name, spec in Q2_GRIDS.items():
        start = time.perf_counter()
        gs = GridSearchCV(build_pipeline(name), spec["grid"], scoring=SCORING,
                          refit="f1_macro", cv=CV, n_jobs=-1, return_train_score=True)
        gs.fit(X, y)
        seconds = time.perf_counter() - start
        cv = pd.DataFrame(gs.cv_results_).drop(columns=["params"])
        cv.to_csv(config.TABLES / f"q2_cv_results_{SLUG[name]}.csv", index=False)
        i = gs.best_index_
        out[name] = {
            "best_params": gs.best_params_,
            "n_configs": int(len(cv)),
            "search_seconds": round(seconds, 1),
            "cv_f1_macro_mean": float(cv.loc[i, "mean_test_f1_macro"]),
            "cv_f1_macro_std": float(cv.loc[i, "std_test_f1_macro"]),
            "train_f1_macro_mean": float(cv.loc[i, "mean_train_f1_macro"]),
            **{f"cv_{m}_mean": float(cv.loc[i, f"mean_test_{m}"])
               for m in ["accuracy", "balanced_accuracy", "roc_auc", "average_precision"]},
        }
        print(f"  {name:20s} best CV Macro-F1 {out[name]['cv_f1_macro_mean']:.4f} "
              f"+/- {out[name]['cv_f1_macro_std']:.4f}  {fmt_params(gs.best_params_)}  "
              f"({seconds:.0f} s)")

    # Reference only: stratified-random dummy (not a candidate)
    ref = cross_validate(Pipeline([("pre", make_preprocessor("linear")),
                                   ("clf", DummyClassifier(strategy="stratified",
                                                           random_state=SEED))]),
                         X, y, cv=CV, scoring=SCORING, return_train_score=True)
    out["Dummy (stratified, reference)"] = {
        "best_params": {"clf__strategy": "stratified"}, "n_configs": 1, "search_seconds": 0.0,
        "cv_f1_macro_mean": float(ref["test_f1_macro"].mean()),
        "cv_f1_macro_std": float(ref["test_f1_macro"].std()),
        "train_f1_macro_mean": float(ref["train_f1_macro"].mean()),
        **{f"cv_{m}_mean": float(ref[f"test_{m}"].mean())
           for m in ["accuracy", "balanced_accuracy", "roc_auc", "average_precision"]},
    }

    nb = max(["Bernoulli NB", "Gaussian NB"], key=lambda n: out[n]["cv_f1_macro_mean"])
    non_dummy = ["Logistic Regression", nb, "kNN"]
    best = max(non_dummy, key=lambda n: out[n]["cv_f1_macro_mean"])
    out["_selection"] = {
        "nb_final": nb,
        "finalized_candidates": ["Dummy"] + non_dummy,
        "R2_error_analysis_model": best,
        "R3_q4_reference_model": best,
    }
    return out


def save_tuning_outputs(res: dict) -> None:
    sel = res["_selection"]
    rows = []
    for name in list(Q2_GRIDS) + ["Dummy (stratified, reference)"]:
        r = res[name]
        role = ("finalized" if name in sel["finalized_candidates"]
                else "reference" if "reference" in name else "not selected (R1)")
        rows.append({
            "Model": name,
            "Status": role,
            "Best parameters": fmt_params(r["best_params"]),
            "Configs": r["n_configs"],
            "CV Macro-F1": f"{r['cv_f1_macro_mean']:.4f} +/- {r['cv_f1_macro_std']:.4f}",
            "Train Macro-F1": f"{r['train_f1_macro_mean']:.4f}",
            "CV Accuracy": f"{r['cv_accuracy_mean']:.4f}",
            "CV Bal. Acc.": f"{r['cv_balanced_accuracy_mean']:.4f}",
            "CV ROC-AUC": f"{r['cv_roc_auc_mean']:.4f}",
            "CV PR-AUC": f"{r['cv_average_precision_mean']:.4f}",
        })
    save_table(pd.DataFrame(rows), name="q2_summary",
               caption="Q2 tuning summary: best configuration per model by mean 5-fold "
               "stratified CV Macro-F1 on the training partition (mean +/- std over folds). "
               "Train Macro-F1 is the mean score on the training folds.",
               label="tab:q2_summary", resize=True)

    nb_rows = []
    for name in ["Bernoulli NB", "Gaussian NB"]:
        r = res[name]
        nb_rows.append({
            "Variant": name,
            "Representation": ("quantile-binned numeric + one-hot categorical"
                               if name == "Bernoulli NB"
                               else "standardized numeric + one-hot categorical"),
            "Best parameters": fmt_params(r["best_params"]),
            "CV Macro-F1": f"{r['cv_f1_macro_mean']:.4f} +/- {r['cv_f1_macro_std']:.4f}",
            "CV ROC-AUC": f"{r['cv_roc_auc_mean']:.4f}",
            "CV PR-AUC": f"{r['cv_average_precision_mean']:.4f}",
            "Selected": "yes" if name == sel["nb_final"] else "no",
        })
    save_table(pd.DataFrame(nb_rows), name="q2_nb_representation",
               caption="Naive Bayes representation comparison (best configuration of each "
               "variant, 5-fold CV on the training partition). The variant with the higher "
               "mean CV Macro-F1 is the finalized NB candidate.",
               label="tab:q2_nb_representation", resize=True)

    grid_rows = [{
        "Model": name,
        "Preprocessor": spec["preprocessor"],
        "Search space": "; ".join(f"{k.split('__')[-1]} in {v}" for k, v in spec["grid"].items()),
        "Fixed settings": Q2_FIXED[name],
    } for name, spec in Q2_GRIDS.items()]
    save_table(pd.DataFrame(grid_rows), name="q2_grids",
               caption="Q2 search spaces (configs/grids.py). All candidates use the same "
               "5-fold stratified CV (seed 42) on the training partition and Macro-F1 "
               "as the selection metric.", label="tab:q2_grids", resize=True)

    BEST_PARAMS_PATH.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")


def plot_heatmaps(res: dict) -> None:
    def pivot(slug, row, col, filt=None):
        cv = pd.read_csv(config.TABLES / f"q2_cv_results_{slug}.csv")
        if filt:
            for k, v in filt.items():
                cv = cv[cv[f"param_{k}"].astype(str) == str(v)]
        if not pd.api.types.is_numeric_dtype(cv[f"param_{col}"]):
            cv[f"param_{col}"] = cv[f"param_{col}"].fillna("None").astype(str)
        return cv.pivot_table(index=f"param_{row}", columns=f"param_{col}",
                              values="mean_test_f1_macro")

    best_p = res["kNN"]["best_params"]["clf__p"]
    panels = [
        (pivot("lr", "clf__C", "clf__class_weight"), "Logistic Regression",
         "C", "class_weight"),
        (pivot("knn", "clf__n_neighbors", "clf__weights", {"clf__p": best_p}),
         f"kNN (p = {best_p})", "n_neighbors", "weights"),
        (pivot("bnb", "clf__alpha", "pre__num__bins__n_bins"), "Bernoulli NB",
         "alpha", "n_bins"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.9))
    vmin = min(p[0].values.min() for p in panels)
    vmax = max(p[0].values.max() for p in panels)
    for ax, (tab, title, rlab, clab) in zip(axes, panels):
        im = ax.imshow(tab.values, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(tab.shape[1]), [f"{c:g}" if isinstance(c, (int, float)) else c
                                            for c in tab.columns])
        ax.set_yticks(range(tab.shape[0]), [f"{v:g}" for v in tab.index])
        ax.set_xlabel(clab)
        ax.set_ylabel(rlab)
        ax.set_title(title)
        ax.grid(False)
        best = np.unravel_index(np.nanargmax(tab.values), tab.shape)
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                v = tab.values[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                        color="black" if v > (vmin + vmax) / 2 else "white",
                        fontweight="bold" if (i, j) == best else "normal")
    fig.subplots_adjust(wspace=0.45)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="Mean CV Macro-F1")
    fig.suptitle("Q2 tuning: mean 5-fold CV Macro-F1 on the training partition "
                 "(bold = best cell)", y=1.02)
    save_fig(fig, "q2_tuning_heatmaps")


# %% [markdown]
# ## F2.2 Validation evaluation of the finalized candidates

# %%
def evaluate_candidates(res: dict) -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    X_va, y_va = load_partition("clf", "val")
    sel = res["_selection"]
    metrics, per_class, cms, curves = [], [], {}, {}
    preds = pd.DataFrame({"y_true": y_va})
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for name in sel["finalized_candidates"]:
        model = build_pipeline(name, res[name]["best_params"]).fit(X_tr, y_tr)
        joblib.dump(model, config.ARTIFACTS / f"q2_{SLUG[name]}.joblib")
        proba = model.predict_proba(X_va)[:, 1]
        pred = model.predict(X_va)
        preds[f"proba_{SLUG[name]}"] = proba
        preds[f"pred_{SLUG[name]}"] = pred
        metrics.append({
            "Model": name,
            "Accuracy": accuracy_score(y_va, pred),
            "Macro-F1": f1_score(y_va, pred, average="macro"),
            "Balanced Acc.": balanced_accuracy_score(y_va, pred),
            "ROC-AUC": roc_auc_score(y_va, proba),
            "PR-AUC": average_precision_score(y_va, proba),
        })
        p, r, f, s = precision_recall_fscore_support(y_va, pred, labels=[0, 1], zero_division=0)
        for k, cls in enumerate(config.CLASS_NAMES):
            per_class.append({"Model": name, "Class": cls, "Precision": p[k], "Recall": r[k],
                              "F1": f[k], "Support": int(s[k])})
        cms[name] = confusion_matrix(y_va, pred, labels=[0, 1])
        curves[name] = (roc_curve(y_va, proba), precision_recall_curve(y_va, proba))

    preds.to_csv(config.RESULTS / "q2_val_predictions.csv")
    met = pd.DataFrame(metrics)
    save_table(met, name="q2_val_metrics",
               caption="Validation metrics of the finalized Q2 candidates (refitted on the full "
               "training partition, decision threshold 0.5). PR-AUC is average precision.",
               label="tab:q2_val_metrics")
    save_table(pd.DataFrame(per_class), name="q2_per_class",
               caption="Per-class precision, recall and F1 on the validation partition.",
               label="tab:q2_per_class")
    plot_confusion_matrices(cms, "q2_confusion_matrices",
                            "Confusion matrices on the validation partition "
                            "(count and row percentage)")
    plot_roc_pr(curves, float(y_va.mean()))
    return {"val_metrics": met.round(4).to_dict(orient="records"),
            "val_positive_rate": float(y_va.mean()),
            "confusion_matrices": {k: v.tolist() for k, v in cms.items()}}


def plot_confusion_matrices(cms: dict, name: str, title: str, ncols: int | None = None) -> None:
    n = len(cms)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.9 * ncols, 2.8 * nrows), squeeze=False)
    for ax, (model, cm) in zip(axes.ravel(), cms.items()):
        row_pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({100 * row_pct[i, j]:.1f}%)", ha="center",
                        va="center", fontsize=8,
                        color="white" if row_pct[i, j] > 0.6 else "black")
        ax.set_xticks([0, 1], config.CLASS_NAMES)
        ax.set_yticks([0, 1], config.CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(model, fontsize=9)
        ax.grid(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    save_fig(fig, name)


def plot_roc_pr(curves: dict, pos_rate: float) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for k, (model, ((fpr, tpr, _), (prec, rec, _))) in enumerate(curves.items()):
        a1.plot(fpr, tpr, color=PALETTE[k], label=model)
        a2.plot(rec, prec, color=PALETTE[k], label=model)
    a1.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="chance")
    a2.axhline(pos_rate, color="black", linestyle="--", linewidth=0.8,
               label=f"positive rate ({pos_rate:.3f})")
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    a2.set(xlabel="Recall (yes)", ylabel="Precision (yes)", title="Precision-recall curves")
    a1.legend(frameon=False, fontsize=8)
    a2.legend(frameon=False, fontsize=8)
    fig.suptitle("Validation partition, finalized Q2 candidates")
    fig.tight_layout()
    save_fig(fig, "q2_roc_pr")


# %%
if __name__ == "__main__":
    with timed_run("q2_classifiers"):
        X_tr, y_tr = load_partition("clf", "train")
        print("F2.1 tuning (5-fold stratified CV on train)")
        res = tune_all(X_tr, y_tr)
        save_tuning_outputs(res)
        plot_heatmaps(res)
        print("Selection:", json.dumps(res["_selection"]))
        print("F2.2 validation evaluation")
        ev = evaluate_candidates(res)
        (config.RESULTS / "q2_eval_facts.json").write_text(json.dumps(ev, indent=2),
                                                           encoding="utf-8")
        print(pd.DataFrame(ev["val_metrics"]).to_string(index=False))
