# %% [markdown]
# # Q1d: Controlled leakage demonstration
#
# Every procedure labelled "INVALID - demonstration only" is deliberately wrong.
# INVALID procedures exist only in this file, cross-validation uses the training
# partition only, and nothing produced here is reused in any later phase.
# The validation partition is used only to show the honest score of each procedure
# (each procedure is fitted on the training partition and scored on validation).
# The test partition is never loaded.

# %%
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.data import load_partition
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.preprocess import make_preprocessor
from src.utils import timed_run

SEED = config.SEED
VALID = "VALID"
INVALID = "INVALID - demonstration only"
SCORING = {"f1_macro": "f1_macro", "recall_yes": "recall", "roc_auc": "roc_auc"}
CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
L2B_TRIGGER = 0.005  # run L2b if |CV Macro-F1(L2) - CV Macro-F1(V3)| is below this


def lr(**kwargs) -> LogisticRegression:
    return LogisticRegression(max_iter=5000, **kwargs)


def unpruned_tree() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(random_state=SEED)


def one_nn() -> KNeighborsClassifier:
    return KNeighborsClassifier(n_neighbors=1)


def ros() -> RandomOverSampler:
    return RandomOverSampler(random_state=SEED)


# %%
def run_procedure(code, label, procedure, model, estimator, X_cv, y_cv, X_fit, y_fit,
                  X_val, y_val) -> dict:
    """Cross-validate on (X_cv, y_cv); fit on (X_fit, y_fit) and score on validation."""
    cv = cross_validate(estimator, X_cv, y_cv, cv=CV, scoring=SCORING, n_jobs=-1)
    fitted = clone(estimator).fit(X_fit, y_fit)
    proba = fitted.predict_proba(X_val)[:, 1]
    pred = fitted.predict(X_val)
    rec = {
        "Code": code,
        "Label": label,
        "Procedure": procedure,
        "Model": model,
        "CV Macro-F1": cv["test_f1_macro"].mean(),
        "CV Macro-F1 std": cv["test_f1_macro"].std(),
        "CV Recall (yes)": cv["test_recall_yes"].mean(),
        "CV ROC-AUC": cv["test_roc_auc"].mean(),
        "Val Macro-F1": f1_score(y_val, pred, average="macro"),
        "Val Recall (yes)": recall_score(y_val, pred),
        "Val ROC-AUC": roc_auc_score(y_val, proba),
    }
    rec["Gap Macro-F1 (CV - Val)"] = rec["CV Macro-F1"] - rec["Val Macro-F1"]
    print(f"  {code:7s} {label:30s} CV F1={rec['CV Macro-F1']:.4f}  "
          f"Val F1={rec['Val Macro-F1']:.4f}  gap={rec['Gap Macro-F1 (CV - Val)']:+.4f}")
    return rec


def run_all_procedures() -> tuple[pd.DataFrame, dict]:
    X_tr, y_tr = load_partition("clf", "train")
    X_va, y_va = load_partition("clf", "val")
    X_tr_d, _ = load_partition("clf", "train", keep_duration=True)
    X_va_d, _ = load_partition("clf", "val", keep_duration=True)
    records = []

    # V1 / L3: post-outcome feature
    v1 = Pipeline([("pre", make_preprocessor("linear")), ("clf", lr())])
    records.append(run_procedure(
        "V1", VALID, "Preprocessing + LR, everything fitted inside each fold",
        "LR", v1, X_tr, y_tr, X_tr, y_tr, X_va, y_va))
    l3 = Pipeline([("pre", make_preprocessor("linear", numeric=config.BANK_NUMERIC + ["duration"])),
                   ("clf", lr())])
    records.append(run_procedure(
        "L3", INVALID, "V1 plus the post-outcome feature duration",
        "LR", l3, X_tr_d, y_tr, X_tr_d, y_tr, X_va_d, y_va))

    # L1 / V2: oversampling before vs inside cross-validation
    X_os, y_os = ros().fit_resample(X_tr, y_tr)
    for model_name, kind, make_model in [("DT (unpruned)", "tree", unpruned_tree),
                                         ("kNN (k=1)", "linear", one_nn)]:
        tag = "DT" if kind == "tree" else "kNN"
        valid = ImbPipeline([("pre", make_preprocessor(kind)), ("ros", ros()),
                             ("clf", make_model())])
        records.append(run_procedure(
            f"V2-{tag}", VALID, "RandomOverSampler inside the pipeline (fold-train only)",
            model_name, valid, X_tr, y_tr, X_tr, y_tr, X_va, y_va))
        leaky = Pipeline([("pre", make_preprocessor(kind)), ("clf", make_model())])
        records.append(run_procedure(
            f"L1-{tag}", INVALID, "RandomOverSampler on the whole training set before CV",
            model_name, leaky, X_os, y_os, X_os, y_os, X_va, y_va))

    # V3 / L2: scaling + feature selection inside vs outside cross-validation
    v3 = Pipeline([("pre", make_preprocessor("linear")),
                   ("select", SelectKBest(f_classif, k=10)), ("clf", lr())])
    records.append(run_procedure(
        "V3", VALID, "Scaling + SelectKBest(k=10) inside the pipeline",
        "LR", v3, X_tr, y_tr, X_tr, y_tr, X_va, y_va))
    selector = Pipeline([("pre", make_preprocessor("linear")),
                         ("select", SelectKBest(f_classif, k=10))]).fit(X_tr, y_tr)
    Z_tr, Z_va = selector.transform(X_tr), selector.transform(X_va)
    records.append(run_procedure(
        "L2", INVALID, "Scaling + SelectKBest(k=10) fitted on the whole training set before CV",
        "LR", lr(), Z_tr, y_tr, Z_tr, y_tr, Z_va, y_va))

    l2_effect = records[-1]["CV Macro-F1"] - records[-2]["CV Macro-F1"]
    extra = {"l2_minus_v3_cv_macro_f1": float(l2_effect),
             "l2b_triggered": bool(abs(l2_effect) < L2B_TRIGGER)}

    # L2b / V3b: the same mechanism made visible at small n with pure-noise features
    if extra["l2b_triggered"]:
        rng = np.random.default_rng(SEED)
        rows = rng.choice(len(X_tr), size=300, replace=False)
        y_sub = y_tr.iloc[rows].to_numpy()
        N_sub = rng.normal(size=(300, 200))
        N_va = rng.normal(size=(len(X_va), 200))
        extra["l2b_positives"] = int(y_sub.sum())
        v3b = Pipeline([("select", SelectKBest(f_classif, k=10)),
                        ("clf", lr(class_weight="balanced"))])
        records.append(run_procedure(
            "V3b", VALID, "300 training rows, 200 pure-noise features; SelectKBest(k=10) "
            "inside the pipeline", "LR (balanced)", v3b, N_sub, y_sub, N_sub, y_sub, N_va, y_va))
        sel = SelectKBest(f_classif, k=10).fit(N_sub, y_sub)
        records.append(run_procedure(
            "L2b", INVALID, "300 training rows, 200 pure-noise features; SelectKBest(k=10) "
            "fitted on all 300 rows before CV", "LR (balanced)", lr(class_weight="balanced"),
            sel.transform(N_sub), y_sub, sel.transform(N_sub), y_sub, sel.transform(N_va), y_va))

    extra["oversampled_rows"] = int(len(y_os))
    extra["train_rows"] = int(len(y_tr))
    return pd.DataFrame(records), extra


# %%
def plot_leakage(df: pd.DataFrame) -> None:
    order = ["V1", "L3", "V2-DT", "L1-DT", "V2-kNN", "L1-kNN", "V3", "L2", "V3b", "L2b"]
    df = df.set_index("Code").loc[[c for c in order if c in set(df["Code"])]].reset_index()
    x = np.arange(len(df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    for i, row in df.iterrows():
        invalid = row["Label"] == INVALID
        hatch = "///" if invalid else None
        ax.bar(x[i] - w / 2, row["CV Macro-F1"], w, yerr=row["CV Macro-F1 std"],
               color=PALETTE[0], hatch=hatch, edgecolor="black", linewidth=0.6, capsize=2,
               label="Cross-validation (training partition)" if i == 0 else None)
        ax.bar(x[i] + w / 2, row["Val Macro-F1"], w, color=PALETTE[1], hatch=hatch,
               edgecolor="black", linewidth=0.6,
               label="Validation partition" if i == 0 else None)
        if invalid:
            top = max(row["CV Macro-F1"] + row["CV Macro-F1 std"], row["Val Macro-F1"])
            ax.text(x[i], top + 0.02, "INVALID", ha="center", fontsize=7, color=PALETTE[3],
                    fontweight="bold")
    short = {"DT (unpruned)": "DT", "kNN (k=1)": "1-NN", "LR (balanced)": "LR bal."}
    ax.set_xticks(x, [f"{c}\n{short.get(m, m)}" for c, m in zip(df["Code"], df["Model"])],
                  fontsize=8)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.08)
    ax.set_title("Leakage demonstration: valid vs deliberately invalid procedures "
                 "(hatched = INVALID, demonstration only)")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    save_fig(fig, "q1_leakage")


def save_outputs(df: pd.DataFrame) -> None:
    df.to_csv(config.TABLES / "q1_leakage_raw.csv", index=False)
    show = pd.DataFrame({
        "Code": df["Code"],
        "Label": df["Label"],
        "Procedure": df["Procedure"],
        "Model": df["Model"],
        "CV Macro-F1 (mean +/- std)": [f"{m:.4f} +/- {s:.4f}"
                                        for m, s in zip(df["CV Macro-F1"], df["CV Macro-F1 std"])],
        "CV Recall (yes)": df["CV Recall (yes)"].map("{:.4f}".format),
        "CV ROC-AUC": df["CV ROC-AUC"].map("{:.4f}".format),
        "Val Macro-F1": df["Val Macro-F1"].map("{:.4f}".format),
        "Val Recall (yes)": df["Val Recall (yes)"].map("{:.4f}".format),
        "Val ROC-AUC": df["Val ROC-AUC"].map("{:.4f}".format),
        "Gap Macro-F1 (CV - Val)": df["Gap Macro-F1 (CV - Val)"].map("{:+.4f}".format),
    })
    save_table(
        show, name="q1_leakage",
        caption="Leakage demonstration. Cross-validation: RepeatedStratifiedKFold (5 folds x 3 "
        "repeats, seed 42) on the training partition. Validation: each procedure fitted on the "
        "training partition and scored on the validation partition. Rows labelled INVALID are "
        "deliberately wrong and used only for this demonstration.",
        label="tab:q1_leakage", resize=True)


# %%
if __name__ == "__main__":
    with timed_run("q1_leakage_demo"):
        results, extra = run_all_procedures()
        save_outputs(results)
        plot_leakage(results)
        (config.RESULTS / "q1_leakage_facts.json").write_text(
            json.dumps({"procedures": results.round(4).to_dict(orient="records")} | extra,
                       indent=2, default=float), encoding="utf-8")
        print(json.dumps(extra, indent=2, default=float))
