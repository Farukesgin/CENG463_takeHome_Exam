# %% [markdown]
# # Q2: Imbalance study (F2.3), OOF threshold analysis ([BONUS] B2), error analysis (F2.4)
#
# Uses the configurations selected in src/q2_classifiers.py (results/q2_best_params.json).
# CV uses the training partition only; the validation partition is used for comparison
# and error analysis. Nothing here changes the selected configurations or the 0.5 threshold.
# The test partition is not used.

# %%
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from src import config
from src.data import load_partition
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.preprocess import make_preprocessor
from src.q2_classifiers import BEST_PARAMS_PATH, CV, SLUG, build_pipeline, plot_confusion_matrices
from src.utils import timed_run

SEED = config.SEED
SHORT = {
    "LR, class_weight=None": "LR, class_weight=None",
    "LR, class_weight='balanced'": "LR, class_weight=balanced",
    "kNN, no resampling": "kNN, no resampling",
    "kNN, RandomOverSampler in pipeline (training folds only)": "kNN, oversampling in pipeline",
    "Bernoulli NB, fit_prior=True": "BNB, fit_prior=True",
    "Bernoulli NB, fit_prior=False (uniform class prior)": "BNB, fit_prior=False",
}
MONTH_ORDER = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def load_best() -> dict:
    return json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))


# %% [markdown]
# ## F2.3 Imbalance interventions

# %%
def imbalance_variants(best: dict) -> list:
    lr = dict(best["Logistic Regression"]["best_params"])
    knn = dict(best["kNN"]["best_params"])
    bnb = dict(best["Bernoulli NB"]["best_params"])
    knn_clf = KNeighborsClassifier(**{k.split("__")[1]: v for k, v in knn.items()})
    ros_knn = ImbPipeline([("pre", make_preprocessor("linear")),
                           ("ros", RandomOverSampler(random_state=SEED)), ("clf", knn_clf)])
    return [
        ("I1", "LR, class_weight=None", f"C={lr['clf__C']}",
         build_pipeline("Logistic Regression", lr | {"clf__class_weight": None})),
        ("I1", "LR, class_weight='balanced'", f"C={lr['clf__C']}",
         build_pipeline("Logistic Regression", lr | {"clf__class_weight": "balanced"})),
        ("I2", "kNN, no resampling", "best kNN parameters", build_pipeline("kNN", knn)),
        ("I2", "kNN, RandomOverSampler in pipeline (training folds only)",
         "best kNN parameters", ros_knn),
        ("I3", "Bernoulli NB, fit_prior=True", "best BNB parameters",
         build_pipeline("Bernoulli NB", bnb | {"clf__fit_prior": True})),
        ("I3", "Bernoulli NB, fit_prior=False (uniform class prior)", "best BNB parameters",
         build_pipeline("Bernoulli NB", bnb | {"clf__fit_prior": False})),
    ]


def run_imbalance(best: dict) -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    X_va, y_va = load_partition("clf", "val")
    rows, cms = [], {}
    for code, variant, fixed, est in imbalance_variants(best):
        cv = cross_val_score(est, X_tr, y_tr, cv=CV, scoring="f1_macro", n_jobs=-1)
        model = clone(est).fit(X_tr, y_tr)
        pred = model.predict(X_va)
        tn, fp, fn, tp = confusion_matrix(y_va, pred, labels=[0, 1]).ravel()
        rows.append({
            "Intervention": code, "Variant": variant, "Fixed": fixed,
            "CV Macro-F1": f"{cv.mean():.4f} +/- {cv.std():.4f}",
            "Val Accuracy": accuracy_score(y_va, pred),
            "Val Macro-F1": f1_score(y_va, pred, average="macro"),
            "Recall (yes)": recall_score(y_va, pred),
            "Precision (yes)": precision_score(y_va, pred, zero_division=0),
            "Recall (no)": recall_score(y_va, pred, pos_label=0),
            "FN": int(fn), "FP": int(fp), "TP": int(tp), "TN": int(tn),
        })
        cms[f"{code}: {SHORT[variant]}"] = np.array([[tn, fp], [fn, tp]])
        print(f"  {code} {variant:55s} CV {cv.mean():.4f}  val F1 {rows[-1]['Val Macro-F1']:.4f}"
              f"  recall(yes) {rows[-1]['Recall (yes)']:.4f}")
    df = pd.DataFrame(rows)
    save_table(df.drop(columns=["TP", "TN"]), name="q2_imbalance",
               caption="Class-imbalance interventions. CV Macro-F1: 5-fold stratified CV on the "
               "training partition (mean +/- std). Other columns: validation partition, "
               "threshold 0.5. I1 and I3 change the loss weighting or class prior; I2 "
               "oversamples inside the pipeline.", label="tab:q2_imbalance",
               resize=True)
    # order: top row = baseline of I1, I2, I3; bottom row = intervention
    keys = list(cms)
    ordered = {k: cms[k] for k in keys[0::2] + keys[1::2]}
    plot_confusion_matrices(ordered, "q2_imbalance_cm",
                            "Imbalance interventions: validation confusion matrices "
                            "(top: baseline, bottom: intervention)", ncols=3)
    return {"imbalance": df.round(4).to_dict(orient="records")}


# %% [markdown]
# ## [BONUS] B2: Macro-F1 against the decision threshold, out-of-fold on the training partition
# Analysis only: the protocol threshold stays 0.5.

# %%
def run_threshold_oof(best: dict) -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    sel = best["_selection"]
    models = [m for m in sel["finalized_candidates"] if m != "Dummy"]
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    rows = []
    for k, name in enumerate(models):
        est = build_pipeline(name, best[name]["best_params"])
        proba = cross_val_predict(est, X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
        f1s = np.array([f1_score(y_tr, (proba >= t).astype(int), average="macro")
                        for t in thresholds])
        i_best = int(np.argmax(f1s))
        i_half = int(np.where(thresholds == 0.5)[0][0])
        rows.append({"Model": name, "OOF Macro-F1 at 0.50": f1s[i_half],
                     "Threshold with max OOF Macro-F1": thresholds[i_best],
                     "Max OOF Macro-F1": f1s[i_best]})
        ax.plot(thresholds, f1s, color=PALETTE[k + 1], label=name)
        ax.plot(thresholds[i_best], f1s[i_best], "o", color=PALETTE[k + 1], markersize=4)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=0.8, label="protocol threshold 0.5")
    ax.set(xlabel="Decision threshold on p(yes)", ylabel="Macro-F1 (out-of-fold, training)",
           title="[BONUS B2] Macro-F1 vs threshold (analysis only)")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "q2_threshold_oof")
    df = pd.DataFrame(rows)
    save_table(df, name="q2_threshold_oof",
               caption="[BONUS B2] Out-of-fold Macro-F1 on the training partition (5-fold "
               "stratified CV) at the protocol threshold 0.5 and at the best threshold. "
               "Analysis only: the threshold is not changed.", label="tab:q2_threshold_oof",
               resize=True)
    return {"threshold_oof_B2": df.round(4).to_dict(orient="records")}


# %% [markdown]
# ## F2.4 Error analysis of the R2 model on the validation partition

# %%
def segment_rows(feature: str, levels: pd.Series, y: pd.Series, pred: pd.Series,
                 order: list | None = None) -> list:
    rows = []
    keys = order if order is not None else sorted(levels.dropna().unique(), key=str)
    for level in keys:
        m = levels == level
        if m.sum() == 0:
            continue
        yy, pp = y[m], pred[m]
        pos, neg = int((yy == 1).sum()), int((yy == 0).sum())
        fn = int(((yy == 1) & (pp == 0)).sum())
        fp = int(((yy == 0) & (pp == 1)).sum())
        rows.append({
            "Segment": feature, "Level": str(level), "n": int(m.sum()), "Positives": pos,
            "Positive rate (%)": 100 * pos / m.sum(),
            "Error rate (%)": 100 * (fn + fp) / m.sum(),
            "FN rate (%)": 100 * fn / pos if pos else np.nan,
            "FP rate (%)": 100 * fp / neg if neg else np.nan,
        })
    return rows


def run_error_analysis(best: dict) -> dict:
    name = best["_selection"]["R2_error_analysis_model"]
    slug = SLUG[name]
    X_va, y_va = load_partition("clf", "val")
    preds = pd.read_csv(config.RESULTS / "q2_val_predictions.csv", index_col=0)
    assert preds.index.equals(X_va.index), "Validation predictions are misaligned"
    p = preds[f"proba_{slug}"]
    pred = preds[f"pred_{slug}"]
    mis = pred != y_va

    fn_conf = p[mis & (y_va == 1)].sort_values().index[:4]
    fp_conf = p[mis & (y_va == 0)].sort_values(ascending=False).index[:4]
    rest = p[mis & ~p.index.isin(fn_conf.union(fp_conf))]
    near = (rest - 0.5).abs().sort_values().index[:4]
    groups = ([(i, "most confident FN") for i in fn_conf]
              + [(i, "most confident FP") for i in fp_conf]
              + [(i, "closest to threshold") for i in near])
    cols = ["age", "job", "contact", "month", "poutcome", "previous", "pdays", "campaign",
            "euribor3m", "nr.employed"]
    ex = []
    for i, grp in groups:
        r = {"Row": int(i), "Group": grp, "y true": config.CLASS_NAMES[int(y_va[i])],
             "y pred": config.CLASS_NAMES[int(pred[i])], "p(yes)": round(float(p[i]), 3)}
        for c in cols:
            v = X_va.loc[i, c]
            r[c] = "NaN" if pd.isna(v) else (f"{v:g}" if isinstance(v, (int, float, np.number))
                                             else str(v))
        ex.append(r)
    ex_df = pd.DataFrame(ex)
    save_table(ex_df, name="q2_error_examples",
               caption=f"Twelve misclassified validation examples of the {name} model (rule R2): "
               "the four most confident false negatives, the four most confident false "
               "positives and the four misclassified examples closest to the 0.5 threshold. "
               "pdays = NaN means 999 in the raw data.", label="tab:q2_error_examples",
               resize=True)

    seg = []
    seg += segment_rows("all", pd.Series("all", index=X_va.index), y_va, pred)
    seg += segment_rows("poutcome", X_va["poutcome"], y_va, pred)
    seg += segment_rows("contact", X_va["contact"], y_va, pred)
    seg += segment_rows("month", X_va["month"], y_va, pred, order=MONTH_ORDER)
    prev = np.where(X_va["previous"] > 0, "previous > 0", "previous = 0")
    seg += segment_rows("previous", pd.Series(prev, index=X_va.index), y_va, pred,
                        order=["previous = 0", "previous > 0"])
    age = pd.cut(X_va["age"], [0, 29, 39, 49, 59, 200],
                 labels=["<30", "30-39", "40-49", "50-59", "60+"]).astype(str)
    seg += segment_rows("age", age, y_va, pred, order=["<30", "30-39", "40-49", "50-59", "60+"])
    camp = pd.cut(X_va["campaign"], [0, 1, 2, 3, 5, 1000],
                  labels=["1", "2", "3", "4-5", "6+"]).astype(str)
    seg += segment_rows("campaign", camp, y_va, pred, order=["1", "2", "3", "4-5", "6+"])
    seg += segment_rows("job", X_va["job"], y_va, pred)
    seg_df = pd.DataFrame(seg)
    save_table(seg_df, name="q2_error_segments",
               caption=f"Validation error rates of the {name} model by segment. FN rate = false "
               "negatives / positives in the segment; FP rate = false positives / negatives in "
               "the segment.", label="tab:q2_error_segments", float_format="%.2f",
               resize=True)

    outcome = np.select([(y_va == 0) & (pred == 0), (y_va == 0) & (pred == 1),
                         (y_va == 1) & (pred == 0), (y_va == 1) & (pred == 1)],
                        ["TN", "FP", "FN", "TP"], default="")
    num = X_va[config.BANK_NUMERIC].copy()
    groups_med = {"Correct": ~mis, "Misclassified": mis}
    groups_med |= {g: pd.Series(outcome == g, index=X_va.index) for g in ["TN", "FP", "FN", "TP"]}
    med = pd.DataFrame({g: num[m].median() for g, m in groups_med.items()})
    med.loc["pdays recorded (%)"] = {g: 100 * num.loc[m, "pdays"].notna().mean()
                                     for g, m in groups_med.items()}
    med.loc["rows"] = {g: int(m.sum()) for g, m in groups_med.items()}
    med = med.reset_index().rename(columns={"index": "Feature (median)"})
    save_table(med, name="q2_error_medians",
               caption=f"Median numeric feature values on the validation partition for correctly "
               f"and incorrectly classified examples of the {name} model, and by outcome. pdays "
               "medians use recorded values only.", label="tab:q2_error_medians",
               float_format="%.3f", resize=True)
    return {"error_model": name, "val_errors": int(mis.sum()),
            "val_fn": int(((y_va == 1) & (pred == 0)).sum()),
            "val_fp": int(((y_va == 0) & (pred == 1)).sum())}


# %%
if __name__ == "__main__":
    with timed_run("q2_imbalance_errors"):
        best = load_best()
        facts = {}
        print("F2.3 imbalance interventions")
        facts |= run_imbalance(best)
        print("[BONUS] B2 threshold analysis (OOF, training partition)")
        facts |= run_threshold_oof(best)
        print("F2.4 error analysis")
        facts |= run_error_analysis(best)
        (config.RESULTS / "q2_imbalance_errors_facts.json").write_text(
            json.dumps(facts, indent=2, default=float), encoding="utf-8")
        print(json.dumps({k: facts[k] for k in ("threshold_oof_B2", "error_model", "val_errors",
                                                 "val_fn", "val_fp")}, indent=2, default=float))
