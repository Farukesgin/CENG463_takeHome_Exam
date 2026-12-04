# %% [markdown]
# # Q4: Decision trees (F4.1 tuning, F4.2 small tree and decision paths)
#
# 5-fold stratified CV on the training partition (Macro-F1, rule R1). The validation
# partition is used only to describe the small tree's leaves and to compare the small
# and the tuned tree. The test partition is not used.

# %%
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from configs.grids import Q4_GRIDS
from src import config
from src.data import load_partition
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.preprocess import make_preprocessor
from src.q2_classifiers import CV, SCORING
from src.utils import timed_run

SEED = config.SEED
BEST_PATH = config.RESULTS / "q4_best_params.json"


def tree_pipeline(params: dict | None = None) -> Pipeline:
    pipe = Pipeline([("pre", make_preprocessor("tree")),
                     ("clf", DecisionTreeClassifier(random_state=SEED))])
    if params:
        pipe.set_params(**params)
    return pipe


def clean_name(raw: str, categorical: list | None = None) -> str:
    """'num__age' -> 'age'; 'cat__job_admin.' -> 'job=admin.';
    'num__missingindicator_pdays' -> 'pdays_not_recorded'."""
    name = raw.split("__", 1)[1]
    if name.startswith("missingindicator_"):
        return name.replace("missingindicator_", "") + "_not_recorded"
    if raw.startswith("cat__"):
        cats = config.BANK_CATEGORICAL if categorical is None else categorical
        for col in sorted(cats, key=len, reverse=True):
            if name.startswith(col + "_"):
                return f"{col}={name[len(col) + 1:]}"
    return name


def original_feature(clean: str) -> str:
    """Map a transformed feature name back to its raw column."""
    if clean.endswith("_not_recorded"):
        return clean.replace("_not_recorded", "")
    return clean.split("=", 1)[0]


def fmt_params(params: dict) -> str:
    return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items())


def update_best(key: str, value: dict) -> None:
    best = json.loads(BEST_PATH.read_text(encoding="utf-8")) if BEST_PATH.exists() else {}
    best[key] = value
    BEST_PATH.write_text(json.dumps(best, indent=2, default=str), encoding="utf-8")


# %% [markdown]
# ## F4.1 Grid search

# %%
def check_entropy_equals_log_loss(X, y) -> bool:
    """In scikit-learn, criterion='log_loss' and 'entropy' are the same criterion."""
    a = tree_pipeline({"clf__criterion": "entropy", "clf__max_depth": 8}).fit(X, y)
    b = tree_pipeline({"clf__criterion": "log_loss", "clf__max_depth": 8}).fit(X, y)
    ta, tb = a["clf"].tree_, b["clf"].tree_
    return bool(np.array_equal(ta.feature, tb.feature)
                and np.allclose(ta.threshold, tb.threshold)
                and np.allclose(ta.impurity, tb.impurity))


def run_dt_grid() -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    start = time.perf_counter()
    gs = GridSearchCV(tree_pipeline(), Q4_GRIDS["Decision Tree"], scoring=SCORING,
                      refit="f1_macro", cv=CV, n_jobs=-1, return_train_score=True)
    gs.fit(X_tr, y_tr)
    seconds = time.perf_counter() - start
    cv = pd.DataFrame(gs.cv_results_).drop(columns=["params"])
    for c in ["param_clf__max_depth", "param_clf__class_weight"]:
        cv[c] = cv[c].astype(object).where(cv[c].notna(), "None").astype(str)
    cv.to_csv(config.TABLES / "q4_cv_results_dt.csv", index=False)
    best = gs.best_params_
    i = gs.best_index_
    info = {
        "best_params": best,
        "n_configs": int(len(cv)),
        "search_seconds": round(seconds, 1),
        "cv_f1_macro_mean": float(cv.loc[i, "mean_test_f1_macro"]),
        "cv_f1_macro_std": float(cv.loc[i, "std_test_f1_macro"]),
        "train_f1_macro_mean": float(cv.loc[i, "mean_train_f1_macro"]),
        "cv_roc_auc_mean": float(cv.loc[i, "mean_test_roc_auc"]),
        "cv_average_precision_mean": float(cv.loc[i, "mean_test_average_precision"]),
        "entropy_equals_log_loss": check_entropy_equals_log_loss(X_tr, y_tr),
    }
    update_best("Decision Tree", info)
    print(f"  DT best CV Macro-F1 {info['cv_f1_macro_mean']:.4f} +/- "
          f"{info['cv_f1_macro_std']:.4f}  {fmt_params(best)}  ({seconds:.0f} s)")

    # Gini vs entropy
    rows = []
    for crit in ["gini", "entropy"]:
        g = cv[cv["param_clf__criterion"] == crit]
        j = g["mean_test_f1_macro"].idxmax()
        rows.append({
            "Criterion": crit,
            "Best configuration": (f"max_depth={g.loc[j, 'param_clf__max_depth']}, "
                                   f"min_samples_leaf={g.loc[j, 'param_clf__min_samples_leaf']}, "
                                   f"ccp_alpha={g.loc[j, 'param_clf__ccp_alpha']}, "
                                   f"class_weight={g.loc[j, 'param_clf__class_weight']}"),
            "CV Macro-F1": f"{g.loc[j, 'mean_test_f1_macro']:.4f} +/- "
                           f"{g.loc[j, 'std_test_f1_macro']:.4f}",
            "Train Macro-F1": f"{g.loc[j, 'mean_train_f1_macro']:.4f}",
            "Mean CV Macro-F1 over all configs": f"{g['mean_test_f1_macro'].mean():.4f}",
        })
    save_table(pd.DataFrame(rows), name="q4_gini_vs_entropy",
               caption="Decision tree: best configuration per split criterion (5-fold stratified "
               "CV on the training partition). In scikit-learn, criterion='log_loss' is "
               "identical to 'entropy' (verified: identical trees).",
               label="tab:q4_gini_vs_entropy", resize=True)

    crit, cw = best["clf__criterion"], str(best["clf__class_weight"])
    ccp = best["clf__ccp_alpha"]
    sel = cv[(cv["param_clf__criterion"] == crit) & (cv["param_clf__class_weight"] == cw)
             & (cv["param_clf__ccp_alpha"] == ccp)]
    depth_order = ["3", "5", "8", "12", "20", "None"]
    heat = sel.pivot_table(index="param_clf__max_depth", columns="param_clf__min_samples_leaf",
                           values="mean_test_f1_macro").reindex(depth_order)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    im = ax.imshow(heat.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(heat.shape[1]), heat.columns)
    ax.set_yticks(range(heat.shape[0]), heat.index)
    ax.set(xlabel="min_samples_leaf", ylabel="max_depth",
           title=f"CV Macro-F1 ({crit}, class_weight={cw}, ccp_alpha={ccp:g})")
    ax.grid(False)
    vmid = np.nanmean(heat.values)
    for a in range(heat.shape[0]):
        for b in range(heat.shape[1]):
            v = heat.values[a, b]
            ax.text(b, a, f"{v:.3f}", ha="center", va="center", fontsize=7,
                    color="black" if v > vmid else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    for label, msl, ccp_v, style in [("min_samples_leaf=1, ccp_alpha=0 (unpruned)", 1, 0.0, "-"),
                                     (f"min_samples_leaf={best['clf__min_samples_leaf']}, "
                                      f"ccp_alpha={ccp:g} (best)", best["clf__min_samples_leaf"],
                                      ccp, "--")]:
        g = cv[(cv["param_clf__criterion"] == crit) & (cv["param_clf__class_weight"] == cw)
               & (cv["param_clf__min_samples_leaf"] == msl) & (cv["param_clf__ccp_alpha"] == ccp_v)]
        g = g.set_index("param_clf__max_depth").reindex(depth_order)
        x = np.arange(len(depth_order))
        ax.plot(x, g["mean_train_f1_macro"], "o" + style, color=PALETTE[0],
                label=f"train, {label}")
        ax.plot(x, g["mean_test_f1_macro"], "s" + style, color=PALETTE[1],
                label=f"CV, {label}")
    ax.set_xticks(np.arange(len(depth_order)), depth_order)
    ax.set(xlabel="max_depth", ylabel="Macro-F1", title="Train vs CV Macro-F1 by depth")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_fig(fig, "q4_dt_tuning")
    return info


# %% [markdown]
# ## F4.2 Small tree (max_depth = 3) and three decision paths

# %%
def leaf_paths(tree: DecisionTreeClassifier, names: list) -> dict:
    t = tree.tree_
    paths = {0: []}
    stack = [0]
    while stack:
        node = stack.pop()
        if t.children_left[node] == -1:
            continue
        f, thr = names[t.feature[node]], t.threshold[node]
        for child, op in [(t.children_left[node], "<="), (t.children_right[node], ">")]:
            paths[child] = paths[node] + [(f, op, thr)]
            stack.append(child)
    return {n: p for n, p in paths.items() if t.children_left[n] == -1}


def readable(cond: tuple) -> str:
    f, op, thr = cond
    if "=" in f:  # one-hot column
        col, level = f.split("=", 1)
        return f"{col} {'!=' if op == '<=' else '='} {level}"
    if f.endswith("_not_recorded"):
        return f"{f.replace('_not_recorded', '')} {'recorded' if op == '<=' else 'not recorded'}"
    return f"{f} {op} {thr:.2f}"


def fmt_value(v) -> str:
    if isinstance(v, (int, float, np.number)):
        return "not recorded" if pd.isna(v) else f"{v:g}"
    return str(v)


def run_small_tree(dt_info: dict) -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    X_va, y_va = load_partition("clf", "val")
    best = dt_info["best_params"]
    params = {"clf__criterion": best["clf__criterion"], "clf__class_weight": best["clf__class_weight"],
              "clf__max_depth": 3}
    small = tree_pipeline(params).fit(X_tr, y_tr)
    tuned = tree_pipeline(best).fit(X_tr, y_tr)
    pre, tree = small["pre"], small["clf"]
    names = [clean_name(n) for n in pre.get_feature_names_out()]

    fig, ax = plt.subplots(figsize=(16, 6.5))
    plot_tree(tree, feature_names=names, class_names=config.CLASS_NAMES, filled=True,
              proportion=True, impurity=False, rounded=True, fontsize=7, ax=ax)
    ax.set_title(f"Decision tree with max_depth = 3 ({best['clf__criterion']}, class_weight="
                 f"{best['clf__class_weight']}); numeric thresholds in original units; "
                 "samples and values are class-weighted proportions")
    save_fig(fig, "q4_small_tree")
    (config.TABLES / "q4_small_tree.txt").write_text(export_text(tree, feature_names=names),
                                                    encoding="utf-8")

    leaf_tr = pd.Series(tree.apply(pre.transform(X_tr)), index=X_tr.index)
    leaf_va = pd.Series(tree.apply(pre.transform(X_va)), index=X_va.index)
    st = pd.DataFrame({"n_train": leaf_tr.value_counts(),
                       "p_train": y_tr.groupby(leaf_tr).mean(),
                       "n_val": leaf_va.value_counts(),
                       "p_val": y_va.groupby(leaf_va).mean()}).fillna({"n_val": 0})
    pred_class = {leaf: config.CLASS_NAMES[int(np.argmax(tree.tree_.value[leaf][0]))]
                  for leaf in st.index}
    chosen = [("(i) highest P(yes)", st["p_train"].idxmax()),
              ("(ii) largest leaf", st["n_train"].idxmax()),
              ("(iii) most mixed leaf", (st["p_train"] - 0.5).abs().idxmin())]
    paths = leaf_paths(tree, names)
    rows = []
    for label, leaf in chosen:
        conds = paths[leaf]
        feats = list(dict.fromkeys(original_feature(c[0]) for c in conds))
        in_leaf = leaf_va[leaf_va == leaf].index
        if len(in_leaf):
            r = in_leaf[0]
            vals = ", ".join(f"{f}={fmt_value(X_va.loc[r, f])}" for f in feats)
            example = f"row {r}: {vals}; y={config.CLASS_NAMES[int(y_va[r])]}"
        else:
            example = "-"
        rows.append({"Path": label, "Rule": " AND ".join(readable(c) for c in conds),
                     "Predicted class": pred_class[leaf],
                     "Train n": int(st.loc[leaf, "n_train"]),
                     "Train P(yes)": round(float(st.loc[leaf, "p_train"]), 4),
                     "Validation n": int(st.loc[leaf, "n_val"]),
                     "Validation P(yes)": (round(float(st.loc[leaf, "p_val"]), 4)
                                           if st.loc[leaf, "n_val"] > 0 else np.nan),
                     "Example validation row": example})
    paths_df = pd.DataFrame(rows)
    save_table(paths_df, name="q4_paths",
               caption="Three decision paths of the depth-3 tree: the leaf with the highest "
               "training P(yes), the largest leaf and the most mixed leaf (training P(yes) "
               "closest to 0.5). P(yes) values are unweighted class proportions of the rows that "
               "reach the leaf. pdays values for not-recorded rows are median-imputed.",
               label="tab:q4_paths", resize=True)

    f_small = f1_score(y_va, small.predict(X_va), average="macro")
    f_tuned = f1_score(y_va, tuned.predict(X_va), average="macro")
    cmp = pd.DataFrame([
        {"Tree": "Small tree (max_depth=3)", "Leaves": int(tree.get_n_leaves()),
         "Depth": int(tree.get_depth()), "Validation Macro-F1": f_small},
        {"Tree": f"Tuned tree ({fmt_params(best)})", "Leaves": int(tuned["clf"].get_n_leaves()),
         "Depth": int(tuned["clf"].get_depth()), "Validation Macro-F1": f_tuned},
    ])
    save_table(cmp, name="q4_small_vs_tuned",
               caption="Interpretability vs performance: size and validation Macro-F1 of the "
               "depth-3 tree and the tuned tree.", label="tab:q4_small_vs_tuned",
               resize=True)
    return {"paths": paths_df.to_dict(orient="records"),
            "small_vs_tuned": cmp.round(4).to_dict(orient="records")}


# %%
if __name__ == "__main__":
    with timed_run("q4_trees"):
        print("F4.1 decision tree grid")
        info = run_dt_grid()
        print("F4.2 small tree and paths")
        out = run_small_tree(info)
        (config.RESULTS / "q4_trees_facts.json").write_text(
            json.dumps({"dt": info} | out, indent=2, default=str), encoding="utf-8")
        print(json.dumps(out["small_vs_tuned"], indent=2))
