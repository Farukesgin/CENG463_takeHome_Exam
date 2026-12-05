# %% [markdown]
# # Q1: Dataset audit and partitioning (Bank Marketing)
#
# Stage 1 (F1.1-F1.2): structural audit on the full raw data. Only dataset-level
# facts are computed here (types, cardinality, missing/"unknown" counts, sentinel
# counts, duplicates, class distribution, positive rate by row order).
# Distributional statistics (ranges, outliers, correlations) are computed on the
# training partition only, after the split (F1.4).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.data import load_clean, load_partition, load_raw, make_splits, target_vector
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.preprocess import make_preprocessor, transform_matrix
from src.utils import timed_run

TARGET = config.BANK_TARGET
PDAYS_SENTINEL = 999

# Group and short description of each column, from bank-additional-names.txt
# (shipped inside the UCI archive).
BANK_DESCRIPTIONS = {
    "age": ("Client", "Age in years"),
    "job": ("Client", "Type of job"),
    "marital": ("Client", "Marital status (divorced includes widowed)"),
    "education": ("Client", "Education level"),
    "default": ("Client", "Has credit in default?"),
    "housing": ("Client", "Has a housing loan?"),
    "loan": ("Client", "Has a personal loan?"),
    "contact": ("Last contact", "Contact communication type"),
    "month": ("Last contact", "Month of the last contact"),
    "day_of_week": ("Last contact", "Weekday of the last contact"),
    "duration": ("Last contact", "Duration of the last contact in seconds"),
    "campaign": ("Campaign history", "Contacts in this campaign, incl. the last one"),
    "pdays": ("Campaign history", "Days since contact in a previous campaign (999 = none)"),
    "previous": ("Campaign history", "Contacts before this campaign"),
    "poutcome": ("Campaign history", "Outcome of the previous campaign"),
    "emp.var.rate": ("Socio-economic", "Employment variation rate (quarterly)"),
    "cons.price.idx": ("Socio-economic", "Consumer price index (monthly)"),
    "cons.conf.idx": ("Socio-economic", "Consumer confidence index (monthly)"),
    "euribor3m": ("Socio-economic", "Euribor 3-month rate (daily)"),
    "nr.employed": ("Socio-economic", "Number of employees (quarterly)"),
    "y": ("Target", "Client subscribed a term deposit?"),
}


# %%
def column_type(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "binary" if series.nunique(dropna=True) == 2 else "categorical"


def example_values(series: pd.Series, k: int = 4) -> str:
    """Categorical: sorted category levels. Numeric: first distinct values in file order."""
    if pd.api.types.is_numeric_dtype(series):
        values = pd.unique(series)[:3]
        return ", ".join(f"{v:g}" for v in values) + ", ..."
    levels = sorted(series.dropna().unique())
    text = ", ".join(levels[:k])
    return text + (", ..." if len(levels) > k else "")


def feature_types_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        group, desc = BANK_DESCRIPTIONS[col]
        rows.append(
            {
                "Feature": col,
                "Group": group,
                "Type": column_type(df[col]),
                "Unique": df[col].nunique(dropna=True),
                "Example values": example_values(df[col]),
                "Description": desc,
            }
        )
    return pd.DataFrame(rows)


def structural_audit_table(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    rows = []
    for col in df.columns:
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        unknown = 0 if is_num else int((s == "unknown").sum())
        sentinel = int((s == PDAYS_SENTINEL).sum()) if col == "pdays" else 0
        top = s.value_counts(dropna=False)
        rows.append(
            {
                "Feature": col,
                "Type": column_type(s),
                "NaN": int(s.isna().sum()),
                "unknown": unknown,
                "unknown (%)": round(100 * unknown / n, 2),
                "Sentinel 999": sentinel,
                "Unique": s.nunique(dropna=True),
                "Top value": f"{top.index[0]:g}" if is_num else str(top.index[0]),
                "Top share (%)": round(100 * top.iloc[0] / n, 2),
            }
        )
    return pd.DataFrame(rows)


def duplicate_counts(df: pd.DataFrame, feature_cols: list) -> dict:
    """Exact duplicates over feature_cols + target, and conflicting-label groups."""
    cols = feature_cols + [TARGET]
    dup_extra = int(df.duplicated(subset=cols, keep="first").sum())
    dup_rows = int(df.duplicated(subset=cols, keep=False).sum())
    labels_per_group = df.groupby(feature_cols, dropna=False, sort=False)[TARGET].nunique()
    conflict_groups = labels_per_group[labels_per_group > 1]
    conflict_keys = conflict_groups.index
    in_conflict = df.set_index(feature_cols).index.isin(conflict_keys)
    return {
        "redundant_copies": dup_extra,
        "rows_in_duplicate_groups": dup_rows,
        "conflicting_groups": int(len(conflict_groups)),
        "rows_in_conflicting_groups": int(in_conflict.sum()),
    }


def dataset_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    features = [c for c in df.columns if c != TARGET]
    types = {c: column_type(df[c]) for c in features}
    counts = df[TARGET].value_counts()
    n = len(df)
    dup_all = duplicate_counts(df, features)
    dup_no_duration = duplicate_counts(df, [c for c in features if c != "duration"])
    any_unknown = df[features].select_dtypes(exclude="number").eq("unknown").any(axis=1)
    facts = {
        "rows": n,
        "columns": df.shape[1],
        "input_features": len(features),
        "numeric_features": sum(t == "numeric" for t in types.values()),
        "categorical_features": sum(t == "categorical" for t in types.values()),
        "binary_features": sum(t == "binary" for t in types.values()),
        "y_no": int(counts.get("no", 0)),
        "y_yes": int(counts.get("yes", 0)),
        "positive_rate_pct": round(100 * counts.get("yes", 0) / n, 2),
        "nan_cells": int(df.isna().sum().sum()),
        "rows_with_any_unknown": int(any_unknown.sum()),
        "rows_with_any_unknown_pct": round(100 * any_unknown.mean(), 2),
        "pdays_999": int((df["pdays"] == PDAYS_SENTINEL).sum()),
        "pdays_999_pct": round(100 * (df["pdays"] == PDAYS_SENTINEL).mean(), 2),
        "default_yes": int((df["default"] == "yes").sum()),
        "pdays_999_but_previous_gt0": int(
            ((df["pdays"] == PDAYS_SENTINEL) & (df["previous"] > 0)).sum()
        ),
        "duration_0": int((df["duration"] == 0).sum()),
        "duration_0_y_yes": int(((df["duration"] == 0) & (df[TARGET] == "yes")).sum()),
        "duplicates_all_columns": dup_all,
        "duplicates_without_duration": dup_no_duration,
    }
    rows = [
        ("Rows", n),
        ("Input features (numeric / categorical / binary)",
         f"{facts['input_features']} ({facts['numeric_features']} / "
         f"{facts['categorical_features']} / {facts['binary_features']})"),
        ("Target y = no", f"{facts['y_no']} ({100 - facts['positive_rate_pct']:.2f}%)"),
        ("Target y = yes", f"{facts['y_yes']} ({facts['positive_rate_pct']:.2f}%)"),
        ("Cells with NaN", facts["nan_cells"]),
        ("Rows with at least one 'unknown'",
         f"{facts['rows_with_any_unknown']} ({facts['rows_with_any_unknown_pct']:.2f}%)"),
        ("pdays = 999 (never contacted before)",
         f"{facts['pdays_999']} ({facts['pdays_999_pct']:.2f}%)"),
        ("pdays = 999 although previous > 0", facts["pdays_999_but_previous_gt0"]),
        ("default = yes", facts["default_yes"]),
        ("duration = 0 (of which y = yes)",
         f"{facts['duration_0']} ({facts['duration_0_y_yes']})"),
        ("Exact duplicate rows, all 21 columns (redundant copies)",
         dup_all["redundant_copies"]),
        ("Feature groups with conflicting labels, all 20 features",
         dup_all["conflicting_groups"]),
        ("Duplicate rows without duration (redundant copies)",
         dup_no_duration["redundant_copies"]),
        ("Feature groups with conflicting labels, without duration",
         dup_no_duration["conflicting_groups"]),
        ("Rows in conflicting groups, without duration",
         dup_no_duration["rows_in_conflicting_groups"]),
    ]
    table = pd.DataFrame(rows, columns=["Property", "Value"])
    table["Value"] = table["Value"].astype(str)
    return table, facts


def positive_rate_by_row_order(df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    decile = np.arange(len(df)) * n_bins // len(df) + 1
    y = (df[TARGET] == "yes").astype(int)
    out = (
        pd.DataFrame({"Row-order decile": decile, "y": y})
        .groupby("Row-order decile")["y"]
        .agg(Rows="size", Positives="sum")
        .reset_index()
    )
    out["Positive rate (%)"] = (100 * out["Positives"] / out["Rows"]).round(2)
    return out


def plot_positive_rate_by_row_order(table: pd.DataFrame, overall_pct: float) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(table["Row-order decile"], table["Positive rate (%)"], color=PALETTE[0])
    ax.axhline(overall_pct, color=PALETTE[3], linestyle="--", linewidth=1.2,
               label=f"Overall positive rate ({overall_pct:.2f}%)")
    for x, v in zip(table["Row-order decile"], table["Positive rate (%)"]):
        ax.text(x, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(table["Row-order decile"])
    ax.set_xlabel("Row-order decile (rows are ordered by date, May 2008 to Nov 2010)")
    ax.set_ylabel("Positive rate, y = yes (%)")
    ax.set_title("Bank Marketing: positive rate by position in the file")
    ax.set_ylim(0, max(table["Positive rate (%)"]) * 1.18)
    ax.legend(loc="upper left", frameon=False)
    save_fig(fig, "q1_positive_rate_by_row_order")


# %%
def run_structural_audit() -> dict:
    df = load_raw("bank")
    assert list(df.columns) == list(BANK_DESCRIPTIONS), "Unexpected column set/order"

    save_table(
        feature_types_table(df),
        name="q1_feature_types",
        caption="Bank Marketing columns: group, type, number of distinct values, "
        "example values and description (from the UCI documentation). Full dataset.",
        label="tab:q1_feature_types",
        resize=True,
    )
    save_table(
        structural_audit_table(df),
        name="q1_structural_audit",
        caption="Structural audit of the full Bank Marketing dataset (41,188 rows): "
        "missing values, 'unknown' labels, the pdays sentinel, cardinality and the "
        "share of the most frequent value.",
        label="tab:q1_structural_audit",
        float_format="%.2f",
        resize=True,
    )
    summary_table, facts = dataset_summary(df)
    save_table(
        summary_table,
        name="q1_dataset_summary",
        caption="Dataset-level summary of the full Bank Marketing dataset.",
        label="tab:q1_dataset_summary",
    )
    order = positive_rate_by_row_order(df)
    save_table(
        order,
        name="q1_positive_rate_by_row_order",
        caption="Positive rate by row-order decile of the full dataset "
        "(rows are ordered by date).",
        label="tab:q1_positive_rate_by_row_order",
        float_format="%.2f",
    )
    plot_positive_rate_by_row_order(order, facts["positive_rate_pct"])
    facts["positive_rate_by_decile"] = order["Positive rate (%)"].tolist()
    return facts


# %% [markdown]
# ## Stage 2 (F1.4): fixed stratified split
# Partition sizes and class counts are recorded once, when the split is created.

# %%
def run_split() -> dict:
    summary = make_splits("clf")
    rows = []
    for part, label in [("train", "Train"), ("val", "Validation"), ("test", "Test"),
                        ("all", "All (after cleaning)")]:
        s = summary[part]
        rows.append(
            {
                "Partition": label,
                "Rows": s["rows"],
                "Share of rows (%)": round(100 * s["rows"] / summary["all"]["rows"], 2),
                "y = no": s["y_no"],
                "y = yes": s["y_yes"],
                "Positive rate (%)": round(s["positive_rate_pct"], 2),
            }
        )
    save_table(
        pd.DataFrame(rows),
        name="q1_split_sizes",
        caption="Stratified 60/20/20 partition of the cleaned Bank Marketing data "
        f"({summary['all']['rows']} rows after removing exact duplicates), seed 42.",
        label="tab:q1_split_sizes",
        float_format="%.2f",
    )
    return summary


# %% [markdown]
# ## Stage 3 (F1.4): distributional audit on the TRAINING partition only

# %%
def iqr_outlier_count(s: pd.Series) -> int:
    d = s.dropna()
    q1, q3 = d.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((d < q1 - 1.5 * iqr) | (d > q3 + 1.5 * iqr)).sum())


def numeric_summary(X: pd.DataFrame, cols: list) -> pd.DataFrame:
    rows = []
    for col in cols:
        d = X[col].dropna()
        out = iqr_outlier_count(X[col])
        rows.append(
            {
                "Feature": col,
                "Non-missing": len(d),
                "Mean": d.mean(),
                "Std": d.std(),
                "Min": d.min(),
                "Median": d.median(),
                "Max": d.max(),
                "Skewness": d.skew(),
                "IQR outliers": out,
                "Outlier share (%)": 100 * out / len(d),
            }
        )
    return pd.DataFrame(rows)


def correlated_pairs(corr: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if abs(r) > threshold:
                rows.append({"Feature A": a, "Feature B": b, "Pearson r": r})
    out = pd.DataFrame(rows, columns=["Feature A", "Feature B", "Pearson r"])
    return out.reindex(out["Pearson r"].abs().sort_values(ascending=False).index)


def categorical_summary(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = []
    for col in config.BANK_CATEGORICAL:
        counts = X[col].value_counts()
        pos = y.groupby(X[col]).mean()
        for level, cnt in counts.items():
            rows.append(
                {
                    "Feature": col,
                    "Level": level,
                    "Count": int(cnt),
                    "Share (%)": 100 * cnt / len(X),
                    "Positive rate (%)": 100 * pos[level],
                }
            )
    return pd.DataFrame(rows)


def plot_target_train(y: pd.Series) -> None:
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    bars = ax.bar(["no (0)", "yes (1)"], counts.values, color=[PALETTE[0], PALETTE[1]])
    for bar, c in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, c, f"{c}\n({100 * c / len(y):.2f}%)",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Rows")
    ax.set_title("Target distribution, training partition")
    ax.set_ylim(0, counts.max() * 1.2)
    save_fig(fig, "q1_target_train")


def plot_corr_heatmap(corr: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title("Numeric feature correlations, training partition")
    save_fig(fig, "q1_corr_heatmap_train")


def plot_histograms(X: pd.DataFrame, y: pd.Series) -> None:
    cols = ["age", "campaign", "previous", "euribor3m", "nr.employed", "cons.conf.idx"]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.2))
    for ax, col in zip(axes.ravel(), cols):
        d = X[col]
        bins = np.histogram_bin_edges(d.dropna(), bins=30)
        for cls, name, color in [(0, "y = no", PALETTE[0]), (1, "y = yes", PALETTE[1])]:
            ax.hist(d[y == cls].dropna(), bins=bins, density=True, histtype="step",
                    linewidth=1.4, color=color, label=name)
        ax.set_title(col)
        ax.set_ylabel("Density")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Selected numeric features by class, training partition (class-wise densities)")
    fig.tight_layout()
    save_fig(fig, "q1_hist_train")


def audit_table(raw: pd.DataFrame, X_train_dur: pd.DataFrame, corr: pd.DataFrame,
                structural_facts: dict) -> pd.DataFrame:
    n = len(raw)
    high_r = correlated_pairs(corr, 0.9)
    partners = {}
    for _, r in high_r.iterrows():
        partners.setdefault(r["Feature A"], []).append(r["Feature B"])
        partners.setdefault(r["Feature B"], []).append(r["Feature A"])
    rows = []
    for col in [c for c in raw.columns if c != TARGET]:
        s = raw[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        if col == "pdays":
            missing = f"999: {structural_facts['pdays_999']} ({structural_facts['pdays_999_pct']:.2f}%)"
        elif is_num:
            missing = "0"
        else:
            unk = int((s == "unknown").sum())
            missing = f"unknown: {unk} ({100 * unk / n:.2f}%)" if unk else "0"
        if is_num:
            d = X_train_dur[col].dropna()
            value_range = f"{d.min():g} to {d.max():g}"
            outliers = str(iqr_outlier_count(X_train_dur[col]))
        else:
            value_range = f"{s.nunique()} levels"
            outliers = "-"
        flags = []
        if col == "duration":
            flags.append("post-outcome (dropped)")
        if col == "pdays":
            flags.append("sentinel")
            flags.append(f"999 with previous > 0: {structural_facts['pdays_999_but_previous_gt0']}")
        if col == "default":
            flags.append(f"near-constant ({structural_facts['default_yes']} yes)")
        if col in config.BANK_MACRO:
            flags.append("time proxy")
        if col in partners:
            flags.append("|r| > 0.9 with " + ", ".join(partners[col]))
        rows.append(
            {
                "Feature": col,
                "Type": column_type(s),
                "Missing / unknown (full data)": missing,
                "Unique": s.nunique(),
                "Range (train)": value_range,
                "IQR outliers (train)": outliers,
                "Flags": "; ".join(flags) if flags else "-",
            }
        )
    return pd.DataFrame(rows)


def run_train_audit(structural_facts: dict) -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    X_tr_dur, _ = load_partition("clf", "train", keep_duration=True)

    num = numeric_summary(X_tr_dur, ["age", "duration"] + config.BANK_NUMERIC[1:])
    save_table(num, name="q1_numeric_train",
               caption="Numeric features on the training partition (24,705 rows). pdays "
               "statistics use non-missing values only (999 mapped to NaN). duration is "
               "shown for the audit only; it is dropped from all models.",
               label="tab:q1_numeric_train", float_format="%.2f", resize=True)

    corr = X_tr[config.BANK_NUMERIC].corr(method="pearson")
    corr.round(4).to_csv(config.TABLES / "q1_corr_train.csv")
    pairs = correlated_pairs(corr, 0.8)
    save_table(pairs, name="q1_corr_pairs_train",
               caption="Numeric feature pairs with |Pearson r| > 0.8 on the training partition.",
               label="tab:q1_corr_pairs_train", float_format="%.3f")

    cat = categorical_summary(X_tr, y_tr)
    save_table(cat, name="q1_categorical_train",
               caption="Categorical levels on the training partition: count, share and "
               "positive rate.", label="tab:q1_categorical_train", float_format="%.2f")

    plot_target_train(y_tr)
    plot_corr_heatmap(corr)
    plot_histograms(X_tr, y_tr)

    raw = load_raw("bank")
    audit = audit_table(raw, X_tr_dur, corr, structural_facts)
    save_table(audit, name="q1_audit_table",
               caption="Dataset audit. Missing and unknown counts refer to the full raw data "
               "(41,188 rows); ranges and IQR outlier counts (1.5 x IQR rule) refer to the "
               "training partition. Flags are factual markers.",
               label="tab:q1_audit_table", resize=True)
    save_table(transform_matrix(), name="q1_transform_matrix",
               caption="Transformations contained in the preprocessing pipeline of each model "
               "family (read from the pipeline objects). All are fitted on training data only.",
               label="tab:q1_transform_matrix", resize=True)

    return {
        "train_rows": len(X_tr),
        "pairs_abs_r_gt_0.8": [
            [a, b, round(float(r), 4)] for a, b, r in pairs.itertuples(index=False)
        ],
        "numeric_train": num.round(4).to_dict(orient="records"),
    }


# %% [markdown]
# ## Stage 4 (F1.5): stratified vs ordinary random sampling
# A label-only sampling experiment: for seeds 0-199 both procedures split the
# label vector 60/20/20 and we measure |p_partition - p_overall| in percentage
# points. Repeated on random subsamples of n = 1000, 200 and 60 rows.

# %%
def partition_deviation(y: np.ndarray, seed: int, stratify: bool) -> dict:
    rows = np.arange(len(y))
    first, rest = train_test_split(rows, test_size=0.4, random_state=seed,
                                   stratify=y if stratify else None)
    second, third = train_test_split(rest, test_size=0.5, random_state=seed,
                                     stratify=y[rest] if stratify else None)
    p = y.mean()
    out = {}
    for name, r in (("train", first), ("val", second), ("test", third)):
        out[name] = abs(y[r].mean() - p) * 100
        out[f"{name}_positives"] = int(y[r].sum())
    return out


def run_strat_vs_random(n_seeds: int = 200) -> dict:
    y_all = target_vector(load_clean("clf"))
    sizes = [("full", len(y_all)), ("1000", 1000), ("200", 200), ("60", 60)]
    records = []
    for label, n in sizes:
        for seed in range(n_seeds):
            if label == "full":
                ys = y_all
            else:
                ys = y_all[np.random.default_rng(seed).choice(len(y_all), n, replace=False)]
            for method in ("stratified", "random"):
                rec = {"n": label, "seed": seed, "method": method, "failed": False}
                try:
                    rec |= partition_deviation(ys, seed, stratify=(method == "stratified"))
                except ValueError:
                    rec["failed"] = True
                records.append(rec)
    df = pd.DataFrame(records)
    df.to_csv(config.TABLES / "q1_strat_vs_random_runs.csv", index=False)

    full = df[df["n"] == "full"].melt(id_vars=["method"], value_vars=["train", "val", "test"],
                                     var_name="partition", value_name="dev")
    summary = (full.groupby(["method", "partition"], sort=False)["dev"]
               .agg(["mean", "std", "max"]).reset_index())
    summary.columns = ["Method", "Partition", "Mean |dev| (pp)", "Std (pp)", "Max |dev| (pp)"]
    save_table(summary, name="q1_strat_vs_random",
               caption=f"Absolute deviation of the partition positive rate from the overall "
               f"rate (percentage points) over {n_seeds} seeds, full cleaned data.",
               label="tab:q1_strat_vs_random", float_format="%.4f")

    small = []
    for label, _ in sizes:
        for method in ("stratified", "random"):
            g = df[(df["n"] == label) & (df["method"] == method)]
            ok = g[~g["failed"]]
            devs = ok[["train", "val", "test"]].to_numpy().ravel()
            zero = (ok[["train_positives", "val_positives", "test_positives"]] == 0).any(axis=1)
            small.append({
                "n": label,
                "Method": method,
                "Mean |dev| (pp)": devs.mean() if len(devs) else np.nan,
                "Max |dev| (pp)": devs.max() if len(devs) else np.nan,
                "Runs with a partition without positives": int(zero.sum()),
                "Runs that raised ValueError": int(g["failed"].sum()),
                "Runs": len(g),
            })
    small_df = pd.DataFrame(small)
    save_table(small_df, name="q1_strat_vs_random_small_n",
               caption="Stratified vs ordinary random 60/20/20 splits on random subsamples of "
               f"decreasing size ({n_seeds} seeds each). Deviations pooled over the three partitions.",
               label="tab:q1_strat_vs_random_small_n", float_format="%.2f",
               resize=True)

    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.4), sharey=False)
    for ax, (label, n) in zip(axes, sizes):
        g = df[(df["n"] == label) & (~df["failed"])]
        data, pos, colors = [], [], []
        for i, part in enumerate(["train", "val", "test"]):
            for j, method in enumerate(["stratified", "random"]):
                data.append(g.loc[g["method"] == method, part].to_numpy())
                pos.append(i * 3 + j)
                colors.append(PALETTE[0] if method == "stratified" else PALETTE[1])
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=True,
                        flierprops={"markersize": 2}, medianprops={"color": "black"})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)
        ax.set_xticks([0.5, 3.5, 6.5], ["train", "val", "test"])
        ax.set_title(f"n = {n}")
    axes[0].set_ylabel("|positive rate - overall| (pp)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[0], alpha=0.7),
               plt.Rectangle((0, 0), 1, 1, color=PALETTE[1], alpha=0.7)]
    fig.legend(handles, ["stratified", "ordinary random"], loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save_fig(fig, "q1_strat_vs_random")

    return {
        "full": summary.round(4).to_dict(orient="records"),
        "small_n": small_df.round(4).to_dict(orient="records"),
    }


# %% [markdown]
# ## Stage 5 ([BONUS] B1): temporal holdout on train+validation rows only
# The test partition is not used. Rows keep their file order (= call date).

# %%
def run_temporal_holdout(n_random_seeds: int = 10) -> dict:
    X_tr, y_tr = load_partition("clf", "train")
    X_va, y_va = load_partition("clf", "val")
    X = pd.concat([X_tr, X_va]).sort_index()
    y = pd.concat([y_tr, y_va]).sort_index()

    def fit_score(fit_rows, eval_rows) -> dict:
        model = Pipeline([("pre", make_preprocessor("linear")),
                          ("clf", LogisticRegression(max_iter=5000))])
        model.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        proba = model.predict_proba(X.iloc[eval_rows])[:, 1]
        pred = (proba >= 0.5).astype(int)
        y_eval = y.iloc[eval_rows]
        return {
            "Macro-F1": f1_score(y_eval, pred, average="macro"),
            "Recall (yes)": recall_score(y_eval, pred),
            "ROC-AUC": roc_auc_score(y_eval, proba),
            "PR-AUC": average_precision_score(y_eval, proba),
            "Positive rate fit (%)": 100 * y.iloc[fit_rows].mean(),
            "Positive rate eval (%)": 100 * y_eval.mean(),
        }

    rows = np.arange(len(X))
    cut = int(round(0.8 * len(X)))
    temporal = fit_score(rows[:cut], rows[cut:])
    randoms = []
    for seed in range(n_random_seeds):
        a, b = train_test_split(rows, test_size=0.2, stratify=y, random_state=seed)
        randoms.append(fit_score(a, b))
    rnd = pd.DataFrame(randoms)

    metrics = list(temporal)
    table = pd.DataFrame([
        {"Scheme": "Temporal: first 80% of rows -> last 20%"}
        | {m: f"{temporal[m]:.4f}" for m in metrics},
        {"Scheme": f"Random stratified 80/20 ({n_random_seeds} seeds, mean +/- std)"}
        | {m: f"{rnd[m].mean():.4f} +/- {rnd[m].std():.4f}" for m in metrics},
    ])
    save_table(table, name="q1_temporal_holdout",
               caption="[BONUS B1] Logistic regression (default settings, linear preprocessing) "
               f"on the {len(X)} training and validation rows: temporal holdout vs random "
               "stratified holdout. The test partition is not used.",
               label="tab:q1_temporal_holdout", resize=True)
    return {"rows": len(X), "cut": cut, "temporal": temporal,
            "random_mean": rnd.mean().to_dict(), "random_std": rnd.std().to_dict()}


# %%
if __name__ == "__main__":
    import json

    with timed_run("q1_audit_split"):
        facts = {"structural": run_structural_audit()}
        facts["split"] = run_split()
        facts["train_audit"] = run_train_audit(facts["structural"])
        facts["strat_vs_random"] = run_strat_vs_random()
        facts["temporal_holdout_B1"] = run_temporal_holdout()
        (config.RESULTS / "q1_audit_facts.json").write_text(
            json.dumps(facts, indent=2, default=float), encoding="utf-8"
        )
        print(json.dumps({k: facts[k] for k in ("split", "temporal_holdout_B1")},
                         indent=2, default=float))
