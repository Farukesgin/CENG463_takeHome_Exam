# %% [markdown]
# # Q3: Regression (California Housing)
#
# Stage 1 (F3.1): structural audit on the full data (dataset-level facts only:
# types, missing values, duplicates, number of rows at the target cap).
# The split (F3.2) follows decision K3; distributional EDA uses the training
# partition only. Later stages are added in Phase 3.

# %%
import json

import pandas as pd

from src import config
from src.data import load_raw
from src.metrics import save_table
from src.utils import timed_run

TARGET = config.CALIFORNIA_TARGET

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


# %%
def run_structural_audit() -> dict:
    df = load_raw("california")
    assert list(df.columns) == list(CA_DESCRIPTIONS), "Unexpected column set/order"
    target_max = float(df[TARGET].max())
    age_max = float(df["HouseAge"].max())
    rows = []
    for col in df.columns:
        rows.append({
            "Column": col,
            "Description": CA_DESCRIPTIONS[col],
            "dtype": str(df[col].dtype),
            "Missing": int(df[col].isna().sum()),
            "Unique": int(df[col].nunique()),
        })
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
        "rows_target_ge_5": int((df[TARGET] >= 5.0).sum()),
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


# %%
if __name__ == "__main__":
    with timed_run("q3_regression.structural_audit"):
        facts = {"structural": run_structural_audit()}
        (config.RESULTS / "q3_facts_structural.json").write_text(
            json.dumps(facts, indent=2), encoding="utf-8")
        print(json.dumps(facts, indent=2))
