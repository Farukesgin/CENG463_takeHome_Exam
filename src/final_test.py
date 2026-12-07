# %% [markdown]
# # F5.9 Final test evaluation (run once)
#
# Requires FROZEN.lock (the test partition is locked otherwise) and checks that
# configs/frozen.json is unchanged since the freeze commit. Every frozen candidate is refitted
# on the training plus validation partitions (D045) and evaluated once on the test partition.
# The run is recorded in results/logs/TEST_RUN_LOG.json; a second evaluation is refused.
# `--reproduce` re-computes the test metrics and compares them with the recorded tables without
# writing anything.

# %%
import argparse
import json
import subprocess
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_fscore_support, r2_score, roc_auc_score,
                             root_mean_squared_error)

from src import config
from src.data import load_partition
from src.freeze import FROZEN_PATH, sha256
from src.metrics import save_table
from src.plotting import save_fig
from src.q2_classifiers import build_pipeline as q2_pipeline
from src.q2_classifiers import plot_confusion_matrices
from src.q3_regression import USD
from src.q3_regression import build as q3_build
from src.q4_ensembles import boosting_pipeline, rf_pipeline
from src.q4_trees import tree_pipeline
from src.utils import timed_run

LOG_PATH = config.LOGS / "TEST_RUN_LOG.json"


def build_clf(name: str, spec: dict):
    if spec["builder"] == "q2":
        return q2_pipeline(spec.get("name", name), spec["params"])
    if spec["builder"] == "tree":
        return tree_pipeline(spec["params"])
    if spec["builder"] == "rf":
        return rf_pipeline(spec["params"], n_jobs=-1)
    return boosting_pipeline(name, spec["params"], spec["n_estimators"])


def concat(parts):
    X = pd.concat([p[0] for p in parts])
    y = pd.concat([p[1] for p in parts])
    return X, y


def clf_metrics(model, X, y) -> tuple[dict, np.ndarray, list]:
    proba = model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    m = {"Accuracy": accuracy_score(y, pred), "Macro-F1": f1_score(y, pred, average="macro"),
         "Balanced Acc.": balanced_accuracy_score(y, pred), "ROC-AUC": roc_auc_score(y, proba),
         "PR-AUC": average_precision_score(y, proba)}
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    per = [{"Class": c, "Precision": p[k], "Recall": r[k], "F1": f[k], "Support": int(s[k])}
           for k, c in enumerate(config.CLASS_NAMES)]
    return m, confusion_matrix(y, pred, labels=[0, 1]), per


def reg_metrics(model, X, y) -> dict:
    pred = model.predict(X)
    return {"MAE (USD)": mean_absolute_error(y, pred) * USD,
            "RMSE (USD)": root_mean_squared_error(y, pred) * USD, "R2": r2_score(y, pred)}


def evaluate(frozen: dict) -> dict:
    tr, va, te = (load_partition("clf", p) for p in ("train", "val", "test"))
    X_fit, y_fit = concat([tr, va])
    specs = frozen["classification"]["candidates"] | frozen["classification"]["reference_models"]
    clf_rows, per_rows, cms, gap_rows = [], [], {}, []
    for name, spec in specs.items():
        est = build_clf(name, spec)
        val_m, _, _ = clf_metrics(clone(est).fit(*tr), *va)          # fitted on train only
        model = clone(est).fit(X_fit, y_fit)                          # refit policy D045
        test_m, cm, per = clf_metrics(model, *te)
        selected = name == frozen["classification"]["selected_model_R5"]
        clf_rows.append({"Model": name + (" [selected, R5]" if selected else "")} | test_m)
        per_rows += [{"Model": name} | r for r in per]
        cms[name] = cm
        gap_rows.append({"Model": name, "Validation Macro-F1 (fit: train)": val_m["Macro-F1"],
                         "Test Macro-F1 (fit: train+validation)": test_m["Macro-F1"],
                         "Difference (test - validation)": test_m["Macro-F1"] - val_m["Macro-F1"],
                         "Validation ROC-AUC": val_m["ROC-AUC"], "Test ROC-AUC": test_m["ROC-AUC"]})
        print(f"  {name:45s} test Macro-F1 {test_m['Macro-F1']:.4f}")

    rtr, rva, rte = (load_partition("reg", p) for p in ("train", "val", "test"))
    Xr_fit, yr_fit = concat([rtr, rva])
    reg_rows = []
    for name, spec in frozen["regression"]["candidates"].items():
        est = q3_build(name, spec["params"])
        val_m = reg_metrics(clone(est).fit(*rtr), *rva)
        test_m = reg_metrics(clone(est).fit(Xr_fit, yr_fit), *rte)
        selected = name == frozen["regression"]["selected_model_R6"]
        reg_rows.append({"Model": name + (" [selected, R6]" if selected else ""),
                         "Validation MAE (USD)": val_m["MAE (USD)"],
                         "Validation RMSE (USD)": val_m["RMSE (USD)"], "Validation R2": val_m["R2"],
                         "Test MAE (USD)": test_m["MAE (USD)"],
                         "Test RMSE (USD)": test_m["RMSE (USD)"], "Test R2": test_m["R2"]})
        print(f"  regression {name:15s} test RMSE {test_m['RMSE (USD)']:,.0f} USD")
    return {"clf": pd.DataFrame(clf_rows), "per_class": pd.DataFrame(per_rows), "cms": cms,
            "gap": pd.DataFrame(gap_rows), "reg": pd.DataFrame(reg_rows)}


def save_outputs(res: dict, frozen: dict) -> None:
    save_table(res["clf"], name="q5_final_test",
               caption="Single final evaluation on the locked test partition (8,236 rows): frozen "
               "classification candidates refitted on the training plus validation partitions, "
               "threshold 0.5. The majority-class dummy is a reference only.",
               label="tab:q5_final_test", float_format="%.4f", resize=True)
    save_table(res["per_class"], name="q5_final_test_per_class",
               caption="Per-class precision, recall and F1 on the test partition.",
               label="tab:q5_final_test_per_class", float_format="%.4f")
    save_table(res["gap"], name="q5_val_vs_test",
               caption="Validation (models fitted on the training partition) versus test (models "
               "refitted on training plus validation) Macro-F1 and ROC-AUC. Descriptive only: "
               "nothing was changed after the test evaluation.", label="tab:q5_val_vs_test",
               float_format="%.4f", resize=True)
    save_table(res["reg"], name="q3_final_test",
               caption="Single final evaluation of the frozen regression candidates on the locked "
               "test partition (4,128 block groups), refitted on training plus validation; "
               "validation columns use models fitted on the training partition. MAE and RMSE "
               "in USD.", label="tab:q3_final_test", float_format="%.4g", resize=True)
    plot_confusion_matrices({k: v for k, v in res["cms"].items() if "Dummy" not in k},
                            "q5_final_test_cm", "Confusion matrices on the test partition "
                            "(count and row percentage)", ncols=4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reproduce", action="store_true",
                        help="re-compute the recorded test metrics without writing anything")
    args = parser.parse_args()

    if not config.FROZEN_LOCK.exists():
        raise SystemExit("Test set is locked until freeze (F5.8): FROZEN.lock is missing")
    lock = json.loads(config.FROZEN_LOCK.read_text(encoding="utf-8"))
    if sha256(FROZEN_PATH) != lock["frozen_json_sha256"]:
        raise SystemExit("configs/frozen.json changed after the freeze: refusing to run")
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    log = json.loads(LOG_PATH.read_text(encoding="utf-8")) if LOG_PATH.exists() else None

    if args.reproduce:
        if log is None:
            raise SystemExit("No recorded test run to reproduce")
        res = evaluate(frozen)
        recorded = pd.read_csv(config.TABLES / "q5_final_test.csv")
        diff = np.abs(recorded.select_dtypes("number").to_numpy()
                      - res["clf"].select_dtypes("number").to_numpy()).max()
        recorded_r = pd.read_csv(config.TABLES / "q3_final_test.csv")
        diff_r = np.abs(recorded_r.select_dtypes("number").to_numpy()
                        - res["reg"].select_dtypes("number").to_numpy()).max()
        print(f"Reproduce mode: max abs difference classification {diff:.2e}, "
              f"regression {diff_r:.2e} (nothing written)")
        return
    if log is not None and log.get("run_count", 0) >= 1:
        raise SystemExit("The test partition has already been evaluated once "
                         f"({log['first_run_utc']}); use --reproduce to re-compute without changes")

    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.ROOT, text=True).strip()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    res = evaluate(frozen)
    save_outputs(res, frozen)
    LOG_PATH.write_text(json.dumps({
        "run_count": 1, "first_run_utc": started, "git_head_at_run": head,
        "freeze_commit": lock["freeze_commit"], "frozen_json_sha256": lock["frozen_json_sha256"],
        "selected_classification_model_R5": frozen["classification"]["selected_model_R5"],
        "selected_regression_model_R6": frozen["regression"]["selected_model_R6"],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Recorded {LOG_PATH.relative_to(config.ROOT)}")


# %%
if __name__ == "__main__":
    with timed_run("final_test"):
        main()
