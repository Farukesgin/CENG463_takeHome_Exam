# %% [markdown]
# # F5.8 Freeze: write configs/frozen.json
#
# Collects, before any test evaluation, every frozen setting needed for the final test:
# the classification candidates (K5a) and the regression candidates with their tuned
# hyperparameters, the decision threshold, the refit policy (D045) and the models selected by
# the pre-registered rules R5 (MCDA winner) and R6 (lowest CV RMSE).
# FROZEN.lock is written separately, after the freeze commit (python -m src.freeze --lock).

# %%
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

from src import config

FROZEN_PATH = config.ROOT / "configs" / "frozen.json"


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_frozen() -> dict:
    q2 = json.loads((config.RESULTS / "q2_best_params.json").read_text(encoding="utf-8"))
    q4 = json.loads((config.RESULTS / "q4_best_params.json").read_text(encoding="utf-8"))
    q3 = json.loads((config.RESULTS / "q3_facts.json").read_text(encoding="utf-8"))["tuning"]
    q5 = json.loads((config.RESULTS / "q5_facts.json").read_text(encoding="utf-8"))
    clf = {
        "Logistic Regression": {"builder": "q2", "preprocessor": "linear",
                                "params": q2["Logistic Regression"]["best_params"]},
        "Gaussian NB": {"builder": "q2", "preprocessor": "linear",
                        "params": q2["Gaussian NB"]["best_params"]},
        "kNN": {"builder": "q2", "preprocessor": "linear", "params": q2["kNN"]["best_params"]},
        "Decision Tree": {"builder": "tree", "preprocessor": "tree",
                          "params": q4["Decision Tree"]["best_params"]},
        "Random Forest": {"builder": "rf", "preprocessor": "tree",
                          "params": q4["Random Forest"]["best_params"]},
        "AdaBoost": {"builder": "boosting", "preprocessor": "tree",
                     "params": q4["AdaBoost"]["best_config"],
                     "n_estimators": q4["AdaBoost"]["best_n_estimators"]},
        "Gradient Boosting": {"builder": "boosting", "preprocessor": "tree",
                              "params": q4["Gradient Boosting"]["best_config"],
                              "n_estimators": q4["Gradient Boosting"]["best_n_estimators"]},
    }
    reference = {"Dummy (majority class, reference only)": {
        "builder": "q2", "name": "Dummy", "preprocessor": "linear",
        "params": {"clf__strategy": "most_frequent"}}}
    reg = {name: {"params": q3[name]["best_params"]}
           for name in ["Dummy", "OLS", "Ridge", "Lasso", "Decision Tree", "Random Forest"]}
    return {
        "frozen_on_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": config.SEED,
        "decision_threshold": 0.5,
        "refit_policy": "refit every candidate on the training plus validation partitions (D045)",
        "selection_rules": {
            "R5": "final classification model = MCDA winner with the author's weights (K5c)",
            "R6": "final regression model = lowest mean CV RMSE",
        },
        "classification": {
            "selected_model_R5": q5["mcda_summary"]["winner (R5)"],
            "mcda_runner_up": q5["mcda_summary"]["runner-up"],
            "mcda_inputs": "configs/mcda.json",
            "candidates": clf,
            "reference_models": reference,
        },
        "regression": {
            "selected_model_R6": q3["_selection"]["R6_final_regression_model"],
            "candidates": reg,
        },
    }


def write_lock() -> None:
    """Write FROZEN.lock after the freeze commit: commit hash, time and frozen.json checksum."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "configs/frozen.json"],
                                    cwd=config.ROOT, text=True).strip()
    if dirty:
        sys.exit("configs/frozen.json has uncommitted changes: commit the freeze first")
    lock = {"freeze_commit": head,
            "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "frozen_json_sha256": sha256(FROZEN_PATH)}
    config.FROZEN_LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(lock, indent=2))


# %%
if __name__ == "__main__":
    if "--lock" in sys.argv:
        write_lock()
    else:
        if config.FROZEN_LOCK.exists():
            sys.exit("FROZEN.lock exists: the configuration is frozen and must not be rewritten")
        FROZEN_PATH.write_text(json.dumps(build_frozen(), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {FROZEN_PATH.relative_to(config.ROOT)}")
