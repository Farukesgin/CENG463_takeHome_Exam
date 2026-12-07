# %% [markdown]
# # Q5d: Multi-criteria model selection (F5.7)
#
# Inputs: the raw criteria of src/q5_selection.py (results/tables/q5_criteria_raw.csv) and the
# author's decision K5c in configs/mcda.json (ordinal interpretability and implementation
# complexity scores, criterion weights). Each criterion is min-max normalized to [0, 1] in its
# preferred direction; the weighted sum ranks the candidates (rule R5).
# Sensitivity: one-at-a-time weight changes (x0.5, x1.5, renormalized), 10,000 Dirichlet(1,...,1)
# weight vectors (seed 42) and three fixed scenarios.

# %%
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.metrics import save_table
from src.plotting import PALETTE, save_fig
from src.utils import timed_run

MCDA_CONFIG = config.ROOT / "configs" / "mcda.json"
SEED = config.SEED
CRITERIA = [  # (key, column in q5_criteria_raw.csv or None for ordinal, higher is better)
    ("performance", "Predictive performance: CV Macro-F1 (higher better)", True),
    ("robustness", "Robustness: normalized AUC (higher better)", True),
    ("interpretability", None, True),
    ("training_cost", "Training cost: fit time in s (lower better)", False),
    ("inference_cost", "Inference cost: ms per 1000 rows (lower better)", False),
    ("complexity", None, False),
]


def load_inputs() -> tuple[pd.DataFrame, dict]:
    cfg = json.loads(MCDA_CONFIG.read_text(encoding="utf-8"))
    raw = pd.read_csv(config.TABLES / "q5_criteria_raw.csv").set_index("Model")
    values = pd.DataFrame(index=raw.index)
    for key, col, _ in CRITERIA:
        values[key] = raw[col] if col else pd.Series(cfg[f"{key}_scores"]).reindex(raw.index)
    assert not values.isna().any().any(), "Missing ordinal score for a candidate"
    weights = pd.Series(cfg["weights"])[[c[0] for c in CRITERIA]]
    assert abs(weights.sum() - 1) < 1e-9, "Weights must sum to 1"
    return values, {"weights": weights, "config": cfg}


def normalize(values: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=values.index)
    for key, _, higher in CRITERIA:
        v = values[key].astype(float)
        span = v.max() - v.min()
        z = (v - v.min()) / span if span > 0 else pd.Series(1.0, index=v.index)
        out[key] = z if higher else 1 - z
    return out


def scores(norm: pd.DataFrame, w: pd.Series) -> pd.Series:
    return norm[w.index].mul(w, axis=1).sum(axis=1)


def run_mcda() -> dict:
    values, inp = load_inputs()
    w = inp["weights"]
    norm = normalize(values)
    total = scores(norm, w).sort_values(ascending=False)
    winner = total.index[0]

    table = values.copy()
    for key in norm.columns:
        table[f"{key} (normalized)"] = norm[key]
    table["Weighted score"] = total
    table["Rank"] = total.rank(ascending=False, method="min").astype(int)
    table = table.sort_values("Rank").reset_index().rename(columns={"index": "Model"})
    save_table(table, name="q5_mcda",
               caption="Multi-criteria selection: raw criteria, min-max normalized criteria (1 = "
               "best) and weighted score with the author's weights (" + ", ".join(
                   f"{k} {v:.2f}" for k, v in w.items()) + "). Interpretability and "
               "implementation complexity are ordinal 1-5 judgements of the author.",
               label="tab:q5_mcda", float_format="%.3f", resize=True)

    # One-at-a-time sensitivity
    oat = []
    for key in w.index:
        for factor in (0.5, 1.5):
            w2 = w.copy()
            w2[key] *= factor
            w2 /= w2.sum()
            s = scores(norm, w2).sort_values(ascending=False)
            oat.append({"Changed weight": key, "Factor": factor, "Winner": s.index[0],
                        "Runner-up": s.index[1], "Winner margin": s.iloc[0] - s.iloc[1],
                        "Winner changes": "yes" if s.index[0] != winner else "no"})
    oat = pd.DataFrame(oat)

    # Fixed scenarios
    perf_only = pd.Series(0.0, index=w.index)
    perf_only["performance"] = 1.0
    equal = pd.Series(1.0 / len(w), index=w.index)
    interp = w * 0.5 / (w.sum() - w["interpretability"])
    interp["interpretability"] = 0.5
    interp /= interp.sum()
    scen = []
    for label, ws in [("Performance only", perf_only), ("Equal weights", equal),
                      ("Interpretability-weighted (0.50)", interp)]:
        s = scores(norm, ws).sort_values(ascending=False)
        scen.append({"Changed weight": label, "Factor": np.nan, "Winner": s.index[0],
                     "Runner-up": s.index[1], "Winner margin": s.iloc[0] - s.iloc[1],
                     "Winner changes": "yes" if s.index[0] != winner else "no"})
    sens = pd.concat([oat, pd.DataFrame(scen)], ignore_index=True)
    save_table(sens, name="q5_sensitivity",
               caption=f"Sensitivity of the MCDA winner ({winner}): each weight multiplied by 0.5 or "
               "1.5 and renormalized, and three fixed weighting scenarios (the "
               "interpretability-weighted scenario gives interpretability 0.50 and rescales the "
               "other weights proportionally).", label="tab:q5_sensitivity",
               float_format="%.3f", resize=True)

    # Monte Carlo over random weight vectors
    rng = np.random.default_rng(SEED)
    W = rng.dirichlet(np.ones(len(w)), size=10_000)
    S = norm[w.index].to_numpy() @ W.T
    wins = pd.Series(norm.index[S.argmax(axis=0)]).value_counts(normalize=True)
    wins = wins.reindex(norm.index).fillna(0.0).sort_values(ascending=False)
    pd.DataFrame({"Model": wins.index, "Win frequency": wins.values}).to_csv(
        config.TABLES / "q5_mcda_win_frequency.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar(wins.index, wins.values,
           color=[PALETTE[3] if m == winner else PALETTE[0] for m in wins.index])
    for x, v in enumerate(wins.values):
        ax.text(x, v + 0.01, f"{100 * v:.1f}%", ha="center", fontsize=8)
    ax.set_ylabel("Share of weight vectors won")
    ax.set_title("MCDA winner over 10,000 random weight vectors (Dirichlet(1,...,1), seed 42)")
    ax.tick_params(axis="x", rotation=20)
    save_fig(fig, "q5_mcda_winners")

    return {"mcda": table.round(5).to_dict(orient="records"),
            "mcda_summary": {"winner (R5)": winner,
                             "runner-up": total.index[1],
                             "margin": round(float(total.iloc[0] - total.iloc[1]), 5),
                             "OAT changes winner": int((oat["Winner changes"] == "yes").sum()),
                             "Monte Carlo win frequency": {k: round(float(v), 4)
                                                          for k, v in wins.items()}},
            "sensitivity": sens.round(5).to_dict(orient="records")}


# %%
if __name__ == "__main__":
    with timed_run("q5_mcda"):
        out = run_mcda()
        facts = json.loads((config.RESULTS / "q5_facts.json").read_text(encoding="utf-8"))
        facts |= out
        (config.RESULTS / "q5_facts.json").write_text(json.dumps(facts, indent=2, default=float),
                                                      encoding="utf-8")
        print(json.dumps(out["mcda_summary"], indent=2))
