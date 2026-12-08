# %% [markdown]
# # Report support tables
# Generates LaTeX tables that are built from configuration and log files rather than
# from experiments: datasets, fixed protocol settings, Q4 search spaces, script
# runtimes, data checksums and the LLM usage log. Output: results/tables/*.tex.

# %%
import json
import re

from configs.grids import BOOSTING_MAX_ESTIMATORS, Q4_FIXED, Q4_GRIDS, RF_N_ESTIMATORS
from src import config
from src.metrics import escape_caption
from src.utils import timed_run

SPECIALS = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}"}


def esc(text) -> str:
    """Escape LaTeX specials and turn "straight quotes" into ``LaTeX quotes''."""
    escaped = "".join(SPECIALS.get(ch, ch) for ch in str(text))
    return re.sub(r'"([^"]*)"', r"``\1''", escaped)


def write_tabularx(name: str, header: list, rows: list, colspec: str, caption: str,
                   label: str, raw_cols: tuple = (), small: bool = True) -> None:
    """Write a booktabs tabularx table; columns in raw_cols are not escaped."""
    lines = [r"\begin{table}[htbp]", r"\centering"]
    if small:
        lines.append(r"\small")
    lines += [rf"\caption{{{escape_caption(caption)}}}", rf"\label{{{label}}}",
              rf"\begin{{tabularx}}{{\textwidth}}{{{colspec}}}", r"\toprule",
              " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    for row in rows:
        cells = [str(c) if i in raw_cols else esc(c) for i, c in enumerate(row)]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""]
    (config.TABLES / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def write_longtable(name: str, header: list, rows: list, colspec: str, caption: str,
                    label: str) -> None:
    """Write a booktabs longtable (breaks across pages, header repeated); text is escaped."""
    head = " & ".join(esc(h) for h in header) + r" \\"
    ncols = len(header)
    lines = [r"\begingroup", r"\small", rf"\begin{{longtable}}{{{colspec}}}",
             rf"\caption{{{escape_caption(caption)}}}\label{{{label}}} \\", r"\toprule", head,
             r"\midrule", r"\endfirsthead",
             rf"\multicolumn{{{ncols}}}{{l}}{{\emph{{Table \ref{{{label}}} continued}}}} \\",
             r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endlastfoot"]
    for row in rows:
        lines.append(" & ".join(esc(c) for c in row) + r" \\")
    lines += [r"\end{longtable}", r"\endgroup", ""]
    (config.TABLES / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


# %%
def datasets_table() -> None:
    clf = json.loads((config.DATA_SPLITS / "clf_split_summary.json").read_text())
    rows = [
        ["Bank Marketing (bank-additional-full)", "Binary classification: term deposit "
         "subscription (y)", f"41,188 x 20 (raw); {clf['rows_after_cleaning']:,} after cleaning",
         "CC BY 4.0", r"\citet{moro2014bank}; \citet{moro2014data}"],
        ["California Housing (scikit-learn)", "Regression: median house value (USD 100,000)",
         "20,640 x 8", "Distributed with scikit-learn", r"\citet{pace1997sparse}"],
    ]
    write_tabularx("q0_datasets", ["Dataset", "Task", "Rows x features", "Licence", "Source"],
                   rows, r">{\raggedright\arraybackslash}p{3.0cm} >{\raggedright\arraybackslash}X "
                   r">{\raggedright\arraybackslash}p{2.8cm} >{\raggedright\arraybackslash}p{2.3cm} "
                   r">{\raggedright\arraybackslash}p{2.9cm}",
                   "Datasets used in this study.", "tab:q0_datasets", raw_cols=(4,))


def protocol_table() -> None:
    rows = [
        ["Random seed", f"{config.SEED} (all estimators, splitters, resamplers, bootstrap and "
                        "noise generators)"],
        ["Partitions", "60/20/20 train/validation/test; classification stratified by class, "
                       "regression stratified by 10 target quantile bins"],
        ["Hyperparameter selection", "5-fold CV on the training partition only: "
                                     "StratifiedKFold(5, shuffle, seed 42) for classification, "
                                     "KFold(5, shuffle, seed 42) for regression"],
        ["Selection metric", "Macro-F1 (classification); RMSE (regression)"],
        ["Finalized candidate", "Per model family, the configuration with the best mean CV score, "
                                "refitted on the full training partition"],
        ["Validation partition", "Model comparison and analyses only; never used to choose "
                                 "hyperparameters"],
        ["Test partition", "Locked in code until the freeze; evaluated once at the end"],
        ["Preprocessing", "Inside scikit-learn / imbalanced-learn pipelines, fitted on training "
                          "data (training folds within CV)"],
        ["Decision threshold", "0.5"],
        ["Timing", "n_jobs = 1; fit: median of 3 runs; inference: median of 5 runs"],
        ["Paired bootstrap", "Validation examples as sampling unit, B = 10,000, 95% percentile "
                             "interval"],
    ]
    write_tabularx("q0_protocol", ["Item", "Setting"], rows,
                   r"l >{\raggedright\arraybackslash}X",
                   "Fixed experimental protocol (pre-registered in docs/PROTOCOL.md).",
                   "tab:q0_protocol")


def q4_grids_table() -> None:
    rows = []
    for name, grid in Q4_GRIDS.items():
        space = "; ".join(f"{k.split('__')[-1]} in {v}" for k, v in grid.items())
        rows.append([name, space, Q4_FIXED[name]])
    write_tabularx("q4_grids", ["Model", "Search space", "Fixed settings"], rows,
                   r"l >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}p{4.2cm}",
                   f"Q4 search spaces (configs/grids.py). Random forests use {RF_N_ESTIMATORS} "
                   f"trees; boosting configurations are evaluated at every stage from 1 to "
                   f"{BOOSTING_MAX_ESTIMATORS} estimators (staged CV). All use 5-fold stratified "
                   "CV on the training partition and Macro-F1.", "tab:q4_grids")


def runtimes_table() -> None:
    latest = {}
    for line in (config.LOGS / "runtimes.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        latest[rec["script"]] = rec
    order = ["data.download_all", "env_info", "q1_audit_split", "q1_leakage_demo",
             "protocol_diagram", "q2_classifiers", "q2_imbalance_errors", "q3_regression",
             "q4_trees", "q4_ensembles", "q4_importance", "q5_selection", "final_test"]
    rows = [[k, f"{latest[k]['seconds']:,.1f}", latest[k]["finished_utc"]]
            for k in order if k in latest]
    write_tabularx("runtimes", ["Script (python -m src.<name>)", "Wall time (s)",
                                "Last run (UTC)"], rows, r"X r l",
                   f"Wall-clock time of the last full run of each script on the machine in "
                   r"Table~\ref{tab:env} (parallel jobs where applicable).", "tab:runtimes")


def checksums_table() -> None:
    rows = []
    for line in config.CHECKSUMS.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        rows.append([name, r"\texttt{" + digest[:32] + r"}\newline\texttt{" + digest[32:] + "}"])
    write_tabularx("checksums", ["File (data/raw)", "SHA256"], rows,
                   r"X >{\raggedright\arraybackslash}p{7.4cm}",
                   "SHA256 checksums of the raw data files (data/raw/CHECKSUMS.txt).",
                   "tab:checksums", raw_cols=(1,))


def llm_usage_table() -> None:
    text = (config.ROOT / "docs" / "LLM_USAGE_LOG.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        if not re.match(r"^\| \d{4}-\d{2}-\d{2} \|", line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        # Markdown backslash escapes (e.g. "\_" written by a Markdown editor) -> the character
        cells = [re.sub(r"\\([\\`*_{}\[\]()#+\-.!<>~])", r"\1", c) for c in cells]
        date, tool, prompt, work = cells[:4]
        rows.append([date, tool.replace("`", ""), prompt, work])
    # A longtable: the log is longer than one page.
    half = r"p{\dimexpr(\textwidth-4.2cm-8\tabcolsep)/2\relax}"
    write_longtable("llm_usage", ["Date", "Tool (model)", "Prompt summary", "Type of work"], rows,
                    r">{\raggedright\arraybackslash}p{1.7cm} >{\raggedright\arraybackslash}p{2.5cm} "
                    rf">{{\raggedright\arraybackslash}}{half} >{{\raggedright\arraybackslash}}{half}",
                    "LLM usage log (docs/LLM_USAGE_LOG.md), one row per working session.",
                    "tab:llm_usage")


def freeze_record_table() -> None:
    lock_path, log_path = config.FROZEN_LOCK, config.LOGS / "TEST_RUN_LOG.json"
    if not (lock_path.exists() and log_path.exists()):
        return
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    log = json.loads(log_path.read_text(encoding="utf-8"))
    rows = [["Freeze commit (configs/frozen.json)", r"\texttt{" + lock["freeze_commit"] + "}"],
            ["SHA256 of configs/frozen.json", r"\texttt{" + lock["frozen_json_sha256"][:32]
             + r"}\newline\texttt{" + lock["frozen_json_sha256"][32:] + "}"],
            ["FROZEN.lock written (UTC)", esc(lock["locked_at_utc"])],
            ["Test evaluation (UTC)", esc(log["first_run_utc"])],
            ["Repository state at the test run", r"\texttt{" + log["git_head_at_run"] + "}"],
            ["Number of test evaluations (run_count)", str(log["run_count"])],
            ["Selected classification model (R5)", esc(log["selected_classification_model_R5"])],
            ["Selected regression model (R6)", esc(log["selected_regression_model_R6"])]]
    write_tabularx("freeze_record", ["Item", "Value"], rows,
                   r"l >{\raggedright\arraybackslash}X",
                   "Freeze and test-run record (FROZEN.lock, results/logs/TEST_RUN_LOG.json).",
                   "tab:freeze_record", raw_cols=(1,))


# %%
if __name__ == "__main__":
    with timed_run("report_tables"):
        datasets_table()
        protocol_table()
        q4_grids_table()
        runtimes_table()
        checksums_table()
        llm_usage_table()
        freeze_record_table()
        print("Wrote q0_datasets, q0_protocol, q4_grids, runtimes, checksums, llm_usage")
