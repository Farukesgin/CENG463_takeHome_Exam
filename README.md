# CENG 463 Take-Home Midterm: Reproducible Machine-Learning Workflow

Author: Faruk Kesgin (student ID 300201024) · Course: CENG 463 Machine Learning

This repository contains all code, configurations, results and the LaTeX report for the
take-home midterm. It covers data preparation and leakage control (Q1), classification and
error analysis (Q2), regression and regularization (Q3), decision trees and ensembles (Q4), and
robustness, statistical comparison and model selection (Q5).

> Draft status: Phase 5 (Q5, freeze and the single test evaluation) and the final report text
> are not yet included. This README is completed after the final clean-environment run.

## Datasets

| Task | Dataset | Source | Licence / citation |
|---|---|---|---|
| Classification (Q1, Q2, Q4, Q5) | Bank Marketing, `bank-additional-full.csv` (41,188 rows, 20 features) | UCI Machine Learning Repository, dataset 222 | CC BY 4.0. Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. https://doi.org/10.24432/C5K306; Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22-31. https://doi.org/10.1016/j.dss.2014.03.001 |
| Regression (Q3) | California Housing (20,640 block groups, 8 features) | `sklearn.datasets.fetch_california_housing` | Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291-297. https://doi.org/10.1016/S0167-7152(96)00140-X |

The raw files are not stored in the repository. `python -m src.data` downloads them into
`data/raw/` and verifies them against `data/raw/CHECKSUMS.txt` (SHA256).

## Setup

Tested with Python 3.12.15 on Linux (see `results/env_info.json`). Python 3.10 to 3.12 should work.

Linux / macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` is fully pinned (`pip freeze`). LaTeX (`latexmk`, `pdflatex`) is only needed to
compile the report.

## Running

```bash
python run_all.py            # every step in order, then compiles the report
python run_all.py --list     # list the steps
python run_all.py --from q3_regression
python run_all.py --only q1_audit_split q1_leakage_demo
python -m pytest             # unit tests
```

Each step is a standalone script (`python -m src.<name>`) written in `# %%` cell format, so it can
also be opened as a notebook in VS Code or Jupyter. Approximate wall times on the machine in
`results/env_info.json` (16 logical cores):

| Step | Content | Time |
|---|---|---|
| `data`, `env_info` | download and checks, environment record | < 1 min |
| `q1_audit_split`, `q1_leakage_demo` | Q1 audit, split, sampling study, leakage demo | about 1 min |
| `q2_classifiers`, `q2_imbalance_errors` | Q2 grid searches, evaluation, imbalance, errors | about 6 min |
| `q3_regression` | Q3 regression | about 6 min |
| `q4_trees`, `q4_ensembles`, `q4_importance` | Q4 trees, ensembles, importance | about 25 min |

## Repository layout

```
configs/grids.py        all search spaces
src/config.py           seed (42), paths, column lists
src/data.py             download, cleaning, fixed splits, test-set lock (load_split)
src/preprocess.py       leakage-safe preprocessing pipelines (linear / nb / tree)
src/q1_*.py ... q4_*.py one script per analysis step
src/report_tables.py    report support tables
src/protocol_diagram.py TikZ protocol diagram
tests/                  unit tests: preprocessing fitted on training data only, test-set lock
data/splits/            fixed partition indices (.npy) and split summaries
results/tables/         every table as .csv and .tex
results/figures/        every figure as .png (300 dpi) and .pdf
results/logs/           script runtimes and run logs
docs/PROTOCOL.md        pre-registered protocol and selection rules (with change log)
docs/DECISIONS.md       decision log
docs/LLM_USAGE_LOG.md   LLM usage log
report/                 LaTeX source (main.tex, sections/, references.bib) and main.pdf
run_all.py              runs everything in order
```

## Outputs and report sections

| Report section | Main outputs |
|---|---|
| 2 Data audit, preprocessing, leakage | `q1_*` tables and figures, `q3_dataset_summary`, `q3_audit`, protocol diagram |
| 3 Methods | `q2_nb_representation`, search-space tables |
| 4 Validation scheme, grids, seeds, environment | `q0_protocol`, `q2_grids`, `q3_grids`, `q4_grids`, `env`, `runtimes` |
| 5 Results | `q2_*`, `q3_*`, `q4_*` metrics, curves and importance |
| 6 Error analysis, robustness, uncertainty | `q2_error_*`, `q3_top_residuals`, `q4_misleading_*` |
| 7 Final selection and test evaluation | Phase 5 outputs |
| 8 LLM Usage Disclosure | `llm_usage` (from `docs/LLM_USAGE_LOG.md`) |
| 9 References and appendix | `references.bib`, `checksums`, supplementary tables |

## Experimental protocol (summary)

- Seed 42 everywhere; fixed 60/20/20 train/validation/test partitions (classification stratified
  by class, regression stratified by 10 target quantile bins).
- Hyperparameters are chosen only by 5-fold cross-validation on the training partition; all
  preprocessing is fitted inside pipelines (training folds only).
- The validation partition is used for comparisons and analyses, never for tuning.
- **Test-set lock:** `src/data.py: load_split(..., "test")` raises an error unless `FROZEN.lock`
  exists. No other code reads the split index files (checked by `tests/test_lock.py`). The test
  partition is evaluated once, after the freeze.
- Full protocol, selection rules and dated changes: `docs/PROTOCOL.md`; all decisions:
  `docs/DECISIONS.md`.

## LLM usage

LLM assistance (claude.ai for planning, Claude Code for coding, debugging, environment setup,
running experiments, reference checks and consistency checks) is recorded in
`docs/LLM_USAGE_LOG.md` and disclosed in Section 8 of the report. The scientific interpretation in
the report is the author's own.
