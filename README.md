# CENG 463 Take-Home Midterm: Reproducible Machine-Learning Workflow

Author: Faruk Kesgin (student ID 300201024) · Course: CENG 463 Machine Learning

Repository: https://github.com/Farukesgin/CENG463_takeHome_Exam

This repository contains all code, configurations, results and the LaTeX report for the
take-home midterm: data preparation and leakage control (Q1), classification and error analysis
(Q2), regression and regularization (Q3), decision trees and ensembles (Q4), and robustness,
statistical comparison and model selection with a single final test evaluation (Q5).

## Datasets

| Task | Dataset | Source | Licence / citation |
|---|---|---|---|
| Classification (Q1, Q2, Q4, Q5) | Bank Marketing, `bank-additional-full.csv` (41,188 rows, 20 features) | UCI Machine Learning Repository, dataset 222 | CC BY 4.0. Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. https://doi.org/10.24432/C5K306; Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22-31. https://doi.org/10.1016/j.dss.2014.03.001 |
| Regression (Q3) | California Housing (20,640 block groups, 8 features) | `sklearn.datasets.fetch_california_housing` | Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291-297. https://doi.org/10.1016/S0167-7152(96)00140-X |

The raw files are not stored in the repository. `python -m src.data` (the first step of
`run_all.py`) downloads them into `data/raw/` and verifies them against `data/raw/CHECKSUMS.txt`
(SHA256). An internet connection is needed for this step and for `pip install`.

## Setup

Tested with Python 3.12.15 on Linux (see `results/env_info.json`); other Python versions were
not tested.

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

`requirements.txt` is fully pinned (`pip freeze`). LaTeX (`latexmk`, `pdflatex`, `bibtex`) is
only needed to compile the report.

## Running

```bash
python run_all.py            # every step in order, then compiles the report
python run_all.py --list     # list the steps
python run_all.py --from q3_regression
python run_all.py --only q1_audit_split q1_leakage_demo
python -m pytest             # unit tests
```

Each step is a standalone script (`python -m src.<name>`) written in `# %%` cell format.

Approximate wall times on the machine in `results/env_info.json` (16 logical cores) are listed
in `results/logs/runtimes.jsonl` and in Table `tab:runtimes` of the report. The longest step is
`q4_ensembles` (random forest and boosting staged cross-validation, about 67 minutes); the
complete `python run_all.py` took 86 minutes in the clean-environment check below.

## Jupyter notebooks

`notebooks/` holds every step as an executed Jupyter notebook, in run order
(`01_data.ipynb` ... `14_final_test.ipynb`). The notebooks are generated from the scripts by
`python -m src.make_notebooks` (the scripts are the source) and were executed in a fresh clone of
this repository, so their outputs are those of a clean run.

```bash
jupyter lab notebooks/        # with the virtual environment active
```

- The first code cell puts the repository root on the import path (Jupyter starts the kernel in
  `notebooks/`), so the notebooks run as they are, in order, with "Run All".
- Every table and figure the code writes to `results/` is also shown inline.
- A notebook writes the same files as the corresponding script. `10_q4_ensembles.ipynb` takes
  about 67 minutes.
- `14_final_test.ipynb` does not open the test set again for a new evaluation: it runs
  `final_test --reproduce`, which re-computes the recorded test metrics and compares them with
  the saved tables, and then shows the recorded results of the single test evaluation.
- In the stored outputs the absolute path of the repository is replaced by `<repo>` (it appears
  in warning messages).
- The generator passes one warning filter to the kernel (`QUIET_WARNINGS` in
  `src/make_notebooks.py`): a scikit-learn `UserWarning` about configuration propagation to
  joblib workers, which `q4_ensembles` would otherwise print thousands of times in a notebook.
  It does not affect the results. `10_q4_ensembles.ipynb` was re-executed with this filter in
  a second fresh clone, so its timing values come from a different run than those of the other
  notebooks.

## Test-set lock, freeze and the single test evaluation

- `src/data.py: load_split(..., "test")` raises an error unless `FROZEN.lock` exists. No other
  code reads the split index files (checked by `tests/test_lock.py`).
- All hyperparameters, the decision threshold (0.5), the refit policy (training plus validation)
  and the selected models were frozen in `configs/frozen.json` before the test partition was
  opened. `FROZEN.lock` records the freeze commit and the SHA256 of `configs/frozen.json`.
- `python -m src.final_test` evaluated all frozen candidates once on the test partition; the
  run is recorded in `results/logs/TEST_RUN_LOG.json` (`run_count = 1`). The script refuses a
  second evaluation and refuses to run if `configs/frozen.json` changed.
- `python -m src.final_test --reproduce` (used by `run_all.py`) re-computes the recorded test
  metrics and compares them with the saved tables without writing anything.

## Repository layout

```
configs/grids.py        all search spaces
configs/mcda.json       multi-criteria inputs set by the author (ordinal scores, weights)
configs/frozen.json     frozen configuration used for the single test evaluation
FROZEN.lock             freeze commit and checksum of configs/frozen.json
src/config.py           seed (42), paths, column lists
src/data.py             download, cleaning, fixed splits, test-set lock (load_split)
src/preprocess.py       leakage-safe preprocessing pipelines (linear / nb / tree)
src/q1_*.py ... q5_*.py one script per analysis step
src/freeze.py           writes configs/frozen.json and FROZEN.lock
src/final_test.py       single final test evaluation (and --reproduce)
src/report_tables.py    report support tables
src/facts.py            collects result numbers into internal fact sheets for the author
                        (output not part of the submission)
src/make_zip.py         builds and checks the submission archive (python -m src.make_zip)
src/make_notebooks.py   generates and executes the notebooks in notebooks/
src/protocol_diagram.py TikZ protocol diagram
tests/                  unit tests: preprocessing fitted on training data only, test-set lock
notebooks/              executed notebooks, generated from the scripts (01 ... 14)
data/splits/            fixed partition indices (.npy) and split summaries
results/tables/         every table as .csv and .tex
results/figures/        every figure as .png (300 dpi) and .pdf
results/logs/           script runtimes, run logs, reference check, TEST_RUN_LOG.json
docs/PROTOCOL.md        pre-registered protocol and selection rules (with dated change log)
docs/DECISIONS.md       decision log
docs/LLM_USAGE_LOG.md   LLM usage log
report/                 LaTeX source (main.tex, sections/, references.bib) and main.pdf
run_all.py              runs everything in order
```

## Outputs and report sections

| Report section | Main outputs |
|---|---|
| 1 Introduction | `q0_datasets` |
| 2 Data audit, preprocessing, leakage | `q1_*` tables and figures, `q3_dataset_summary`, `q3_audit`, protocol diagram |
| 3 Methods | `q2_nb_representation`, search-space tables |
| 4 Validation scheme, grids, seeds, environment | `q0_protocol`, `q2_grids`, `q3_grids`, `q4_grids`, `env`, `runtimes` |
| 5 Results | `q2_*`, `q3_*`, `q4_*` metrics, curves and importance; `q5_cv` |
| 6 Error analysis, robustness, uncertainty, limitations | `q2_error_*`, `q3_top_residuals`, `q4_misleading_*`, `q5_robustness`, `q5_bootstrap` |
| 7 Final selection and test evaluation | `q5_cost`, `q5_mcda`, `q5_sensitivity`, `q5_final_test`, `q5_val_vs_test`, `q3_final_test` |
| 8 LLM Usage Disclosure | `llm_usage` (from `docs/LLM_USAGE_LOG.md`) |
| 9 References and appendix | `references.bib`, `checksums`, `freeze_record`, supplementary tables |

## Experimental protocol (summary)

- Seed 42 everywhere; fixed 60/20/20 train/validation/test partitions (classification stratified
  by class, regression stratified by 10 target quantile bins).
- Hyperparameters are chosen only by 5-fold cross-validation on the training partition; all
  preprocessing is fitted inside pipelines (training folds only).
- The validation partition is used for comparisons and analyses, never for tuning.
- The full protocol, the selection rules R1-R6 and every dated change are in `docs/PROTOCOL.md`;
  all decisions are in `docs/DECISIONS.md`.

## Reproducibility notes

- All model results are deterministic given the seed. Timing measurements (fit and inference
  times) vary between runs and machines, so the multi-criteria scores that use them can differ
  slightly in a re-run; the frozen configuration and the test evaluation do not change.
- Clean-environment check (2026-12-07): fresh clone, new Python 3.12 virtual environment,
  `pip install -r requirements.txt`, `python run_all.py`. All steps succeeded in 86 minutes.
  68 of the 87 result tables were byte-identical to the stored ones. The other 19 differed only
  in timing values (fit and score times of the grid searches, fit and inference times in
  `q4_comparison` and `q5_cost`) and in the multi-criteria scores computed from them (largest
  change of a weighted score 0.0034; ranking, winner and sensitivity results unchanged). The
  recorded test evaluation was reproduced with a difference of 0.
- Notebook run (2026-12-07/08, in the same clean-environment clone after updating it to the
  commit with the notebook generator; all 14 notebooks executed in order): the same
  68 tables were byte-identical and the same 19 differed only in timing values and the
  multi-criteria scores computed from them (largest change of a weighted score 0.0025). Ranks
  4 and 5 of the multi-criteria table (Gaussian NB and gradient boosting, whose weighted scores
  differ by less than 0.001) swapped places; the winner, ranks 1-3, the runner-up in every
  sensitivity scenario and the recorded test evaluation (difference 0) did not change. The
  stored tables in `results/` are those of the original run, on which the report is based.
- Comparison files: `results/logs/reproduction_compare_run_all.json` and
  `results/logs/reproduction_compare_notebooks.json` (tables that differ, with the largest
  absolute difference per column; in `q5_mcda.csv` rows are compared by position, so the swap
  of ranks 4 and 5 appears as differences in every column of those rows).
- Details are in `docs/DECISIONS.md` (D050).

## LLM usage

LLM assistance (claude.ai for planning, Claude Code for coding, debugging, environment setup,
running experiments, reference checks and consistency checks) is recorded in
`docs/LLM_USAGE_LOG.md` and disclosed in Section 8 of the report. The scientific interpretation
in the report is the author's own.
