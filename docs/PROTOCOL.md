# Experimental Protocol (Pre-registration)

Written on 2026-12-04, before any model was fitted. This protocol changes only with the author's approval; every change is dated in the change log at the end of this file.

## Fixed settings

| Topic | Value |
|---|---|
| `SEED` | 42 (everywhere) |
| Classification dataset | UCI Bank Marketing, `bank-additional-full.csv` (confirmed by the author at K0, 2026-12-04) |
| Regression dataset | California Housing (`sklearn.datasets.fetch_california_housing`) (confirmed by the author at K0, 2026-12-04) |
| Split | 60/20/20 train/validation/test. Classification: stratified by `y`. Regression: stratified by 10 quantile bins of the target (confirmed by the author at K3, 2026-12-05) |
| Hyperparameter selection | 5-fold CV on the training set only. Classification: `StratifiedKFold(5, shuffle=True, random_state=42)`. Regression: `KFold(5, shuffle=True, random_state=42)` |
| Classification selection metric | Macro-F1 (`refit="f1_macro"`). Accuracy, Balanced Accuracy, ROC-AUC and PR-AUC (average precision) are also logged |
| Regression selection metric | RMSE (`neg_root_mean_squared_error`). MAE and R^2 are also logged |
| Finalized candidate | For each model family, the configuration with the highest mean CV score, refitted on the full training set |
| Role of the validation set | Comparison between models, error analysis, evaluation of the imbalance intervention, permutation importance, robustness, paired bootstrap, MCDA inputs. **Never used to select hyperparameters.** |
| Test set | Locked. Used only in step F5.9, when `FROZEN.lock` exists, once, for all frozen candidates |
| Preprocessing | Entirely inside `Pipeline` / `ColumnTransformer`. Every `fit` uses training data only (fold-training data inside CV) |
| Row-level cleaning that learns nothing from data | May be applied before the split: dropping `duration`, mapping `pdays=999` to NaN, removing exact duplicates. None of these estimates a statistic from the data |
| Distributional EDA (correlation, outliers, histograms) | Training set only. Dataset-level structural facts (row count, dtypes, missing counts, duplicate count, class distribution) may be reported on the full data |
| Decision threshold | 0.5 (unless this protocol states otherwise in advance) |
| Timing | `n_jobs=1`, `time.perf_counter`; fit time = median of 3 repetitions, predict time = median of 5 repetitions |
| Paired bootstrap | Sampling unit: validation example. B = 10,000. Same resampled indices for both models. 95% percentile CI |

## Pre-registered selection rules

- **R1:** In each model family, the final configuration is the one with the highest mean CV Macro-F1 (for regression, the lowest mean CV RMSE).
- **R2:** The "finalized candidate" for the Q2e error analysis is the Q2 model with the highest mean CV Macro-F1.
- **R3:** The Q4 reference model is the non-dummy Q2 model with the highest mean CV Macro-F1.
- **R4:** The Q5c bootstrap pair is the best ensemble versus the best linear/probabilistic model (by mean CV Macro-F1).
- **R5:** The final selected classification model is the MCDA winner under the weights set by the author at decision point K5c. It is fixed before the test evaluation and written into the freeze commit.
- **R6:** The final regression model is the one with the lowest mean CV RMSE.

## Test-set lock

`src/data.py: load_split(dataset, part)` raises `RuntimeError("Test set is locked until freeze (F5.8)")` for `part="test"` unless `FROZEN.lock` exists in the repository root. No other code reads the split index files; this is enforced by `tests/test_lock.py`.

## Change log

| Date | Change | Approved by |
|---|---|---|
| 2026-12-04 | Initial version | - |
| 2026-12-04 | Classification and regression datasets confirmed at decision point K0 (Bank Marketing, California Housing) | Author |
| 2026-12-04 | Row-level cleaning confirmed at decision point K1: drop duration, pdays=999 to NaN with a missing indicator, keep 'unknown' as a category, remove exact duplicates over all 21 original columns before the split, keep default and the socio-economic variables | Author |
| 2026-12-05 | Gaussian NB var_smoothing grid extended with 1e-2, 1e-1, 1 and Bernoulli NB n_bins grid extended with 30, 50, because the best CV configurations lay on the grid boundary (decided from training-partition CV only; no validation or test information used) | Author |
| 2026-12-05 | Regression decisions confirmed at K3: stratified 60/20/20 split by 10 target quantile bins (seed 42), capped targets kept, no target transformation, outliers kept and reported | Author |
| 2026-12-05 | Q4 boosting grids changed before any test use: AdaBoost learning_rate adds 1.5 and 2.0, gradient boosting max_depth adds 5 and 6, the maximum number of estimators rises from 500 to 1000, and both models add class weighting (none or balanced, applied as balanced sample weights computed from the training fold). Reason: best configurations were on the grid boundary and the decision tree and random forest grids already included class weighting (consistent protocol, Q4a). Decided from training-partition CV only | Author |
| 2026-12-07 | Question 5 design confirmed at K5a/K5b: seven candidates; robustness under MCAR missing cells (0-50%, five seeds); R4 evaluated on the repeated-CV means | Author |
| 2026-12-07 | MCDA inputs fixed at K5c (configs/mcda.json) and refit policy fixed (training plus validation partitions) before any MCDA result was computed | Author |
| 2026-12-07 | Random forest (classification) max_depth grid extended with 5 and 7 after a pre-freeze review found the optimum on the grid boundary (D046); decided from training-partition CV only | Author |
