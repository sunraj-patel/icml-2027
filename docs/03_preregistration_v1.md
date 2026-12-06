# Preregistration v1 (primary hypotheses and analysis plan)

Frozen by git tag `prereg-v1`. Written 2026-12-07 before any full benchmark run. Anything not stated here is **exploratory** and will be labelled so.
Changes after the tag go into `docs/prereg_amendments.md` with date and reason; the original text is never edited.

## 0. Disclosures (what I had seen before freezing)
- Earlier battery and perovskite work (submitted elsewhere) suggested that publication grouping changes performance little there and that cross-paper value repetition survives it. This motivated H1b/H5 and the decision not to promise large degradation.
- On the current four datasets I saw only code smoke-test output: one outer fold, one seed, two to four models, tuning budget 2-3, for every task and protocol. I did not analyse them and changed no design choice because of them (I fixed two bugs: mixed-type categoricals; MLP target scaling). Those numbers are discarded and not used anywhere.
- Dataset audits (docs/01, docs/02) used only metadata, group sizes and duplicate counts, never model performance.

## 1. Data and targets (frozen)
| Task id | Dataset | Target | Rows used | Provenance fields |
|---|---|---|---:|---|
| `am_sn` | AM fatigue DB, S-N sheet | log10(life N), runouts (censored) excluded | 13,295 | DOI, curve, material, institution community (reconstructed), country, year (recorded) |
| `mpea_ys` | MPEA (Sci Data 2020) | yield strength MPa | 1,067 | DOI/reference, material (formula), year |
| `concrete_cs` | SCM concrete (Mendeley v2) | cylinder compressive strength MPa | 1,456 | reference **forward-filled (reconstructed)** |
| `cu_ec` | Copper alloys (Sci Data 2023) | electrical conductivity %IACS | 1,826 | DOI, alloy formula |

Features and exclusions are exactly those in `src/splitbench/data.py` at the tag. Institution grouping for `am_sn` is the greedy-modularity community assignment frozen in `data.py` (docs/02), selected **before** any model result. The battery and perovskite datasets are not used.

## 2. Evaluation protocols (frozen)
Outer K = 5. Protocols per task as in `splits.available`: `random`, `dedup_random` (groups = identical feature vector), `group_doi`, `group_inst` (am_sn only), `group_country` (am_sn only), `group_material`, `temporal` (am_sn, mpea_ys only; training rows with year <= the 70% or 80% row-quantile, test = later). Group folds are size-balanced bin packings with seed-shuffled order. A protocol is skipped for a task if it has fewer than 10 groups.
Seeds: **0-9** for all non-temporal protocols (50 test folds per protocol/model). Temporal protocols are deterministic (2 splits); their seed variation comes only from model randomness, and uncertainty is reported as such.
Models (all six are primary): ridge, random forest, XGBoost, LightGBM, CatBoost, MLP, with the hyperparameter grids and random-search budget **6** (inner folds K=3 with the same grouping rule as the outer split; temporal: latest 25% of training years) exactly as in `models.py` at the tag. Preprocessing is fitted on training rows only. Compute cost (wall-clock) is logged for every fit.
Metrics: R2, MAE, RMSE on the target scale, plus the training-mean predictor RMSE. Primary metric for ranking and gaps: **RMSE (and MAE as a robustness check)**; R2 is descriptive because it is not additive across subsets and its denominator changes with the test set.

## 3. Primary analyses and decision rules
**Replication unit and uncertainty.** Primary point estimate per (task, protocol, model): mean over seeds of the pooled out-of-fold metric. Primary CI: 2,000 cluster-bootstrap resamples of the pooled out-of-fold predictions with clusters = DOI (cluster = row for `random`; = curve in a sensitivity analysis for `am_sn`). Seed-to-seed SD is reported separately as partition variability. These intervals describe evaluation noise on this fixed dataset; they are not claimed to cover the population risk (Bates et al. 2023).

**A. Gap table (descriptive).** For each task/model: absolute and relative change of RMSE and MAE of every protocol relative to `random`, with CIs by paired cluster bootstrap. No test of "significance of leakage" is made from this table.

**H1 (channel attribution; fixed-test-set counterfactual).** Design (Han & Zhou-style, extended; the code is written after this tag but its design is frozen here):
1. Draw 10% of DOIs as test DOIs; within each, a random half of rows is the test set T, the other half are *same-DOI relatives*. Pool = all rows of non-test DOIs plus those relatives.
2. Conditions C0 ("strict"): training rows from DOIs that are neither test DOIs nor in the same institution community (am_sn) as any test DOI, nor sharing an exact feature vector with a test row. C1: C0 plus rows from other DOIs in the same institution community (`am_sn` only). C2: C0 plus same-DOI relatives. C3: C0 plus both. For `am_sn`, C2 is split into C2a (same curve) and C2b (same DOI, other curve). Added relatives are balanced by removing an equal number of random strict rows so that every condition has the same training size n (the size of the strict pool minus the added rows).
3. Per model: effect(channel) = RMSE(C0) - RMSE(Cx) on the **same fixed T**, averaged over 20 seeds (different DOI draws); cluster bootstrap over test DOIs.
4. Channel share = effect(channel) divided by the random-minus-group_doi RMSE gap of the same task and model (from the main grid).
H1 is **supported** for a task if the largest single-channel share exceeds 0.20 with the lower end of its 95% cluster CI above 0.10, for the best-RMSE model, in at least two of the four tasks. Otherwise H1 is **not supported** and the paper says so. Matched-size control: C0 vs the same-size random strict subsample must differ by less than the CI half-width (checked, reported).

**H1b (estimand dependence).** Descriptive and conceptual; the paper reports each task's gap under every protocol and labels, per deployment question (new observations from known sources / new publications / new institutions / future experiments / new materials), which protocol is its estimator. Falsified (as a claim of practical relevance) if in all tasks the protocols give indistinguishable RMSE within CI.

**H2 (ranking stability).** For each task and each pair of protocols, Kendall tau between the six models' RMSE ranks. Noise floor: tau between rankings from two disjoint halves of the seeds (0-4 vs 5-9) of the same protocol. Reported as "reversal beyond noise" when tau(protocol A, protocol B) is below the 5th percentile of the noise-floor distribution, computed over all 126 distinct splits of the 10 seeds into two halves of 5. With six models tau has low resolution; the top-model identity under each protocol is reported alongside. Not supported if no task shows tau below the noise floor.

**H3 (synthetic no-leakage control).** Simulate datasets with the real group-size distribution of each task, targets generated from features plus a group-level random effect and a group-level covariate shift but **no** record-level recurrence or duplicated information, then run the identical pipeline. Expected under the framework: random-vs-group gaps arise from the group effect and shift (not recurrence), and the channel attribution in H1 assigns near-zero shares to the relative channels once the group effect is removed. Failure (a large attributed relative-channel share on data with none by construction) invalidates the H1 estimator and is reported. Implementation after this tag; generator spec: Gaussian linear target, group random-effect variance fractions {0, 0.25, 0.5}, covariate shift magnitude {0, 0.5, 1} SD.

**H5 (uncertainty vs number of groups).** For each task/protocol, subsample G in {10, 20, 40, all} groups, recompute the cluster-bootstrap CI half-width of RMSE, and report the half-width as a function of G and of effective groups (1/sum p^2). Claim supported if half-width increases as G falls and the group-level (strict) protocols have wider intervals than `random` at equal rows in at least three tasks. Estimator-bias claims are limited to what H3 simulations demonstrate.

**H6 (multi-protocol reporting).** Descriptive: share of (task, model-pair) comparisons whose better model differs between `random` and the strictest available grouped protocol, and the share where the difference is within the cluster CI.

**H4 (detector)** is **not preregistered here**; it will be preregistered as v2 before any detector evaluation (injection types and levels: docs/00 section 6; baselines: exact-match, deepchecks-style checks if installable, kNN-distance, performance-gap heuristic).

## 4. Kill criteria and fallback
- If H1 is not supported in at least two tasks **and** H2 is not supported, the decomposition is not the headline; the paper is rescoped to the estimand/uncertainty analysis (H5, H1b), the dataset benchmark and the detector.
- If H3 fails, the decomposition instrument is dropped and only the descriptive gap and overlap analyses are reported.
- If fewer than three tasks pass the audit criteria after the licence check (docs/01), the benchmark is described as a case study and venue fit is reconsidered.

## 5. Sensitivity analyses (preregistered, labelled secondary)
1. Concrete without the forward-filled reference (cluster = row) and with it.
2. `am_sn` clustering by curve instead of DOI; institution grouping by modal institution instead of communities.
3. Metric MAE instead of RMSE.
4. Excluding material-family features is **not** performed (no post hoc feature removal).
5. Tuning budget 6 vs 12 on `am_sn` and `mpea_ys` for the best model per protocol to check that conclusions are not budget-driven.

## 6. Reporting commitments
Negative and inconclusive results are reported. Every figure and table is generated from `results/*.jsonl` by scripts in `scripts/`. Licences for MPEA and the AM fatigue database are unconfirmed (docs/01): derived split indices are not redistributed until confirmed. Overlap shares (docs/02) accompany every protocol, and all institution-based statements say "reconstructed".

## 7. Known limitations accepted in advance
Small tasks (`concrete_cs`, `cu_ec`, `mpea_ys`) have few groups (eff. 14-102); `cu_ec` has 46 DOIs. Temporal splits use two deterministic cutoffs and AM data are concentrated in 2017-2022. Institution grouping is reconstructed and leaves residual overlap (0.387 under communities). Hyperparameter grids are small. Six models is not exhaustive. Results are for these datasets and feature sets only.

## 8. Frozen code (SHA-256, first 16 hex characters, at the tag)
- src/splitbench/data.py: 14770866d30b1265
- src/splitbench/splits.py: e0a0a59e26861607
- src/splitbench/models.py: 68440b67a7063763
- src/splitbench/run.py: 7d749aead8f13a92
Environment: Python 3.13.5, scikit-learn 1.6.1, xgboost 3.2.0, lightgbm 4.6.0, catboost 1.2.10, pymatgen (installed), networkx 3.4.2.
Run command for the primary grid: `PYTHONPATH=src python3 -m splitbench.run --task <task> --seeds 0 1 2 3 4 5 6 7 8 9 --budget 6`.
