# Preregistration v2: leakage detection (dataset-level and model-level, equal weight)

Written 2026-12-07 before any detector implementation or evaluation. Supplements `docs/03_preregistration_v1.md`; changes go into `docs/prereg_amendments.md`.
Goal (author's): show leakage in predictive modelling through (1) benchmarks, (2) better split types, (3) detection. Detection has two families of equal standing:
**D (dataset-level audit)**, which inspects the data, provenance and a train/test partition, and **M (model-level detectors)**, which inspect a trained model's behaviour on a partition.

## 1. Detectors (frozen definitions)
All detectors output a score and a severity (none/low/medium/high) from thresholds set **on the clean calibration data only** (Section 4); thresholds are never tuned on contaminated data.

**Dataset-level (D)**
- **D1 duplicates:** share of test rows whose feature vector is an exact duplicate (hash) or has a training row within the 1st percentile of within-training nearest-neighbour distances (standardised features).
- **D2 provenance overlap:** share of test rows with a same-curve / same-publication / same-institution-entity / same-material training row, reported with a z-score against a permutation null (groups reassigned at random with the same sizes).
- **D3 temporal order:** share of test rows dated earlier than the training maximum (when dates exist) and the rank correlation between split assignment and year.
- **D4 target-derived features:** features whose out-of-fold single-feature R2 exceeds 0.95, or that are a monotone function of the target within a tolerance; reported as candidates (correlation alone is not evidence of leakage; the report says so).
- **D5 residual overlap:** for institution-type groupings, the share of test papers sharing an institution entity with a training paper.

**Model-level (M)** (take a fitted model and a partition)
- **M1 recall baseline ratio:** RMSE of a 1-nearest-neighbour-in-training predictor on the test rows divided by the model's RMSE, together with the share of test rows whose nearest training neighbour is closer than the within-training median. A ratio near 1 with many close neighbours indicates the model's accuracy is matched by lookup.
- **M2 relation-stratified gap:** model RMSE on test rows with a related training row (same curve/publication/institution entity) versus without, with a cluster-bootstrap CI and a permutation null that shuffles the relation labels. A gap that the null does not reproduce indicates the model performs better where relatives exist.
- **M3 provenance probe:** a small probe (gradient-boosted classifier, 5-fold grouped by test rows' own groups) predicts the publication/institution community from the model's **inputs** and from the model's **predictions plus leaf-index embedding** (tree models); accuracy above a label-permuted baseline and above the same probe on a model trained on shuffled targets indicates the model carries source identity (cf. bibliographic shortcut tests in the literature).
- **M4 residual structure (exploratory, not in decision rules):** intraclass correlation of test residuals by source.

D and M are reported side by side for every partition; a combined flag is the union (any detector at severity at least medium).

## 2. Controlled contamination (known levels)
Starting from a clean partition (publication-grouped for the real tasks; random for synthetic controls), contamination at level `l` in {0, 5, 10, 25, 50}% of test rows, 10 replicates per cell, applied to each of the four real tasks and to the synthetic tasks of Amendment 4:
1. exact duplicate: copy test rows (features and target) into training;
2. converted duplicate: features rounded to 2 significant digits and unit-scaled, target kept;
3. perturbed near-duplicate: Gaussian noise of 5% of each feature SD, target jittered by 2% of target SD;
4. same-source series: move `l`% of rows from test publications into training (source overlap with different rows);
5. cross-source recurrence: copy rows whose (material, value) pair already occurs under another publication into the training set (tasks with a material label);
6. temporal reversal: swap the latest `l`% of training rows with the earliest `l`% of test rows (tasks with year);
7. target-derived feature: add a feature equal to the target plus noise of SD in {0.1, 0.5, 1.0} target SD, for `l` of the rows' training set.
Injected forms intentionally include ones that exact matching cannot detect (types 2-5, 7). Detection results on injected leakage do not estimate the false-positive rate on naturally occurring leakage; both are reported separately.

## 3. Hypotheses and decision rules
- **H4a:** at a false-positive rate of 5% on clean partitions, the best D detector for each injection type has higher recall than the strongest baseline for that type at contamination levels of 10% or more, in at least three of the four real tasks. Otherwise not supported.
- **H4b:** M detectors reach recall at least 0.8 (FPR at most 0.05) at level 25% for types 4 and 5, which the exact-match baseline cannot detect by construction. Otherwise not supported.
- **H4c (complementarity):** the union of D and M has higher recall than the better family alone for at least two injection types at the same FPR. Reported either way.
- **H4d (shift is not leakage):** on the H3 synthetic tasks with group-level covariate shift and no recurrence (f = 0, s in {0.5, 1}), D and M detectors raise a medium-or-higher flag in at most 5% of replicates, whereas a performance-gap heuristic flags more than 20%. Failure of the first part is reported as a detector false-positive result.
- **Sensitivity:** recall as a function of level (detection threshold = smallest level with recall at least 0.8), by injection type.

## 4. Calibration and evaluation protocol
Calibration partition (to set severity thresholds): clean publication-grouped partitions of half the seeds; evaluation on the other half and on all contamination cells. Thresholds are the 95th percentile of each detector's score on calibration clean partitions (severity medium) and the 99th percentile (high).
Metrics per detector, injection type and level: precision, recall, F1, false-positive rate on clean partitions, AUC of the score; mean and bootstrap CI over replicates. Negative examples: clean replicates at level 0 and, separately, naturally grouped partitions of the real tasks (flagged as "natural, unlabeled").

## 5. Baselines
(a) exact hash match; (b) Deepchecks-style train-test checks (the library if it installs cleanly, otherwise our re-implementation of its sample-overlap, date-leakage and feature-label-correlation checks, labelled as a re-implementation); (c) nearest-neighbour distance threshold; (d) performance-gap heuristic (random-versus-grouped RMSE ratio above 1.25); (e) high-performance heuristic (test R2 above 0.9); (f) feature-target correlation above 0.9. Heuristics (d)-(f) are included to show where correlation or performance alone fails, not as strawmen: each is evaluated on the same cells and at its own best threshold on calibration data.

## 6. Robustness and cost
- **Missing metadata:** drop 0, 20, 40, 60, 80% of provenance fields (random cells set missing); report recall by family.
- **Scalability:** synthetic tasks with 1e3 to 1e6 rows; wall-clock and memory of every detector; the nearest-neighbour components use an approximate index above 1e5 rows (reported).
- **Compute logging:** seconds per detector per partition, in every result row.

## 7. Known limitations accepted in advance
Preprocessing fitted on the full dataset and augmentation contamination at the code level are outside what data or model behaviour can reveal; they are listed in the taxonomy but not detected. Injected contamination is synthetic and cannot establish natural-leakage prevalence. The model-level probes need a fitted model and, for M3, tree models for the leaf embedding (other families use inputs and predictions only). Severity thresholds depend on calibration data from these four tasks.
