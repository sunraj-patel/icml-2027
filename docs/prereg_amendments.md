# Preregistration amendments (prereg-v1 text is never edited)

## Amendment 1 (2026-12-07, before any full-grid result existed)
**MLP implementation.** In prereg-v1 the MLP was scikit-learn `MLPRegressor` (300 epochs, batch 200, standardised target). Timing a single am_sn
unit (5 folds x 6 models, 2 threads) showed the MLP alone took about 205 s per fold, about 70% of total compute, making the grid infeasible on Colab/T4.
Replaced by `TorchMLP` in `src/splitbench/models.py`: same hidden-size, weight-decay (alpha) and Adam learning-rate grid, standardised target,
batch 512, 200 epochs, MSE loss, GPU if available. Checked only for sanity (one fold each: am_sn random R2 0.72 vs LightGBM 0.72; mpea_ys random 0.76 vs 0.75),
not for performance comparisons. Reason is compute only; no result informed it.
Seed-averaged conclusions about the MLP family should note the implementation difference from the registered text.

## Amendment 2 (2026-12-07, before any full-grid result existed)
**Seeds for am_sn.** Primary grid uses seeds 0-4 (not 0-9) for am_sn only, because the registered 10 seeds need an estimated 8+ hours on 2 vCPUs even after Amendment 1.
Seeds 5-9 will be added later if compute allows and will be labelled as an extension; H2's noise floor for am_sn then uses halves of the available seeds
(with 5 seeds: all 10 splits into 2+3 are not comparable, so the noise floor for am_sn is computed from leave-one-seed-out ranking agreement, stated in the analysis).
Other tasks keep seeds 0-9. Temporal protocols run once (deterministic splits).

## Frozen code after amendments (SHA-256 first 16 hex)
- src/splitbench/models.py: e068258049b447d8
- scripts/colab_run.py: 8a8e83b3ae7a182d
(data.py, splits.py, run.py unchanged from prereg-v1.)

## Amendment 3 (2026-12-07, before any full-grid result existed)
**Two earlier datasets enter the paper as previously obtained results.** At the author's instruction, the battery (Huang & Cole database) and perovskite (PDP)
results from two manuscripts under review elsewhere are reported in the ICML paper (Table "prior", `paper/main.tex`, Section "Two literature-derived databases").
They are **not** part of the preregistered grid: they come from different pipelines (CatBoost-XGBoost ensemble, five hold-outs, seed 42), were obtained before prereg-v1
and informed the hypotheses (see the prereg-v1 disclosures). They are labelled as such in the paper and are not used in the confirmatory H1-H6 tests.
Risk recorded: ICML 2025/2026 calls bar papers substantially similar to work submitted in parallel; the 2027 wording was not verified. Mitigation in the draft: anonymous citations,
explicit statement that the pipelines differ, and the new contributions (benchmark on four further datasets, counterfactual framework, detector, selection rule). The author should read the
ICML 2027 Call for Papers dual-submission paragraph before submitting and be ready to remove Table "prior" if required.

## Amendment 4 (2026-12-07, before any full-grid or counterfactual result existed)
**Clarifications and one design change to H1/H3 (code: `counterfactual.py`, `synthetic.py`, `scripts/run_counterfactual.py`, `scripts/run_synthetic.py`).**
1. *Infeasibility of the prereg-v1 AM design, found by measuring pool sizes (no model results used).* With institution **communities** as the relation, the institution-relative
   set was 8-9k rows, larger than the strict pool (3-4k), so matched-size training was impossible for am_sn; and a random half-split of rows within a DOI made nearly all relatives same-curve
   (626 same-curve vs 1 other-curve). Changes for am_sn: (a) the institution channel uses **institution entities** (any shared entity between a row's paper and a test DOI), not communities;
   (b) 5% instead of 10% of DOIs are test DOIs (10% remains for the other tasks); (c) within a test DOI, half of the curves are test curves (their rows split half T / half same-curve relatives) and the other
   curves are other-curve relatives. Resulting am_sn sizes per seed: T about 150-230 rows (about 23 DOIs), same-curve about 170-250, other-curve about 270-410, institution relatives about 3.6-4.2k, matched n about 3.3-4.9k.
2. *Matched size.* n = |strict pool| minus the largest added set over conditions; every condition (including C0 and the independent strict control C0ctrl) trains on exactly n rows. Rows whose feature vector equals that of a test row are excluded from all pools.
   Minimum 5 test DOIs (binds only for cu_ec, 46 DOIs). Tuning folds inside each training set are grouped by DOI. Runs are per seed 0-19, all six models available; the best-RMSE model under C0 is the primary model for H1.
3. *H3.* Generator: Gaussian features with group-level mean shift (SD s), linear signal, group random effect carrying share f of target variance, noise share 0.2; group sizes copy the DOI sizes of cu_ec, concrete_cs and mpea_ys;
   f in {0, 0.25, 0.5}, s in {0, 0.5, 1}; ridge, LightGBM and XGBoost; 5 seeds for the split gap, 10 for the counterfactual. Decision rule as H1 (a share above 0.20 on a cell with f = 0 counts as a failure).
4. *Observation from a code smoke test of the synthetic generator (cu_ec sizes, LightGBM, 3-5 seeds, budget 2; not the confirmatory H3).* With f = 0 and s = 1 (pure group-level covariate shift, no group effect) the same-DOI add-back effect
   was large relative to the split gap. The likely reason is that same-DOI relatives supply training data in the shifted region of feature space. If this holds in the full run, H3 is failed for s > 0 and the paper must say that relation-channel effects
   measure source-specific information, which includes local coverage of a shifted covariate region, and not recall of target values alone.
Frozen code: counterfactual.py bf371bcd2113b7dd; synthetic.py c931acf8abd5a53d.

## Amendment 5 (2026-12-07, before any detector evaluation; a code smoke test on one synthetic task with 2 seeds was run to check execution only)
Implementation clarifications to docs/04 (no change to hypotheses or decision rules; thresholds are still set on clean calibration seeds only):
1. **D2** returns the share of test rows with a training row in the same group for **each** provenance channel (reported as separate detectors `D2:doi`, `D2:curve`, `D2:material`, ...). The label-permutation null described in docs/04 is a descriptive reference, not part of the score, because under a grouped split the permutation null is dominated by random-split overlap and cannot separate clean from contaminated partitions.
2. **M1** score = 1 - RMSE(1-nearest-neighbour lookup) / RMSE(training-mean predictor), the skill of pure lookup; the share of close neighbours is logged separately.
3. **M3** probe classifier is LightGBM (RandomForest and HistGradientBoosting crashed with an OpenMP conflict when run beside LightGBM on this machine). The detector model for M1-M3 is an untuned LightGBM regressor (200 trees).
4. **D3 / type 6** use a **temporal** clean partition as the base (a publication-grouped partition has no ordering to violate); other injection types use a publication-grouped base, fold 0 of each seed. Seeds 0-4 calibrate, 5-9 evaluate (10 seeds default).
5. **Type 7** puts the target-derived feature on a fraction `level` of all rows (missing elsewhere), noise 0.5 target SD by default (0.1 and 1.0 run as variants).
6. **Type 5** keeps material and target, perturbs numeric features by 0.5 SD and relabels the source with that of a random training row; it is run only on tasks with a material label.
Frozen code: detect.py dee1e5542e80f01c; contaminate.py d98fc0a821984734; run_detection.py ee55083678e90173.

## Amendment 6 (2026-12-07, before any grid analysis or detector evaluation; analysis code tested only on scratch mini-runs and synthetic data)
1. **Predictions are regenerated, not logged.** The grid rows store metrics and chosen hyperparameters, not predictions, so the cluster bootstrap of pooled out-of-fold predictions (docs/03 section 3)
   uses predictions regenerated by `scripts/regen_predictions.py`: refit each logged row with its logged hyperparameters on the same split and seed (no tuning) and check the reproduced RMSE against the logged value.
   On a scratch mini-run the reproduction matched exactly (0 mismatches). Rows merged from another machine (Colab) are checked with the same script and any mismatch is reported.
2. **Cluster rules.** Per-protocol intervals cluster by row for `random`/`dedup_random` and by DOI otherwise, as registered; relative changes versus random use paired DOI-cluster resamples shared by both protocols. Temporal cutoffs are analysed as two separate variants (`temporal70`, `temporal80`) with unpaired intervals, since they test different rows. The ranking noise floor needs at least 4 seeds and at least 3 models.
3. **H1 intervals.** The counterfactual stores per-seed RMSE, not per-row predictions, so intervals are a bootstrap over seeds (each seed is an independent draw of test DOIs) instead of over test DOIs (`scripts/analyze_counterfactual.py`). The decision rule is unchanged.
4. **Baselines implemented** in `src/splitbench/baselines.py` and added to every detection row: B_exact (= exact sample-mix check), B_date (= date-leakage check), B_corrchange (feature-label correlation change), B_knn (nearest-neighbour distance ratio), B_gap (honest grouped-CV error on the training set minus test error, normalised), B_perf (test R2), B_corr (maximum feature-target correlation). The Deepchecks library was not installed; B_exact, B_date and B_corrchange are re-implementations of its three train-test checks and are labelled that way.
5. **Detector metrics.** Thresholds are the 95th percentile of the clean calibration scores (needs at least 3 calibration seeds, i.e. at least 6 seeds in total); precision is computed on the balanced set of contaminated and clean evaluation rows. Detection runs use 10 seeds (5 calibration, 5 evaluation).
Frozen code: regen_predictions.py 42a3c744efbff25e; analyze_grid.py d7a9be0fc76a2532; analyze_counterfactual.py 6f4fb614c1188928; detect_metrics.py 1bb7d497f87ce123; baselines.py 268c7c45f372e332; run_detection.py 894ce34f147665ad; stats.py eeea0bea82e476c1.
