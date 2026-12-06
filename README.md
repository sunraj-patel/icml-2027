# icml-2027

Evaluation-protocol study for provenance-structured scientific tabular data. Planning: `docs/00_proposal_and_feasibility.md`;
dataset audits: `docs/01_dataset_audit.md`, `docs/02_am_institution_resolution.md`.

## Split ladder (`src/splitbench`)
Raw data go in `audit_raw/` (untracked; see docs/01 for sources). From the repo root:
```bash
PYTHONPATH=src python3 -m pytest -q tests
PYTHONPATH=src python3 -m splitbench.run --task am_sn --protocols random group_doi group_inst temporal --models ridge rf xgb lgbm --seeds 0 1 2 --budget 6
```
Tasks: `am_sn` (AM fatigue S-N, log10 life), `mpea_ys`, `concrete_cs`, `cu_ec`. Protocols: random, dedup_random, group_doi, group_inst
(AM only; reconstructed communities), group_country, group_material, temporal (two cutoffs). Tuning folds use the same grouping rule as the
outer split; preprocessing is fitted on training rows only. Each result row logs R2/MAE/RMSE, a mean-predictor baseline, overlap shares,
a split fingerprint and wall-clock cost. Smoke runs (1 fold) have been executed only to check the code; **no results have been analysed**.

## Analysis workflow
```bash
PYTHONPATH=src python3 scripts/regen_predictions.py            # refit logged rows, store out-of-fold predictions (checks logged RMSE)
PYTHONPATH=src python3 scripts/analyze_grid.py --h5            # gap, rank-stability, overlap, cost, group-count tables -> results/tables
PYTHONPATH=src python3 scripts/run_counterfactual.py --task am_sn   # H1 design (also: mpea_ys, concrete_cs, cu_ec)
PYTHONPATH=src python3 scripts/analyze_counterfactual.py       # channel effects, shares, H1 decision rule
PYTHONPATH=src python3 scripts/run_synthetic.py                # H3 control
PYTHONPATH=src python3 scripts/run_detection.py --task am_sn   # detectors on clean and contaminated partitions
PYTHONPATH=src python3 scripts/detect_metrics.py               # thresholds from calibration seeds, recall/FPR/precision/AUC
PYTHONPATH=src python3 scripts/make_figures.py                 # figures from tables -> paper/figures
```
