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
