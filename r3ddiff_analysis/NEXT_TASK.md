# Next Task: Validate RATD Official-Semantics Repair

## Objective

Finish the no-test RATD ETTm1 adapter repair by validating the corrected
official semantics on CUDA before any retraining or frozen-test decision.

## Starting Point

- The prior RATD ETTm1 validation freeze
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053845Z/`
  is **suspect** and must not be advanced to frozen test.
- The runner has been repaired so that:
  - validation proxy uses `model(batch, is_train=0)`;
  - sampling can pass `reference` into the vectorized diffusion path;
  - reference conditioning is explicit through
    `--reference-mode disabled|nearest_train_history`;
  - hidden placeholder references are no longer the default.
- Loader smokes passed for both reference modes:
  - `r3ddiff_analysis/ratd_semantics_loader_disabled_2026-07-30.json`;
  - `r3ddiff_analysis/ratd_semantics_loader_nearest_ref_2026-07-30.json`.
- CUDA forward smokes were blocked in the current session by
  `RuntimeError: No CUDA GPUs are available`; no CPU fallback was used.

## Required Next Step

When CUDA is available, run lightweight no-test forward smokes for:

- `--reference-mode disabled`;
- `--reference-mode nearest_train_history`.

Both must prove forward loss, sampling, `(B,S,192,C)` conversion, same-ensemble
metrics, and `test_access=forbidden`. If both pass, perform a small no-test
`train-val` smoke with corrected `val_loss` selection before any formal long
training.

## Boundary

Do not launch long training, frozen-test sampling, post-hoc calibration,
downloads, large artifact relocation, or `paper/` work. Frozen test remains
forbidden. Do not use CPU fallback for the CUDA-blocked forward smoke unless
the user explicitly authorizes a CPU-only diagnostic.
