# Next Task: Confirm Corrected RATD ETTm1 Train/Validation Relaunch

## Objective

Choose and launch, or further revise, a corrected RATD ETTm1 no-test
train/validation run after official-semantics repair passed CUDA smokes.

## Starting Point

- The prior RATD ETTm1 validation freeze
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053845Z/`
  is **suspect** and must not be advanced to frozen test.
- Corrected runner semantics now include:
  - validation proxy uses `model(batch, is_train=0)`;
  - sampling passes `reference` into vectorized diffusion;
  - reference conditioning is explicit through
    `--reference-mode disabled|nearest_train_history`;
  - hidden placeholder references are not used.
- CUDA forward smokes passed for both reference modes:
  - `r3ddiff_analysis/ratd_semantics_forward_disabled_2026-07-30.json`;
  - `r3ddiff_analysis/ratd_semantics_forward_nearest_ref_2026-07-30.json`.
- Corrected one-epoch no-test train/validation smokes passed for:
  - `reference_mode=disabled` with AMP;
  - `reference_mode=nearest_train_history` without AMP.
- `reference_mode=nearest_train_history` with AMP produced NaN raw-audit
  metrics in smoke and is fail-closed for `train-val` until separately fixed.

## Required User Decision

Choose one corrected formal ETTm1 no-test train/validation relaunch:

- `reference_mode=disabled` with AMP: fastest stable corrected path, but it
  evaluates RATD without reference conditioning.
- `reference_mode=nearest_train_history` without AMP: preserves a train-only
  reference-conditioning path, but is slower and still uses a lightweight
  cosine retrieval implementation rather than the original RATD TCN reference
  generator.
- Continue improving reference retrieval/AMP stability before any long run.

## Boundary

Do not launch long training until the user confirms the selected reference
mode, AMP setting, expected time budget, stop condition, and QQ monitor plan.
Frozen test remains forbidden until a later corrected validation freeze exists
and the user separately authorizes test access. Do not run post-hoc
calibration, downloads, large artifact relocation, or `paper/` work.
