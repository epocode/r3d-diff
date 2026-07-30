# Next Task: Decide RATD ETTm1 Frozen-Test Boundary

## Objective

Choose the next RATD step after ETTm1 no-test validation freeze completed.

## Current Validated Artifact

- Dataset/protocol: ETTm1, `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, seed `2021`.
- Run directory:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053845Z/`.
- Status: `validation_freeze_complete`.
- Checkpoint selection: validation-only proxy diffusion loss.
- Selected epoch: `1`.
- Selection metric: `0.5509694370192709`.
- Checkpoint SHA256:
  `c7d40d72851c7c1b4843600ddca1d5c0f91a3069a37fd765bbadaa5cdeddc9f2`.
- Raw validation audit coverage: `11329/11329` ETTm1 validation windows.
- Raw validation audit metrics from the same 100-sample ensemble:
  MSE `1.517859638559281`, MAE `0.9037852971093989`, sample CRPS
  `0.8242536819487704`, D3U-style CRPS_SUM `1.050364318423685`,
  PICP90 `0.20694467212253426`.

## Required User Decision

Choose one:

- Authorize a separate RATD ETTm1 frozen-test sampling/scoring stage using the
  frozen checkpoint above, raw 100-sample ensemble, no post-hoc calibration,
  and same-ensemble MSE/MAE/sample CRPS/CRPS_SUM/PICP.
- Do not authorize test access yet; instead prepare the next RATD dataset
  no-test train/validation protocol.
- Pause RATD and inspect the poor ETTm1 raw validation audit before any further
  RATD execution.

## Boundary

Frozen-test access remains forbidden until the user explicitly authorizes it.
Do not launch test sampling, post-hoc calibration, downloads, or `paper/` work.
