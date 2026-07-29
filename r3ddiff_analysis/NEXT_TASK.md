# Next Task: Summarize Matched NsDiff And Prepare Next Baseline

## Objective

Summarize the completed matched NsDiff baseline across ETTm1, Weather, ECL,
and Traffic, then prepare the next probability-baseline stage from the frozen
baseline list. Do not start training, sampling, test access, downloads,
post-hoc calibration, large artifact relocation, or `paper/` work unless the
user explicitly authorizes that next stage.

## Starting Point

- ETTm1, Weather, ECL, and Traffic matched NsDiff train/validation freezes and
  frozen-test scoring are complete under `seq_len=336`, `pred_len=192`,
  `features=M`, `samples=100`, and seed `2021`.
- Traffic final train-standardized metrics:
  - MSE `0.6670400566135615`
  - MAE `0.3771315949270735`
  - sample CRPS `0.38011408060167673`
  - D3U-style CRPS_SUM `0.21911756380451192`
  - PICP90 `0.9710140010879295`
- Traffic coverage is `3317/3317` rows in `208` parts, no tmp parts.
- Traffic standardized metrics file:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/test_metrics_standardized.json`.
- Traffic report:
  `r3ddiff_analysis/nsdiff_traffic_frozen_test_result_2026-07-29.md`.

## Required Work

- Verify and tabulate the four completed NsDiff standardized metric files and
  hashes from local artifacts only.
- Compare matched NsDiff evidence against already completed matched D3U and
  other available raw-to-raw probability baselines without changing any
  protocol.
- Identify the next most appropriate probability baseline among the remaining
  frozen list, with a GO/NO-GO audit and resource/test-access boundary.
- Keep `paper/` untouched.

## Completion Boundary

This is a protocol/summary preparation stage only unless the user explicitly
confirms a concrete next baseline execution and resource envelope.
