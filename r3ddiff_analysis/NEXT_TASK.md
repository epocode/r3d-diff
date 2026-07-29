# Next Task: Confirm Optimized RATD ETTm1 Train/Validation Launch

## Objective

Confirm and launch, or revise, the optimized RATD ETTm1 no-test
train/validation plan after vectorized sampling reduced validation cost.

## Starting Point

- RATD dependency and smoke gates passed.
- `tools/run_ratd_matched_336_192.py` supports vectorized sampling,
  `sample_chunk_size`, AMP, and four-GPU DataParallel.
- Best stable validation probe so far:
  `val_batch_size=32`, `sample_chunk_size=25`, `--amp`, four RTX 2080 Ti.
- This processes `32` validation rows in `1m43.197s`, estimating one full
  ETTm1 raw validation pass at about `10h`.
- Full ETTm1 validation has `11329` rows.
- No formal long training, test access, frozen-test sampling, post-hoc
  calibration, large artifact relocation, or `paper/` work is running.

## Required User Decision

Choose one:

- Launch strict raw validation CRPS training at lower frequency:
  `cuda:0,1,2,3`, `batch_size=32`, `val_batch_size=32`,
  `sample_chunk_size=25`, `--amp`, `epochs=50`,
  `validation_interval=10`, `patience=3`, hard stop at least `72h`.
  This selects among epochs `9,19,29,39,49` by raw validation sample CRPS.
- Continue optimizing before launch, such as implementing resumable validation
  part cache/sharding or testing additional AMP/chunk/batch settings.
- Change checkpoint selection to a cheaper validation-only proxy and label the
  RATD protocol accordingly.

## Completion Boundary

Do not start formal long training until the user confirms the selected
strategy, GPU/time/disk budget, stop conditions, and QQ monitor registration
plan. Frozen test remains forbidden until a later validation freeze exists and
the user separately authorizes test access.
