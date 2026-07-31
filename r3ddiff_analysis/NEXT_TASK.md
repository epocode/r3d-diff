# Next Task: Run RATD Adapter ETTm1 Frozen Test

## Objective

Run the authorized RATD adapter ETTm1 frozen test from the validation-frozen
checkpoint and produce raw-to-raw 100-sample metrics.

## Starting Point

- Baseline label: `RATD_adapter_reproduction`, not faithful official RATD.
- Validation freeze:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260730T025958Z_adapter/validation_freeze.json`.
- Selected epoch: `1`.
- Checkpoint SHA256:
  `1a99c93e22b5f8a7288d76eae98f32f6595c920b9c0f69293488d0a26abfad3f`.
- The user authorized test access by saying "进行测试".
- Two-row frozen-test smoke passed:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_frozen_test_adapter_20260731/`.

## Required Next Step

Launch full ETTm1 `frozen-test` with:

- `--reference-mode nearest_train_history`;
- `--adapter-reproduction`;
- `--device cuda:0,1,2,3`;
- `--batch-size 32`;
- `--sample-chunk-size 25`;
- `--confirm-test-access`;
- no AMP;
- no post-hoc calibration.

Register the run with the QQ monitor and provide a compact progress-only
command showing completed part/query coverage. After completion, update
`CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md`, run lightweight
verification, and commit only lightweight metrics/manifests.

## Boundary

Do not run post-hoc calibration, additional datasets, downloads, large
artifact relocation, or `paper/` work. Do not report this as faithful official
RATD unless later validated against official `336/192` artifacts.
