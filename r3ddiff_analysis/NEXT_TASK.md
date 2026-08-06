# Next Task: Launch ECL Deadline Test Diagnostic

## Objective

Launch and monitor the predeclared `128/5069`-query raw-100 ECL test
diagnostic after the fixed-q64 validation diagnostic completed and froze all
selection/sampler/query identities. This is diagnostic-only and cannot enter a
paper-level/full-test comparison unit.

## Frozen Identities

- protocol:
  `r3ddiff_analysis/ratd_submission_deadline_protocol_2026-08-06.json`;
- diagnostic validation marker:
  `r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260806_deadline_validation_diagnostic_q64_dual3090/diagnostic_validation_complete.json`;
- marker SHA256:
  `a0794b21724c2d7ee34ca76ef7beff76875be7ecf5d3d266b1e203646051b4e8`;
- selected epoch/checkpoint SHA256: `16` /
  `7f2d5201361b3b6e5d5831996a098bbea6882d7829b6e96727383a875b7ed36c`;
- test query file:
  `r3ddiff_analysis/ratd_ecl_deadline_test_queries_2026-08-06.json`;
- test query int64 SHA256:
  `e71fce72d8ed4949a28cd5c013b11b5eb3307021f3919e2c5a64c2cc8c46f1f3`;
- output root:
  `r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260806_deadline_test_diagnostic_q128_dual3090/`;
- `336/192/M`, `100` samples, `50` diffusion steps, seed `2021`;
- `cuda:0,1`, batch `2`, sample chunk `4`, no AMP, no calibration;
- expected `16--22 h`, hard `28 h`; expected `3.2 GiB`, hard `6 GiB`;
- test access is limited to the predeclared 128 actual split indices;
- immutable NPZ part resume;
- completion marker: `diagnostic_test_metrics.json`, never `test_metrics.json`.

## Required Work

1. Commit the completed validation-diagnostic stage after lightweight checks.
2. Reverify both RTX 3090 devices, disk, validation marker, checkpoint/query/
   runner identities, QQ sender, and completion-monitor daemon.
3. Launch with a `28 h` timeout, `6 GiB` disk watchdog, exact PID-bound QQ
   registration, and a one-line part/query progress command.
4. Inspect only on user request or QQ completion/failure notice.
5. On completion verify `128/128` exact query coverage, finite same-ensemble
   metrics, train-only retrieval, marker/checkpoint/query identities, and both
   eligibility flags false.

## Boundary

Do not resume ECL training, access any ECL test query outside the predeclared
128 IDs, call the result full-test/paper-level, start Weather test or Traffic
training concurrently, enable AMP, calibrate, use CPU fallback, alter query
IDs, move/delete large artifacts, or touch `paper/`. Keep
`RATD_adapter_reproduction` and `fixed_query_diagnostic` labels.
