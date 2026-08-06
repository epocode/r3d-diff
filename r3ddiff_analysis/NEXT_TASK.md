# Next Task: Launch ECL Deadline Validation Diagnostic

## Objective

Complete the predeclared `64/2441`-query raw-100 ECL validation diagnostic for
the selected epoch-16 `RATD_adapter_reproduction` checkpoint. Do not resume
training and do not access test during this stage.

## Frozen Identities

- protocol:
  `r3ddiff_analysis/ratd_submission_deadline_protocol_2026-08-06.json`;
- training root:
  `r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260805T022256Z_adapter_fast_recovery_dual3090/`;
- selected epoch: `16`;
- balanced validation proxy: `0.157357888904792`;
- checkpoint SHA256:
  `7f2d5201361b3b6e5d5831996a098bbea6882d7829b6e96727383a875b7ed36c`;
- validation query file:
  `r3ddiff_analysis/ratd_ecl_deadline_validation_queries_2026-08-06.json`;
- validation query int64 SHA256:
  `25336eb21b7c9dd3efa2182eeac29a83c0910badd2baf01864a2b4933ea4a877`;
- output root:
  `r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260806_deadline_validation_diagnostic_q64_dual3090/`;
- `336/192/M`, `100` samples, `50` diffusion steps, seed `2021`;
- `cuda:0,1`, batch `2`, sample chunk `4`, no AMP, no calibration;
- expected `8--11 h`, hard `14 h`; expected `1.6 GiB`, hard `3 GiB`;
- immutable NPZ part resume; test access forbidden;
- completion marker: `diagnostic_validation_complete.json`, never
  `validation_freeze.json`.

## Required Work

1. Commit the lightweight deadline-protocol/runner preparation after all
   tests and workspace checks pass.
2. Before launch, verify both RTX 3090 devices, free disk, checkpoint/query/
   runner identities, QQ sender, and completion-monitor daemon.
3. Obtain/record the complete long-run resource confirmation, then launch the
   diagnostic with an exact PID-bound QQ monitor registration.
4. Report a single-line progress command showing part and query coverage.
5. On completion, verify `64/64` coverage, finite same-ensemble metrics,
   checkpoint/query/reference/scaler identities, `test_access=forbidden`, and
   both eligibility flags false.
6. Only after this diagnostic marker is complete may the already predeclared
   `128/5069` fixed test diagnostic be considered; it remains a separately
   monitored long task and cannot be promoted to paper-level/full-test.

## Boundary

Do not resume ECL training, instantiate/read ECL test, start Weather full test,
train Traffic, enable AMP, calibrate, use CPU fallback, alter fixed query IDs,
move/delete large artifacts, or touch `paper/`. Keep the label
`RATD_adapter_reproduction` and evidence class `fixed_query_diagnostic`.
