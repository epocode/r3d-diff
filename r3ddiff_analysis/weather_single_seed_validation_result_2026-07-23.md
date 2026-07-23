# Weather-336-192 Full R3D Seed-2021 Validation Selection Result

Date: `2026-07-23`

## Disposition

The validation-only, test-free power selection and calibration stage completed normally. Final recovery `20260723T020148Z` ended at `2026-07-23T02:41:28Z` with `exit_code=0` and `reason=validation_selection_complete`.

This is validation evidence only. It does not contain a Weather test score and is not paper-level test evidence. Metadata records `test_access=forbidden`, `test_loaded=0`, and `paper_level_eligible=0`.

## Frozen identities and coverage

- Training seed: `2021`
- Validation queries: `5,079`
- Probabilistic samples per query: `100`
- Power grid: `{0.5, 1.0, 2.0}`
- Calibration grid: `8 × 7 = 56` rows
- Checkpoint SHA256: `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`
- Model-state SHA256: `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`
- Compact-cache identity: `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`
- Protocol SHA256: `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`
- Selected sample-cache identity: `b93c4d17720e43a20498a0928177ac265868e5b9a80570ec849b4c2896a1caf0`
- Durable power coverage: `1,270/1,270` parts and `5,079/5,079` rows for each power

## Validation-only power selection

| Power | Sample CRPS | CRPS_SUM | PICP90 | Sample-mean MSE | Sample-mean MAE | Point gate |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.5 | 0.265397 | 0.543250 | 0.794130 | 0.456775 | 0.323946 | pass |
| 1.0 | 0.271025 | 0.555066 | 0.682169 | 0.456775 | 0.323946 | pass |
| 2.0 | 0.280492 | 0.562579 | 0.608253 | 0.456775 | 0.323946 | pass |

The frozen selector chose power `0.5` by minimum validation sample CRPS among candidates passing the point non-regression gate. Relative to the validation backbone (`MSE=0.459308`, `MAE=0.326523`), the selected sample mean improves MSE by about `0.551%` and MAE by about `0.789%`.

## Metric-specific calibration

The two selections are separate and must not be presented as one configuration optimizing both metrics:

- CRPS selection: `sum_scale=3.0`, `residual_scale=0.5`, validation sample CRPS `0.2621827961`.
- CRPS_SUM selection: `sum_scale=1.5`, `residual_scale=0.75`, validation CRPS_SUM `0.5244418896`.

All `56/56` calibration rows are complete, and the raw `(sum_scale=1.0, residual_scale=1.0)` row is retained.

## Execution and incident boundary

The initial runner and first recovery stopped fail-closed only at phase boundaries. Both preserved logs contain an explicit `du: cannot access ...tmp...: No such file or directory` caused by `du` racing an optimized-I/O atomic temporary-file rename. The attribution of those selection stops to NVML is superseded.

Commit `750ea96` added bounded output-measurement retries. The second recovery read-validated and skipped all complete sample caches, crossed all three phase boundaries, and finished selection normally. Focused validation tests passed `9/9`.

Conservative cumulative active time across the three execution windows was about `3,822 s` (`1 h 03 m 42 s`), below the authorized `6 h`. Final root usage was `24,779,002 KiB` (about `23.63 GiB`), below `32 GiB`. In the successful recovery, maximum temperature/utilization/used GPU memory were `43 C`, `1%`, and `159 MiB`; minimum MemAvailable and disk free were `352,121,640 KiB` and `37,139,424,256 KiB`. No thermal slowdown occurred.

## Artifact identities

- `validation_selection.json`: `51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3`
- `calibration_sweep_state.jsonl`: `95730ae959aa0bd6ec5bb8bf61c228c2241624bf1823267f60125f4123fd6b11`
- Final status: `5dd57bd6bae6c14a4d883673c759a40c4f1ff9d78b02d9a74131a72e8874673f`
- Power `0.5` completion: `55d19928871fad03cc44a565c0cdc450f1816cbc4a0e1f96e70d3ee336b1a6aa`
- Power `1.0` completion: `3e18e8ee4a6031ba271f9e8697b4cba9abb5b4693db717573d820c04f9c126c4`
- Power `2.0` completion: `118c0585a596b56b707e64a064a27ee7c3813a99e65867d547edf0cf328cb825`

## Next gate

No Weather test operation is authorized by this result. The next stage is a read-only feasibility and leakage audit for a validation-frozen Full R3D seed-2021 standard test, followed by a new explicit confirmation gate. No test target may be opened during that audit.
