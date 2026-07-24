# Next Task: Monitor and complete Traffic No-Retrieval direct raw full-test

## Objective

Monitor canonical run `20260724T043008Z` through compact test-cache
construction, immutable sampling, and raw scoring. On normal completion,
verify all coverage and metrics, refresh comparison evidence, record the
result, and commit the completed stage.

The manuscript currently reports the pre-completion `9/14` registry and marks
Traffic No-Retrieval as unavailable. On completion, refresh that row and all
derived comparison rates, then rebuild
`paper/icassp2027_r3ddiff/build/main.pdf` before the final manuscript freeze.

## Frozen bindings

- checkpoint SHA256
  `3d19a48ebf6e15ae1600050cae824dd2250dcab4e824933d3b9d054092637003`;
- model SHA256
  `b674ea53e0145a81fc4a748194c78ca978b7876c391fcb849e9dad28fe0d754d`;
- raw scales `(sum_scale,residual_scale)=(1.0,1.0)`;
- 100 samples, 20 sampling steps, seed 2021;
- all 3,317 ordered Traffic test queries;
- MSE, MAE, sample CRPS, D3U-style CRPS_SUM, and PICP90 from one ensemble;
- no validation calibration/sweep and no test-driven configuration change.

## Active execution

1. Canonical root:
   `r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_raw_test/seed_2021/20260724T043008Z/`.
2. Outer PID `2250014`; initial sampler PID `2250249`.
3. Protocol SHA256:
   `ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c`.
4. The normal sampling-to-scoring transition is already authorized and does
   not require another prompt.

## Completion checks

1. Require `26/26` compact test-cache shards, `3,317/3,317` ordered queries,
   `830/830` immutable parts, and `100` samples/query.
2. Verify checkpoint/model/protocol/contract/sample-manifest/completion
   identities and no validation reselection.
3. Require raw MSE, MAE, sample CRPS, CRPS_SUM, and PICP90 from the same
   `(1.0,1.0)` ensemble.
4. Refresh the raw comparison registry/audit and point non-regression gate.
5. Update `CURRENT_STATE.md`, set one next objective, append
   `experiment_log.md`, and commit tracked metrics/reports only.

## Stop conditions

Stop on CUDA/NVML failure, CPU fallback, temperature `>=83 C`, hardware
thermal slowdown, leakage or identity mismatch, protocol drift, runtime
MemAvailable/disk floor, `24 h`/`240 GiB` hard limit, or any need to change
the frozen configuration.

## Explicit boundary

The confirmed single direct raw test cache/sampling/scoring flow is active.
Training, validation work, calibration/sweep, artifact relocation, baseline
work, and configuration changes remain prohibited.
