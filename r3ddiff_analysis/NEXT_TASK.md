# Next Task: Monitor and complete recovered Traffic No-Retrieval raw full-test

## Objective

Monitor same-root recovery attempt `20260724T075939Z` through compact-cache
completion, sampling, and raw scoring. Reuse verified immutable cache shards
and do not start a replacement experiment.

The manuscript currently reports the pre-completion descriptive `8/12`
current-policy set and marks Traffic No-Retrieval and NsDiff as unavailable.
On Traffic completion, refresh that row and all derived descriptive rates,
then rebuild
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

## Active recovery

1. Canonical root:
   `r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_raw_test/seed_2021/20260724T043008Z/`.
2. Previous outer PID `2250014` and sampler PID `2250249` exited.
3. Protocol SHA256:
   `ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c`.
4. Previous status: `exit_code=86`, `reason=failed_closed`,
   `phase=test_cache_and_sampling`, ended `2026-07-24T06:21:38Z`.
5. Cause: monitor observed `Failed to initialize NVML: Unknown Error`.
6. Preserved coverage: compact-cache shards `0--8`, `1152/3317` queries.
7. Recovery attempt `20260724T075939Z` is running with outer PID `16218`
   and sampler/cache PID `16369`.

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

The repository-hygiene stage is complete and does not change this experiment
or its frozen identities.

The explicitly confirmed same-root recovery is active. CPU fallback,
replacement-root execution, training, validation work, calibration/sweep,
artifact relocation, baseline execution, and configuration changes remain
prohibited. The later paper baseline plan is
frozen as probability main-table methods D3U/NsDiff/RATD/TEDM, internal
controls PatchTST/Naive Retrieval/No-Retrieval, and point-only supplementary
methods RAFT/SimDiff/SARAF. This records future scope only: none of these
baseline tasks may start while this fail-closed Traffic recovery remains the
single current objective. No unlisted optional baseline is planned.
