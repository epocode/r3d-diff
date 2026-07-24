# Next Task: Launch Traffic No-Retrieval direct raw full-test after confirmation

## Objective

After the user explicitly confirms protocol SHA256
`ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c`,
launch the prepared Traffic-336-192 latest-flow No-Retrieval direct raw
full-test runner immediately.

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

## Authorized execution after exact confirmation

1. Use one new UTC `RUN_ID`/`ATTEMPT_ID` and the exact command in
   `traffic_no_retrieval_raw_test_launch_package_2026-07-24.md`.
2. Verify the runner starts, records PID/status/monitor/manifest, and enters
   test-cache construction or sampling without fail-closed error.
3. Report the canonical root, PID, initial phase, resource snapshot, and
   recovery command.
4. Continue the confirmed sampling and scoring flow without another normal
   phase-transition prompt.

## Stop conditions

Stop on CUDA/NVML failure, CPU fallback, temperature `>=83 C`, hardware
thermal slowdown, leakage or identity mismatch, protocol drift, runtime
MemAvailable/disk floor, `24 h`/`240 GiB` hard limit, or any need to change
the frozen configuration.

## Explicit boundary

Before the exact confirmation, no Traffic test access or long process is
authorized. After it, the single direct raw test cache/sampling/scoring flow
is authorized; training, validation work, calibration/sweep, artifact
relocation, baseline work, and configuration changes remain prohibited.
