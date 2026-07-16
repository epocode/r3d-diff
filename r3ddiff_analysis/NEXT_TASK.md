# Next Task: Monitor and Verify Restarted D3U Traffic

## Objective

Monitor the restarted matched D3U Traffic `336/192` batch-4 job through validation-selected condition/diffusion training and complete durable full-test evaluation, then independently verify coverage, metrics, and checkpoint hashes.

## Running Job

- Wrapper PID `37168`; initial condition child PID `37185`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Traffic/run_20260716T031750Z.log`.
- Monitor: `r3ddiff_analysis/d3u_matched_336_192/Traffic/gpu_monitor_20260716T031750Z.tsv`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/Traffic/`.
- Early restarted training passed health checks with 56--62°C, 77--83% utilization, and 7411--7653 MiB free.
- Estimated end-to-end runtime remains 20--27 hours; full-test sampling remains about 12.8 hours.

## Frozen Configuration

- DataParallel devices `0,1,2,3` at unchanged 260 W limits.
- Global batch 4, accumulation 4, effective batch 16.
- Test batch 1, 100 samples, 20 DPM-Solver steps, no sample departures.
- Batch 8 and batch 16 are not part of the restarted formal run.

## Required Monitoring and Verification

1. Monitor process state, epoch/validation progress, thermal history, CUDA health, and free memory.
2. Confirm condition and diffusion checkpoints are retained only by validation early stopping.
3. Monitor full-test durable coverage toward `3317/3317` contiguous parts.
4. Require exactly 3317 rows and 100 samples per row.
5. Independently aggregate MSE, MAE, sample CRPS, and D3U CRPS_SUM and verify checkpoint hashes.

## Stop Conditions

- Any further CUDA failure or attempted CPU fallback.
- Per-GPU free memory below 1.5 GiB during formal execution.
- DataParallel changes sample count, query ordering, seed policy, or output metrics.
- Dataset/architecture ambiguity or cache-manifest mismatch.
- Any need to overwrite or move large artifacts.

## Definition of Done

- Formal training and full test finish without a stop-condition violation.
- Exact coverage, sample count, metrics, and hashes are independently verified.
- Result documentation and Git state are updated without committing large artifacts.
