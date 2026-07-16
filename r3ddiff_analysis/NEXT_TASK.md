# Next Task: Monitor and Verify Formal Four-GPU D3U Traffic

## Objective

Monitor the running matched D3U Traffic `336/192` formal job through validation-selected training and complete durable full-test evaluation, then independently verify its outputs and metrics.

## Running Job

- Wrapper PID: `19963`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Traffic/run_20260716T025615Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/Traffic/`.
- Four-card condition training started normally; early free memory was 7.088 GiB on the primary and 7.324 GiB on each secondary GPU.
- Estimated end-to-end runtime is 20--27 hours; reserve 30 hours.

## Frozen Configuration

- Use D3U `nn.DataParallel` on devices `0,1,2,3`.
- Training global micro-batch 4, split to one row per GPU; gradient accumulation 4; effective batch 16.
- Test batch remains one query; the 100-sample diffusion batch should split to approximately 25 samples per GPU.
- Keep `NUM_SAMPLE_DEPARTURES=0`; no chunking is needed under the measured memory margin.
- Durable output root: `r3ddiff_analysis/d3u_matched_336_192/Traffic/`.

## Required Monitoring and Verification

1. Monitor condition and diffusion epoch progress, validation losses, early stopping, process health, and four-card memory.
2. Confirm both retained checkpoints were selected only from validation and record their hashes.
3. During full test, monitor durable coverage toward `3317/3317` contiguous parts.
4. Require exactly 3317 rows and 100 samples per row.
5. Independently aggregate MSE, MAE, sample CRPS, and D3U CRPS_SUM and compare them with stored metrics.

## Stop Conditions

- Any CUDA failure or attempted CPU fallback.
- Per-GPU free memory below 1.5 GiB during formal execution.
- DataParallel changes sample count, query ordering, seed policy, or output metrics.
- Dataset/architecture ambiguity or cache-manifest mismatch.
- Any need to overwrite or move large artifacts.

## Definition of Done

- Formal training selects checkpoints only by validation.
- Full test completes `3317/3317` exact durable coverage and the independent metrics audit.
- Result documentation and Git state are updated without committing large artifacts.
