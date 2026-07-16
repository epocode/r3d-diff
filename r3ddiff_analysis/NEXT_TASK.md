# Next Task: Decide Whether to Launch Formal Four-GPU D3U Traffic

## Objective

After separate user confirmation, launch the matched D3U Traffic `336/192` formal run on four RTX 2080 Ti GPUs with the validated DataParallel configuration.

## Validated Preflight

- Four RTX 2080 Ti GPUs are healthy, each with about 10.75 GiB total and 10.60 GiB free.
- Four-GPU condition training, diffusion training/validation, and one complete 100-sample query passed.
- Minimum free memory was 4.222 GiB on the primary and 7.324 GiB on each secondary GPU.
- Ten-query benchmark completed all durable parts at about 13.86 seconds/query.
- No CPU fallback, reduced sample count, sample chunking, or formal launch occurred.

## Frozen Formal Configuration

- Use D3U `nn.DataParallel` on devices `0,1,2,3`.
- Training global micro-batch 4, split to one row per GPU; gradient accumulation 4; effective batch 16.
- Test batch remains one query; the 100-sample diffusion batch should split to approximately 25 samples per GPU.
- Keep `NUM_SAMPLE_DEPARTURES=0`; no chunking is needed under the measured memory margin.
- Fresh durable output root: `r3ddiff_analysis/d3u_matched_336_192/Traffic/`.

## Required Work After Formal Confirmation

1. Recheck all four GPUs with real allocation and matrix computation; require at least 4 GiB free per card before launch.
2. Verify the formal Traffic output root is absent and launch with durable parts and a timestamped log/PID.
3. Monitor early training for CUDA, DataParallel, loader, and validation-checkpoint errors.
4. On completion, require `3317/3317` contiguous parts, 3317 rows, and 100 samples per row.
5. Independently aggregate MSE, MAE, sample CRPS, and D3U CRPS_SUM and verify checkpoint hashes.

Expected runtime: condition about 12--14 minutes/epoch, diffusion about 10--11 minutes/epoch, full-test about 12.8 hours. Total likely 20--27 hours; reserve 30 hours.

## Stop Conditions

- Any CUDA failure or attempted CPU fallback.
- Per-GPU free memory below 1.5 GiB during formal execution.
- DataParallel changes sample count, query ordering, seed policy, or output metrics.
- Dataset/architecture ambiguity or cache-manifest mismatch.
- Any need to overwrite or move large artifacts.

## Definition of Done

- Formal training selects checkpoints only by validation.
- Full test completes the exact durable coverage and metrics audit.
- Phase documents and Git state are updated without committing large artifacts.
