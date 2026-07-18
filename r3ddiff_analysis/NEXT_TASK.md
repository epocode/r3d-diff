# Next Task: Monitor And Verify ECL Stage B Full-Test

## Objective

Monitor the authorized ECL/Electricity `336/192` Stage B full-test through complete 5069-row durable sampling and validation-frozen streaming scoring, then independently verify coverage, metrics, query order, and the point-metric non-regression gate.

## Completed Primary Job

- Former wrapper PID `32272` and scorer PID `92991` exited normally.
- Log: `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/eval_full_4gpu_20260717T115924Z.log`.
- Output: `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/`.
- Monitor: `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/gpu_monitor.tsv`.
- Hardware: physical GPUs `0,1,2,3`, all RTX 2080 Ti.
- Primary completion time: `2026-07-18T01:58:00Z`.
- Durable sample coverage: `317/317` parts, 5069 rows.
- Primary selected metrics: MSE `0.147321`, MAE `0.241160`, CRPS `0.185989`, CRPS_SUM `0.122070`, PICP90 `0.739346`.

## Frozen Configuration

- Checkpoint SHA256: `21af4b593e28d0419a33f4e9270cd4fe0f205c1d61848264f29dc10fbd4900c0`.
- Complete test order: 5069 rows, `max_queries=0`, seed 2021, pair seed 2023.
- 100 samples, 20 steps, `start_t=30`, `x0_clip=3`.
- Four-GPU single-process denoiser DataParallel; query chunk 16, sample chunk 100.
- Calibration selection remains the frozen q2048 validation-only 8 by 7 grid. Both metrics previously selected `sum_scale=3.0`, `residual_scale=0.25`.

## Required Monitoring And Verification

1. [completed] Monitor wrapper/child state, pair-cache completion, durable part/row coverage, temperatures, free memory, thermal slowdown, and NVML health.
2. [completed] Require the safety monitor to stop rather than continue after any stop condition.
3. [primary check passed; independent order check pending] Require exactly 5069 ordered test rows and sample shape `(B,100,192,321)` across contiguous parts.
4. [completed] Reproduce the 56-row validation sweep using the frozen q2048 validation cache; do not select on full-test labels.
5. [pending] Independently aggregate MSE, MAE, sample CRPS, D3U-style CRPS_SUM, and PICP90.
6. [primary check passed; independent confirmation pending] Check sample-mean MSE/MAE against the frozen PatchTST query baseline with the 1% non-regression gate.

## Stop Conditions

- NVML query failure, CUDA error, or any CPU fallback.
- Any GPU reaches `83°C`, activates thermal slowdown, or falls below `1536 MiB` free memory.
- Checkpoint, pair seed, query order, part shape, validation cache, or calibration grid mismatch.
- Any need to overwrite, move, delete, compress, or symlink a large artifact.

## Definition Of Done

- Sampling completes 5069 ordered rows with 100 samples each without a stop violation.
- Validation-only scoring and selected full-test metrics complete.
- Independent aggregation and point non-regression checks agree.
- Lightweight result/state/log documentation is committed; large artifacts remain uncommitted.
