# Next Task: Decide Weather Compile-TF32 Full Frozen-Test Launch

## Objective

Obtain explicit user approval or rejection for implementing and launching the
Weather full raw-100 frozen test with the validation-selected compile-TF32
two-worker backend.

## Frozen Boundary

- Label: `RATD_adapter_reproduction`, not faithful official RATD.
- Protocol: Weather `336/192/M`, raw `100`, 50 steps, seed `2021`.
- Epoch `1` checkpoint SHA256:
  `f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`.
- Selected backend: `compile_tf32`, two independent single-GPU processes,
  batch 4/chunk 50 per worker, no AMP or calibration.
- Validation gate: speedup `2.5275x`; maximum relative MSE/MAE/CRPS/CRPS_SUM
  delta `0.006612%`, passing frozen `1.52x / 1%` thresholds.
- Full test: `10348` queries split into two contiguous 5174-query shards;
  projected `28.87 h`, hard `48 h`; expected about `16 GiB`, hard `24 GiB`.
- Backend freeze:
  `r3ddiff_analysis/ratd_weather_inference_backend_freeze_2026-08-07.json`.

## Required Work

1. Wait for explicit full-test approval; the acceleration freeze alone does
   not authorize test.
2. If approved, implement a resumable two-worker frozen-test orchestrator that
   compiles locally per GPU, writes immutable worker part caches, preserves
   exact global test query IDs/order, and streams both caches for one final raw
   ensemble score without copying sample arrays.
3. Reverify validation/backend freezes, checkpoint/data/scaler/train-only
   references, runner identities, GPUs, disk, exclusivity, and QQ before test
   access.
4. Run a no-test/lightweight orchestration check, then launch with a new run
   root and exact QQ PID/start/status/completion bindings.
5. Fail closed on CUDA/NVML/non-finite/identity/resource errors; do not change
   the frozen backend or protocol.

## Boundary

Do not access test or launch without approval, use `nn.DataParallel`, rerun
validation gates, enable AMP, calibrate, change steps/samples/checkpoint/
retrieval, use CPU fallback, retry Traffic, resume ECL, move/delete large
artifacts, or touch `paper/`.
