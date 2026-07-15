# Next Task: Monitor and Close Matched D3U Weather-336-192 Recovery

## Objective

Monitor the authorized Weather `seq_len=336`, `pred_len=192` recovery on the healthy backup GPU through validation-selected training and durable full-test evaluation, then independently verify and register the result.

## Authorization

On 2026-07-15 the user authorized the recommended sequence: first ETTm1, then continue the remaining selected Weather, ECL, and Traffic datasets after each prior dataset passes its pipeline audit. ETTm1 is complete and passed.

## Frozen Protocol

- dataset: Weather (`weather.csv`, 21 channels)
- `seq_len=336`, `pred_len=192`, features `M`
- seed `2021`
- SparseVQ condition model: `d_model=256`, 8 heads, 2 layers
- PatchDN diffusion: depth 1, `d_model_d=256`
- 100 diffusion timesteps
- 100 samples, 20 DPM-Solver steps
- validation-only checkpoint selection
- metrics: sample-mean MSE/MAE, sample CRPS, D3U quantile CRPS, D3U-style CRPS_SUM, PICP90, sample standard deviation
- official D3U `96/192` numbers remain a separate protocol track
- resource-only adaptation: micro-batch 64 with gradient accumulation 2, preserving effective train batch 128

## Running Inputs

- runner commit: `88b7b81`
- PID/session: `46259`; launch child PID: `46266`
- command: `CONFIRM_LONG_D3U=1 GPU=1 OUTPUT_ROOT=.../Weather_attempt2 TRAIN_BATCH_SIZE_OVERRIDE=64 GRADIENT_ACCUMULATION_STEPS=2 CONDITION_CHECKPOINT_OVERRIDE=.../Weather/.../checkpoint.pth bash scripts/r3ddiff/run_d3u_weather_336_192.sh`
- log: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/run_20260715T081440Z.log`
- output: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/`
- expected test rows: `10348`

## Recovery Boundary

- Physical GPU 2 disappeared from CUDA/NVML during diffusion epoch 11 validation.
- `nvidia-smi` reports `Unknown Error` for its device handle.
- PyTorch device count dropped from 3 to 2.
- The failed validation read a corrupted timestep index `1024023209` where the valid range is 0--99.
- No formal Weather test part exists, so no test result was observed.
- Existing condition/diffusion checkpoints are preserved and were not overwritten.
- The user explicitly authorized moving the task to another healthy GPU.
- Before launch, `cuda:1` had about 11.69 GiB free and passed a 7 GiB real allocation/touch and finite 4096x4096 matrix multiplication.
- The normally completed condition checkpoint is reused by immutable path/hash; diffusion training starts fresh under `Weather_attempt2`.

## Required Work

1. Monitor PID `46259`, its child, the recovery log, and `cuda:1`; do not use global NVML success as the only health signal because failed physical GPU 2 still breaks global NVML initialization.
2. Do not use the first attempt's epoch-10 diffusion checkpoint as a completed formal run.
3. Confirm clean validation-selected diffusion training completion before accepting full-test evaluation.
4. Verify all expected durable parts, exactly `10348` rows, and 100 samples per row independently.
5. Recompute metrics from durable parts and verify manifest checkpoint fingerprints.
6. Register only complete full-test values and update state, handoff, experiment log, and Git.

## Stop Conditions

- Any use of test labels for checkpoint or hyperparameter selection.
- CUDA failure or attempted CPU fallback.
- Official-script ambiguity that changes the Weather architecture materially.
- Checkpoint fingerprint, manifest, row-count, or cache mismatch.
- Any need to delete, move, compress, overwrite, or symlink large artifacts.

## Definition of Done

- Weather condition and diffusion checkpoints are validation-selected and readable.
- Every full-test durable part exists with 100 samples.
- Final metrics reproduce from parts and are registered at the correct evidence class.
- Result remains labeled matched local `336/192`, not official D3U `96/192` reproduction.
- State, handoff, experiment log, and Git commit are complete.
