# Next Task: Matched D3U Weather-336-192 Reproduction

## Objective

Recover the blocked Weather `seq_len=336`, `pred_len=192` run only after physical GPU 2 is healthy again or the user explicitly selects a different GPU/restart policy.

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

## Running Inputs

- runner commit: `7633f48`
- PID: `37509`
- command: `CONFIRM_LONG_D3U=1 GPU=2 bash scripts/r3ddiff/run_d3u_weather_336_192.sh`
- log: `r3ddiff_analysis/d3u_matched_336_192/Weather/run_20260715T073909Z.log`
- output: `r3ddiff_analysis/d3u_matched_336_192/Weather/`
- expected test rows: `10348`

## Blocking Fact

- Physical GPU 2 disappeared from CUDA/NVML during diffusion epoch 11 validation.
- `nvidia-smi` reports `Unknown Error` for its device handle.
- PyTorch device count dropped from 3 to 2.
- The failed validation read a corrupted timestep index `1024023209` where the valid range is 0--99.
- No formal Weather test part exists, so no test result was observed.
- Existing condition/diffusion checkpoints are preserved and were not overwritten.

## Required Work

1. Recheck `nvidia-smi`, PyTorch CUDA device count, and the existing ECL GPU 1 job before any restart.
2. Obtain user direction before selecting another GPU or restarting after the CUDA failure.
3. Do not use the epoch-10 diffusion checkpoint as a completed formal run without an explicit recovery decision.
4. If restarting from scratch, use a new output root unless the user explicitly authorizes overwriting the incomplete Weather artifacts.
5. If implementing training resume, document that the official checkpoint lacks optimizer/epoch state and treat any optimizer reset as a protocol change.
6. After a clean validation-selected training completion, run the frozen durable full-test and verify coverage independently.
7. Register only complete full-test values and update state, handoff, experiment log, and Git.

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
