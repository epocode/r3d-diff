# Next Task: Matched D3U Weather-336-192 Reproduction

## Objective

Complete the running Weather `seq_len=336`, `pred_len=192` condition training, diffusion training, and full-test evaluation with 100 samples and 20 DPM-Solver steps.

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

## Required Work

1. Monitor PID/log and stop on shape, CUDA, leakage, manifest, or cache failure; never fall back to CPU.
2. Verify validation-selected condition and diffusion checkpoints.
3. Let the durable full-test finish or resume missing parts with the exact same command.
4. Verify full row/part coverage and independently aggregate all metrics.
5. Register only complete full-test values as formal matched comparison units.
6. Update state, next-task handoff, experiment log, lightweight result files, and Git commit.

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
