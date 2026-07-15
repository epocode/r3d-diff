# Next Task: Matched D3U Weather-336-192 Reproduction

## Objective

Run a full pipeline smoke for Weather at `seq_len=336`, `pred_len=192`; if it passes, launch the already authorized formal condition training, diffusion training, and full-test evaluation with 100 samples and 20 DPM-Solver steps.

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

## Required Work

1. Add or verify the generic matched D3U wrapper reproduces the completed ETTm1 setting exactly and encodes the official Weather model dimensions.
2. Run lightweight tests, syntax checks, CUDA check, and a two-batch/one-query Weather smoke on GPU 2.
3. Stop on shape, CUDA, leakage, manifest, or cache failure; never fall back to CPU.
4. If smoke passes, launch with `setsid`/`nohup`, stdin `/dev/null`, independent log, confirmation gate, and durable metric parts.
5. Record PID, log, command, checkpoints, manifest, and progress in current state.
6. On completion, verify full row/part coverage and independently aggregate all metrics.
7. Register only complete full-test values as formal matched comparison units.
8. Update state, next-task handoff, experiment log, lightweight result files, and Git commit.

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
