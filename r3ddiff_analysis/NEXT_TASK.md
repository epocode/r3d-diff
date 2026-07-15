# Next Task: Monitor and Close Matched D3U ECL-336-192

## Objective

Monitor the running ECL `seq_len=336`, `pred_len=192` D3U baseline through validation-selected condition/diffusion training and durable full-test evaluation, then independently verify and register the result.

## Authorization

The user explicitly approved implementation of the ECL formal-run plan. Long execution is authorized with the frozen protocol below. Do not broaden this authorization to a new R3D paper-level full-test or another baseline.

## Frozen Protocol

- dataset: ECL / Electricity (`electricity.csv`, 321 channels)
- `seq_len=336`, `pred_len=192`, features `M`
- seed `2021`
- SparseVQ condition: `d_model=512`, 8 heads, 2 layers, `d_ff=512`, two codebooks of size 256
- PatchDN diffusion: depth 2, denoising dimension 128
- train batch 4, gradient accumulation 1; test batch 1
- 100 diffusion timesteps
- 100 samples, 20 DPM-Solver steps
- validation-only checkpoint selection
- metrics: sample-mean MSE/MAE, sample CRPS, D3U quantile CRPS, D3U-style CRPS_SUM, PICP90, sample standard deviation
- official D3U `96/192` numbers remain a separate protocol track

## Running Inputs

- runner commit: `88b7b81`
- PID/session: `71935`; condition child at launch: `71940`
- command: `CONFIRM_LONG_D3U=1 DATASET=ECL GPU=0 PYTHON=.../.venv/bin/python OUTPUT_ROOT=.../d3u_matched_336_192/ECL bash scripts/r3ddiff/run_d3u_matched_336_192.sh`
- log: `r3ddiff_analysis/d3u_matched_336_192/ECL/run_20260715T104010Z.log`
- output: `r3ddiff_analysis/d3u_matched_336_192/ECL/`
- expected test rows/parts: `5069/5069`

## Required Work

1. Monitor wrapper/child PIDs, the ECL log, and direct PyTorch memory on `cuda:0`; global NVML remains unreliable because failed physical GPU 2 is unavailable.
2. Confirm condition and diffusion checkpoints are selected only by validation and both training phases exit normally.
3. Do not lower batch, switch GPU, or fall back to CPU after any CUDA failure without new user direction.
4. During full-test, confirm durable parts advance monotonically and each row has 100 samples.
5. At completion, verify contiguous parts `00000` through `05068`, exactly 5069 rows, manifest fingerprints, and independently recomputed metrics.
6. Register ECL D3U only after complete verification; preserve the R3D q2048 versus full-test evidence boundary.
7. Update state, handoff, experiment log, audits, and Git with lightweight files only.

## Stop Conditions

- Any test-label use for checkpoint or hyperparameter selection.
- CUDA failure, OOM, or attempted CPU fallback.
- Checkpoint fingerprint, manifest, row-count, part-contiguity, or sample-count mismatch.
- Baseline protocol ambiguity that changes the frozen architecture or evaluation.
- Any need to delete, move, compress, overwrite, or symlink large artifacts.

## Definition of Done

- Condition and diffusion training finish with validation-selected readable checkpoints.
- All 5069 durable full-test parts exist with 100 samples per row.
- Independent aggregation exactly reproduces final metrics.
- Result remains labeled matched local `336/192`, not official D3U `96/192`.
- State, experiment log, comparison registry, lightweight report, validation, and Git commit are complete.
