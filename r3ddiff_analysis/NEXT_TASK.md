# Next Task: Matched D3U ECL-336-192 Preflight

## Objective

Prepare and smoke-test the next authorized matched D3U baseline on ECL (`seq_len=336`, `pred_len=192`) without disturbing the independently running ECL q2048 No-Retrieval CPU scoring job.

## Authorization

On 2026-07-15 the user authorized the sequence ETTm1, Weather, ECL, and Traffic after each prior dataset passes its pipeline audit. ETTm1 and Weather are complete and verified. A new long formal ECL launch still requires the normal pre-launch GPU/resource check and must use a fresh dataset-specific output root.

## Frozen Protocol

- dataset: ECL / Electricity (`electricity.csv`, 321 channels)
- `seq_len=336`, `pred_len=192`, features `M`
- seed `2021`
- D3U dataset-specific condition and diffusion dimensions from the generalized matched runner
- 100 diffusion timesteps
- 100 samples, 20 DPM-Solver steps
- validation-only checkpoint selection
- metrics: sample-mean MSE/MAE, sample CRPS, D3U quantile CRPS, D3U-style CRPS_SUM, PICP90, sample standard deviation
- official D3U `96/192` numbers remain a separate protocol track

## Required Work

1. Confirm the ECL data path, channel dimensions, expected train/validation/test rows, and runner-generated manifest before launch.
2. Check both PyTorch-visible GPUs with real allocation/compute; do not rely solely on global NVML while failed physical GPU 2 remains unavailable.
3. Inspect memory requirements with a bounded smoke. Select micro-batch and gradient accumulation so the effective frozen train batch is preserved where possible.
4. Keep the existing ECL q2048 No-Retrieval scoring PID `9165` / child `43362` running and record its current state.
5. Use a fresh ECL D3U output root. Do not overwrite, move, or link Weather/ETTm1 artifacts.
6. Launch the formal run only after the smoke passes without CUDA, shape, split, or manifest errors.
7. Record PID, command, GPU, log, expected coverage, and code commit in state and experiment log.

## Stop Conditions

- Any test-label use for checkpoint or hyperparameter selection.
- CUDA failure or attempted CPU fallback.
- ECL architecture/dimension ambiguity that materially changes the official D3U dataset configuration.
- Interference with the existing ECL q2048 No-Retrieval scoring job.
- Any need to delete, move, compress, overwrite, or symlink large artifacts.

## Definition of Done

- ECL smoke passes training, validation, and one 100-sample test query.
- Formal ECL D3U run is either launched with a durable fresh cache and recorded PID/log, or a concrete stop condition is documented.
- State, handoff, experiment log, lightweight validation, and Git commit are complete.
