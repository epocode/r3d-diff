# Next Task: Matched D3U Traffic-336-192 Preflight

## Objective

Assess whether the final selected D3U dataset, Traffic (`seq_len=336`, `pred_len=192`), can run safely on the available GPU resources and estimate formal runtime before any long launch.

## Authorization Boundary

The earlier selected-dataset sequence includes Traffic after ETTm1, Weather, and ECL. This next stage is preflight only: inspect configuration, run a bounded smoke/throughput benchmark if safe, and report memory/runtime. Do not launch the long formal Traffic run without confirming the preflight result with the user.

## Frozen Protocol

- dataset: Traffic (`traffic.csv`, 862 channels)
- `seq_len=336`, `pred_len=192`, features `M`
- seed `2021`
- D3U dataset-specific architecture from the generalized matched runner
- 100 diffusion timesteps
- 100 samples, 20 DPM-Solver steps
- validation-only checkpoint selection
- metrics: MSE, MAE, sample CRPS, D3U quantile CRPS, D3U-style CRPS_SUM, PICP90, sample standard deviation

## Required Work

1. Check current PyTorch-visible GPUs with real allocation/compute; global NVML may remain unreliable.
2. Confirm Traffic data path, 862-channel dimensions, train/validation/test rows, and expected durable parts.
3. Run an isolated smoke using a fresh temporary output only if current free memory is adequate.
4. Measure peak incremental memory and steady condition/diffusion/test throughput.
5. Recommend train/test batch and gradient accumulation while preserving the frozen effective batch where possible.
6. Report expected runtime and explicit OOM/stop thresholds; do not start formal execution.

## Stop Conditions

- CUDA failure or attempted CPU fallback.
- Dataset/architecture ambiguity affecting protocol fairness.
- Any need to overwrite, move, delete, compress, or symlink large artifacts.
- Insufficient GPU memory for a bounded smoke.

## Definition of Done

- Traffic memory feasibility and runtime are supported by measured evidence.
- A safe formal configuration and GPU choice are specified, or the run is documented as infeasible.
- No formal long run is launched in this stage.
