# D3U Weather-336-192 Recovery Launch

Date: `2026-07-15T08:14Z`

The user authorized moving the failed Weather run to a functioning backup GPU. Before launch, PyTorch `cuda:1` (RTX 4090) reported about 11.69 GiB free and passed a 7 GiB allocation/touch plus a finite 4096x4096 matrix multiplication.

The recovery uses a fresh output root and reuses only the normally completed, validation-selected condition checkpoint. Diffusion training starts from scratch. To fit the available memory without changing the effective training batch, it uses micro-batch 64 and gradient accumulation 2 (effective batch 128).

- PID/session: `46259`
- launch child PID: `46266`
- log: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/run_20260715T081440Z.log`
- output: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/`
- expected full-test rows: `10348`
- samples per row: `100`
- DPM-Solver steps: `20`
- code commit: `88b7b81`

At the launch audit, epoch 2 had completed and validation loss improved from `0.100794` to `0.072184`. No OOM or CUDA error was observed. The original failed output and checkpoints remain preserved and are not promoted.
