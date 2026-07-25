# Next Task: NsDiff no-test train/validation loop implementation and launch confirmation

## Objective

Implement the real matched NsDiff train/validation loop for ETTm1 without
stock test access, then present the final launch protocol for explicit user
confirmation before starting any long run.

## Required work

1. Preserve the current `uv`/`.venv` environment: do not downgrade numpy,
   pandas, torch, or torchmetrics unless the user explicitly approves a
   separate environment rebuild.
2. Reuse the committed local-data loader layer in
   `tools/run_nsdiff_matched_336_192.py`; do not instantiate stock
   `torch_timeseries` loaders that create test objects or call `download()`.
3. Implement a controlled NsDiff train/validation loop that does not call
   `NsDiffForecast.run()`, because stock `run()` calls `_test()` after each
   epoch and again after best-checkpoint load.
4. Ensure checkpoint selection uses validation only. Proposed first selection
   metric: raw validation sample CRPS from the same 100-sample ensemble used
   for MSE, MAE, sample CRPS, CRPS_SUM, and PICP.
5. Add or extend tests/dry-runs proving:
   - no stock `_test()` call is reachable;
   - no test dataset/loader is instantiated;
   - no auto-download path is reachable;
   - train-only scaler and split hashes match the current smoke manifest;
   - raw prediction export shape is convertible to `(B,S,H,C)`.
6. Prepare the final ETTm1 launch package using
   `r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json` as the base:
   exact command, seed, samples, diffusion steps, epochs, patience, batch size,
   output root, identity hashes, GPU/time/disk budget, recovery/resume design,
   validation freeze rule, and fail-closed stop conditions.
7. Stop and ask the user for explicit confirmation before starting any long
   training, full validation sampling, full-test sampling, or test access.

## Current confirmed facts

- NsDiff local source is `/root/coding/NsDiff` at commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b` on clean `main`.
- The current `.venv` can import `NsDiffForecast`.
- `uv pip check` still reports incompatibilities involving `timesfm`,
  `torch-timeseries`, and `pytorchts`; do not force-resolve these by
  downgrading the active R3D stack.
- Four-dataset local loader smoke passed and is recorded in
  `r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`.
- ETTm1 protocol package is recorded in
  `r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`.

## Explicit paper boundary

Do not write, revise, review, compile, or rebuild anything under `paper/`.
Paper work begins only when the user explicitly requests it in the current
task.

## Authorization boundary

This next-task record does not itself authorize long training, full validation
sampling, full-test sampling, test access, remote execution, data
copying/symlinking, large-artifact relocation, or dependency downgrades. Stop
and ask before any such action.
