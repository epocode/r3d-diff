# Next Task: NsDiff local-data no-test runner and launch protocol

## Objective

Implement a local-data, no-download, no-test NsDiff train/validation wrapper
and prepare the complete formal train/test launch protocol for user
confirmation.

## Required work

1. Preserve the current uv environment: do not downgrade numpy, pandas, torch,
   or torchmetrics unless the user explicitly approves a separate environment
   rebuild.
2. Add local dataset adapters for ETTm1, Weather, ECL/Electricity, and Traffic
   that read existing files under `/root/coding/dataset` and never call
   `download()`.
3. Add train/validation-only loader construction. Do not instantiate
   `test_dataset` or `test_loader` during training, checkpoint selection, or
   validation freeze.
4. Patch or wrap NsDiff so stock train-time `_test()` calls are unreachable.
5. Verify train-only scaler fit, split boundaries, tensor shapes, and
   `test_access=forbidden` with unit tests and tiny no-training loader checks.
6. Prepare a formal one-dataset launch package, preferably ETTm1 first,
   including:
   - exact command;
   - seed, samples, diffusion steps, epochs, patience, batch size;
   - output root and identity hashes;
   - GPU/time/disk budget;
   - recovery/resume design;
   - validation freeze rule;
   - separate test-access request;
   - fail-closed stop conditions.
7. Stop and ask the user for explicit confirmation before starting any long
   training, full validation sampling, full-test sampling, or test access.

## Current environment facts

The current `uv`/`.venv` can import NsDiff after the dependency install
recorded in
`r3ddiff_analysis/nsdiff_uv_dependency_install_2026-07-25.md`.
`uv pip check` still reports incompatibilities involving `timesfm`,
`torch-timeseries`, and `pytorchts`; do not force-resolve these by downgrading
the active R3D stack.

## Explicit paper boundary

Do not write, revise, review, compile, or rebuild anything under `paper/`.
Paper work begins only when the user explicitly requests it in the current
task.

## Authorization boundary

This next-task record does not itself authorize long training, full validation
sampling, full-test sampling, test access, remote execution, data
copying/symlinking, large-artifact relocation, or dependency downgrades. Stop
and ask before any such action.
