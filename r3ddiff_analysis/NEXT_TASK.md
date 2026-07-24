# Next Task: NsDiff no-test adapter smoke package

## Objective

After explicit user authorization, implement and verify the first
validation-only NsDiff adapter smoke package without download, long training,
full-test sampling, or test access.

## Required work

1. Confirm the authorization boundary before starting: dependency installation,
   local dataset exposure method, output root, GPU/time/disk budget, and stop
   conditions.
2. Build a minimal matched NsDiff runner/exporter skeleton that treats
   `/root/coding/NsDiff@dd7b97a` as the source identity, disables stock
   train-time `_test()` access, and records source/config/environment hashes.
3. Use local R3D-Diff dataset files only; do not let NsDiff auto-download
   datasets. Verify dataset mapping for ETTm1, Weather, ECL/Electricity, and
   Traffic before any formal run.
4. Run only import, loader, split/scaler, shape, and tiny validation-export
   smoke checks. The smoke must keep `test_access=forbidden` and prove that a
   raw `(B,S,192,C)` ensemble plus `(B,192,C)` target can be scored by the
   existing R3D-Diff metrics.
5. Produce a GO/NO-GO report for subsequent formal train/validation freeze.

## Explicit paper boundary

Do not write, revise, review, compile, or rebuild anything under `paper/`.
Paper work begins only when the user explicitly requests it in the current
task.

## Authorization boundary

This next-task record does not itself authorize external repository download,
package installation, data copying/symlinking, long training, full validation
sampling, full-test sampling, test access, remote execution, or large-artifact
relocation. Stop and ask before any such action.
