# Next Task: Real NsDiff validation-only loader smoke authorization

## Objective

Obtain explicit authorization for, then run if authorized, a dependency-contained
real NsDiff import/loader smoke that verifies local-data loading, split/scaler
identity, and validation-only raw export shape without download, training, or
test access.

## Required pre-authorization package

Before any package installation or environment change, present the user with:

1. Proposed environment method, such as a dedicated `.venv` or conda env for
   `/root/coding/NsDiff`, with no changes to the existing R3D `.venv` unless
   explicitly approved.
2. Dependency source and expected installs from
   `/root/coding/NsDiff/requirements.txt`; no network download starts until
   the user confirms.
3. Dataset policy: use existing local files under `/root/coding/dataset`;
   do not auto-download, copy, move, or symlink data.
4. Output root for tiny validation-only smoke artifacts.
5. Resource budget: CPU/GPU use, wall time, and disk cap.
6. Stop conditions: any attempted test loader construction/iteration,
   auto-download, split/scaler mismatch, dependency failure, CUDA/NVML error,
   or shape mismatch.

## If authorized

1. Install or activate the approved isolated environment.
2. Import NsDiff and `torch_timeseries` from the approved environment.
3. Verify dataset class mapping for ETTm1, Weather, ECL/Electricity, and
   Traffic using local files only.
4. Instantiate train/validation-only loaders or a guarded equivalent that
   proves `test_access=forbidden`.
5. Verify scaler fit is train-only or fail closed if this cannot be proven.
6. Run at most a tiny validation-only forward/export shape smoke if feasible;
   do not train.
7. Update the GO/NO-GO report for formal train/validation freeze.

## Explicit paper boundary

Do not write, revise, review, compile, or rebuild anything under `paper/`.
Paper work begins only when the user explicitly requests it in the current
task.

## Authorization boundary

This next-task record does not itself authorize package installation, network
download, data copying/symlinking, long training, full validation sampling,
full-test sampling, test access, remote execution, or large-artifact
relocation. Stop and ask before any such action.
