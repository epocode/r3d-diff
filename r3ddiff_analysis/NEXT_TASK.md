# Next Task: Matched NsDiff feasibility and protocol package

## Objective

Determine whether NsDiff can produce a protocol-matched raw 100-sample
ensemble for the frozen `seq_len=336`, `pred_len=192`, multivariate setting,
and prepare a reproducible execution protocol and resource estimate.

## Required work

1. Inspect only the locally available repository, notes, and existing
   artifacts first.
2. Resolve the expected NsDiff source/version, dataset support, checkpoint or
   training requirements, raw sample semantics, tensor shape, seed handling,
   and compatibility with MSE, MAE, sample CRPS, and CRPS_SUM.
3. Define train/validation/test boundaries, train-only normalization, test
   access timing, recovery identity, disk/GPU/time budgets, and stopping
   conditions.
4. Produce a GO/NO-GO feasibility report and an exact proposed command or
   runner design.
5. Before any download, long training, full-test sampling, or test access,
   present the complete protocol and resource envelope to the user for
   explicit confirmation.

## Explicit paper boundary

Do not write, revise, review, compile, or rebuild anything under `paper/`.
The stale manuscript PDF and pending result synchronization are informational
only. Paper work begins only when the user explicitly requests it in the
current task.

## Authorization boundary

This next-task record does not authorize external repository download,
baseline installation, training, sampling, test access, package installation,
remote execution, or large-artifact relocation.
