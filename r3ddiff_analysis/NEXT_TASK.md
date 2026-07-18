# Next Task: Resolve the Traffic Fresh-Data Blocker

## Objective

Resolve exactly one external blocker before any Traffic long job: either supply/authorize a genuine consecutive temporal extension for the same 862 sensors, or keep Traffic diagnostic-only and exclude it from the formal main table.

The selected recommended protocol requires 5,264 hourly rows immediately following `2018-07-02 01:00`: 1,756 hours for prospective validation and 3,508 hours for a sealed untouched test. A 3,508-hour full-test-only extension is a weaker alternative, not the selected design. This is a decision/intake stage, not a training or sampling stage.

## Accepted Resolution Paths

1. **Supply a local extension (recommended for keeping Traffic formal):** provide the exact local path to a CSV containing the existing history plus at least 5,264 new consecutive hours, or a new-hours-only CSV with the same 862 sensor columns and ordering.
2. **Explicitly authorize a named source acquisition:** identify the source and scope. Acquisition must be handled in a later dedicated stage; this task does not silently browse for or download data.
3. **Diagnostic-only exclusion:** confirm that no fresh extension will be supplied; Traffic remains development evidence and the next task moves to one remaining protocol-matched main-baseline gap.

## Intake Checks If Data Is Supplied

- Read-only hash, size, schema, column-order, units, timestamp frequency, gap, duplicate, and overlap checks.
- Exact continuity from `2018-07-02 02:00` and at least 5,264 new hours through `2019-02-06 09:00`.
- Evidence that the source is not the byte-identical local backup.
- A lightweight sealed manifest for prospective boundaries; no test metric or target-distribution inspection.
- Confirmation that architecture/hyperparameters, selection budget, 100 samples, metrics, and baseline scope will be frozen before test unsealing.

## Prohibited In This Stage

- Do not start diagnostic/full training, sampling, calibration, or any baseline run.
- Do not run the current unsafe `tools/train_r3ddiff_v0.py` full command.
- Do not download data without an explicitly named source and a later execution stage.
- Do not rewrite, append to, move, delete, compress, overwrite, or symlink existing Traffic artifacts.
- Do not inspect or use prospective test outcomes for selection.
- Do not fall back to CPU after CUDA failure.

## Definition Of Done

- One accepted resolution path is explicitly recorded.
- If data is supplied, its lightweight continuity/schema manifest passes and `NEXT_TASK.md` advances to diagnostic-trainer hardening and bounded preflight.
- If acquisition is authorized, `NEXT_TASK.md` becomes one source-specific acquisition/integrity task with no training mixed into it.
- If Traffic is excluded, `NEXT_TASK.md` advances to one remaining protocol-matched main-baseline gap.
- State/log updates and lightweight checks are committed; no long job or large artifact is created in this stage.
