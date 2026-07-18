# Next Task: Traffic Untouched-Holdout and Fairness Audit

## Objective

Determine whether the user-selected sequential plan is protocol-feasible before any long job starts: develop/freeze a better Traffic model using the current split as diagnostic-only evidence, then run a separately retrained paper-level experiment against a prospectively frozen untouched temporal holdout.

This is a planning-only, read-only stage. It does not authorize training, sampling, downloading new data, or changing any stored split/artifact.

## Required Audit

1. Reconstruct the timestamp coverage and exact train/validation/test boundaries of the current Traffic source without rewriting archives.
2. Inventory which timestamps, rows, aggregate metrics, checkpoints, sampling recipes, and baseline results have already influenced development.
3. Decide whether any contiguous period in the locally available data is genuinely untouched at the project level. Seeing aggregate outcomes for a period counts as exposure.
4. If an untouched period exists, propose exact prospective train/validation/test boundaries and freeze rules. If none exists, identify the minimum fresh temporal extension needed and issue a formal-stage `NO-GO` until it is supplied.
5. Enumerate all R3D/backbone/baseline retraining and reevaluation required for changed-split fairness; no paper value or current-split result may be counted as protocol-matched.
6. Estimate memory, disk, GPU-hours, runtime, thermal monitoring, durable recovery, and independent-log/PID requirements for both the diagnostic-development run and the later formal run.
7. Audit `tools/train_r3ddiff_v0.py` for test-free model selection, durable resume, atomic output, cache identity, CUDA fail-closed behavior, and four-RTX-2080-Ti feasibility. Record required hardening, but do not implement or launch it in this stage.

## Evidence Boundary

- The existing Traffic split, power-2 recipe, q32/q64 caches, and any complete-test expansion are permanently diagnostic/development-seen.
- A diagnostic checkpoint may guide a prospectively frozen architecture or hyperparameter choice, but it may not be presented as the formal checkpoint.
- The formal checkpoint and every protocol-matched baseline must be trained/selected without access to the new test outcomes.
- Formal stage 2 may begin only after diagnostic stage 1 is completed and accepted, as the user requested.

## Prohibited In This Stage

- Do not launch R3D training, full-test sampling, or any baseline job.
- Do not download a fresh Traffic extension.
- Do not create, rewrite, move, delete, compress, overwrite, or symlink large artifacts.
- Do not modify existing memory-bank arrays or split files.
- Do not fall back to CPU after any CUDA issue.
- Do not relabel current-split evidence as paper-level.

## Definition Of Done

- A lightweight audit report gives an explicit untouched-data `GO` or `NO-GO`, exact evidence boundaries, required reruns, and resource estimates.
- `CURRENT_STATE.md` records the verified conclusion and confirms that no long job ran.
- `NEXT_TASK.md` advances to exactly one safe objective: either diagnostic-training hardening/freeze (when the later formal route remains feasible) or resolution of the missing untouched-data blocker.
- `experiment_log.md` receives commands, verified facts, negative findings, and the no-execution boundary.
- Necessary lightweight checks pass and only small reports/metrics/docs are committed.
