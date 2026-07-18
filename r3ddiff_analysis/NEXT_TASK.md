# Next Task: Traffic Paper-Level Protocol Disposition

## Objective

Record one explicit governance decision for Traffic-336-192 after the feasibility audit found the current R3D checkpoint/power-2 recipe resource-feasible but test-guided and therefore ineligible for paper-level promotion under the frozen split.

This is a decision-only stage. Do not launch sampling, training, downloads, or split reconstruction.

## Decision Required

Choose exactly one path:

1. **Diagnostic-only exclusion (recommended):** keep all existing Traffic R3D results as diagnostic/development evidence, do not run the prepared complete-test command, and exclude Traffic R3D from the paper-level main table under the current split.
2. **New untouched protocol design:** authorize a separate planning stage to define a prospectively frozen temporal holdout/retraining protocol that has not been used for Traffic model, noise, or scale selection. The plan must quantify changed-split fairness, baseline rerun requirements, compute/storage cost, and what prior Traffic evidence must be relabeled.

The existing power-2 complete test may never be retroactively labeled untouched or paper-level.

## Evidence To Use

- `r3ddiff_analysis/traffic_192_full_feasibility.md`;
- the `2026-07-10` Traffic power-2 experiment-log entry;
- commit `2ee398e`, which froze the staged protocol on `2026-07-12`;
- current q32/q64 test exposure and checkpoint provenance;
- the frozen main-table and comparison-unit rules in `AGENTS.md`.

## Prohibited In This Stage

- Do not run `scripts/r3ddiff/eval_traffic_192_full_4gpu.sh`.
- Do not set `ACK_TRAFFIC_PROTOCOL_LIMITATION=1`.
- Do not redefine train/validation/test boundaries before explicit authorization.
- Do not delete, move, compress, overwrite, or symlink existing Traffic artifacts.
- Do not relabel diagnostic or development-seen results as formal comparison units.

## Definition Of Done

- The user-selected disposition is recorded in `CURRENT_STATE.md` and `experiment_log.md`.
- If diagnostic-only exclusion is selected, `NEXT_TASK.md` advances to one remaining protocol-matched main-baseline gap.
- If a new untouched protocol is selected, `NEXT_TASK.md` becomes a planning-only holdout/fairness audit with no execution authorization.
- Lightweight documentation changes are committed; no long job or large artifact is created.
