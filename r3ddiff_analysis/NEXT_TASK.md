# Next Task: Close ECL-336-192 q2048 Full R3D Scoring

## Objective

Complete and report the optimized, frozen ECL q2048 Full R3D calibration/scoring run without changing samples, checkpoint, calibration grid, seeds, or metric definitions.

## Read First

- `AGENTS.md`
- `r3ddiff_analysis/CURRENT_STATE.md`
- `r3ddiff_analysis/WORKSPACE_POLICY.md`
- `r3ddiff_analysis/ecl_192_frozen_evaluation_protocol.md`
- `r3ddiff_analysis/fast_scoring_validation.md`

Do not read the entire experiment log unless one of these files identifies a missing historical fact.

## Required Work

1. Run `.venv/bin/python tools/check_r3ddiff_workspace.py` and confirm execution is in the canonical artifact workspace.
2. Check whether the optimized scorer is still running.
3. If it is running, monitor it; do not start a duplicate scorer.
4. If it exited without complete outputs, inspect the failure and resume the exact frozen command using `--force_parts` and the compatible state file.
5. Verify the validation cache and test cache each contain 2048 complete parts.
6. Verify the state file contains all 56 compatible calibration rows.
7. Verify both CRPS-selected and CRPS_SUM-selected metrics files exist.
8. Report MSE, MAE, CRPS, CRPS_SUM, selected scales, point non-regression, and the `< 0.191` Stage A gate.
9. Keep q2048 labeled fixed-query, not paper-level.
10. Update `CURRENT_STATE.md`, replace this file with the next single-stage objective, append `experiment_log.md`, and commit lightweight results.

## Frozen Resume Command

```bash
.venv/bin/python -u tools/score_cached_r3ddiff_samples.py \
  --cache_dir r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full \
  --output_dir r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full \
  --sum_scales 0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0 \
  --residual_scales 0.25 0.5 0.75 1.0 1.25 1.5 2.0 \
  --select_metrics crps crps_sum \
  --chunk_size 8 \
  --force_parts
```

Do not launch this command if an equivalent scorer is already active.

## Decision Rules

- Stage A pass: Full R3D q2048 CRPS `< 0.191` and point MSE/MAE remain within 1% of the frozen PatchTST query baseline.
- Mixed result: CRPS and CRPS_SUM select different configurations or only one metric improves; report both configurations explicitly.
- Stage A warning: CRPS `>= 0.191`; stop expansion and report the negative result.
- Any missing coverage, incompatible state fingerprint, metric mismatch, test-driven tuning proposal, or cache corruption requires stopping and reporting.

## Not Authorized By This Task

- No new training.
- No new q2048 or full-test sampling.
- No matched No-Retrieval q2048 sampling until the Stage A result is reported and the user confirms.
- No 5069-query full-test.
- No large artifact moves, copies, compression, deletion, or symlink layout changes.

## Definition of Done

- `calibration_sweep_state.jsonl` has 56 compatible completed rows.
- `calibration_index.json` exists and references both selection metrics.
- Both final metrics files exist and are readable.
- The Stage A gate and evidence class are explicitly reported.
- State, next-task handoff, experiment log, and Git commit are complete.

