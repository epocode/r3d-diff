# R3D-Diff Current State

Updated: `2026-07-14T15:38Z`

这是新 task 的权威状态入口。完整历史保存在 `experiment_log.md`，但默认不要求通读。

## Repository State

- Canonical artifact workspace: `/root/coding/Time-Series-Library`
- Main branch: `main`
- Authoritative commit before this stage-close update: `a4db950` (`Record detached ECL scoring recovery`)
- `main` is three commits ahead of `origin/main` before this stage-close update.
- Linked Codex worktrees do not contain ignored memory/sample/checkpoint artifacts unless explicitly provisioned.

## Current Stage

Stage A ECL/Electricity `seq_len=336`, `pred_len=192`, q2048 frozen Full R3D scoring is complete.

Sampling, validation-only calibration selection, and selected-configuration test scoring are complete. Both selection metrics chose `sum_scale=3.0`, `residual_scale=0.25`.

This remains fixed-query evidence. It is not paper-level full-test evidence.

## Completed Job Snapshot

- Detached recovery PID `470085` exited normally after producing all required outputs.
- Log: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/score_force_parts_20260714T110428Z.log`
- Command family: `tools/score_cached_r3ddiff_samples.py --force_parts`; list-valued CLI arguments were passed as quoted strings, as required by the current argparse interface.
- Frozen grid: 8 `sum_scale` values x 7 `residual_scale` values = 56 combinations
- Validation coverage: `2048/2048` sample parts available
- Test coverage: `2048/2048` sample parts available
- Calibration state has 56 unique compatible rows, each with `num_rows=2048`.
- Final outputs:
  - `.../calibration_index.json`
  - `.../sum_decomp_crps/calibration_metrics.txt`
  - `.../sum_decomp_crps_sum/calibration_metrics.txt`

Verification commands:

```bash
.venv/bin/python tools/check_r3ddiff_workspace.py
wc -l r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/calibration_sweep_state.jsonl
ls -l r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/{calibration_index.json,sum_decomp_crps/calibration_metrics.txt,sum_decomp_crps_sum/calibration_metrics.txt}
```

The previous PID `408449` exited before writing sweep state. Its cache boundary near `part_00622` was checked and was readable; no OOM, segfault, or kernel kill was found. The likely cause was loss of the owning Codex PTY. Because sweep rows are written only after the shared validation traversal completes, that partial validation work was not resumable.

## Completed Evidence

### OOF residual-risk audit

- ETTm1-336-192 four-fold cross-fitting and OOF residual bank are complete.
- OOF train residuals are wider than in-sample residuals.
- Naive retrieval remains harmful; test history-similarity/residual-consistency Spearman is negative.
- This supports conservative shrink and retrieval-uncertainty framing, not a strong learned reliability-gate claim.

Primary report: `residual_bank_risk_ettm1_336_192_oof_compare.md`.

### ECL q512 paired pilot

| Model | MSE | MAE | CRPS | CRPS_SUM |
| --- | ---: | ---: | ---: | ---: |
| Full R3D | 0.147600 | 0.241142 | 0.187019 | 0.127031 |
| No-Retrieval residual diffusion | 0.153297 | 0.247084 | 0.191800 | 0.131613 |

Full R3D wins all four q512 pilot metrics, but q512 is fixed-query evidence only.

### ECL q2048 frozen Full R3D

| MSE | MAE | CRPS | CRPS_SUM | Selected sum/residual scales |
| ---: | ---: | ---: | ---: | --- |
| 0.148496 | 0.241843 | 0.186631 | 0.123979 | 3.0 / 0.25 |

The frozen query backbone has MSE `0.154789` and MAE `0.247953`; both point metrics improve, so the 1% non-regression gate passes. CRPS is below `0.191`, so Stage A passes. This remains fixed-query evidence. Primary report: `ecl_192_q2048_full_r3d_result.md`.

### Current 336/192 readiness

- ETTm1: paper-level R3D row exists; CRPS loses to matched local MMPD, CRPS_SUM wins.
- Weather: q2048 fixed-query; CRPS remains above the MMPD paper-average target.
- ECL: q2048 fixed-query Stage A passed; matched q2048 No-Retrieval and paper-level full-test evidence remain missing.
- Traffic: diagnostic evidence only.
- Formal matched probability comparison rate remains `1/2 = 50%`, below the predeclared 60% gate.
- Matched D3U and SimDiff results remain missing.

Primary report: `main_table_336_192.md`.

## Current Risks

1. q512/q2048 are fixed-query subsets and have been observed during development; they cannot be presented as untouched paper-level test results.
2. The matched q2048 No-Retrieval comparison must receive the same validation-only 56-combination calibration budget.
3. MMPD Electricity `0.191` is currently a paper-average target, not yet a fully protocol-matched local baseline.
4. Full R3D must beat No-Retrieval under equal calibration budget before retrieval can remain a core performance contribution.
5. Large ignored artifacts exist only in the canonical artifact workspace by default.

## Decision Gate

- Frozen q2048 Full R3D CRPS is `0.186631 < 0.191`; Stage A is a stability pass.
- The user authorized proceeding to the next stage on 2026-07-14. The next single stage is matched q2048 No-Retrieval sampling/scoring with the existing checkpoint and equal calibration budget.
- Regardless of Stage A outcome, do not launch the 5069-query paper-level full-test without separate user confirmation.

The exact next-stage checklist is in `NEXT_TASK.md`.
