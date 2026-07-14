# R3D-Diff Current State

Updated: `2026-07-14T11:05Z`

这是新 task 的权威状态入口。完整历史保存在 `experiment_log.md`，但默认不要求通读。

## Repository State

- Canonical artifact workspace: `/root/coding/Time-Series-Library`
- Main branch: `main`
- Authoritative commit before this status update: `6d49598` (`Add durable R3D task handoff structure`)
- `main` is two commits ahead of `origin/main` before this status update.
- Linked Codex worktrees do not contain ignored memory/sample/checkpoint artifacts unless explicitly provisioned.

## Current Stage

Stage A ECL/Electricity `seq_len=336`, `pred_len=192`, q2048 frozen Full R3D scoring.

Sampling is complete. The current job performs validation-only calibration selection on the existing q2048 sample-part cache, then computes complete test metrics only for the validation-selected configuration(s).

This remains fixed-query evidence. It is not paper-level full-test evidence.

## Running Job Snapshot

- Process at update time: PID `470085`
- Process is detached with `nohup` and `setsid`: PPID `1`, no controlling TTY, stdin `/dev/null`.
- Log: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/score_force_parts_20260714T110428Z.log`
- Command family: `tools/score_cached_r3ddiff_samples.py --force_parts`; list-valued CLI arguments are passed as quoted strings, as required by the current argparse interface.
- Frozen grid: 8 `sum_scale` values x 7 `residual_scale` values = 56 combinations
- Validation coverage: `2048/2048` sample parts available
- Test coverage: `2048/2048` sample parts available
- Progress observed after detached restart: `part_00009` of 2048 validation parts; first log progress was `5/2048`, ETA approximately `3h31m`.
- Expected state file: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/calibration_sweep_state.jsonl`
- Expected final outputs:
  - `.../calibration_index.json`
  - `.../sum_decomp_crps/calibration_metrics.txt`
  - `.../sum_decomp_crps_sum/calibration_metrics.txt`

Always verify the process and output files rather than trusting this PID snapshot:

```bash
.venv/bin/python tools/check_r3ddiff_workspace.py
ps -eo pid,stat,etime,%cpu,%mem,rss,cmd | rg '[s]core_cached_r3ddiff_samples.py.*--force_parts'
tail -f r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/score_force_parts_20260714T110428Z.log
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

### Current 336/192 readiness

- ETTm1: paper-level R3D row exists; CRPS loses to matched local MMPD, CRPS_SUM wins.
- Weather: q2048 fixed-query; CRPS remains above the MMPD paper-average target.
- ECL: q512 fixed-query is promising; q2048 scoring is running.
- Traffic: diagnostic evidence only.
- Formal matched probability comparison rate remains `1/2 = 50%`, below the predeclared 60% gate.
- Matched D3U and SimDiff results remain missing.

Primary report: `main_table_336_192.md`.

## Current Risks

1. q512/q2048 are fixed-query subsets and have been observed during development; they cannot be presented as untouched paper-level test results.
2. ECL q2048 calibration must remain validation-only and use the frozen grid.
3. MMPD Electricity `0.191` is currently a paper-average target, not yet a fully protocol-matched local baseline.
4. Full R3D must beat No-Retrieval under equal calibration budget before retrieval can remain a core performance contribution.
5. Large ignored artifacts exist only in the canonical artifact workspace by default.

## Decision Gate

- If frozen q2048 Full R3D CRPS is `< 0.191`, record Stage A as a stability pass and request confirmation before matched q2048 No-Retrieval sampling/scoring.
- If CRPS is `>= 0.191`, record a regression warning, do not claim an ECL baseline win, and do not automatically launch full-test.
- Regardless of Stage A outcome, do not launch the 5069-query paper-level full-test without separate user confirmation.

The exact next-stage checklist is in `NEXT_TASK.md`.
