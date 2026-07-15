# R3D-Diff Current State

Updated: `2026-07-15T06:58Z`

这是新 task 的权威状态入口。完整历史保存在 `experiment_log.md`，但默认不要求通读。

## Repository State

- Canonical artifact workspace: `/root/coding/Time-Series-Library`
- Main branch: `main`
- Authoritative D3U execution commit: `dc52d6f` (`Add durable matched D3U evaluation`)
- `main` is seven commits ahead of `origin/main` before this running-state update.
- Linked Codex worktrees do not contain ignored memory/sample/checkpoint artifacts unless explicitly provisioned.

## Current Stage

Matched local D3U reproduction for ETTm1 at `seq_len=336`, `pred_len=192` is running after explicit user authorization on 2026-07-15.

This is the first dataset in the selected ETTm1, Weather, ECL, Traffic D3U baseline sequence. It trains the SparseVQ condition model and D3U residual diffusion using validation-only early stopping, then evaluates all 11329 test queries with 100 samples and 20 DPM-Solver steps. MSE, MAE, sample CRPS, and D3U-style CRPS_SUM are accumulated into durable per-batch metric states.

The official D3U paper track uses `seq_len=96`; it remains separately labeled and is not mixed with this matched `336/192` result.

## Running Job Snapshots

### D3U ETTm1-336-192

- Detached wrapper PID: `30599`; PPID `1`; session/process group `30599`; stdin `/dev/null`.
- Current child at snapshot: PID `31323`, PatchDN diffusion training.
- GPU: physical GPU `2` (RTX 4090); CUDA tensor allocation passed before launch.
- Command: `CONFIRM_LONG_D3U=1 GPU=2 bash scripts/r3ddiff/run_d3u_ettm1_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/ETTm1/run_20260715T065737Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/ETTm1/`.
- Progress at snapshot: condition training early-stopped after epoch 8 with best validation loss `0.486224` at epoch 5; diffusion epoch 2 completed with best validation loss `0.061163`.
- Smoke coverage before launch: 2 condition train batches, 1 condition validation batch, 2 diffusion train batches, 1 diffusion validation batch, and 1 test query with 100 samples x 20 DPM-Solver steps.
- Durable evaluation fixes per-batch seeds as `2021 + batch_index`, fingerprints both checkpoints, rejects incompatible manifests, and atomically writes mergeable metric totals.

### Existing ECL q2048 No-Retrieval job

- Detached wrapper PID: `9165`; session/process group `9165`; stdin `/dev/null`.
- GPU: physical GPU `1` (RTX 4090).
- Command: `CONFIRM_LONG_EVAL=1 GPU=1 PYTHON=.venv/bin/python bash scripts/r3ddiff/eval_ecl_192_q2048_no_retrieval.sh`.
- Log: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_no_retrieval/eval_no_retrieval_20260715T034532Z.log`.
- Progress at snapshot: validation `2048/2048`; test `1006/2048` complete parts.
- This previously authorized fixed-query job continues independently and was not interrupted or modified by the D3U launch.

Verify rather than trusting the PID snapshot:

```bash
ps -p 30599,9165 -o pid,ppid,sid,stat,etime,cmd
tail -f r3ddiff_analysis/d3u_matched_336_192/ETTm1/run_20260715T065737Z.log
```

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
- Matched SimDiff remains missing; matched D3U ETTm1 is running and has no eligible result yet.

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
