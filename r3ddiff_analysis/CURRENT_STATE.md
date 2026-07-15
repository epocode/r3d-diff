# R3D-Diff Current State

Updated: `2026-07-15T09:35Z`

这是新 task 的权威状态入口。完整历史保存在 `experiment_log.md`，但默认不要求通读。

## Repository State

- Canonical artifact workspace: `/root/coding/Time-Series-Library`
- Main branch: `main`
- Authoritative D3U execution commits: `dc52d6f` (durable evaluation), `7633f48` (generic matched runner), and `88b7b81` (memory-safe recovery mode).
- `main` is fourteen commits ahead of `origin/main` before this completion update.
- Linked Codex worktrees do not contain ignored memory/sample/checkpoint artifacts unless explicitly provisioned.

## Current Stage

Matched local D3U Weather `336/192` recovery completed normally on the user-selected healthy backup GPU (`cuda:1`). The failed physical GPU 2 attempt remains preserved and was not used for the result.

The recovery used micro-batch 64 with gradient accumulation 2, preserving effective training batch 128. Diffusion training early-stopped after epoch 67 with best validation loss `0.0270801` at epoch 52. Durable full-test evaluation completed all `2587` parts and `10348` rows with 100 samples per row. Independent aggregation exactly reproduced the stored metrics.

The selected D3U sequence is ETTm1, Weather, ECL, Traffic. Each result uses the frozen `336/192`, 100-sample, 20-step comparison protocol. The official D3U paper track uses `seq_len=96`; it remains separately labeled.

## Completed and Running Job Snapshots

### Completed D3U Weather-336-192 recovery on backup GPU

- Detached wrapper PID `46259` and training child `46266` exited normally.
- GPU: PyTorch `cuda:1`, RTX 4090; pre-launch free memory about `11.69 GiB`; health test passed.
- Command: `CONFIRM_LONG_D3U=1 GPU=1 OUTPUT_ROOT=.../Weather_attempt2 TRAIN_BATCH_SIZE_OVERRIDE=64 GRADIENT_ACCUMULATION_STEPS=2 CONDITION_CHECKPOINT_OVERRIDE=.../Weather/.../checkpoint.pth bash scripts/r3ddiff/run_d3u_weather_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/run_20260715T081440Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/`.
- Training: early-stop epoch 67; best validation loss `0.0270801` at epoch 52; no OOM or CUDA error.
- Resource adaptation: train/validation micro-batch `64`, gradient accumulation `2`, effective train batch `128`; frozen model, seed, data split, optimizer schedule, 100 samples, and 20-step sampler are unchanged.
- Reused condition checkpoint hash: `10e564b91832bab38cf35d6670ecf3d7970b83edb14c86c03d71bce2702126a9`.
- Diffusion checkpoint hash: `755f7360aa5816e43058bfba79c68a831ae8c4c8e85f5cb38ffbea5ded98827b`.
- Full-test coverage: `2587/2587` parts, `10348` rows, 100 samples.
- Metrics: MSE `0.199376`, MAE `0.248823`, sample CRPS `0.194928`, CRPS_SUM `0.283381`.
- Result: `r3ddiff_analysis/d3u_weather_336_192_result.md`.

### Preserved D3U Weather-336-192 CUDA failure

- Failed wrapper PID `37509` was terminated after recovery launch; failed child PID `38164` remains a defunct process reparented to PID 1.
- GPU: physical GPU `2` initially passed CUDA allocation, then disappeared; `nvidia-smi` reports device handle `Unknown Error`, and PyTorch device count dropped from 3 to 2.
- Command: `CONFIRM_LONG_D3U=1 GPU=2 bash scripts/r3ddiff/run_d3u_weather_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Weather/run_20260715T073909Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/Weather/`.
- Frozen full-test rows: `10348`; no formal full-test part was generated.
- Smoke passed two condition train batches, one condition validation batch, two diffusion train batches, one diffusion validation batch, and one 100-sample test query.
- Condition training early-stopped after epoch 7; best validation loss `0.464963` at epoch 4.
- Diffusion checkpoint was last improved at epoch 10 with validation loss `0.033776`; epoch 11 training finished, but its validation crashed with an invalid timestep index after the GPU device failure. This checkpoint is preserved but not promoted as a normally completed formal run.
- Preserved hashes: condition `10e564b91832bab38cf35d6670ecf3d7970b83edb14c86c03d71bce2702126a9`; diffusion `cf2659fe9babec6c7d0ae71ad1389d4263644c46a4218815d18a95f7bf4c0a75`.

### Existing ECL q2048 No-Retrieval job

- Detached wrapper PID: `9165`; session/process group `9165`; stdin `/dev/null`.
- GPU: physical GPU `1` (RTX 4090).
- Command: `CONFIRM_LONG_EVAL=1 GPU=1 PYTHON=.venv/bin/python bash scripts/r3ddiff/eval_ecl_192_q2048_no_retrieval.sh`.
- Log: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_no_retrieval/eval_no_retrieval_20260715T034532Z.log`.
- Sampling is complete. Equal-budget CPU scoring is at validation row `1462/2048` (`71.4%`) for the shared 56-combination sweep and still advancing under child PID `43362`.
- This previously authorized fixed-query job continues independently and was not interrupted or modified by the D3U launch.

Verify rather than trusting the PID snapshot:

```bash
ps -p 9165,43362 -o pid,ppid,sid,stat,etime,cmd
tail -f r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_no_retrieval/eval_no_retrieval_20260715T034532Z.log
```

## Completed Job Snapshot

### D3U ETTm1-336-192

- Detached PID `30599` exited normally.
- Condition training early-stopped after epoch 8; best validation loss `0.486224` at epoch 5.
- Diffusion training early-stopped after epoch 35; best validation loss `0.051797` at epoch 20.
- Full-test durable coverage: `2833/2833` parts, `11329` rows, 100 samples.
- Metrics: MSE `0.334384`, MAE `0.371021`, sample CRPS `0.278857`, CRPS_SUM `0.572685`.
- Independent aggregation reproduced all metrics exactly; the final part contains the expected one query.
- Result: `r3ddiff_analysis/d3u_ettm1_336_192_result.md`.

### Frozen ECL q2048 Full R3D scoring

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
- Weather: D3U has a complete matched local full-test baseline; R3D remains q2048 fixed-query and cannot yet form a formal unit. Directionally, D3U wins CRPS while R3D wins CRPS_SUM.
- ECL: q2048 fixed-query Stage A passed; matched q2048 No-Retrieval and paper-level full-test evidence remain missing.
- Traffic: diagnostic evidence only.
- Formal matched probability comparison rate is `2/4 = 50%`, below the predeclared 60% gate.
- ETTm1 versus D3U adds one loss on CRPS and one win on CRPS_SUM.
- Matched D3U results remain missing for ECL/Traffic; matched SimDiff remains missing.

Primary report: `main_table_336_192.md`.

## Current Risks

1. q512/q2048 are fixed-query subsets and have been observed during development; they cannot be presented as untouched paper-level test results.
2. The matched q2048 No-Retrieval comparison must receive the same validation-only 56-combination calibration budget.
3. MMPD Electricity `0.191` is currently a paper-average target, not yet a fully protocol-matched local baseline.
4. Full R3D must beat No-Retrieval under equal calibration budget before retrieval can remain a core performance contribution.
5. Large ignored artifacts exist only in the canonical artifact workspace by default.

## Decision Gate

- Frozen q2048 Full R3D CRPS is `0.186631 < 0.191`; Stage A is a stability pass.
- Matched D3U ETTm1 and Weather completed without leakage, coverage, or manifest failure. Weather's recovered full-test result is registered, but it does not change the formal rate because Weather R3D is still fixed-query.
- The previously authorized matched ECL q2048 No-Retrieval job continues independently on GPU 1 and must still be closed with equal-budget scoring.
- Regardless of Stage A outcome, do not launch the 5069-query paper-level full-test without separate user confirmation.

The exact next-stage checklist is in `NEXT_TASK.md`.
