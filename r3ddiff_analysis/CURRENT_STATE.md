# R3D-Diff Current State

Updated: `2026-07-16T02:34Z`

这是新 task 的权威状态入口。完整历史保存在 `experiment_log.md`，但默认不要求通读。

## Repository State

- Canonical artifact workspace: `/root/coding/Time-Series-Library`
- Main branch: `main`
- Authoritative D3U execution commits: `dc52d6f` (durable evaluation), `7633f48` (generic matched runner), and `88b7b81` (memory-safe recovery mode).
- `main` is seventeen commits ahead of `origin/main` before this preflight update.
- Linked Codex worktrees do not contain ignored memory/sample/checkpoint artifacts unless explicitly provisioned.

## Current Stage

Matched local D3U Traffic `336/192` preflight is paused after the required single-query 100-sample smoke OOM on an RTX 2080 Ti. Training and validation passed with micro-batch 1 and gradient accumulation 16; only the existing single-GPU 100-sample evaluation path failed.

The machine now exposes four healthy RTX 2080 Ti GPUs, each with about 10.75 GiB total and 10.60 GiB free. All four passed real allocation and matrix-compute tests. No formal Traffic run was launched and no CPU fallback was attempted.

The selected D3U sequence is ETTm1, Weather, ECL, Traffic. Each result uses the frozen `336/192`, 100-sample, 20-step comparison protocol. The official D3U paper track uses `seq_len=96`; it remains separately labeled.

## Completed and Running Job Snapshots

### Paused D3U Traffic-336-192 preflight on four RTX 2080 Ti GPUs

- GPUs: PyTorch `cuda:0` through `cuda:3`, all RTX 2080 Ti compute capability 7.5, about 10.75 GiB each; four health checks passed.
- Frozen Traffic architecture: 862 channels; SparseVQ `d_model=256`, 16 heads, 3 layers, two codebooks of size 512; PatchDN depth 1, denoising dimension 128.
- Frozen data coverage: train `11753` rows, validation `1565` rows, test `3317` rows.
- Smoke command family: `MODE=smoke DATASET=Traffic GPU=0 TRAIN_BATCH_SIZE_OVERRIDE=1 GRADIENT_ACCUMULATION_STEPS=16 ... run_d3u_matched_336_192.sh`.
- Temporary output: `/tmp/d3u_traffic_2080ti_preflight_20260716T023126Z/`.
- Condition and diffusion training/validation passed on one card with effective batch 16.
- Single-query 100-sample DPM-Solver evaluation OOMed after using about 10.22 GiB and requesting another 1012 MiB; minimum observed free memory was about 0.377 GiB.
- No durable metric part was written and no formal Traffic output root was created.
- Recommended recovery: four-GPU DataParallel with global micro-batch 4 and accumulation 4 for training; distribute the 100-sample diffusion batch across four GPUs for evaluation. If needed, combine with the built-in `n_z_samples_depart=2` chunking.
- A new CUDA smoke requires user confirmation because the single-GPU attempt hit the CUDA stop condition.

### Completed D3U ECL-336-192

- Detached wrapper PID `71935` and its training/evaluation children exited normally.
- GPU: PyTorch `cuda:0`, RTX 4090; pre-launch free memory about `19.66 GiB`; 8 GiB allocation/compute health test passed.
- Command: `CONFIRM_LONG_D3U=1 DATASET=ECL GPU=0 PYTHON=.../.venv/bin/python OUTPUT_ROOT=.../d3u_matched_336_192/ECL bash scripts/r3ddiff/run_d3u_matched_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/ECL/run_20260715T104010Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/ECL/`.
- Frozen data coverage: train `17885` rows / `4471` batches; validation `2441` rows / `610` batches; test `5069` rows / `5069` durable parts.
- Frozen architecture: 321 channels; SparseVQ `d_model=512`, 8 heads, 2 layers, two codebooks; PatchDN depth 2, denoising dimension 128.
- Resource settings: train batch 4, gradient accumulation 1, test batch 1.
- Preflight estimates: condition 9--10 minutes/epoch; diffusion 5--6 minutes/epoch; full-test about 3.3 hours; total likely 8--11 hours with 12--14 hours reserved.
- Condition early-stopped after epoch 7; its validation-selected checkpoint was saved at epoch 4 under `delta=0.001`.
- Diffusion early-stopped after epoch 67; best validation loss `0.0365732` at epoch 52.
- Full-test coverage: `5069/5069` contiguous parts, 5069 rows, 100 samples per row.
- Metrics: MSE `0.150567`, MAE `0.246314`, sample CRPS `0.188479`, CRPS_SUM `0.142378`, PICP90 `0.950282`.
- Checkpoint hashes: condition `8a676ff0ffb139e21564278d9939b770959671a4c427c2de0dc980e4fbe86ec9`; diffusion `eeb5ddf0d59a639f308641e19b731cc100a6d1b9a3c282c7c5926e773c877454`.
- Result: `r3ddiff_analysis/d3u_ecl_336_192_result.md`.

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

### Completed ECL q2048 No-Retrieval job

- Detached wrapper PID `9165` and scoring child `43362` exited normally.
- GPU: physical GPU `1` (RTX 4090).
- Command: `CONFIRM_LONG_EVAL=1 GPU=1 PYTHON=.venv/bin/python bash scripts/r3ddiff/eval_ecl_192_q2048_no_retrieval.sh`.
- Log: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_no_retrieval/eval_no_retrieval_20260715T034532Z.log`.
- Sampling and equal-budget CPU scoring completed all 56 calibration combinations.
- CRPS-selected No-Retrieval: CRPS `0.192022`, CRPS_SUM `0.127680`; Full R3D: `0.186631` / `0.123979`.
- CRPS_SUM-selected No-Retrieval: CRPS_SUM `0.129007`; Full R3D: `0.123979`.
- Result: `r3ddiff_analysis/ecl_192_q2048_no_retrieval_result.md`.

Verify rather than trusting the PID snapshot:

```bash
find r3ddiff_analysis/d3u_matched_336_192/ECL/full_test_metrics/metric_parts -name 'part_*.npz' | wc -l
sha256sum r3ddiff_analysis/d3u_matched_336_192/ECL/{pretrain_build/*/checkpoint.pth,checkpoints/*/checkpoint.pth}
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

The frozen query backbone has MSE `0.154789` and MAE `0.247953`; both point metrics improve, so the 1% non-regression gate passes. CRPS is below `0.191`, so Stage A passes. The equal-budget No-Retrieval comparison is now complete and Full R3D wins both probability units. This remains fixed-query evidence. Primary reports: `ecl_192_q2048_full_r3d_result.md` and `ecl_192_q2048_no_retrieval_result.md`.

### Current 336/192 readiness

- ETTm1: paper-level R3D row exists; CRPS loses to matched local MMPD, CRPS_SUM wins.
- Weather: D3U has a complete matched local full-test baseline; R3D remains q2048 fixed-query and cannot yet form a formal unit. Directionally, D3U wins CRPS while R3D wins CRPS_SUM.
- ECL: q2048 fixed-query Stage A and equal-budget No-Retrieval comparison passed; D3U has a complete matched local full-test baseline. R3D paper-level full-test evidence remains missing.
- Traffic: diagnostic evidence only.
- Formal matched probability comparison rate is `2/4 = 50%`, below the predeclared 60% gate.
- ETTm1 versus D3U adds one loss on CRPS and one win on CRPS_SUM.
- Matched D3U remains missing for Traffic; matched SimDiff remains missing.

Primary report: `main_table_336_192.md`.

## Current Risks

1. q512/q2048 are fixed-query subsets and have been observed during development; they cannot be presented as untouched paper-level test results.
2. ECL R3D still lacks paper-level full-test evidence and cannot form a formal D3U comparison unit.
3. MMPD Electricity `0.191` is currently a paper-average target, not yet a fully protocol-matched local baseline.
4. Large ignored artifacts exist only in the canonical artifact workspace by default.

## Decision Gate

- Frozen q2048 Full R3D CRPS is `0.186631 < 0.191`; Stage A is a stability pass.
- Matched D3U ETTm1, Weather, and ECL completed without leakage, coverage, or manifest failure.
- ECL Full R3D beats matched No-Retrieval at q2048 under equal validation-only calibration budgets, but this remains fixed-query evidence.
- Traffic formal D3U execution is not yet authorized after the 2080 Ti single-GPU OOM; four-GPU recovery must pass a new smoke first.
- Regardless of Stage A outcome, do not launch the 5069-query paper-level full-test without separate user confirmation.

The exact next-stage checklist is in `NEXT_TASK.md`.
