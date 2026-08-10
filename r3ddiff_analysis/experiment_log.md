# R3D-Diff Experiment Log

## 2026-07-18 - ECL Stage B Independently Verified And Closed

Goal: independently verify the complete ECL-336-192 R3D full-test cache without reusing the primary scorer's aggregation path, then update the formal comparison audit.

Independent verifier:
- Added `tools/verify_r3ddiff_full_parts.py` and synthetic tests at commit `1937907`.
- Command used 8 CPU workers, exact authoritative memory hashes, per-part atomic JSON state, and the frozen `sum_scale=3.0`, `residual_scale=0.25`.
- All `317/317` contiguous parts passed; row coverage is 5069 and shape is `(B,100,192,321)`.
- Every target and backbone-mean slice exactly matches the same ordered rows in `r3ddiff_memory/long_term_forecast_ECL_336_192_PatchTST_R3DStrongBackbone/test.npz`.
- Independent metrics: backbone MSE/MAE `0.1534997093/0.2471890680`; R3D MSE/MAE `0.1473205305/0.2411604220`; sample CRPS `0.1859890194`; D3U CRPS_SUM `0.1220700634`; PICP90 `0.7393462526`.
- Maximum absolute difference from the primary scorer is `3.21e-9`; the 1% point non-regression gate passes.

Protocol and safety verification:
- Checkpoint SHA256 exactly matches `21af4b593e28d0419a33f4e9270cd4fe0f205c1d61848264f29dc10fbd4900c0`.
- Calibration state has 56 unique configurations, each evaluated on 2048 validation rows under one compatible cache identity.
- GPU maximum temperatures were `55/49/47/45°C`; minimum free memory was `5339/9403/9403/9403 MiB`; no thermal slowdown or logged CUDA/NVML/safety/CPU-fallback failure occurred.

Decision:
- ECL R3D becomes paper-level evidence.
- Against matched D3U, R3D wins CRPS (`0.185989 < 0.188479`) and CRPS_SUM (`0.122070 < 0.142378`).
- Formal matched comparison rate becomes `4/6 = 66.7%`, passing the predeclared 60% gate.
- PICP90 `0.739346` is a material undercoverage limitation and remains explicit in the result report.
- Large ignored cache, per-part verifier state, logs, and GPU monitor remain under `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/` and were not committed.

## 2026-07-18 - ECL Stage B Primary Sampling And Scoring Completed

The four-GPU ECL-336-192 full-test run completed its primary generation and streaming scorer without a CUDA, NVML, thermal, memory, or CPU-fallback violation.

- Former wrapper PID `32272` and scorer PID `92991` exited after the explicit completion marker.
- Coverage is `317/317` contiguous sample parts and 5069 rows; parts 0 through 315 contain 16 rows and part 316 contains 13 rows. Sample headers are `(B,100,192,321)`.
- The ignored pair/sample cache occupies approximately 229 GB and remains uncommitted.
- Sampling temperature maxima were `55/49/47/45°C`; no thermal slowdown occurred.
- The q2048 validation-only calibration traversal completed all 56 grid configurations. CRPS and CRPS_SUM both selected `sum_scale=3.0`, `residual_scale=0.25`.
- Primary full-test metrics: backbone MSE `0.1534997`, backbone MAE `0.2471891`, sample-mean MSE `0.1473205`, sample-mean MAE `0.2411604`, sample CRPS `0.1859890`, D3U-style CRPS_SUM `0.1220701`, and PICP90 `0.7393462`.
- Sample-mean MSE and MAE improve about 4.03% and 2.44% over the complete-test backbone, passing the 1% non-regression gate in the primary scorer.
- Against matched D3U ECL (`0.188479` CRPS, `0.142378` CRPS_SUM), the primary R3D result is directionally better on both frozen probability metrics. This comparison is not finalized until independent aggregation passes.
- PICP90 is materially below nominal 90% coverage despite favorable CRPS metrics and must be reported as a calibration limitation, not hidden.

The stage remains open because `NEXT_TASK.md` also requires an independent second aggregation and exact memory-order comparison. No subsequent dataset stage has been started.

## 2026-07-17 - ECL Stage B Four-GPU Full-Test Launch

Goal: run the user-authorized 5069-row ECL-336-192 Stage B expansion under the frozen checkpoint, sampling, query-order, and validation-only calibration protocol.

Audit and implementation:
- Four RTX 2080 Ti GPUs passed NVML visibility and 1 GiB allocation/compute checks with about 11 GiB free each.
- Checkpoint SHA256 is `21af4b593e28d0419a33f4e9270cd4fe0f205c1d61848264f29dc10fbd4900c0`.
- Memory headers verify 5069 test rows with `x=(5069,336,321)` and `y/mu=(5069,192,321)`; `max_queries=0` preserves `np.arange(5069)` order.
- The existing q2048 validation sweep has 56 complete rows; CRPS and CRPS_SUM both selected sum/residual scales `3.0/0.25`.
- Added single-process four-GPU denoiser DataParallel, parts-only full generation, separate validation/test cache roots for streaming scoring, and a full-test launcher at commit `e5e6f9c`.
- Parts-only generation skips the unused retrieval calibration bank, avoiding an approximately 125 GB host allocation. Expected full output reserve is about 300 GB; 36 TiB was free.
- Six cached-scoring tests, Python compilation, Bash syntax, dry-run, and NPZ header-only shape validation passed.

Thermal preflight:
- Container permissions rejected a 200 W power-limit request; cards remain at 260 W.
- 100-trajectory peak temperatures were `43/36/39/35°C`.
- 400-trajectory peak temperatures were `57/44/46/43°C`.
- Selected 1600-trajectory load peaked at `60/55/49/48°C`; primary minimum free memory was 5359 MiB and other GPUs retained 9403 MiB. No thermal slowdown occurred.
- The formal monitor samples every five seconds and stops at 83°C, active thermal slowdown, less than 1536 MiB free memory, or NVML failure.

Launch:
- Wrapper PID `32272`, PPID `1`, session/process group `32272`.
- Command: `CONFIRM_LONG_EVAL=1 PYTHON=.venv/bin/python PHYSICAL_GPUS=0,1,2,3 DATA_PARALLEL_DEVICES=0,1,2,3 MAX_TEMP_C=83 MIN_FREE_MIB=1536 EVAL_BATCH_SIZE=16 QUERY_CHUNK_SIZE=16 SAMPLE_CHUNK_SIZE=100 bash scripts/r3ddiff/eval_ecl_192_full_4gpu.sh`.
- Log: `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/eval_full_4gpu_20260717T115924Z.log`.
- Monitor: `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/gpu_monitor.tsv`.
- Initial state: workspace guards passed and the process began complete test pair-cache construction. No large existing artifact was moved, deleted, overwritten, compressed, symlinked, or committed.

## 2026-07-15 - Matched ECL q2048 No-Retrieval Launch

Goal: launch the user-authorized, fixed-query matched No-Retrieval comparison with the existing checkpoint and equal validation-only calibration budget.

Protocol audit:
- Canonical primary-worktree artifact check passed.
- After a prior NVML failure required stopping, the resumed gate passed with three visible RTX 4090 GPUs and `torch.cuda.is_available() == True`.
- Frozen checkpoint SHA256: `72c8e606d3c3ac1a832d3d333867991524500cf18ef2cb0d65b6f566e5ebb714`.
- No training is enabled or launched.
- Full q2048 and No-Retrieval use the same `choose_indices` function, memory, `max_queries=2048`, and pair seeds 2022/2023.
- Every Full q2048 cached target and backbone mean was compared with the corresponding selected memory row: exact equality passed for all 2048 validation and 2048 test parts.
- Validation target/mu hashes: `03f069d7d41b1ecacd3e7cd216b3a4971a38b01491078b19fb8347eafbf3c8d4` / `e40b09cf4ae2a3373812079ac8069f53a993ba17c6ba341854acff27df95eac9`.
- Test target/mu hashes: `a736675873b56faa13d9513cbc560f110892b0e3b40850229e2450d70dfa273a` / `ab8a9cf5be7265f4eed2e5781f3a520e298e9aedd239a478292e56a4e0c454dc`.

Implementation and launch:
- Added and committed `scripts/r3ddiff/eval_ecl_192_q2048_no_retrieval.sh` plus `ecl_192_q2048_no_retrieval_protocol.md` at commit `36f4145`.
- Bash syntax, dry-run, artifact guards, checkpoint/memory presence, empty output coverage, and NPZ header-only validation were checked before launch.
- Frozen generation: 2048 queries per split, 100 samples, 20 steps, zero prior, sample chunks of 10, query parts of 1, seed 2021.
- Equal calibration grid: 8 sum scales x 7 residual scales; CRPS and CRPS_SUM selected on validation only.
- Detached wrapper PID `9165`, launch command `CONFIRM_LONG_EVAL=1 GPU=1 PYTHON=.venv/bin/python bash scripts/r3ddiff/eval_ecl_192_q2048_no_retrieval.sh`.
- Independent log: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_no_retrieval/eval_no_retrieval_20260715T034532Z.log`.
- Wrapper is reparented to PID 1 with no controlling terminal and stdin `/dev/null`.
- First durable observation: validation pair cache written; the job subsequently reached `50/2048` complete validation parts while this launch record was prepared; test `0/2048`.
- No giant merged sample array is assembled. No existing large artifact was moved, deleted, compressed, overwritten, symlinked, or committed.
- Evidence remains fixed-query; the 5069-query full test is not authorized.

## 2026-07-14 - Frozen ECL q2048 Full R3D Stage A Completed

Goal: close the frozen ECL-336-192 q2048 Full R3D calibration/scoring stage without changing samples, checkpoint, seeds, grid, or metric definitions.

Coverage and integrity:
- Validation and test caches each contain 2048 continuous sample parts.
- `calibration_sweep_state.jsonl` contains 56 unique completed rows, exactly matching the frozen 8 x 7 grid.
- All rows share cache identity `a0d9617237fe6c5fa857639cd5ef388781b97ce6b063711f4cd085859c111d3b` and `num_rows=2048`.
- `calibration_index.json` references both CRPS and CRPS_SUM selections.
- Both selection metrics chose `sum_scale=3.0`, `residual_scale=0.25`, so complete test scoring was reused.

Final q2048 fixed-query metrics:
- MSE: `0.14849572695273353`.
- MAE: `0.24184341177824006`.
- sample CRPS: `0.18663142924445564`.
- D3U-style CRPS_SUM: `0.12397946903211682`.
- Frozen query-backbone MSE/MAE: `0.1547885331463529` / `0.24795292193304094`.
- Sample-mean MSE improves approximately `4.07%`; MAE improves approximately `2.46%`; the 1% non-regression gate passes.
- CRPS is below the MMPD Electricity paper-average target `0.191` by `0.004369`; Stage A passes.

Interpretation:
- This is fixed-query stability evidence, not paper-level full-test evidence.
- `0.191` remains a paper-average target, not a protocol-matched local baseline.
- Formal matched probability comparison units remain `1/2 = 50%`; this result does not manufacture a new matched baseline unit.
- A retrieval contribution claim now requires the equal-budget matched q2048 No-Retrieval comparison.
- The user authorized proceeding to that next stage on 2026-07-14; the 5069-query full test remains separately unapproved.

Primary report: `r3ddiff_analysis/ecl_192_q2048_full_r3d_result.md`.

Stage-close validation:
- `.venv/bin/python -m unittest -v tests.test_score_cached_r3ddiff_samples tests.test_check_r3ddiff_workspace` passed (`8/8`).
- `.venv/bin/python -m py_compile tools/score_cached_r3ddiff_samples.py tools/check_r3ddiff_workspace.py` passed.
- `.venv/bin/python tools/check_r3ddiff_workspace.py --require-artifacts` confirmed the canonical primary workspace and all critical artifact roots.

## 2026-07-14 - Detached Recovery of Frozen ECL q2048 Scoring

Goal: recover the exact frozen q2048 scorer after its Codex-owned PTY disappeared, without changing samples, checkpoint, seeds, calibration grid, or metric definitions.

Failure inspection:
- Previous PID `408449` exited before creating `calibration_sweep_state.jsonl` or final metrics.
- Validation and test caches remained complete at `2048/2048` continuous parts each.
- Validation parts `00618` through `00627`, including the last observed boundary near `00622`, opened successfully with the expected shapes.
- No OOM, segfault, or kernel-kill record was present.
- The process had stdin/stdout/stderr connected to the old Codex PTY; PTY loss/SIGHUP is the most likely cause, although no retained traceback or exit code was available.
- Since the optimized scorer writes the 56 sweep rows after the shared validation traversal, partial work before `part_00622` had no compatible state row to resume and the validation traversal restarted at part zero.

Recovery:
- User explicitly authorized recovery with `nohup` and an independent log.
- Workspace artifact check passed in `/root/coding/Time-Series-Library`.
- No duplicate scorer or pre-existing state/final output was present.
- A first launch attempt exited immediately at argparse because the Markdown resume command did not quote list-valued arguments. It did not read or modify caches. Failure log: `score_force_parts_20260714T110325Z.log`.
- The compatible invocation preserves the exact 8 x 7 frozen grid by passing `sum_scales`, `residual_scales`, and `select_metrics` as quoted strings.
- Detached scorer PID: `470085`; PPID `1`; session/process group `470085`; no controlling TTY; stdin `/dev/null`.
- Independent log: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/score_force_parts_20260714T110428Z.log`.
- The log records the complete command and start time. First progress: `[0/56] validation rows=5 source=0.2% elapsed=0m31s ETA=3h31m00s`.
- No large artifact was moved, deleted, compressed, overwritten, or committed. q2048 remains fixed-query evidence.

## 2026-07-14 - Durable Task Handoff and Worktree Artifact Guard

Goal: reduce long-task context drift while making the missing-untracked-artifact behavior of Codex/Git worktrees explicit and machine-checkable.

Context structure:
- Replaced the stale, stage-heavy `AGENTS.md` with stable research, protocol, safety, worktree, and Git rules.
- Added `r3ddiff_analysis/CURRENT_STATE.md` as the concise authoritative status entry point.
- Added `r3ddiff_analysis/NEXT_TASK.md` with one measurable stage objective and definition of done.
- Added `r3ddiff_analysis/WORKSPACE_POLICY.md` with a clean-task bootstrap prompt and primary-vs-linked-worktree execution policy.
- The full append-only history remains in this file and is no longer a default new-task read.

Worktree guard:
- Added `tools/check_r3ddiff_workspace.py`.
- It discovers the primary `main` worktree, reports branch/detached state, checks critical ignored artifact roots in both current and primary worktrees, and supports `--require-artifacts` exit status `2`.
- Added `tests/test_check_r3ddiff_workspace.py` for worktree-list parsing and primary-worktree selection.

Validation:
- `.venv/bin/python -m unittest -v tests.test_check_r3ddiff_workspace` passed (`3/3`).
- `.venv/bin/python -m py_compile tools/check_r3ddiff_workspace.py` passed.
- Main-worktree `--require-artifacts` check passed with `r3ddiff_memory`, `checkpoints`, and the ECL q2048 part cache visible.
- Running the same check from linked worktree `435c` correctly reported all three roots missing there, found them in `/root/coding/Time-Series-Library`, and exited `2`.
- No large artifact was moved, copied, deleted, compressed, symlinked, or committed.
- The active optimized ECL q2048 scorer was not interrupted by this documentation/tooling change.

Effect:
- New tasks can start from four small durable files instead of inheriting or reconstructing the full transcript.
- Artifact-dependent work is directed to the canonical primary workspace before an expensive command is launched.
- Current stage facts are separated from permanent instructions, eliminating the stale OOF-priority instruction that remained after the OOF audit completed.

## 2026-07-13 - ECL-336-192 Paired Evaluation Preflight

Goal: determine the exact reusable cache coverage and remaining work before the confirmation-gated ECL q2048/full-test evaluation.

Read-only findings:
- Added `r3ddiff_analysis/ecl_336_192_paired_eval_preflight.md`.
- ECL memory contains `2441` validation windows and `5069` test windows.
- Existing q512 paired evidence already favors Full R3D over no-retrieval on MSE, MAE, CRPS, and CRPS_SUM, but remains fixed-query evidence.
- Frozen Full R3D q2048 validation coverage is complete (`2048/2048` query parts); its merged validation cache is about 94.7 GB.
- Frozen Full R3D q2048 test coverage is missing (`0/2048`).
- No-retrieval has completed q512 evidence but no matched q2048 cache.
- Three RTX 4090 GPUs were visible and CUDA was healthy at preflight time; the workspace filesystem had about 37 TB free.

Effect:
- No retraining is required.
- The next long action is to resume the frozen Full R3D Stage A run without regenerating validation, complete its missing q2048 test cache, and score it with validation-only calibration.
- Long sampling was not launched; explicit user confirmation remains required.

Resume safety update:
- Inspection found that the original calibration entry point would skip validation generation but first load the approximately 94.7 GB merged validation archive into memory, then assemble a similarly large test array before scoring.
- Added `--generate_only_split` and `--parts_only` to `tools/calibrate_r3ddiff_all.py` / `tools/calibrate_r3ddiff_sampling.py`.
- Added the confirmation-gated `scripts/r3ddiff/resume_ecl_192_q2048_test_parts.sh` entry point.
- The new entry point verifies `2048/2048` validation parts, generates or resumes only missing test parts, never loads validation, and leaves scoring to the existing streaming scorer.

## 2026-07-11 - OOF Residual Audit Protocol Prepared

Goal: prepare the minimum OOF/cross-fitting residual-bank audit without launching fold-backbone training or creating new residual memory.

Added protocol:
- `r3ddiff_analysis/oof_residual_audit_protocol.md`
- Defines the first audit dataset as ETTm1, `seq_len=336`, `pred_len=192`, PatchTST backbone.
- Documents why the current train residual bank is in-sample and why an OOF/cross-fit residual bank is needed before investing further in learned reliability gates.
- Freezes the required OOF memory format:
  - `train.npz`
  - `val.npz`
  - `test.npz`
  - `setting.txt`
- Requires every train-window residual in `train.npz` to come from a backbone that did not train on that window.

Added runner:
- `scripts/r3ddiff/audit_oof_residual_bank_ETTm1_336_192.sh`
- This runner does not train a model and does not create memory.
- It compares the existing in-sample bank against a provided OOF bank by calling `tools/audit_residual_bank_risk.py`.
- If `OOF_MEMORY_DIR` is missing, it exits with instructions and explicitly says not to start fold-backbone training without user confirmation.

Current evidence:
- Searched existing `r3ddiff_memory/` directories for OOF/fold/cross-fit residual banks.
- No OOF residual bank currently exists.
- Existing ETTm1-336-192 in-sample bank remains:
  `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone`

Effect:
- The project now has a reusable, non-training OOF audit entry point and a written protocol.
- The actual OOF audit is still blocked on creating or providing an OOF residual memory bank.
- Creating that bank likely requires fold PatchTST backbone training, which must be confirmed by the user before launch.

## 2026-07-11 - OOF Residual Bank Assembly Guardrails

Goal: remove manual risk from OOF residual-bank assembly while still not launching fold training.

Added assembler:
- `tools/export_oof_residual_memory.py`
- It assembles OOF `train.npz` from explicit `start:end:checkpoint.pth` fold ranges.
- It predicts each train-window range with the fold checkpoint that did not train on that range.
- It checks that fold ranges cover every train index exactly once.
- It copies `val.npz` and `test.npz` from the existing in-sample memory, so the first audit changes only the retrieved train residual bank.
- It supports `--require_cuda` and refuses CPU fallback when requested.

Added runner:
- `scripts/r3ddiff/build_oof_residual_bank_ETTm1_336_192.sh`
- It requires `FOLD_SPECS`; without them it exits with instructions.
- It runs `nvidia-smi` before batch export.
- It does not train fold backbones.
- After assembling the OOF bank, it calls `scripts/r3ddiff/audit_oof_residual_bank_ETTm1_336_192.sh`.

Read-only check:
- Existing ETTm1-336-192 in-sample train memory has `34033` windows.
- Therefore `FOLD_SPECS` must cover train-window range `[0, 34033)` exactly once.

Effect:
- If fold checkpoints are provided, the OOF residual audit can now be run without hand-copying arrays or risking shuffled train order.
- This does not remove the main blocker: fold PatchTST checkpoints still do not exist in the current workspace.
- Training those fold checkpoints remains a user-confirmation boundary.

## 2026-07-11 - Protected OOF Fold Training Entry

Goal: make the missing fold-checkpoint step reproducible while keeping the no-training boundary intact.

Added fold trainer:
- `tools/train_patchtst_oof_folds.py`
- It trains PatchTST fold backbones over explicit holdout train-window ranges.
- Each fold removes its holdout range from the fold train loader.
- Optional `--fold_gap` removes neighboring windows around the holdout range to reduce overlap leakage risk.
- Fold ranges are checked to cover all train-window indices exactly once.
- The training loop uses validation loss for early stopping and does not compute test loss during training.
- It writes `checkpoint.pth` per fold and can write a `FOLD_SPECS` file consumed by the OOF memory assembler.

Added protected runner:
- `scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh`
- It exits without training unless `CONFIRM_OOF_TRAIN=1`.
- It runs `nvidia-smi` before training.
- Default folds cover `[0, 34033)` as:
  `[0, 8508)`, `[8508, 17016)`, `[17016, 25524)`, `[25524, 34033)`.
- After fold training, it calls the OOF memory assembler and then the OOF audit runner.

Validation:
- Python compile check passed for `tools/train_patchtst_oof_folds.py`.
- Shell syntax check passed for `scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh`.
- Running the shell script without `CONFIRM_OOF_TRAIN=1` exits before training and prints the required confirmation command.
- `tools/train_patchtst_oof_folds.py --help` completed; first attempt needed a longer timeout because importing torch and project modules took more than 10 seconds.

Effect:
- The project now has a reproducible path from user confirmation to fold checkpoints, OOF memory assembly, and residual-risk audit.
- No training was launched in this step.
- The next action still requires explicit user confirmation because it starts a long GPU training job.

## 2026-07-11 - OOF Fold Dry-Run Precheck

Goal: validate the ETTm1-336-192 OOF fold plan without training, checkpoint writes, memory export, or audit execution.

Changes:
- Added `--dry_run` to `tools/train_patchtst_oof_folds.py`.
- Added `DRY_RUN=1` support to `scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh`.
- Dry-run mode validates fold coverage and prints planned holdout/excluded/train counts.
- Dry-run mode does not require `CONFIRM_OOF_TRAIN=1` and does not run `nvidia-smi`, because it does not train or batch sample.

Command:
```bash
DRY_RUN=1 scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh
```

Output summary:
- train windows: `34033`
- fold 0: holdout `[0:8508)`, holdout `8508`, excluded `8508`, train `25525`
- fold 1: holdout `[8508:17016)`, holdout `8508`, excluded `8508`, train `25525`
- fold 2: holdout `[17016:25524)`, holdout `8508`, excluded `8508`, train `25525`
- fold 3: holdout `[25524:34033)`, holdout `8509`, excluded `8509`, train `25524`

Effect:
- The fold plan is internally consistent and covers `[0, 34033)` exactly once.
- This is a precheck only, not the OOF audit.
- No fold checkpoints, OOF memory, or audit metrics were produced.

## 2026-07-11 - OOF Audit Readiness Report

Goal: create a small, reproducible readiness record before any long fold-backbone training.

Added:
- `tools/check_oof_audit_readiness.py`
- Output reports:
  - `r3ddiff_analysis/oof_audit_readiness_ettm1_336_192.json`
  - `r3ddiff_analysis/oof_audit_readiness_ettm1_336_192.md`

Read-only command:
```bash
.venv/bin/python tools/check_oof_audit_readiness.py
```

Readiness outcome:
- `ready_to_run_audit_now=False`
- `requires_fold_training_confirmation=True`
- In-sample memory is complete.
- OOF memory is not complete.
- Existing OOF/fold/cross-fit checkpoint hits: `0`
- Existing OOF/fold/cross-fit memory hits: `0`

In-sample memory statistics:
- train: shape `[34033, 192, 7]`, MSE `0.267287`, MAE/residual abs mean `0.357003`, residual std `0.516972`
- val: shape `[11329, 192, 7]`, MSE `0.486566`, MAE/residual abs mean `0.468531`, residual std `0.697499`
- test: shape `[11329, 192, 7]`, MSE `0.330884`, MAE/residual abs mean `0.368625`, residual std `0.575214`

Effect:
- The audit-readiness state is now captured in a lightweight tracked report.
- The next required action remains explicit confirmation to run fold PatchTST training.
- No training, OOF memory export, or audit was performed in this step.

Update:
- `tools/check_oof_audit_readiness.py` now computes and writes the planned fold coverage directly into the JSON/Markdown report.
- Refreshed:
  - `r3ddiff_analysis/oof_audit_readiness_ettm1_336_192.json`
  - `r3ddiff_analysis/oof_audit_readiness_ettm1_336_192.md`
- Fold coverage in the refreshed report:
  - coverage ok: `True`
  - missing train windows: `0`
  - duplicated train windows: `0`
  - fold gap: `0`
  - fold train sizes: `25525`, `25525`, `25525`, `25524`
- The report now includes both the dry-run command and the confirmation-gated training command.

## 2026-07-11 - Resumable OOF Fold Training Guard

Goal: make the eventual long fold-backbone training resumable without changing the frozen OOF protocol.

Changes:
- `tools/train_patchtst_oof_folds.py` now skips an existing `fold_i/checkpoint.pth` by default.
- Added `--force_retrain` for intentionally retraining an existing fold.
- `scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh` now exposes this through `FORCE_RETRAIN=1`.
- `tools/check_oof_audit_readiness.py` now records `checkpoint_exists` for each planned fold and reports completed fold checkpoints as `completed/total`.
- Refreshed the readiness reports:
  - `r3ddiff_analysis/oof_audit_readiness_ettm1_336_192.json`
  - `r3ddiff_analysis/oof_audit_readiness_ettm1_336_192.md`

Validation:
- Python compile checks passed for `tools/train_patchtst_oof_folds.py` and `tools/check_oof_audit_readiness.py`.
- Shell syntax check passed for `scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh`.
- `DRY_RUN=1 scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh` still performs only the fold plan precheck.
- Readiness report currently shows completed fold checkpoints `0/4`.

Effect:
- If the confirmed OOF training run is interrupted after some folds finish, rerunning the same command will continue from missing folds.
- No training, OOF memory export, or audit was performed in this step.

## 2026-07-11 - ETTm1-336-192 OOF Residual Audit Completed

Goal: complete the first minimum OOF/cross-fitting residual risk audit for ETTm1-336-192.

GPU gate:
- `nvidia-smi` succeeded before training.
- GPU1 was used for the fold PatchTST training/export chain.
- GPU0 still had the known ~3.3GB residual allocation, so it was avoided.

Command:
```bash
CONFIRM_OOF_TRAIN=1 GPU=1 PYTHON=.venv/bin/python scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh
```

Artifacts:
- Fold checkpoints:
  `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST/fold_*/checkpoint.pth`
- OOF memory:
  `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DOOFBackbone/`
- Fold specs:
  `r3ddiff_analysis/oof_ettm1_336_192_fold_specs.txt`
- Audit outputs:
  - `r3ddiff_analysis/residual_bank_risk_ettm1_336_192_oof_compare.json`
  - `r3ddiff_analysis/residual_bank_risk_ettm1_336_192_oof_compare.md`

Fold training summary:
- fold 0 best val around `0.485048`
- fold 1 best val around `0.499070`
- fold 2 best val around `0.490442`
- fold 3 best val around `0.499959`
- Fold training used validation loss for early stopping and did not use test loss for model selection.

OOF residual memory summary:
- OOF train memory:
  - windows `34033`
  - MSE `0.301391`
  - MAE/residual abs mean `0.374546`
  - residual std `0.548987`
- Current in-sample train memory for comparison:
  - MSE `0.267287`
  - MAE/residual abs mean `0.357003`
  - residual std `0.516972`

Retrieval audit summary:
- In-sample bank, val:
  - base MSE `0.466412`
  - naive MSE `0.690909`
  - oracle best MSE `0.697361`
  - Spearman `0.403445`
- In-sample bank, test:
  - base MSE `0.326715`
  - naive MSE `0.572336`
  - oracle best MSE `0.593031`
  - Spearman `-0.115545`
- OOF bank, val:
  - base MSE `0.466412`
  - naive MSE `0.721383`
  - oracle best MSE `0.727000`
  - Spearman `0.433117`
- OOF bank, test:
  - base MSE `0.326715`
  - naive MSE `0.622349`
  - oracle best MSE `0.643169`
  - Spearman `-0.125386`

Interpretation:
- OOF residuals are less optimistic than in-sample residuals, as expected.
- Naive residual retrieval remains harmful and is even more harmful with the OOF bank:
  - val MSE delta vs base: `+0.254972`
  - test MSE delta vs base: `+0.295634`
- Oracle best within retrieved top-k still does not beat the zero-residual/base predictor.
- Similarity/residual-consistency Spearman remains split-unstable: positive on val, negative on test.
- This supports the conservative-shrink/retrieval-uncertainty paper line.
- This does not support promoting learned reliability gate as a core contribution unless later evidence finds a stronger non-oracle reliability signal.

## 2026-07-11 - ETTm1-336-192 Full R3D q512 Fixed-Query Pilot

Goal: start the ETTm1 internal evidence chain after OOF audit by evaluating the current Full R3D checkpoint under a 100-sample fixed-query budget.

GPU gate:
- `nvidia-smi` succeeded before sampling.
- The run was launched with `CUDA_VISIBLE_DEVICES=1`.

Checkpoint:
- `r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_ddpm_calibrated/r3ddiff_v0.pt`

Sampling command family:
- `tools/calibrate_r3ddiff_all.py`
- fixed query budget: `max_queries=512`
- samples: `100`
- sample steps: `20`
- calibration mode: `sum_decomp`
- initial broad grid: `sum_scale in {0.5,0.75,1.0,1.25,1.5,2.0}`, `residual_scale in {0.5,0.75,1.0,1.25,1.5,2.0}`

Runtime note:
- The first launch failed before sampling because `--select_metrics` was passed incorrectly; no GPU work was done.
- The corrected run completed val/test sample caching:
  - `r3ddiff_analysis/ettm1_internal_eval_q512/current_full_r3d/val_samples.npz`
  - `r3ddiff_analysis/ettm1_internal_eval_q512/current_full_r3d/test_samples.npz`
- The original calibration process then spent too long in CPU scoring without writing metrics, so it was stopped after sample caches were complete.
- The cached samples were scored with `tools/score_cached_r3ddiff_samples.py`.
- A broad 36-combination scoring attempt exceeded 5 minutes, so the first committed pilot uses the narrow grid:
  - `sum_scale in {1.0, 1.5}`
  - `residual_scale = 0.5`

Output:
- Cached samples:
  `r3ddiff_analysis/ettm1_internal_eval_q512/current_full_r3d/`
- Narrow scored metrics:
  `r3ddiff_analysis/ettm1_internal_eval_q512/current_full_r3d_narrow_score/sum_decomp_crps/`
- Evidence-chain report:
  `r3ddiff_analysis/internal_evidence_ettm1_336_192.md`

Metrics:
- Selected calibration: `sum_scale=1.5`, `residual_scale=0.5`
- Test base MSE `0.315848`
- Test base MAE `0.360626`
- Test sample-mean MSE `0.314740`
- Test sample-mean MAE `0.359577`
- Test CRPS `0.279280`
- Test D3U-style CRPS_SUM `0.525020`
- Test PICP90 `0.846032`

Interpretation:
- Current Full R3D does not degrade point prediction on this q512 subset.
- ETTm1 CRPS_SUM is much better than older 20-sample ETTm1 runs, but this remains fixed-query pilot evidence.
- The internal evidence chain still lacks a matched `Residual Diffusion without Retrieval` baseline.

## 2026-07-11 - Protect Snapshot and Minimal Residual Bank Risk Audit

Goal: protect the current R3D-Diff work state in Git, then prepare the OOF/cross-fitting residual audit without launching long training.

Protection snapshot:
- Committed lightweight R3D-Diff code, scripts, protocol records, reports, summaries, and small metrics.
- Added `.gitignore` rules so `r3ddiff_memory/` and nested `r3ddiff_analysis/` artifacts such as samples, checkpoints, and caches are not accidentally staged.
- Left the unrelated `dataset_related.ipynb` kernel metadata change unstaged.
- Commit: `dfbf55a Protect R3D-Diff research snapshot`.

Audit tool:
- Added `tools/audit_residual_bank_risk.py`.
- The tool does not train a backbone or diffusion model.
- It compares one or more residual banks against a query memory directory and reports:
  - train/val/test residual scale;
  - history similarity vs negative residual L1 Spearman;
  - PatchTST base MSE/MAE;
  - naive mean retrieval;
  - similarity-weighted prior;
  - shrinked prior for a fixed alpha grid;
  - oracle best and oracle softmax retrieval within the retrieved top-k set.
- It is designed to compare the current in-sample residual bank with a future OOF/cross-fit residual bank once that bank exists.

Pilot run:
- Dataset: ETTm1, `seq_len=336`, `pred_len=192`.
- Candidate residual bank:
  `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone`
- Query splits: `val,test`.
- Budget: `max_queries=512`, `top_k=5`.
- Output:
  - `r3ddiff_analysis/residual_bank_risk_ettm1_336_192_insample.json`
  - `r3ddiff_analysis/residual_bank_risk_ettm1_336_192_insample.md`

Key findings:
- Residual scale is clearly split-dependent:
  - train MSE `0.267287`, residual std `0.516972`;
  - val MSE `0.486566`, residual std `0.697499`;
  - test MSE `0.330884`, residual std `0.575214`.
- Naive retrieval is harmful on this subset:
  - val base MSE `0.466412` -> naive MSE `0.690909`;
  - test base MSE `0.326715` -> naive MSE `0.572336`.
- Similarity-weighted residual prior is similarly harmful:
  - val similarity prior MSE `0.691318`;
  - test similarity prior MSE `0.572719`.
- Oracle best among retrieved top-k residuals still does not beat the zero-residual/base predictor:
  - val oracle best MSE `0.697361`;
  - test oracle best MSE `0.593031`.
- History similarity vs residual consistency is split-unstable:
  - val Spearman `0.403445`;
  - test Spearman `-0.115545`.

Interpretation:
- This is not yet the requested OOF audit; it is the in-sample residual-bank baseline that the OOF bank must be compared against.
- The result strengthens the current paper claim that naive residual retrieval can be harmful.
- It also suggests that if OOF residuals further weaken the signal, learned reliability should remain a negative/appendix result rather than the core contribution.

## 2026-07-10 - Handoff Audit and Stage Decision

Goal: take over the existing R3D-Diff work without restarting or overwriting prior artifacts.

Audit file:
- `r3ddiff_analysis/current_progress_audit_2026-07-10.md`

GPU status:
- `nvidia-smi` succeeded at handoff start.
- Three NVIDIA GeForce RTX 4090 GPUs were visible and idle.

Git status:
- `main` is ahead of `origin/main` by 7 commits.
- R3D-Diff artifacts are mostly untracked:
  - `r3ddiff_analysis/`
  - `r3ddiff_memory/`
  - `scripts/r3ddiff/`
  - R3D-Diff tools under `tools/`
- The only tracked worktree change is notebook kernel metadata in `dataset_related.ipynb`.

Stage decision:
- Current stage is Stage 7, with partial Stage 8 evidence for 192-horizon strong-backbone comparisons.
- Strategy decision: Continue, not Repair or Restart.
- Reason: residual-memory export, retrieval, residual diffusion, calibration, summaries, coverage audit, and benchmark reports are all present and runnable; no systemic leakage was found in the inspected retrieval path.

Evidence caution:
- Existing 192-horizon results are valuable pilot evidence but not final paper evidence.
- Many calibrated runs use reduced budgets such as 32/64/128 queries and 2/4/8 samples.
- Reliability-gate learning is currently a negative/unstable result on the strong PatchTST residual setting.

Next unique highest-priority task:
- Create and run a full-budget evaluation-only script for already-trained best 192-horizon checkpoints, starting with Weather and ECL.
- Use 100 samples and a frozen full-test or predeclared query budget.
- Do not train new models until those existing checkpoints are evaluated under the frozen protocol.

Implementation update:
- Added `scripts/r3ddiff/eval_best_192_full_budget.sh`.
- The script is eval-only: it does not export residual memory and does not train new models.
- It runs `nvidia-smi` before evaluation, uses existing checkpoints, generates cached val/test samples, runs validation-selected calibration modes, and can refresh summary reports.
- Default datasets: `Weather ECL`.
- Default formal budget: `MAX_QUERIES=0`, `NUM_SAMPLES=100`, `SAMPLE_STEPS=20`.
- `MAX_QUERIES=0` means all available val/test queries through the existing `choose_indices` logic.
- Smoke validation completed for Weather with `MAX_QUERIES=4`, `NUM_SAMPLES=2`, `SAMPLE_STEPS=1`; output:
  `r3ddiff_analysis/full_budget_eval_192_smoke/weather_336_192_best_full/`.

Formal command to run first:
```bash
DATASETS="Weather" \
MAX_QUERIES=0 \
NUM_SAMPLES=100 \
SAMPLE_STEPS=20 \
OUTPUT_ROOT="r3ddiff_analysis/full_budget_eval_192" \
PYTHON=".venv/bin/python" \
GPU=2 \
scripts/r3ddiff/eval_best_192_full_budget.sh
```

Runtime outcome:
- Full Weather eval with `MAX_QUERIES=0`, `NUM_SAMPLES=100`, `SAMPLE_STEPS=20` exceeded a 1-hour command timeout.
- It completed and cached full validation samples for 5079 queries:
  `r3ddiff_analysis/full_budget_eval_192/weather_336_192_best_full/val_samples.npz`
- It did not complete test sample generation; no full-test metrics were produced.
- Weather `MAX_QUERIES=2048` also exceeded available runtime during calibration/reporting.
- It completed and cached both val/test samples:
  `r3ddiff_analysis/frozen_eval_192_q2048/weather_336_192_best_full/val_samples.npz`
  `r3ddiff_analysis/frozen_eval_192_q2048/weather_336_192_best_full/test_samples.npz`
- Metrics for q2048 were not produced because the current calibration tool loads/copies too much data at once.

Completed fixed-budget evidence:
- Weather-192 q512 completed with `NUM_SAMPLES=100`, `SAMPLE_STEPS=20`.
- Output:
  `r3ddiff_analysis/frozen_eval_192_q512/weather_336_192_best_full/sum_decomp_crps/calibration_metrics.txt`
- Protocol:
  - checkpoint: `r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5/r3ddiff_v0.pt`
  - max queries: `512`
  - samples: `100`
  - sampling steps: `20`
  - calibration mode: `sum_decomp`
  - narrow grid: `sum_scale in {1.0, 1.5}`, `residual_scale=0.5`
- Test metrics:
  - MSE `0.203347`
  - MAE `0.247111`
  - CRPS sample `0.218038`
  - D3U-style CRPS_SUM `0.320654`
  - PICP90 `0.901550`
- Interpretation:
  - This is a completed 100-sample fixed-query pilot, not full-test evidence.
  - CRPS is close to but still worse than the MMPD Weather average target `0.199`.
  - CRPS remains better than RATD Weather average target `0.301`, but the protocol is not RATD-matched.
  - Next repair should make calibration metric computation chunked/streaming so q2048 and full-test cached samples can be scored without timeout.

Chunked scoring repair:
- Added `tools/score_cached_r3ddiff_samples.py`.
- It reads `val_samples.npz` and `test_samples.npz` from an existing cached evaluation directory and computes `sum_decomp` metrics in chunks.
- q512 chunked scoring was checked against `tools/calibrate_r3ddiff_all.py`; CRPS and CRPS_SUM matched to normal floating-point tolerance.
- Fixed a `sample_std_mean` aggregation bug during this check; q2048 metrics below were generated after the fix.

Completed stronger fixed-budget evidence:
- Weather-192 q2048 completed from cached samples with `NUM_SAMPLES=100`, `SAMPLE_STEPS=20`.
- Output:
  `r3ddiff_analysis/frozen_eval_192_q2048/weather_336_192_best_full/sum_decomp_crps/calibration_metrics.txt`
- Test metrics:
  - MSE `0.197057`
  - MAE `0.243054`
  - CRPS sample `0.214771`
  - D3U-style CRPS_SUM `0.307191`
  - PICP90 `0.906520`
  - sample std mean `0.447472`
- Interpretation:
  - This is stronger than the q512 evidence and uses 100 samples, but it is still a fixed-query subset, not full test.
  - It remains better than RATD Weather average CRPS target `0.301`.
  - It remains worse than MMPD Weather average CRPS target `0.199`.
  - The existing benchmark report still selects the older lower-CRPS small-budget Weather run (`0.210846`) because it sorts by best CRPS. Treat q2048 as the more credible Weather checkpoint audit result until full-test scoring is practical.

## 2026-07-10 - ECL-192 Fixed-Budget Evaluation

Goal: extend the post-audit 100-sample checkpoint evaluation from Weather to ECL/Electricity without training new models.

GPU status:
- `nvidia-smi` succeeded before evaluation.
- During/after ECL runs, GPU0 showed about `3315MiB` allocated with no process listed by `nvidia-smi`.
- Because the GPU did not disappear, the hard stop rule did not trigger; however, no further large GPU evaluation should be launched until this residual allocation clears or the next run is deliberately placed on an idle GPU.

ECL q512 attempt:
- Command family: `scripts/r3ddiff/eval_best_192_full_budget.sh`
- Settings:
  - `DATASETS="ECL"`
  - `MAX_QUERIES=512`
  - `NUM_SAMPLES=100`
  - `SAMPLE_STEPS=20`
- Output status:
  - val cache completed:
    `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/val_samples.npz`
  - test cache and final metrics did not complete before timeout.

ECL q128 completed result:
- Output:
  `r3ddiff_analysis/frozen_eval_192_q128/ECL_336_192_best_full/sum_decomp_crps/calibration_metrics.txt`
- Protocol:
  - checkpoint: `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt`
  - max queries: `128`
  - samples: `100`
  - sampling steps: `20`
  - calibration mode: `sum_decomp`
  - selected by CRPS
- Test metrics:
  - MSE `0.146819`
  - MAE `0.241546`
  - CRPS sample `0.187198`
  - D3U-style CRPS_SUM `0.130359`
  - PICP90 `0.713342`
- Interpretation:
  - This is fixed-query evidence, not full-test evidence.
  - It improves over the MMPD Electricity average CRPS target `0.191` under this q128 protocol.
  - It also improves over RATD Electricity average CRPS target `0.373`.
  - Because query budget is only 128, this should be treated as promising but not final paper evidence.

Updated reports:
- Refreshed:
  - `r3ddiff_analysis/r3ddiff_results_summary.json`
  - `r3ddiff_analysis/r3ddiff_results_summary.tsv`
  - `r3ddiff_analysis/benchmark_report.md`
- Initial refresh made a reporting-policy mistake: fixed-query and reduced-budget rows could appear in main target tables.
- Repair:
  - `tools/make_r3ddiff_benchmark_report.py` now excludes fixed-query audit and `_qN`/`_sN` budget-limited runs from the main target tables by default.
  - It lists fixed-query audits and budget-limited calibrations in separate sections.
  - `tools/summarize_r3ddiff_results.py` now writes `diagnostic`, `fixed_query_audit`, and `budget_limited` fields to JSON/TSV.
  - The default TSV printout excludes diagnostic rows; the complete JSON still preserves every row.
- Current conservative benchmark status after this repair:
  - Electricity/ECL main-table CRPS is `0.200186`, so it is still worse than the MMPD Electricity average target `0.191`.
  - The better ECL q128 fixed-query result (`0.187198`) remains promising but is explicitly listed as fixed-query evidence, not full-protocol evidence.

Resumable sample-cache repair:
- Added optional per-batch sample part caching to `tools/calibrate_r3ddiff_sampling.py`.
- Added `--sample_part_cache_dir` to `tools/calibrate_r3ddiff_all.py` and `tools/calibrate_r3ddiff_sampling.py`.
- Updated `scripts/r3ddiff/eval_best_192_full_budget.sh` to enable part caching by default:
  `--sample_part_cache_dir "${output_dir}/sample_part_cache"`.
- Behavior:
  - Complete split caches remain the canonical files:
    `val_samples.npz` and `test_samples.npz`.
  - During generation, each eval batch is also saved as:
    `sample_part_cache/val_sample_parts/part_*.npz` or
    `sample_part_cache/test_sample_parts/part_*.npz`.
  - If a wall-time timeout interrupts generation before the final split cache is written, rerunning the same command skips already completed batch parts and continues from the first missing/mismatched part.
  - Cached parts are shape-checked against the current batch and `num_samples`, so changing `EVAL_BATCH_SIZE` or `NUM_SAMPLES` does not silently reuse incompatible parts.
- Verification:
  - `python -m py_compile` passed for the modified Python tools.
  - `bash -n scripts/r3ddiff/eval_best_192_full_budget.sh` passed.
  - `tools/calibrate_r3ddiff_all.py --help` exposes `--sample_part_cache_dir`.
- No new GPU evaluation was launched in this repair pass because GPU0 still showed about `3315MiB` allocated with no process listed; GPU1/GPU2 remained visible and idle.

Part-cache smoke verification:
- Ran a tiny Weather-192 eval on GPU1:
  `MAX_QUERIES=4`, `NUM_SAMPLES=2`, `SAMPLE_STEPS=1`, `EVAL_BATCH_SIZE=2`,
  `OUTPUT_ROOT=r3ddiff_analysis/part_cache_smoke`, `REFRESH_REPORTS=0`.
- Output:
  `r3ddiff_analysis/part_cache_smoke/weather_336_192_best_full/`.
- First run wrote:
  - `sample_part_cache/val_sample_parts/part_00000.npz`
  - `sample_part_cache/val_sample_parts/part_00001.npz`
  - `sample_part_cache/test_sample_parts/part_00000.npz`
  - `sample_part_cache/test_sample_parts/part_00001.npz`
  - final `val_samples.npz` and `test_samples.npz`
- Observed shapes:
  - final split samples: `(4, 2, 192, 21)`
  - each part samples: `(2, 2, 192, 21)`
- Resume simulation:
  - moved final `val_samples.npz` and `test_samples.npz` aside to `.pre_resume_check.npz`;
  - reran the same command;
  - logs showed all four part files were loaded, not regenerated;
  - rebuilt final split caches matched the pre-resume copies exactly for every stored field.
- Smoke metrics are diagnostic only and must not be used as paper evidence:
  - best `sum_decomp_crps` test CRPS `0.295081`
  - best `sum_decomp_crps` CRPS_SUM `0.549537`

ECL q512 continuation and chunk-cache repair:
- Attempted to continue ECL-192 q512 on GPU1 with the existing validation cache:
  `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/val_samples.npz`.
- Settings:
  - `MAX_QUERIES=512`
  - `NUM_SAMPLES=100`
  - `SAMPLE_STEPS=20`
  - checkpoint: `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt`
- Runtime findings:
  - `EVAL_BATCH_SIZE=128` timed out after 30 minutes before any test part was saved.
  - `EVAL_BATCH_SIZE=16`, serial sample generation, saved one test part:
    `sample_part_cache/test_sample_parts/part_00000.npz`.
  - The serial part had shape `(16, 100, 192, 321)` but no `sample_chunk_size` metadata, because it was created before the chunk metadata patch.
  - `EVAL_BATCH_SIZE=16`, `SAMPLE_CHUNK_SIZE=10` still timed out before finishing a full part, so full-part checkpointing alone is not granular enough for ECL.
- Repair:
  - Added optional sample chunking via `--sample_chunk_size`.
  - `scripts/r3ddiff/eval_best_192_full_budget.sh` defaults `SAMPLE_CHUNK_SIZE=10`.
  - Added chunk-level cache files under:
    `part_*.npz.chunks/sample_*.npz`.
  - A run can now resume inside a single eval batch, not only between completed eval batches.
  - Full part files and final split caches store `sample_chunk_size` metadata.
  - Existing part files without matching `sample_chunk_size` metadata are ignored when chunk size differs, preventing silent mixing of serial and chunked generation.
- Chunk-cache smoke verification:
  - Ran Weather-192 with `MAX_QUERIES=4`, `NUM_SAMPLES=4`, `SAMPLE_STEPS=1`, `EVAL_BATCH_SIZE=2`, `SAMPLE_CHUNK_SIZE=2`.
  - Output:
    `r3ddiff_analysis/sample_chunk_part_smoke/weather_336_192_best_full/`.
  - The run wrote chunk files such as:
    `sample_part_cache/test_sample_parts/part_00000.npz.chunks/sample_00000.npz`
    and assembled full part files plus final split caches.
  - Resume simulation moved final split caches and one full part aside, then reran the same command.
  - Logs showed chunk files were loaded to rebuild the missing part, while intact parts were loaded directly.
  - Rebuilt `val_samples.npz` and `test_samples.npz` matched the pre-resume copies exactly for every stored field.

Query-chunk and pair-cache repair:
- Added `--query_chunk_size` so one eval batch can be split into smaller query parts before sample generation.
- Added split-level pair caches under `sample_part_cache/*_pairs_*.npz`.
  This prevents repeated ECL train/test split loading and retrieval computation across continuation attempts.
- Pair-cache smoke verification:
  - Ran Weather-192 with `MAX_QUERIES=4`, `NUM_SAMPLES=2`, `SAMPLE_STEPS=1`, `EVAL_BATCH_SIZE=2`, `QUERY_CHUNK_SIZE=1`, `SAMPLE_CHUNK_SIZE=1`.
  - First run wrote:
    - `val_pairs_mq4_seed2022_topk5_mc0.npz`
    - `test_pairs_mq4_seed2023_topk5_mc0.npz`
    - one-query sample parts for both splits.
  - After moving final split caches aside, rerunning loaded both pair caches and all sample parts; rebuilt final caches matched the pre-check copies exactly.

ECL q512 latest continuation state:
- The q512 ECL run now has:
  - existing validation cache:
    `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/val_samples.npz`
  - saved test pair cache:
    `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/sample_part_cache/test_pairs_mq512_seed2023_topk5_mc0.npz`
  - 84 complete chunks for test query part 0:
    `sample_part_cache/test_sample_parts/part_00000.npz.chunks/sample_00000.npz` through `sample_00083.npz`
  - no complete final `test_samples.npz` yet.
- The latest q512 command used:
  - `EVAL_BATCH_SIZE=16`
  - `QUERY_CHUNK_SIZE=1`
  - `SAMPLE_CHUNK_SIZE=1`
- An interrupted atomic write left a zero-byte temporary file:
  `sample_00084.npz.tmp.npz`.
  It is ignored by the loader because it is not the canonical `sample_00084.npz` path; rerunning should overwrite the temp path and continue from `sample_00084`.
- Practical implication:
  - The next q512 continuation should first finish the remaining 16 chunks of `part_00000`, assemble that one-query part, then continue to `part_00001`.
  - Full q512 at 100 samples remains expensive; the cache now makes progress durable but does not make it cheap.

ECL q512 continuation progress update:
- Optimized resume behavior in `tools/calibrate_r3ddiff_sampling.py`:
  - during generation, existing completed part files are now skipped without loading their arrays;
  - all part arrays are loaded only after the split is complete and final `test_samples.npz` can be assembled.
  This avoids spending each continuation reloading hundreds of completed one-query parts before reaching the missing part.
- After this repair, q512 ECL progressed from 84 chunks of `part_00000` to:
  - 337 complete one-query test parts: `part_00000.npz` through `part_00336.npz`
  - partial `part_00337.npz` with 65/100 chunks complete
  - no final `test_samples.npz` yet.
- The q512 run still uses:
  - `MAX_QUERIES=512`
  - `NUM_SAMPLES=100`
  - `SAMPLE_STEPS=20`
  - `EVAL_BATCH_SIZE=16`
  - `QUERY_CHUNK_SIZE=1`
  - `SAMPLE_CHUNK_SIZE=1`
- Latest resume logs are under:
  `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/q512_resume_*.log`

## 2026-07-08 - Reliability-Weighted Residual Consistency

Goal: improve the PatchTST-backbone R3D-Diff distribution quality, especially CRPS, without relying on oracle information at inference.

Change:
- Added an optional training-only residual consistency regularizer in `tools/train_r3ddiff_v0.py`.
- The regularizer builds an oracle reliability target from train/val retrieved residual L1 distances only during training.
- Inference remains unchanged: it still uses history-similarity retrieval prior and uncertainty.
- Default `--consistency_weight 0.0` preserves previous behavior.

Smoke test:
- Command: `uv run python tools/train_r3ddiff_v0.py ... --max_train_queries 64 --max_val_queries 32 --max_test_queries 32 --epochs 1 --device cpu --consistency_weight 0.05`
- Result: completed successfully and produced metrics in `r3ddiff_analysis/smoke_consistency_cpu/`.
- Observation: consistency loss scale is much larger than diffusion loss, so formal sweeps should start small: `0.002`, `0.005`, `0.01`.

Formal run script:
- `scripts/r3ddiff/train_patchtst_consistency_ETTm1_192.sh`
- Uses the current strong PatchTST memory:
  `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone`
- Writes separate outputs under:
  `r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_consistency_cw*`

Blocked runtime note:
- At the time of implementation, `nvidia-smi` failed with `Failed to initialize NVML: Unknown Error`.
- `CUDA_VISIBLE_DEVICES=2 uv run python` reported `torch.cuda.is_available() == False`.
- GPU formal training was therefore not started in this turn.

## 2026-07-08 - D3U-Style Quantile Evaluation

Goal: avoid comparing R3D-Diff to RATD/MMPD using a mismatched CRPS implementation.

Change:
- Added D3U-style quantile CRPS and CRPS_sum to `tools/train_r3ddiff_v0.py`.
- Added the same metrics to `tools/evaluate_r3ddiff_modes.py`.
- Added `tools/summarize_r3ddiff_results.py` to aggregate experiment directories and report gaps to RATD/MMPD reference targets.

Notes:
- Existing experiment directories do not contain the new `*_crps_quantile_d3u` fields, so the summary tool falls back to the older sample CRPS for old runs.
- New formal runs will write both old sample CRPS and D3U-style quantile CRPS fields.
- Current GPU status remained unavailable: NVML failed and PyTorch reported no CUDA devices.

Correction:
- D3U's per-variable CRPS is computed with the `CRPS` package; the vectorized `sample_crps` in this repo is the closest matching main CRPS.
- D3U's CRPS_sum uses quantile pinball loss normalized by `sum(abs(target))`.
- Result summaries therefore sort main CRPS by `*_crps_sample`, while preferring D3U-style quantile fields for CRPS_sum when available.

## 2026-07-08 - Validation-Calibrated Sampling Scale

Goal: improve distribution calibration without retraining, then reuse the same sweep after consistency-loss training.

Change:
- Added `tools/calibrate_r3ddiff_sampling.py`.
- Added `scripts/r3ddiff/calibrate_patchtst_ETTm1_192.sh`.
- The tool generates samples once, sweeps scales around a fixed center, selects the best validation scale, and reports test metrics.
- Default center is `sample_mean`, which preserves point MSE while changing distribution spread.

Smoke test:
- Command used CPU with 16 val/test queries, 4 samples, and 2 sample steps.
- Output: `r3ddiff_analysis/smoke_calibration_cpu/`.
- Observation: validation CRPS improved monotonically from scale `0.5` to `1.5` in the smoke run, suggesting current samples are under-dispersed at that tiny setting.

Formal run when GPU is available:
- `GPU=2 bash scripts/r3ddiff/calibrate_patchtst_ETTm1_192.sh`

## 2026-07-08 - Cross-Dataset Expansion Plan

Goal: move beyond ETTm1 and cover datasets required for RATD/MMPD comparisons.

Coverage audit:
- Added `tools/audit_r3ddiff_coverage.py`.
- Output: `r3ddiff_analysis/coverage_audit.json`.
- Current status:
  - ETTm1 has PatchTST checkpoints for 96/192/336/720; only 192 has R3D memory/results.
  - Weather has PatchTST checkpoints for 96/192/336/720; memory export is needed.
  - Traffic has PatchTST checkpoints for 96/192/336/720; memory export is needed.
  - Exchange and Electricity have data and scripts, but no matching PatchTST checkpoints yet.

Weather-192 pipeline:
- Added `scripts/r3ddiff/weather_patchtst_r3d_192.sh`.
- It exports Weather-192 residual memory from the existing PatchTST checkpoint, trains R3D with consistency weights `0`, `0.002`, `0.005`, then runs validation-calibrated sampling.
- CPU smoke export succeeded for Weather-192 val split:
  `r3ddiff_memory/smoke_weather_336_192_PatchTST_val/val.npz`
- Smoke export metrics: val MSE `0.459308`, MAE `0.326523`.

Backbone queue:
- Added `scripts/r3ddiff/train_missing_patchtst_backbones.sh` for Exchange and Electricity PatchTST checkpoints.
- This should run after Weather-192 because Weather already has checkpoint coverage and is directly related to RATD/MMPD.

## 2026-07-08 - Existing-Backbone Batch Pipeline

Goal: turn existing PatchTST checkpoints into comparable R3D-Diff results without writing one script per dataset/horizon.

Change:
- Added `scripts/r3ddiff/run_existing_patchtst_r3d.sh`.
- Default queue: `DATASETS="ETTm1 Weather Traffic"` and `HORIZONS="192"`.
- Each target runs:
  1. residual memory export if missing,
  2. R3D training with consistency weights `0`, `0.002`, `0.005`,
  3. validation-calibrated sampling for both `crps` and `crps_sum`.

Calibration update:
- `scripts/r3ddiff/calibrate_patchtst_ETTm1_192.sh` now runs both `crps` and `crps_sum` calibration targets by default.
- `scripts/r3ddiff/weather_patchtst_r3d_192.sh` now also runs both calibration targets by default.
- `tools/summarize_r3ddiff_results.py` now includes `best_scale` and `select_metric` columns for calibration outputs.

Validation:
- Bash syntax checks passed for:
  - `scripts/r3ddiff/run_existing_patchtst_r3d.sh`
  - `scripts/r3ddiff/weather_patchtst_r3d_192.sh`
  - `scripts/r3ddiff/calibrate_patchtst_ETTm1_192.sh`
- Python compile checks passed for the updated R3D tools.

Preferred GPU command:
- `GPU=2 DATASETS="Weather" HORIZONS="192" bash scripts/r3ddiff/run_existing_patchtst_r3d.sh`
- Then expand to `DATASETS="ETTm1 Weather Traffic" HORIZONS="96 192 336 720"` once the 192-horizon smoke is clean.

## 2026-07-08 - Sum-Decomposed Calibration for CRPS_SUM

Goal: directly target the joint/channel-sum distribution used by CRPS_SUM.

Change:
- Extended `tools/calibrate_r3ddiff_sampling.py` with `--calibration_mode sum_decomp`.
- `sum_decomp` decomposes sample deviations into:
  - channel-common component: affects the summed trajectory and CRPS_SUM strongly,
  - channel-residual component: preserves per-channel diversity and CRPS.
- Added separate grids:
  - `--sum_scales`
  - `--residual_scales`
- Updated ETTm1, Weather, and generic existing-backbone scripts to use `sum_decomp` by default.
- Updated `tools/summarize_r3ddiff_results.py` to show `calibration_mode`, `best_sum_scale`, and `best_residual_scale`.

Smoke test:
- CPU smoke command used 16 val/test queries, 4 samples, and 2 sampling steps.
- Output: `r3ddiff_analysis/smoke_calibration_sum_decomp_cpu/`.
- Best validation CRPS_SUM setting in the smoke run:
  `best_sum_scale=1.5`, `best_residual_scale=1.0`.

Interpretation:
- The optimal channel-common scale can differ from the per-channel residual scale, so CRPS_SUM should be tuned separately rather than relying on a single global sample scale.

## 2026-07-08 - Retrieval-Blend Calibration

Goal: test whether topK retrieved residual trajectories can provide useful joint residual covariance beyond diffusion noise.

Change:
- Extended `tools/calibrate_r3ddiff_sampling.py` with `--calibration_mode retrieval_blend`.
- The tool now builds a query-wise retrieval residual bank from topK residuals:
  `retrieval_deviation = shrink_alpha * retrieved_residual - weighted_prior`.
- Calibrated samples are:
  `center + gen_scale * generated_deviation + retrieval_scale * retrieval_deviation`.
- Added grids:
  - `--gen_scales`
  - `--retrieval_scales`
- Updated ETTm1, Weather, and generic existing-backbone scripts to run both `sum_decomp` and `retrieval_blend`.
- Updated result summaries with `best_gen_scale` and `best_retrieval_scale`.

Smoke test:
- CPU smoke output: `r3ddiff_analysis/smoke_calibration_retrieval_blend_cpu/`.
- In the tiny ETTm1-192 smoke run, validation selected:
  `best_gen_scale=1.0`, `best_retrieval_scale=0.0`.

Interpretation:
- Retrieval residual trajectories should not be blindly injected.
- The validation gate is necessary: if retrieval covariance helps on Weather/Traffic or larger samples, it will choose `retrieval_scale > 0`; otherwise it safely falls back to generated samples.

## 2026-07-08 - Benchmark Report Against RATD/MMPD

Goal: make the current target gaps explicit and prevent smoke/diagnostic runs from being mistaken for paper-comparable results.

Change:
- Added `tools/make_r3ddiff_benchmark_report.py`.
- Generated `r3ddiff_analysis/benchmark_report.md`.
- Diagnostic directories such as `smoke`, `small`, and eval-only runs are excluded by default.
- Added `r3ddiff_analysis/next_gpu_runs.md` with the preferred GPU execution order.

Current formal status:
- ETTm1-192 formal R3D result:
  - MSE `0.3276` vs MMPD horizon target `0.3550`: win by `0.0274`.
  - CRPS `0.2960` vs MMPD horizon target `0.2590`: still worse by `0.0370`.
- MMPD ETTm1 average:
  - MSE `0.3276` vs target `0.3370`: win by `0.0094`.
  - CRPS `0.2960` vs target `0.2700`: still worse by `0.0260`.
- Weather/Exchange/Electricity RATD rows are still empty because comparable R3D results have not been produced yet.

Immediate implication:
- The next meaningful experiment is Weather-192, not another local ETTm1-only diagnostic.

## 2026-07-08 - Correlated Channel Noise Training

Goal: move CRPS_SUM improvement from post-hoc calibration into the diffusion training distribution.

Change:
- Added `--common_noise_train` and `--common_noise_sample` to `tools/train_r3ddiff_v0.py`.
- Training noise is now optionally:
  `sqrt(1-rho) * iid_noise + sqrt(rho) * channel_common_noise`.
- Sampling can use the same kind of channel-common noise through `--common_noise_sample`.
- Default `rho=0` preserves all old behavior.
- Updated:
  - `tools/calibrate_r3ddiff_sampling.py`
  - `tools/evaluate_r3ddiff_modes.py`
  - `tools/sweep_r3ddiff_sampling.py`
  - `tools/summarize_r3ddiff_results.py`
- Updated GPU scripts to sweep `COMMON_NOISE_TRAINS="0 0.25"` by default.

Smoke test:
- CPU smoke output: `r3ddiff_analysis/smoke_common_noise_cpu/`.
- Command used `common_noise_train=0.25`, `common_noise_sample=0.25`, 64/32/32 queries, 1 epoch.
- Result: training/evaluation completed and metrics include common-noise fields.

Interpretation:
- This is the first training-side mechanism specifically aimed at cross-channel joint variability, rather than only after-the-fact sample scaling.
- Formal value should be judged on Weather/Traffic CRPS_SUM and MMPD/RATD CRPS after GPU training.

## 2026-07-08 - Joint Uncertainty Conditioning

Goal: expose channel-common retrieval uncertainty to the denoiser without changing tensor shapes or breaking old checkpoints.

Change:
- Added `--joint_uncert_weight` to `tools/train_r3ddiff_v0.py`.
- The denoiser still receives four channel-sized inputs, but the uncertainty input becomes:
  `uncertainty + joint_uncert_weight * mean_channel(uncertainty)`.
- Default `joint_uncert_weight=0` preserves old behavior.
- Updated calibration/evaluation/summarization tools to propagate and report the field.
- Updated GPU scripts to sweep `JOINT_UNCERT_WEIGHTS="0 1"` by default.

Smoke test:
- CPU smoke output: `r3ddiff_analysis/smoke_joint_uncert_cpu/`.
- Command used `joint_uncert_weight=1`, 64/32/32 queries, 1 epoch.
- Result: training/evaluation completed and metrics include `joint_uncert_weight=1.0`.

Interpretation:
- This is a low-risk v2 condition: no architecture shape change, but the denoiser can distinguish per-channel uncertainty from shared/systemic uncertainty.
- It should be judged on Weather/Traffic formal runs, especially CRPS_SUM and PICP behavior.

## 2026-07-08 - Budgeted Weather-192 Quick Scan

Goal: make the next GPU run realistic and staged instead of launching the full combinatorial grid immediately.

Change:
- Parameterized training/calibration budgets in:
  - `scripts/r3ddiff/run_existing_patchtst_r3d.sh`
  - `scripts/r3ddiff/weather_patchtst_r3d_192.sh`
  - `scripts/r3ddiff/train_patchtst_consistency_ETTm1_192.sh`
- Added `scripts/r3ddiff/weather_192_quick_scan.sh`.
- Quick scan defaults:
  - `MAX_TRAIN_QUERIES=4096`
  - `MAX_VAL_QUERIES=1024`
  - `MAX_TEST_QUERIES=1024`
  - `EPOCHS=4`
  - `TRAIN_NUM_SAMPLES=10`
  - `TRAIN_SAMPLE_STEPS=10`
  - `CALIB_NUM_SAMPLES=20`
  - `CALIB_SAMPLE_STEPS=10`
  - `CALIBRATION_MODES="sum_decomp"`

Validation:
- Bash syntax checks passed for the updated scripts.
- Python compile checks passed for updated tools.

Preferred first GPU command:
- `GPU=2 bash scripts/r3ddiff/weather_192_quick_scan.sh`

## 2026-07-08 - Quick-Scan to Formal Config Selector

Goal: automatically turn quick-scan outputs into a smaller formal-run command.

Change:
- Added `tools/select_r3ddiff_formal_configs.py`.
- The selector:
  - filters by dataset and horizon,
  - excludes diagnostic runs by default,
  - ranks configs by `crps`, `crps_sum`, or a balanced score,
  - extracts `consistency_weight`, `common_noise_train`, `joint_uncert_weight`,
    `calibration_mode`, and `select_metric`,
  - emits a ready-to-run formal command.

Dry run:
- `ETTm1-192` selection works on existing formal results, but currently falls back to old configs because the new grid has not been run yet.
- `Weather-192` selection correctly reports that no non-diagnostic quick-scan results exist yet and instructs to run:
  `GPU=2 bash scripts/r3ddiff/weather_192_quick_scan.sh`.

Post-run command:
- `uv run python tools/select_r3ddiff_formal_configs.py --root r3ddiff_analysis --dataset Weather --horizon 192 --objective balanced --top_k 4 --output r3ddiff_analysis/formal_config_selection_weather_192.md`

## 2026-07-08 - All-in-One Calibration Runner

Goal: reduce redundant sampling in Weather/Traffic quick scans and formal runs.

Change:
- Added `tools/calibrate_r3ddiff_all.py`.
- The runner generates validation/test samples once per checkpoint, then evaluates multiple calibration modes and selection metrics in memory.
- It writes one subdirectory per `(calibration_mode, select_metric)` pair, for example:
  - `sum_decomp_crps`
  - `sum_decomp_crps_sum`
  - `retrieval_blend_crps`
  - `retrieval_blend_crps_sum`
- Updated `scripts/r3ddiff/run_existing_patchtst_r3d.sh` and `scripts/r3ddiff/weather_patchtst_r3d_192.sh` to call the all-in-one runner.

Validation:
- Python compile checks passed for the calibration and summary tools.
- Bash syntax checks passed for the Weather and generic R3D scripts.
- CPU smoke output: `r3ddiff_analysis/smoke_calibration_all_cpu/`.
- `tools/summarize_r3ddiff_results.py` successfully collected all four smoke calibration subdirectories.

Immediate implication:
- The next GPU run should use the existing quick-scan entrypoint:
  `GPU=2 bash scripts/r3ddiff/weather_192_quick_scan.sh`

## 2026-07-08 - Shared Residual Head for Channel-Sum Distribution

Goal: improve CRPS_SUM by giving the denoiser an explicit channel-common residual/noise component.

Change:
- Added `--common_head_scale` to `tools/train_r3ddiff_v0.py`.
- When `common_head_scale > 0`, `R3DResidualDenoiser` predicts:
  - the existing per-channel output, plus
  - a shared one-channel head expanded across all channels.
- This shared head is zero-initialized and scaled by `common_head_scale`.
- Default `common_head_scale=0` preserves old model structure and old checkpoint loading.
- Updated `tools/sweep_r3ddiff_sampling.py` so checkpoints with the shared head are reconstructed correctly.
- Calibration outputs, result summaries, and formal-config selection now report `common_head_scale`.
- Updated GPU scripts to sweep `COMMON_HEAD_SCALES="0 0.5"` by default.

Smoke tests:
- Python compile checks passed for training, loading, calibration, summary, and selection tools.
- Bash syntax checks passed for:
  - `scripts/r3ddiff/run_existing_patchtst_r3d.sh`
  - `scripts/r3ddiff/weather_patchtst_r3d_192.sh`
  - `scripts/r3ddiff/weather_192_quick_scan.sh`
  - `scripts/r3ddiff/train_patchtst_consistency_ETTm1_192.sh`
- CPU training smoke output: `r3ddiff_analysis/smoke_common_head_cpu/`.
- CPU all-in-one calibration smoke output: `r3ddiff_analysis/smoke_common_head_calibration_cpu/`.

Interpretation:
- This is a targeted architecture candidate for the RATD/MMPD joint-distribution gap.
- It should be judged on Weather/Traffic quick scans, especially CRPS_SUM and PICP, not on the tiny CPU smoke metrics.

## 2026-07-08 - Retrieval-Strength Hyperparameter Sweep

Goal: directly test the observed weakness of RATD-style retrieval: history similarity does not guarantee residual/future similarity.

Change:
- Added script-level sweeps for:
  - `TOP_KS`
  - `SHRINK_ALPHAS`
  - `SOFTMAX_TEMPERATURES`
- Output directories now include retrieval configuration:
  `_tk{top_k}_sa{shrink_alpha}_st{softmax_temperature}_...`
- Training and calibration now use the same `top_k`.
- Calibration metrics now record `top_k`, `shrink_alpha`, and `softmax_temperature`.
- Result summaries and formal-config selection report these fields and emit them in generated formal commands.
- Weather-192 quick scan now defaults to:
  - `TOP_KS="5"`
  - `SHRINK_ALPHAS="0 0.02 0.05 0.08"`
  - `SOFTMAX_TEMPERATURES="0.15"`

Rationale:
- `shrink_alpha=0` is the critical control: it turns off retrieved residual mean injection while still allowing the model/calibration stack to use uncertainty and generated residual samples.
- If `shrink_alpha=0` wins, that is evidence that direct residual prior injection is harmful on that dataset.
- If `shrink_alpha=0.08` wins, retrieval residual prior is useful after reliability/consistency and calibration.

Validation:
- Python compile checks passed for calibration, summary, and selection tools.
- Bash syntax checks passed for:
  - `scripts/r3ddiff/run_existing_patchtst_r3d.sh`
  - `scripts/r3ddiff/weather_patchtst_r3d_192.sh`
  - `scripts/r3ddiff/weather_192_quick_scan.sh`
  - `scripts/r3ddiff/train_patchtst_consistency_ETTm1_192.sh`
- Selector parsing smoke confirmed `_tk..._sa..._st...` directory names recover the expected values.

## 2026-07-08 - Decoupled Retrieval Mean and Retrieval Covariance

Goal: test whether retrieved residual trajectory shapes/covariance are useful even when retrieved residual mean prior is harmful.

Issue found:
- `retrieval_residual_bank` previously multiplied retrieved residuals by `shrink_alpha`.
- Therefore `shrink_alpha=0` disabled both:
  - retrieved residual mean prior, and
  - retrieved residual deviations used by `retrieval_blend`.
- This prevented the key control: "no retrieval mean, but allow retrieval covariance if validation likes it."

Change:
- Added `--retrieval_bank_scale` to:
  - `tools/calibrate_r3ddiff_sampling.py`
  - `tools/calibrate_r3ddiff_all.py`
- `shrink_alpha` now controls residual prior injection.
- `retrieval_bank_scale` controls retrieved residual deviation bank strength.
- Default remains backward-compatible: if `retrieval_bank_scale` is omitted, it falls back to `shrink_alpha`.
- GPU scripts set `RETRIEVAL_BANK_SCALE="1.0"` so Weather quick scans can evaluate raw retrieved residual covariance even when `SHRINK_ALPHAS` includes `0`.
- Result summaries and formal command generation now preserve `retrieval_bank_scale`.

Smoke test:
- CPU calibration smoke output:
  `r3ddiff_analysis/smoke_retrieval_bank_decoupled_cpu/`
- Command used:
  `--shrink_alpha 0 --retrieval_bank_scale 1.0 --calibration_modes retrieval_blend`
- Metrics JSON confirms:
  - `shrink_alpha=0.0`
  - `retrieval_bank_scale=1.0`
- Tiny validation selected `best_retrieval_scale=0.0`, which is acceptable: it shows the validation gate can reject retrieval covariance when it is not helpful.

Interpretation:
- The formal Weather/Traffic quick scans can now distinguish three cases:
  1. retrieval mean prior helps,
  2. retrieval covariance helps but mean prior hurts,
  3. retrieval should be rejected entirely.

## 2026-07-08 - Retrieval Prior Strength Diagnostic

Goal: choose `shrink_alpha` candidates from residual-memory evidence instead of only guessing.

Change:
- Added `tools/sweep_retrieval_prior.py`.
- Added `scripts/r3ddiff/sweep_retrieval_prior_existing.sh`.
- The tool evaluates `mu + shrink_alpha * retrieved_residual_prior` without training diffusion.
- It sweeps:
  - `top_k`
  - softmax temperature over history similarity
  - `shrink_alpha`
- It reports base MSE/MAE, prior MSE/MAE, deltas, raw prior L1 error, and oracle per-query shrink potential.

CPU diagnostic:
- Ran a fast ETTm1-192 sweep on existing PatchTST residual memory:
  `r3ddiff_analysis/ETTm1_336_192_retrieval_prior_sweep_fast_cpu/`
- Search:
  - `top_k in {1, 5}`
  - `temperature=0.15`
  - `shrink_alpha in {0, 0.02, 0.05, 0.08, 0.12, 0.2}`
  - 128 val/test queries
- Best validation MSE row:
  - `top_k=5`
  - `temperature=0.15`
  - `shrink_alpha=0.02`
  - val MSE delta `-0.000224`
  - test MSE delta `-0.000668`
- Oracle per-query shrink still has much larger potential:
  - val oracle MSE delta `-0.020756`
  - oracle alpha mean about `0.173`

Interpretation:
- Fixed `shrink_alpha=0.08` is not obviously optimal; very small shrink (`0.02` or `0.05`) should be included.
- The oracle gap suggests a learned or validation-gated per-query shrink remains a promising direction.
- Updated Weather quick scan default:
  `SHRINK_ALPHAS="0 0.02 0.05 0.08"`.

Validation:
- Python compile passed for `tools/sweep_retrieval_prior.py`.
- Bash syntax passed for `scripts/r3ddiff/sweep_retrieval_prior_existing.sh`.

## 2026-07-08 - Uncertainty-Adaptive Retrieval Prior Shrink

Goal: approximate the oracle per-query shrink signal without using future/residual labels at inference.

Motivation:
- Retrieval prior diagnostic found fixed `shrink_alpha` has only small gains, but oracle per-query shrink has much larger potential.
- A label-free proxy is retrieval disagreement: if topK retrieved residuals disagree strongly, the retrieved residual mean should be trusted less.

Change:
- Added `--prior_shrink_mode` to `tools/train_r3ddiff_v0.py`:
  - `global`: old behavior, `prior = shrink_alpha * raw_prior`.
  - `uncertainty`: adaptive behavior,
    `prior = shrink_alpha * exp(-mean_retrieval_uncertainty / prior_shrink_tau) * raw_prior`.
- Added `--prior_shrink_tau`.
- Calibration tools reconstruct the checkpoint with the same prior shrink mode/tau.
- Result summaries and formal config selection now report:
  - `prior_shrink_mode`
  - `prior_shrink_tau`
- GPU scripts now support:
  - `PRIOR_SHRINK_MODES`
  - `PRIOR_SHRINK_TAUS`
- Weather quick scan defaults include:
  - `PRIOR_SHRINK_MODES="global uncertainty"`
  - `PRIOR_SHRINK_TAUS="0.5"`

Validation:
- Python compile checks passed for training, calibration, summary, and selector tools.
- Bash syntax checks passed for updated R3D scripts.
- CPU training smoke:
  `r3ddiff_analysis/smoke_prior_uncert_shrink_cpu/`
- CPU all-in-one calibration smoke:
  `r3ddiff_analysis/smoke_prior_uncert_shrink_calibration_cpu/`
- Metrics JSON confirms `prior_shrink_mode="uncertainty"` and `prior_shrink_tau=0.5` are preserved through training and calibration.

Interpretation:
- This is the first inference-safe per-query shrink mechanism.
- It targets the exact failure mode "x similar but residual not similar" by reducing prior injection when retrieved residuals disagree.

## 2026-07-08 - Weather-192 Stage-1 Protocol and GPU Smoke

Goal: move from ETTm1-only optimization to a cross-dataset baseline decision.

Protocol update:
- Added `r3ddiff_analysis/baseline_protocol.md`.
- Fixed three comparison tracks:
  - D3U-compatible focused track: seq_len 96, pred_len 192, metrics MSE/MAE/CRPS/CRPS_sum.
  - MMPD-compatible long-horizon track: seq_len 336, pred_len 96/192/336/720, metrics MSE/MAE/CRPS.
  - RATD-compatible retrieval track: history length 168, pred_len 96/192/336 average, metrics MSE/MAE/CRPS.
- Current decision set is ETTm1, Weather, Traffic, Electricity/ECL, Exchange.
- The near-term win criterion is at least 3/5 datasets.

Script update:
- Added `scripts/r3ddiff/weather_192_stage1_scan.sh`.
- The Stage-1 scan reduces the Weather sweep to:
  - `shrink_alpha in {0, 0.02, 0.05, 0.08, 0.12}`
  - `prior_shrink_mode in {global, uncertainty}`
  - `common_head_scale in {0, 0.5}`
  - fixed `consistency_weight=0`, `common_noise_train=0.25`, `joint_uncert_weight=1`.
- Updated `r3ddiff_analysis/next_gpu_runs.md` to recommend Stage-1 before the broader quick scan.

GPU smoke:
- Verified CUDA with `CUDA_VISIBLE_DEVICES=2`; visible device was NVIDIA GeForce RTX 4090.
- Exported full Weather-192 residual memory:
  `r3ddiff_memory/long_term_forecast_weather_336_192_PatchTST_R3DStrongBackbone`.
- Weather PatchTST memory metrics:
  - train MSE 0.455017, MAE 0.334566
  - val MSE 0.459308, MAE 0.326523
  - test MSE 0.195374, MAE 0.241837
- Ran a tiny one-config GPU smoke:
  - `shrink_alpha=0.02`
  - `prior_shrink_mode=uncertainty`
  - `common_noise_train=0.25`
  - `joint_uncert_weight=1`
  - `common_head_scale=0.5`
  - 512/256/256 query budget, 1 epoch, 2 samples.

Smoke result:
- Raw R3D test sample-mean MSE 0.207099, MAE 0.251643, CRPS 0.393849.
- Sum-decomposed calibrated result:
  `r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_tk5_sa0.02_psuncertainty_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_calibrated/sum_decomp_crps`
  - MSE 0.204665
  - MAE 0.247129
  - CRPS 0.260451
  - CRPS_sum 0.306237

Interpretation:
- Weather-192 now has a working R3D pipeline and appears strong on point metrics.
- Against RATD Weather averages, this smoke result wins MSE, MAE, and CRPS.
- Against MMPD Weather average, MSE wins but CRPS is still worse: 0.260451 vs 0.199.
- The next real run should execute the full Stage-1 scan to determine whether shrink mode, shrink strength, or common head improves CRPS enough before expanding to Traffic/Electricity/Exchange.

Validation:
- Bash syntax checks passed for the new Stage-1 script and the shared pipeline.
- Refreshed:
  - `r3ddiff_analysis/coverage_audit.json`
  - `r3ddiff_analysis/r3ddiff_results_summary.json`
  - `r3ddiff_analysis/benchmark_report.md`
  - `r3ddiff_analysis/formal_config_selection_weather_192.md`

Follow-up retrieval-prior diagnostic:
- The broad Weather prior sweep was too slow for 512-query multi-topK execution and timed out after 15 minutes, so it was replaced with a fast 128/128 diagnostic at `top_k=5`, temperature `0.15`.
- Output:
  `r3ddiff_analysis/weather_336_192_retrieval_prior_sweep_fast/retrieval_prior_sweep.md`.
- Best validation row:
  - `shrink_alpha=0.12`
  - val MSE delta `-0.003871`
  - test MSE delta `-0.000955`
  - val oracle alpha mean `0.1844`
  - val oracle MSE delta `-0.017058`
- Interpretation:
  - Weather differs from ETTm1: retrieved residual mean has a stronger positive signal.
  - Stage-1 Weather scan should include `shrink_alpha=0.12`, not stop at `0.08`.

## 2026-07-08 - Weather-192 Stage-1-Lite Results

Goal: run a focused Weather scan before spending full GPU time on the broader Stage-1 grid.

Command shape:
- Dataset/horizon: Weather-192.
- Query budget: 2048 train, 512 val, 512 test.
- Training: 2 epochs, 6 generated samples, 6 sampling steps.
- Calibration: 512 queries, 10 samples, 6 sampling steps.
- Swept:
  - `shrink_alpha=0.08`
  - `prior_shrink_mode in {global, uncertainty}`
  - `common_head_scale in {0, 0.5}`
- Fixed:
  - `common_noise_train=0.25`
  - `joint_uncert_weight=1`
  - `consistency_weight=0`
  - `calibration_mode=sum_decomp`

Outcome:
- The 2-hour command timed out after completing the four `shrink_alpha=0.08` trainings and most calibrations.
- The interrupted `uncertainty/ch0.5` calibration was rerun manually and completed.
- No residual training/calibration process remained after timeout.

Best calibrated Weather-192 row:
- Path:
  `r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_calibrated/sum_decomp_crps`
- MSE `0.203347`
- MAE `0.247111`
- CRPS `0.222276`
- CRPS_sum `0.290204`

Comparison:
- Against RATD Weather averages:
  - MSE win: `0.2033 < 0.281`
  - MAE win: `0.2471 < 0.293`
  - CRPS win: `0.2223 < 0.301`
- Against MMPD Weather average:
  - MSE win: `0.2033 < 0.229`
  - CRPS still behind: `0.2223 > 0.199`

Ablation signal:
- `common_head_scale=0.5` is slightly better than `0` for CRPS:
  - global: `0.222276` vs `0.223669`
  - uncertainty: `0.222305` vs `0.223684`
- `global` and `uncertainty` shrink are nearly tied at `shrink_alpha=0.08`.
- Calibration is essential: raw CRPS around `0.291-0.296`, calibrated CRPS around `0.222-0.224`.

Next:
- Complete the missing `shrink_alpha=0.12` single-point run because the prior-only diagnostic ranked it best on validation MSE.
- If `0.12` does not improve CRPS, use `0.08/global/common_head=0.5` as the Weather formal seed and expand to Traffic-192.

## 2026-07-08 - Weather-192 Shrink 0.12 Check

Goal: verify whether the prior-only diagnostic winner (`shrink_alpha=0.12`) also improves calibrated probabilistic metrics.

Run:
- `shrink_alpha=0.12`
- `prior_shrink_mode=global`
- `common_head_scale=0.5`
- same Stage-1-lite budget:
  - 2048 train queries
  - 512 val/test queries
  - 2 epochs
  - 6 training samples/steps
  - 10 calibration samples

Result:
- Path:
  `r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_tk5_sa0.12_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_calibrated/sum_decomp_crps`
- MSE `0.203836`
- MAE `0.247906`
- CRPS `0.222622`
- CRPS_sum `0.289811`

Interpretation:
- `shrink_alpha=0.12` slightly improves CRPS_sum versus `0.08` (`0.289811` vs `0.290204`).
- `shrink_alpha=0.08` remains slightly better for CRPS (`0.222276` vs `0.222622`) and point metrics.
- Weather formal seed should use:
  - `shrink_alpha=0.08`
  - `prior_shrink_mode=global`
  - `common_head_scale=0.5`
- Keep `0.12` as the CRPS_sum backup, not as the primary CRPS setting.

## 2026-07-08 - Traffic-192 Backbone, Memory, and Channel-Subset Smoke

Goal: expand from ETTm1/Weather to the next MMPD/D3U/SimDiff-relevant dataset.

Coverage fix:
- `tools/audit_r3ddiff_coverage.py` previously treated an empty checkpoint directory as a valid checkpoint.
- It now requires `checkpoint.pth`.
- It also requires full residual memory (`train.npz`, `val.npz`, `test.npz`) and excludes `max_channels>0` diagnostic R3D results from formal coverage.
- `tools/select_r3ddiff_formal_configs.py` now prints a dataset-specific run command when no formal result exists.

Backbone:
- Added Traffic support to `scripts/r3ddiff/train_missing_patchtst_backbones.sh`.
- Trained Traffic-192 PatchTST short budget:
  - `TRAIN_EPOCHS=3`
  - `PATIENCE=2`
  - `LRADJ=TST`
  - `PCT_START=0.2`
- Checkpoint:
  `checkpoints/long_term_forecast_traffic_336_192_PatchTST_custom_ftM_sl336_ll48_pl192_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/checkpoint.pth`
- Test result from `run.py`:
  - MSE `0.419204`
  - MAE `0.287544`
- Interpretation:
  - This short-budget backbone is slightly worse than MMPD Traffic average MSE target `0.409`.
  - A stronger Traffic backbone is likely needed for formal MMPD comparison.

Residual memory:
- Exported full Traffic-192 memory:
  `r3ddiff_memory/long_term_forecast_traffic_336_192_PatchTST_R3DStrongBackbone`
- Export metrics:
  - train MSE `0.249910`, MAE `0.238398`
  - val MSE `0.342335`, MAE `0.246072`
  - test MSE `0.419330`, MAE `0.287688`
- Disk footprint: about `45G`.

R3D speed issue:
- A direct full-channel Traffic R3D seed with 256/128/128 queries timed out after one hour, finishing retrieval but not metrics.
- Cause: Traffic has 862 channels; pair construction computes channel-correlation features with C^2 cost, and the denoiser input projection is also wide.

Implementation update:
- Added diagnostic `--max_channels` to `tools/train_r3ddiff_v0.py`.
- `tools/sweep_r3ddiff_sampling.py`, `tools/calibrate_r3ddiff_sampling.py`, and `tools/calibrate_r3ddiff_all.py` now respect saved `max_channels`.
- `scripts/r3ddiff/run_existing_patchtst_r3d.sh` now accepts `MAX_CHANNELS`.
- `tools/summarize_r3ddiff_results.py` reports `max_channels`.
- Benchmark and formal selector exclude `max_channels>0` by default.

Traffic 64-channel diagnostic:
- Config:
  - first 64 channels
  - `top_k=5`
  - `shrink_alpha=0.08`
  - `prior_shrink_mode=global`
  - `common_noise_train=0.25`
  - `joint_uncert_weight=1`
  - `common_head_scale=0.5`
  - `hidden=64`, `layers=2`
  - 256 train / 128 val / 128 test queries
  - 1 epoch, 2 samples/steps
- Raw R3D result:
  - base MSE `0.315333`
  - sample-mean MSE `0.310026`
  - CRPS `0.429061`
  - D3U CRPS_sum `0.181147`
- Calibrated result:
  `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_calibrated/sum_decomp_crps`
  - MSE `0.310026`
  - MAE `0.265753`
  - CRPS `0.293418`
  - D3U CRPS_sum `0.177453`
  - `max_channels=64`

Interpretation:
- R3D improves Traffic subset point MSE (`0.315333 -> 0.310026`).
- CRPS_sum on the subset is strong relative to MMPD Traffic average CRPS target scale, but it is not a formal full-channel result.
- Single-variable CRPS remains high (`0.293`), so Traffic needs either:
  - stronger backbone training,
  - faster full-channel R3D pair construction,
  - or a channel-group/sharded R3D design before formal comparison.

Current formal status:
- Traffic-192 now has checkpoint and residual memory.
- It does not yet have a valid full-channel R3D result.

## 2026-07-08 - Traffic-192 Full-Channel Fast Pair Construction

Goal: make Traffic-192 full-channel R3D feasible by removing the C^2 channel-correlation bottleneck from retrieval pair construction.

Change:
- Added `pair_corr_channels` to `tools/train_reliability_gate.py`.
- `corr_l1` now uses all channels by default, but if `pair_corr_channels > 0`, it computes the correlation feature on evenly spaced channel samples only.
- Added `--pair_corr_channels` to `tools/train_r3ddiff_v0.py`.
- Added `PAIR_CORR_CHANNELS` to `scripts/r3ddiff/run_existing_patchtst_r3d.sh`.
- Output directories now include:
  - `_mc{N}` for `MAX_CHANNELS`
  - `_pc{N}` for `PAIR_CORR_CHANNELS`
- Summary/formal selector now parse `_mc/_pc`, report them, and reproduce them in formal commands.

Traffic full-channel seed:
- Dataset/horizon: Traffic-192.
- Full output channels: 862 (`MAX_CHANNELS=0`).
- Fast pair feature: `PAIR_CORR_CHANNELS=64`.
- Query budget:
  - train 128
  - val 64
  - test 64
- Training:
  - 1 epoch
  - hidden 64
  - layers 2
  - 2 samples/steps
- Calibration:
  - 32 val/test queries
  - 2 samples/steps
  - sum-decomposed scaling.

Raw full-channel result:
- Path:
  `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64`
- Base MSE `0.418714`
- Sample-mean MSE `0.414506`
- CRPS `0.432523`
- D3U CRPS_sum `0.174173`

Calibrated full-channel result:
- Path:
  `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_calibrated/sum_decomp_crps`
- MSE `0.370124`
- MAE `0.260956`
- CRPS `0.295509`
- D3U CRPS_sum `0.132906`

Comparison to MMPD Traffic average:
- MSE wins: `0.3701 < 0.409`.
- CRPS loses: `0.2955 > 0.202`.

Interpretation:
- The full-channel Traffic pipeline now runs with approximate corr features.
- R3D plus calibration strongly improves point MSE relative to the short-budget Traffic backbone subset used in calibration.
- CRPS_sum is promising, but single-variable CRPS is still the main weakness.
- Next improvement should target CRPS, not more point-MSE tuning:
  - train longer/full budget on Traffic,
  - improve sample diversity without overdispersion,
  - or make denoising channel-group aware so high-dimensional Traffic does not collapse into overly broad per-channel samples.

## 2026-07-08 - Traffic-192 Stronger Backbone Rerun

Goal: test whether Traffic CRPS is limited by the short-budget PatchTST backbone.

Change:
- Added `FORCE_BACKBONE=1` to `scripts/r3ddiff/train_missing_patchtst_backbones.sh`.
- Backed up the old 3-epoch checkpoint as:
  `checkpoints/long_term_forecast_traffic_336_192_PatchTST_custom_ftM_sl336_ll48_pl192_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/checkpoint_epoch3_short.pth`.

Backbone training:
- Dataset/horizon: Traffic-192.
- PatchTST, seq_len 336.
- Budget:
  - `TRAIN_EPOCHS=10`
  - `PATIENCE=4`
  - `LRADJ=TST`
  - `PCT_START=0.2`
- Test result:
  - MSE `0.408608`
  - MAE `0.275984`
- Previous 3-epoch checkpoint:
  - MSE about `0.419204`
  - MAE about `0.287544`
- Interpretation:
  - Backbone is now roughly at the MMPD Traffic average MSE target `0.409`.

Memory export:
- Re-exported:
  `r3ddiff_memory/long_term_forecast_traffic_336_192_PatchTST_R3DStrongBackbone`.
- New memory metrics:
  - train MSE `0.240827`, MAE `0.227416`
  - val MSE `0.336848`, MAE `0.237172`
  - test MSE `0.408752`, MAE `0.276137`

R3D seed on stronger backbone:
- Output:
  `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10`
- Full channels: 862.
- Pair corr approximation: `PAIR_CORR_CHANNELS=64`.
- Budget:
  - 128 train queries
  - 64 val/test queries
  - 1 epoch
  - 2 samples/steps
- Raw result:
  - base MSE `0.408105`
  - sample-mean MSE `0.404786`
  - CRPS `0.421965`
  - D3U CRPS_sum `0.164899`

Small calibration:
- Output:
  `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10_calibrated/sum_decomp_crps`
- Calibration budget:
  - 32 val/test queries
  - 2 samples/steps
  - sum-decomposed scaling
- Calibrated result:
  - MSE `0.359602`
  - MAE `0.250433`
  - CRPS `0.286792`
  - D3U CRPS_sum `0.123952`

Comparison:
- Against MMPD Traffic average:
  - MSE win: `0.3596 < 0.409`
  - CRPS loss: `0.2868 > 0.202`
- Compared with old Traffic R3D full-channel pc64 calibration:
  - CRPS improves from `0.295509` to `0.286792`
  - CRPS_sum improves from `0.132906` to `0.123952`

Interpretation:
- Stronger backbone helps CRPS, but not enough.
- Traffic now supports the broader claim that R3D improves point prediction and joint/sum distribution.
- Remaining problem is single-variable CRPS/sample quality, not retrieval feasibility or backbone MSE.

## 2026-07-09 - Weather-192 Sampling Distribution Sweep

Goal:
- Diagnose whether the remaining CRPS gap is mainly caused by sampling parameters rather than retrieval prior or backbone quality.

Tooling:
- Updated `tools/sweep_r3ddiff_sampling.py` to write `sweep_rows.jsonl` and `partial_best.json` during a sweep, so interrupted long GPU sweeps keep partial results.

Traffic check:
- Tried a small full-channel Traffic pc64 sweep on the stronger backbone.
- Even a tiny full-channel sweep did not finish the first evaluated row within 15 minutes.
- Interpretation: Traffic full 862-channel sampling/evaluation is too slow for interactive parameter search; use Weather/ETTm1 for fast distribution diagnosis, then port promising settings to Traffic.

Weather sweep:
- Checkpoint:
  `r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5/r3ddiff_v0.pt`
- Sweep budget:
  - 128 val queries, 256 test queries
  - 4 samples, 4 sample steps
- Best validation sampling setting:
  - `start_t=30`
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `common_noise_sample=0.0`
  - `center_samples=prior`
- Small-sweep test result before calibration:
  - MSE `0.206675`
  - CRPS `0.235686`
  - CRPS_sum `0.323120`
  - PICP90 `0.711596`

Calibration with the best sampling setting:
- Output:
  `r3ddiff_analysis/weather_336_192_sampling_sweep_best_calibrated/sum_decomp_crps`
- Budget:
  - 512 val/test queries
  - 10 samples
  - 6 sample steps
  - sum-decomposed calibration
- Result:
  - MSE `0.203347`
  - MAE `0.247111`
  - CRPS `0.210846`
  - CRPS_sum `0.286112`
  - PICP90 `0.728682`
- Previous best Weather calibrated result:
  - CRPS `0.222276`
  - CRPS_sum `0.290204`
- Improvement:
  - CRPS improves by about `0.01143`.
  - CRPS_sum improves slightly.

Interpretation:
- The default sampling setting (`base_noise_scale=1.0`, `uncert_noise_scale=3.0`, `common_noise_sample=0.25`) is too aggressive for Weather single-variable CRPS.
- Lower `uncert_noise_scale` improves sample quality; calibration then recovers a better CRPS/CRPS_sum tradeoff.
- Still does not beat MMPD Weather average CRPS target `0.199`, but the gap narrows substantially.
- Next move: port the Weather-derived sampling setting to Traffic calibration first, then consider a faster Traffic evaluator or channel-grouped denoiser if full-channel calibration remains too slow.

## 2026-07-09 - Traffic-192 Port of Weather Sampling Parameters

Goal:
- Test whether the Weather-derived lower-noise sampling setting transfers to full-channel Traffic.

Setup:
- Checkpoint:
  `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10/r3ddiff_v0.pt`
- Full output channels: 862.
- Pair-correlation approximation: `pair_corr_channels=64`.
- Diagnostic budget:
  - 32 val/test queries
  - 2 samples
  - 2 sample steps
- Sampling parameters:
  - `start_t=30`
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `common_noise_sample=0.0`
  - `center_samples=prior`
- Calibration:
  - sum-decomposed scaling
  - selected by CRPS

Result:
- Output:
  `r3ddiff_analysis/traffic_336_192_weather_sampling_params_calibrated_tiny/sum_decomp_crps`
- MSE `0.359602`
- MAE `0.250433`
- CRPS `0.259442`
- CRPS_sum `0.137301`
- PICP90 `0.602021`
- sample std mean `0.237562`
- Best scales:
  - `sum_scale=1.25`
  - `residual_scale=0.5`

Comparison to previous Traffic pc64/b10 tiny calibration:
- Previous sampling:
  - `base_noise_scale=1.0`
  - `uncert_noise_scale=3.0`
  - `common_noise_sample=0.25`
- Previous result:
  - MSE `0.359602`
  - MAE `0.250433`
  - CRPS `0.286792`
  - CRPS_sum `0.123952`
  - PICP90 `0.628944`
- Change:
  - CRPS improves by about `0.02735`.
  - CRPS_sum worsens by about `0.01335`.

Interpretation:
- Lower `uncert_noise_scale` transfers from Weather to Traffic and improves single-variable CRPS.
- There is a clear tradeoff: less uncertainty noise improves per-channel CRPS but weakens sum/joint calibration.
- This suggests we need metric-aware sampling/calibration:
  - a CRPS-oriented setting for single-variable quality,
  - and a CRPS_sum-oriented setting with stronger common/joint noise for joint distribution.
- The next engineering bottleneck is Traffic evaluation speed; a formal Traffic run with larger query/sample budget will be expensive unless we add a faster channel-batched or cached evaluation path.

## 2026-07-09 - Electricity/ECL-192 MMPD-Compatible Coverage

Goal:
- Add Electricity/ECL to the MMPD-compatible track with `seq_len=336`, `pred_len=192`.
- This extends current formal coverage from ETTm1/Weather/Traffic to four datasets.

Protocol update:
- Updated `tools/audit_r3ddiff_coverage.py` so Electricity uses `seq_len=336` instead of the older RATD/D3U-style `seq_len=96`.
- Added `Electricity|ECL` support to `scripts/r3ddiff/run_existing_patchtst_r3d.sh`.

PatchTST backbone:
- Dataset/horizon: ECL-192.
- Input length: 336.
- Channels: 321.
- Training budget:
  - 6 epochs
  - batch size 16
  - accumulation steps 2
  - `lradj=TST`
  - `pct_start=0.2`
- Checkpoint:
  `checkpoints/long_term_forecast_ECL_336_192_PatchTST_custom_ftM_sl336_ll48_pl192_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/checkpoint.pth`
- Test result from `run.py`:
  - MSE `0.153499`
  - MAE `0.247188`
- Interpretation:
  - Backbone MSE is already better than MMPD Electricity average MSE target `0.164`.

Residual memory:
- Exported:
  `r3ddiff_memory/long_term_forecast_ECL_336_192_PatchTST_R3DStrongBackbone`
- Memory metrics:
  - train MSE `0.154072`, MAE `0.248347`
  - val MSE `0.131139`, MAE `0.223313`
  - test MSE `0.153499`, MAE `0.247188`

R3D seed:
- Output:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64`
- Full output channels: 321.
- Pair-correlation approximation: `pair_corr_channels=64`.
- Diagnostic budget:
  - 128 train queries
  - 64 val/test queries
  - 1 epoch
  - 2 samples/steps
- Raw result:
  - base MSE `0.143482`
  - sample MSE `0.141319`
  - CRPS `0.344462`
  - CRPS_sum `0.133249`

Default sampling calibration:
- Output:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_calibrated/sum_decomp_crps`
- Sampling:
  - `base_noise_scale=1.0`
  - `uncert_noise_scale=3.0`
  - `common_noise_sample=0.25`
- Budget:
  - 32 val/test queries
  - 2 samples/steps
- Result:
  - MSE `0.144970`
  - MAE `0.243036`
  - CRPS `0.247890`
  - CRPS_sum `0.130503`
  - PICP90 `0.514327`

Low-noise sampling diagnostic:
- Output:
  `r3ddiff_analysis/ECL_336_192_weather_sampling_params_calibrated_tiny/sum_decomp_crps`
- Sampling:
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `common_noise_sample=0.0`
- Result:
  - MSE `0.144970`
  - MAE `0.243036`
  - CRPS `0.228542`
  - CRPS_sum `0.145621`
  - PICP90 `0.489621`

Comparison:
- Against MMPD Electricity average:
  - MSE win: `0.144970 < 0.164`
  - CRPS loss: `0.247890 > 0.191` for the current formal default calibration.
- Against RATD Electricity average:
  - MSE win: `0.144970 < 0.151`
  - MAE win: `0.243036 < 0.246`
  - CRPS win: `0.247890 < 0.373`
- Low-noise sampling improves ECL CRPS from `0.247890` to `0.228542`, but worsens CRPS_sum from `0.130503` to `0.145621`.

Interpretation:
- The low-uncertainty-noise finding now holds on Weather, Traffic, and ECL:
  - lower `uncert_noise_scale` improves single-variable CRPS,
  - but weaker common/joint noise hurts CRPS_sum.
- Current evidence supports metric-aware sampling:
  - CRPS-oriented low-noise setting,
  - CRPS_sum-oriented stronger common/joint setting.
- ECL gives a strong RATD win and adds a fourth MMPD-track dataset, but MMPD CRPS remains the main gap.

## 2026-07-09 - Metric-Split Calibration Script and ECL Medium Budget

Goal:
- Turn the observed CRPS/CRPS_sum tradeoff into a reusable calibration protocol.
- Validate that ECL CRPS keeps improving when the low-noise calibration budget is increased beyond the tiny diagnostic.

Tooling:
- Added:
  `scripts/r3ddiff/calibrate_metric_split.sh`
- The script runs two calibration passes for one checkpoint:
  - `crps_low_noise`: selected by CRPS with `base_noise_scale=0.75`, `uncert_noise_scale=1.0`, `common_noise_sample=0.0`.
  - `crps_sum_joint_noise`: selected by CRPS_sum with `base_noise_scale=1.0`, `uncert_noise_scale=3.0`, `common_noise_sample=0.25`.

ECL medium-budget metric split:
- Checkpoint:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64/r3ddiff_v0.pt`
- Output:
  `r3ddiff_analysis/ECL_336_192_metric_split_calibrated`
- Budget:
  - 128 val/test queries
  - 4 samples
  - 4 sample steps

CRPS low-noise result:
- Path:
  `r3ddiff_analysis/ECL_336_192_metric_split_calibrated/crps_low_noise/sum_decomp_crps`
- MSE `0.150291`
- MAE `0.244682`
- CRPS `0.212821`
- CRPS_sum `0.141107`
- PICP90 `0.740121`
- sample std mean `0.306811`
- Best scales:
  - `sum_scale=2.0`
  - `residual_scale=0.5`

CRPS_sum joint-noise result:
- Path:
  `r3ddiff_analysis/ECL_336_192_metric_split_calibrated/crps_sum_joint_noise/sum_decomp_crps_sum`
- MSE `0.150291`
- MAE `0.244682`
- CRPS `0.328372`
- CRPS_sum `0.135177`
- PICP90 `0.918926`
- sample std mean `0.729047`
- Best scales:
  - `sum_scale=0.5`
  - `residual_scale=1.0`

Comparison:
- ECL CRPS progression:
  - default tiny calibration: `0.247890`
  - low-noise tiny calibration: `0.228542`
  - low-noise medium calibration: `0.212821`
- MMPD Electricity average CRPS target: `0.191`.
- Current remaining gap: about `0.0218`.
- RATD Electricity CRPS target: `0.373`, still comfortably beaten.

Interpretation:
- Increasing calibration budget materially improves ECL CRPS, so the low-noise direction is not just a tiny-split artifact.
- The CRPS_sum joint-noise medium result did not beat the earlier tiny default CRPS_sum (`0.130503`), suggesting CRPS_sum needs its own sweep rather than simply increasing sample variance.
- Next priority for MMPD CRPS:
  - run medium-budget low-noise calibration for Traffic if runtime allows,
  - or train a slightly stronger ECL/Traffic R3D head before calibration.

## 2026-07-09 - ECL Stronger R3D Head Check

Goal:
- Test whether the ECL CRPS gap to MMPD can be reduced by training a stronger R3D head, rather than only changing sampling/calibration.

Setup:
- Memory:
  `r3ddiff_memory/long_term_forecast_ECL_336_192_PatchTST_R3DStrongBackbone`
- Output:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_e3_q512`
- Changes vs previous ECL seed:
  - train queries: `128 -> 512`
  - epochs: `1 -> 3`
  - eval queries: `64 -> 128`
  - samples/steps during raw eval: `2 -> 4`
  - pair-correlation approximation unchanged: `pair_corr_channels=64`

Training:
- epoch 1: train loss `0.889765`, val loss `0.827277`
- epoch 2: train loss `0.827592`, val loss `0.806033`
- epoch 3: train loss `0.814328`, val loss `0.803270`
- Interpretation:
  - The denoising objective improves, so the larger training budget is doing real optimization.

Raw strong-noise evaluation:
- MSE `0.150291`
- MAE `0.244682`
- CRPS `0.348081`
- CRPS_sum `0.150513`
- PICP90 `0.909112`
- sample std mean `0.758845`
- Interpretation:
  - Strong-noise sampling is over-dispersed for per-channel CRPS.

Low-noise calibration:
- Output:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_pc64_e3_q512_metric_split/crps_low_noise/sum_decomp_crps`
- Budget:
  - 128 val/test queries
  - 4 samples
  - 4 sample steps
- Result:
  - MSE `0.150291`
  - MAE `0.244682`
  - CRPS `0.213454`
  - CRPS_sum `0.149999`
  - PICP90 `0.740169`

Comparison:
- Previous best ECL low-noise medium CRPS:
  - `0.212821`
- Stronger-head low-noise CRPS:
  - `0.213454`
- Difference:
  - stronger head is slightly worse by about `0.00063`.

Interpretation:
- More R3D head training improves the denoising loss but does not improve calibrated CRPS.
- The current ECL bottleneck is likely sampling/calibration/architecture, not simply undertraining.
- Avoid spending more GPU on naive extra epochs for this exact head.
- Next better directions:
  - sweep low-noise calibration scales more finely near the selected region,
  - try lower `uncert_noise_scale` values,
  - or change the denoiser/retrieval conditioning rather than only training longer.

## 2026-07-09 - ECL Low-Noise Fine Sweep

Goal:
- Reduce the remaining ECL CRPS gap to MMPD by tuning sampling noise around the low-noise regime.
- Use the original 1-epoch pc64 checkpoint because the stronger 3-epoch head did not improve calibrated CRPS.

Checkpoint:
- `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64/r3ddiff_v0.pt`

Small uncalibrated sweep:
- Output:
  `r3ddiff_analysis/ECL_336_192_low_noise_fine_sweep_small`
- Budget:
  - 32 val/test queries
  - 2 samples
  - 2 sample steps
- Grid:
  - `base_noise_scale`: `0.5, 0.65, 0.75, 0.85`
  - `uncert_noise_scale`: `0.5, 0.75, 1.0, 1.25`
  - `common_noise_sample`: `0.0, 0.05, 0.1`
  - `center_samples=prior`
- Best validation candidate:
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
  - validation CRPS `0.210393`
  - validation PICP90 `0.528894`
  - validation sample std mean `0.223758`

Medium-budget calibration of the best candidate:
- Output:
  `r3ddiff_analysis/ECL_336_192_low_noise_fine_best_calibrated/sum_decomp_crps`
- Budget:
  - 128 val/test queries
  - 4 samples
  - 4 sample steps
- Sampling:
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
- Calibration:
  - sum-decomposed scaling
  - selected by CRPS
- Result:
  - MSE `0.150291`
  - MAE `0.244682`
  - CRPS `0.202860`
  - CRPS_sum `0.152247`
  - PICP90 `0.621988`
  - sample std mean `0.215000`
- Best scales:
  - `sum_scale=0.5`
  - `residual_scale=0.5`

Comparison:
- Previous best ECL CRPS:
  - `0.212821`
- New ECL CRPS:
  - `0.202860`
- Improvement:
  - about `0.00996`
- MMPD Electricity average CRPS target:
  - `0.191`
- Remaining gap:
  - about `0.01186`

Interpretation:
- ECL CRPS improves materially from lower noise.
- This confirms that the bottleneck is sampling/calibration rather than naive R3D head training.
- The new setting is CRPS-specialized; CRPS_sum worsens (`0.152247`), so metric-aware reporting remains necessary.
- Next ECL refinement should search even lower noise values and finer calibration scales around `0.5/0.5/0.05`.

## 2026-07-09 - ECL Very-Low-Noise Local Sweep

Goal:
- Check whether pushing below the current `base_noise_scale=0.5`, `uncert_noise_scale=0.5` regime can close the remaining ECL CRPS gap to MMPD.

Small sweep:
- Output:
  `r3ddiff_analysis/ECL_336_192_very_low_noise_sweep_small`
- Budget:
  - 32 val/test queries
  - 2 samples
  - 2 sample steps
- Grid:
  - `base_noise_scale`: `0.35, 0.45, 0.5, 0.55`
  - `uncert_noise_scale`: `0.25, 0.4, 0.5, 0.6`
  - `common_noise_sample`: `0.0, 0.05, 0.1`
- Pure validation-CRPS top candidates:
  - `0.35 / 0.25 / 0.10`: val CRPS `0.197035`, PICP90 `0.400347`, std `0.140524`
  - `0.35 / 0.25 / 0.05`: val CRPS `0.197308`, PICP90 `0.407112`, std `0.144241`
  - `0.35 / 0.25 / 0.00`: val CRPS `0.197774`, PICP90 `0.414063`, std `0.147912`
- Note:
  - `sweep_summary.json` reports the best row using a score that penalizes low coverage, not pure CRPS. For CRPS-focused refinement, use `sweep_rows.jsonl`.

Medium-budget calibration of the pure-CRPS best candidate:
- Output:
  `r3ddiff_analysis/ECL_336_192_very_low_noise_rawbest_calibrated/sum_decomp_crps`
- Sampling:
  - `base_noise_scale=0.35`
  - `uncert_noise_scale=0.25`
  - `common_noise_sample=0.1`
- Budget:
  - 128 val/test queries
  - 4 samples
  - 4 sample steps
- Calibration:
  - `sum_scale` candidates from `0.25` to `4.0`
  - `residual_scale` candidates from `0.25` to `2.0`
- Result:
  - MSE `0.150291`
  - MAE `0.244682`
  - CRPS `0.202868`
  - CRPS_sum `0.155886`
  - PICP90 `0.591927`
  - sample std mean `0.199448`
- Best scales:
  - `sum_scale=0.35`
  - `residual_scale=0.75`

Comparison:
- Previous ECL best:
  - `r3ddiff_analysis/ECL_336_192_low_noise_fine_best_calibrated/sum_decomp_crps`
  - CRPS `0.202860`
  - CRPS_sum `0.152247`
- Very-low-noise result:
  - CRPS `0.202868`
  - CRPS_sum `0.155886`
- Interpretation:
  - essentially tied on CRPS, slightly worse on CRPS_sum.

Conclusion:
- ECL appears to have reached a low-noise plateau around CRPS `0.20286`.
- Further decreasing the sampling noise narrows coverage but does not improve calibrated CRPS.
- To reach MMPD Electricity CRPS `0.191`, the next promising directions are:
  - retrieval-blend calibration instead of only sum-decomp,
  - improving the residual center/prior,
  - or changing the R3D residual denoiser/conditioning rather than only scaling sample noise.

## 2026-07-09 - ECL Retrieval-Blend Calibration Check

Goal:
- Test whether retrieval residual samples can improve ECL CRPS after the low-noise scaling plateau.

Setup:
- Checkpoint:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64/r3ddiff_v0.pt`
- Sampling:
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
- Budget:
  - 128 val/test queries
  - 4 samples
  - 4 sample steps
- Calibration mode:
  - `retrieval_blend`
  - `gen_scale`: `0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0`
  - `retrieval_scale`: `0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0`

CRPS-selected result:
- Output:
  `r3ddiff_analysis/ECL_336_192_low_noise_retrieval_blend_calibrated/retrieval_blend_crps`
- Result:
  - MSE `0.150291`
  - MAE `0.244682`
  - CRPS `0.202860`
  - CRPS_sum `0.152247`
  - PICP90 `0.621988`
- Best scales:
  - `gen_scale=0.5`
  - `retrieval_scale=0.0`

CRPS_sum-selected result:
- Output:
  `r3ddiff_analysis/ECL_336_192_low_noise_retrieval_blend_calibrated/retrieval_blend_crps_sum`
- Result:
  - MSE `0.151017`
  - MAE `0.245667`
  - CRPS `0.342143`
  - CRPS_sum `0.138375`
  - PICP90 `0.950975`
- Best scales:
  - `gen_scale=2.0`
  - `retrieval_scale=2.0`

Interpretation:
- For single-variable CRPS, validation selects `retrieval_scale=0.0`, so retrieval residual deviations do not help.
- For CRPS_sum, strong retrieval blending improves the sum metric relative to low-noise CRPS mode, but per-channel CRPS becomes much worse.
- Retrieval-blend calibration is not the path to beating MMPD Electricity CRPS.
- Next ECL direction should target residual prior/center or denoiser conditioning, not another calibration scale sweep.

## 2026-07-09 - ECL Residual Prior Center Sweep

Goal:
- Test whether changing the residual prior center before sampling can improve ECL CRPS, after calibration-scale and retrieval-blend experiments plateaued.

Small prior-center sweep:
- Output:
  `r3ddiff_analysis/ECL_336_192_prior_center_sweep_small`
- Checkpoint:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64/r3ddiff_v0.pt`
- Budget:
  - 32 val/test queries
  - 2 samples
  - 2 sample steps
- Fixed sampling:
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
- Swept:
  - `prior_mode`: `mean`, `similarity`
  - `shrink_alpha`: `0, 0.04, 0.08, 0.12, 0.2`
- Best small-sweep row:
  - `prior_mode=similarity`
  - `shrink_alpha=0.2`
  - val CRPS `0.210158`
  - val sample-mean MSE `0.124275`
  - val PICP90 `0.530002`

Medium-budget calibration:
- Output:
  `r3ddiff_analysis/ECL_336_192_prior_center_sa0.2_calibrated/sum_decomp_crps`
- Budget:
  - 128 val/test queries
  - 4 samples
  - 4 sample steps
- Sampling/prior:
  - `prior_mode=similarity`
  - `shrink_alpha=0.2`
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
- Result:
  - MSE `0.148087`
  - MAE `0.242809`
  - CRPS `0.201184`
  - CRPS_sum `0.154790`
  - PICP90 `0.624248`
- Best scales:
  - `sum_scale=0.25`
  - `residual_scale=0.5`

Comparison:
- Previous ECL best:
  - MSE `0.150291`
  - MAE `0.244682`
  - CRPS `0.202860`
  - CRPS_sum `0.152247`
- New ECL prior-center result:
  - MSE `0.148087`
  - MAE `0.242809`
  - CRPS `0.201184`
  - CRPS_sum `0.154790`
- Improvements:
  - MSE improves by about `0.00220`
  - MAE improves by about `0.00187`
  - CRPS improves by about `0.00168`
- MMPD Electricity average CRPS target:
  - `0.191`
- Remaining CRPS gap:
  - about `0.01018`

Interpretation:
- Residual prior center is a better direction than pure noise-scale tuning or retrieval-blend post-calibration.
- Larger `shrink_alpha` improves the point center and slightly improves CRPS.
- Next ECL experiment should sweep larger `shrink_alpha` values and/or uncertainty-based shrink, e.g. `0.2, 0.3, 0.4, 0.6`, before changing model architecture.

## 2026-07-09 - ECL Stronger Prior Center and Uncertainty Shrink

Goal:
- Continue the residual prior-center direction that improved ECL CRPS.
- Test whether larger `shrink_alpha` and uncertainty-based shrink can further reduce the gap to MMPD Electricity CRPS.

Global alpha small sweep:
- Output:
  `r3ddiff_analysis/ECL_336_192_prior_center_alpha_sweep_small`
- Budget:
  - 32 val/test queries
  - 2 samples
  - 2 sample steps
- Fixed:
  - `prior_mode=similarity`
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
- Swept:
  - `shrink_alpha`: `0.2, 0.3, 0.4, 0.6, 0.8`
- Best validation row:
  - `shrink_alpha=0.2`
  - val CRPS `0.210057`
  - val sample-mean MSE `0.124275`
- Interpretation:
  - global shrink above `0.2` over-pushes the residual center and hurts validation CRPS/MSE.

Uncertainty-shrink calibration:
- Tested stronger nominal prior with uncertainty reliability:
  - `prior_mode=similarity`
  - `shrink_alpha=0.3`
  - `prior_shrink_mode=uncertainty`
- Result with `prior_shrink_tau=0.5`:
  - output `r3ddiff_analysis/ECL_336_192_prior_center_sa0.3_uncert_calibrated/sum_decomp_crps`
  - MSE `0.148051`
  - MAE `0.242703`
  - CRPS `0.201132`
  - CRPS_sum `0.154411`
- Result with `prior_shrink_tau=1.0`:
  - output `r3ddiff_analysis/ECL_336_192_prior_center_sa0.3_uncert_tau1_calibrated/sum_decomp_crps`
  - MSE `0.147478`
  - MAE `0.242307`
  - CRPS `0.200730`
  - CRPS_sum `0.154316`

Comparison:
- Previous best ECL:
  - MSE `0.148087`
  - MAE `0.242809`
  - CRPS `0.201184`
- New best ECL:
  - MSE `0.147478`
  - MAE `0.242307`
  - CRPS `0.200730`
- MMPD Electricity average CRPS target:
  - `0.191`
- Remaining CRPS gap:
  - about `0.00973`

Interpretation:
- Uncertainty shrink is useful: it lets us use a larger nominal residual prior while dampening unreliable retrieval neighborhoods.
- Improvements are now small but consistent across MSE/MAE/CRPS.
- Next targeted sweep:
  - `shrink_alpha=0.35, 0.4, 0.5`
  - `prior_shrink_tau=0.8, 1.0, 1.5, 2.0`
  - keep low-noise sampling fixed.

## 2026-07-09 - ECL Targeted Uncertainty-Shrink Sweep

Goal:
- Continue the ECL residual-prior direction with targeted `(shrink_alpha, prior_shrink_tau)` pairs.

Setup:
- Checkpoint:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64/r3ddiff_v0.pt`
- Fixed:
  - `prior_mode=similarity`
  - `prior_shrink_mode=uncertainty`
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
  - `center_samples=prior`
- Budget:
  - 128 val/test queries
  - 4 samples
  - 4 sample steps

Tested pairs:
- `(shrink_alpha=0.4, prior_shrink_tau=1.0)`
  - output `r3ddiff_analysis/ECL_336_192_prior_center_a0.4_tau1.0_uncert_calibrated/sum_decomp_crps`
  - MSE `0.146761`
  - MAE `0.241880`
  - CRPS `0.200251`
  - CRPS_sum `0.154041`
- `(shrink_alpha=0.4, prior_shrink_tau=1.5)`
  - output `r3ddiff_analysis/ECL_336_192_prior_center_a0.4_tau1.5_uncert_calibrated/sum_decomp_crps`
  - MSE `0.146679`
  - MAE `0.241903`
  - CRPS `0.200221`
  - CRPS_sum `0.154146`
- `(shrink_alpha=0.5, prior_shrink_tau=2.0)`
  - output `r3ddiff_analysis/ECL_336_192_prior_center_a0.5_tau2.0_uncert_calibrated/sum_decomp_crps`
  - MSE `0.146646`
  - MAE `0.242295`
  - CRPS `0.200346`
  - CRPS_sum `0.154405`

New best:
- `shrink_alpha=0.4`
- `prior_shrink_tau=1.5`
- MSE `0.146679`
- MAE `0.241903`
- CRPS `0.200221`

Comparison:
- Previous best CRPS:
  - `0.200730`
- New best CRPS:
  - `0.200221`
- Improvement:
  - about `0.00051`
- MMPD Electricity average CRPS target:
  - `0.191`
- Remaining gap:
  - about `0.00922`

Interpretation:
- The uncertainty-shrink prior-center direction still improves, but gains are now small.
- The best region appears around `alpha=0.4`, `tau=1.0~1.5`.
- Before changing architecture, one more local sweep around this region is reasonable.

## 2026-07-09 - ECL Tight Uncertainty-Shrink Local Sweep

Goal:
- Run one final tight local search around the best ECL uncertainty-shrink prior center.
- Stop ECL calibration work if the improvement is below `0.001`.

Setup:
- Checkpoint:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64/r3ddiff_v0.pt`
- Fixed:
  - `prior_mode=similarity`
  - `prior_shrink_mode=uncertainty`
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
- Budget:
  - 128 val/test queries
  - 4 samples
  - 4 sample steps

Tested pairs:
- `(alpha=0.35, tau=1.5)`
  - CRPS `0.200364`
  - MSE `0.146928`
  - CRPS_sum `0.154198`
- `(alpha=0.4, tau=1.25)`
  - CRPS `0.200228`
  - MSE `0.146707`
  - CRPS_sum `0.154098`
- `(alpha=0.45, tau=1.5)`
  - CRPS `0.200186`
  - MSE `0.146561`
  - CRPS_sum `0.154168`
- `(alpha=0.45, tau=2.0)`
  - CRPS `0.200223`
  - MSE `0.146581`
  - CRPS_sum `0.154274`

New best:
- Output:
  `r3ddiff_analysis/ECL_336_192_prior_center_a0.45_tau1.5_uncert_tight_calibrated/sum_decomp_crps`
- Result:
  - MSE `0.146561`
  - MAE `0.241957`
  - CRPS `0.200186`
  - CRPS_sum `0.154168`

Comparison:
- Previous best CRPS:
  - `0.200221`
- New best CRPS:
  - `0.200186`
- Improvement:
  - about `0.000035`
- MMPD Electricity average CRPS target:
  - `0.191`
- Remaining gap:
  - about `0.00919`

Conclusion:
- ECL calibration/prior-center tuning has reached a practical plateau.
- The improvement is far below the `0.001` continuation threshold.
- Stop spending GPU on ECL calibration sweeps for this checkpoint.
- Next move: port the low-noise + stronger residual-prior center strategy to Weather and Traffic, where current CRPS gaps are still larger.

## 2026-07-09 - Weather Prior-Center Transfer Check

Goal:
- Test whether the ECL residual-prior center improvement transfers to Weather-192.

Current Weather best:
- Output:
  `r3ddiff_analysis/weather_336_192_sampling_sweep_best_calibrated/sum_decomp_crps`
- Sampling/prior:
  - `prior_mode=similarity`
  - `shrink_alpha=0.08`
  - `prior_shrink_mode=global`
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `common_noise_sample=0.0`
- Result:
  - MSE `0.203347`
  - MAE `0.247111`
  - CRPS `0.210846`
  - CRPS_sum `0.286112`

Small prior-center sweep:
- Output:
  `r3ddiff_analysis/weather_336_192_prior_center_sweep_small`
- Budget:
  - 128 val queries
  - 256 test queries
  - 4 samples
  - 4 sample steps
- Swept:
  - `shrink_alpha`: `0.08, 0.12, 0.2, 0.3, 0.4`
- Best small-sweep row:
  - `shrink_alpha=0.12`
  - val CRPS `0.274734`
  - val sample-mean MSE `0.373090`
- Larger values (`0.2+`) clearly hurt the point center and CRPS.

Formal-budget calibration for `shrink_alpha=0.12`:
- Output:
  `r3ddiff_analysis/weather_336_192_prior_center_sa0.12_calibrated/sum_decomp_crps`
- Budget:
  - 512 val/test queries
  - 10 samples
  - 6 sample steps
- Result:
  - MSE `0.203836`
  - MAE `0.247906`
  - CRPS `0.211610`
  - CRPS_sum `0.291426`
  - PICP90 `0.752431`

Comparison:
- Previous Weather best:
  - CRPS `0.210846`
  - CRPS_sum `0.286112`
- Prior-center transfer:
  - CRPS `0.211610`
  - CRPS_sum `0.291426`
- Interpretation:
  - Stronger residual prior center does not transfer to Weather.
  - Weather is sensitive to over-pushing the retrieval residual center.
  - Keep Weather formal best at `shrink_alpha=0.08`.
  - Next Weather direction should be calibration-center/noise tradeoff or model-side changes, not stronger prior center.

## 2026-07-09 - Traffic Prior-Center Transfer Check

Goal:
- Test whether the ECL residual-prior center improvement transfers to Traffic-192.
- Traffic is expensive because it uses the full 862 channels at evaluation time, so this run is explicitly a tiny diagnostic, not a formal report row.

Script improvement:
- Updated `tools/calibrate_r3ddiff_all.py` to cache generated `val_samples.npz` and `test_samples.npz` under the output directory.
- This prevents long Traffic calibration runs from losing all progress after a timeout.

Small prior-center sweep:
- Output:
  `r3ddiff_analysis/traffic_336_192_prior_center_sweep_tiny`
- Budget:
  - 32 val queries
  - 2 samples
  - 2 sample steps
- Sampling:
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `common_noise_sample=0.0`
  - `center_samples=prior`
- Swept:
  - `shrink_alpha`: `0.08, 0.12, 0.2, 0.3`
- Best validation row:
  - `shrink_alpha=0.30`
  - val sample-mean MSE `0.346233`
  - val CRPS `0.296328`
  - val D3U-style CRPS `0.286400`
  - val CRPS_sum `0.128651`

Tiny test calibration for `shrink_alpha=0.30`:
- Output:
  `r3ddiff_analysis/traffic_336_192_prior_center_sa0.30_low_noise_calibrated_tiny/sum_decomp_crps`
- Best calibration:
  - `sum_scale=1.25`
  - `residual_scale=0.5`
- Result:
  - MSE `0.354004`
  - MAE `0.246779`
  - CRPS `0.256759`
  - CRPS_sum `0.130140`
  - PICP90 `0.609274`

Comparison:
- Previous low-noise tiny result:
  - CRPS `0.259442`
  - CRPS_sum `0.137301`
- Prior-center tiny result:
  - CRPS `0.256759`
  - CRPS_sum `0.130140`
- Interpretation:
  - Stronger residual prior center appears useful for Traffic, unlike Weather.
  - Together with ECL, this suggests the next method-side step should be a data-dependent residual-center gate, not a single fixed `shrink_alpha` for every dataset.
  - For Traffic, `shrink_alpha=0.30` deserves a larger-budget confirmation if runtime is acceptable.

## 2026-07-09 - Adaptive Residual-Center Gate

Goal:
- Convert the fixed residual-prior center into a data-dependent gate.
- Motivation: RATD assumes similar `x` implies similar `y`, but R3D-Diff's target claim is that similar `x` is only useful when the retrieved residuals are reliable/consistent.

Code changes:
- Extended `tools/train_r3ddiff_v0.py::build_retrieval_condition` with new `prior_shrink_mode` values:
  - `residual_consistency`: alias of the existing uncertainty shrink.
  - `similarity_entropy`: uses retrieval softmax concentration as the reliability score.
  - `adaptive`: combines residual consistency and similarity concentration.
- Extended CLI choices in:
  - `tools/train_r3ddiff_v0.py`
  - `tools/calibrate_r3ddiff_sampling.py`
  - `tools/calibrate_r3ddiff_all.py`
- Extended `tools/sweep_r3ddiff_sampling.py` so validation sweeps can scan:
  - `prior_shrink_mode`
  - `prior_shrink_tau`
- Verified syntax with:
  `uv run python -m py_compile tools/train_r3ddiff_v0.py tools/calibrate_r3ddiff_sampling.py tools/calibrate_r3ddiff_all.py tools/sweep_r3ddiff_sampling.py`

Gate formula:
- Let `raw_prior = sum_k w_k residual_k`.
- Let residual reliability be:
  `exp(-mean_abs(residual_k - raw_prior) / prior_shrink_tau)`.
- Let similarity concentration be:
  `1 - entropy(w) / log(top_k)`.
- For `adaptive`:
  `reliability = residual_reliability * (0.25 + 0.75 * similarity_concentration)`.
- Final prior:
  `prior = shrink_alpha * reliability * raw_prior`.

Traffic tiny adaptive sweep:
- Output:
  `r3ddiff_analysis/traffic_336_192_adaptive_gate_sweep_tiny`
- Budget:
  - 16 val/test queries
  - 2 samples
  - 2 sample steps
- Swept:
  - `shrink_alpha`: `0.3, 0.5, 0.8, 1.0`
  - `prior_shrink_mode=adaptive`
  - `prior_shrink_tau=0.5`
- Best validation row:
  - `shrink_alpha=1.0`
  - val sample-mean MSE `0.309342`
  - val CRPS `0.288711`
  - val D3U-style CRPS `0.268664`
  - val CRPS_sum `0.108053`

Traffic tiny adaptive calibration:
- Output:
  `r3ddiff_analysis/traffic_336_192_adaptive_gate_sa1.0_calibrated_tiny/sum_decomp_crps`
- Best calibration:
  - `sum_scale=1.0`
  - `residual_scale=0.5`
- Result:
  - MSE `0.347347`
  - MAE `0.246511`
  - CRPS `0.256516`
  - CRPS_sum `0.138675`
  - PICP90 `0.607096`

Traffic interpretation:
- Adaptive gate needs a larger base `shrink_alpha` than fixed global shrink because it actively suppresses unreliable retrieval priors.
- Tiny calibrated CRPS is slightly better than the previous fixed `shrink_alpha=0.30` tiny result (`0.256516` vs `0.256759`), but CRPS_sum is worse (`0.138675` vs `0.130140`).
- This is a weak positive signal for CRPS, not yet a formal improvement.

ECL tiny adaptive sweep:
- Output:
  `r3ddiff_analysis/ECL_336_192_adaptive_gate_sweep_tiny`
- Budget:
  - 32 val/test queries
  - 2 samples
  - 2 sample steps
- Swept:
  - `shrink_alpha`: `0.5, 0.8, 1.0`
  - `prior_shrink_mode=adaptive`
  - `prior_shrink_tau=1.5`
- Best validation row:
  - `shrink_alpha=1.0`
  - val sample-mean MSE `0.124331`
  - val CRPS `0.244125`
  - val D3U-style CRPS `0.243404`
  - val CRPS_sum `0.114357`
- Raw test result:
  - MSE `0.142910`
  - MAE `0.241308`
  - CRPS `0.263259`
  - CRPS_sum `0.148051`

Current conclusion:
- Adaptive gate behaves as intended: it requires a higher base prior strength, then decides per query how much to keep.
- Evidence is promising but not yet strong enough to replace the current formal best rows.
- Next step should be one of:
  - run larger-budget adaptive calibration on Traffic (`shrink_alpha >= 1.0`, possibly `1.2/1.5`, CRPS and CRPS_sum split), or
  - train a new R3D checkpoint with `prior_shrink_mode=adaptive` so the denoiser learns this reliability-conditioned prior during training, not only at calibration time.

## 2026-07-09 - ECL Adaptive Gate Training Smoke

Goal:
- Check whether `prior_shrink_mode=adaptive` is more useful when the denoiser sees the adaptive prior during training, not only at calibration/evaluation time.

Attempted matched-budget training:
- Output:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64`
- Intended budget:
  - 128 train queries
  - 64 val queries
  - 64 test queries
- Result:
  - Timed out after train/val retrieval, before checkpoint creation.
  - No files were written.

Completed smoke training:
- Output:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_smoke`
- Budget:
  - 64 train queries
  - 32 val queries
  - 16 test queries
  - 1 epoch
- Settings:
  - `shrink_alpha=1.0`
  - `prior_shrink_mode=adaptive`
  - `prior_shrink_tau=1.5`
  - `common_noise_train=0.25`
  - raw evaluation used `base_noise_scale=1.0`, `uncert_noise_scale=3.0`, `common_noise_sample=0.25`
- Raw smoke result:
  - test MSE `0.148556`
  - test MAE `0.247494`
  - test CRPS `0.358308`
  - test CRPS_sum `0.142507`

Low-noise calibration of adaptive-trained smoke:
- Output:
  `r3ddiff_analysis/ECL_336_192_adaptive_train_smoke_calibrated`
- Budget:
  - 16 val/test queries
  - 2 samples
  - 2 sample steps
- Sampling:
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `common_noise_sample=0.0`
- CRPS-selected result:
  - MSE `0.148556`
  - MAE `0.247494`
  - CRPS `0.221164`
  - CRPS_sum `0.153114`
  - best scales: `sum_scale=1.5`, `residual_scale=0.25`
- CRPS_sum-selected result:
  - CRPS `0.221086`
  - CRPS_sum `0.150517`
  - best scales: `sum_scale=2.0`, `residual_scale=0.25`

Same-budget old-checkpoint adaptive-prior control:
- Output:
  `r3ddiff_analysis/ECL_336_192_old_ckpt_adaptive_sa1.0_calibrated_tiny16`
- CRPS-selected result:
  - CRPS `0.221355`
  - CRPS_sum `0.150932`
- CRPS_sum-selected result:
  - CRPS `0.339827`
  - CRPS_sum `0.150932`

Interpretation:
- Adaptive training gives a very small same-budget CRPS improvement over applying adaptive prior only at calibration time (`0.221164` vs `0.221355`).
- CRPS_sum also slightly improves in the CRPS_sum-selected comparison (`0.150517` vs `0.150932`), but the gain is tiny.
- The low optimal `residual_scale=0.25` and low PICP show the current adaptive-trained samples still need noise/calibration retuning.
- Do not launch Traffic adaptive training yet; Traffic is much slower and this ECL signal is too small.
- Next best move is a medium ECL run with:
  - `prior_shrink_mode=adaptive`
  - `shrink_alpha >= 1.0`
  - low-noise sampling/calibration from the start
  - enough val/test queries to determine whether the tiny gain is real.

## 2026-07-09 - Pair Cache and ECL Adaptive Medium

Goal:
- Make repeated R3D training experiments feasible on ECL, whose memory file is large (`train.npz` is about 18GB).
- Then test whether a medium adaptive-gate training run improves over the smoke result.

Code changes:
- Added pair caching to `tools/train_r3ddiff_v0.py`:
  - New CLI: `--pair_cache_dir`.
  - Each split writes a deterministic `.npz` cache after `prepare_pairs` finishes.
  - Future runs with the same memory/query/top-k/correlation settings load the cached pairs.
- Reduced repeated preprocessing inside `train_r3ddiff_v0.py`:
  - Train feature mean/std and normalized train features are now built once.
  - Train/val/test pair construction reuses the same train feature statistics.
  - Pair definitions are unchanged; this only removes repeated standardization/top-k preparation work.
- Verified with:
  `uv run python -m py_compile tools/train_r3ddiff_v0.py`

Cache smoke:
- Output:
  `r3ddiff_analysis/ECL_pair_cache_smoke_fast`
- Cache:
  `r3ddiff_analysis/pair_cache_smoke`
- Result:
  - Cache files were written for train/val/test.
  - The smoke checkpoint completed successfully.

ECL adaptive medium training:
- Output:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium`
- Pair cache:
  `r3ddiff_analysis/pair_cache_ecl_adaptive_medium`
- Budget:
  - 128 train queries
  - 64 val queries
  - 32 test queries
  - 1 epoch
- Settings:
  - `shrink_alpha=1.0`
  - `prior_shrink_mode=adaptive`
  - `prior_shrink_tau=1.5`
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `common_noise_sample=0.0`
- Raw result:
  - MSE `0.142910`
  - MAE `0.241308`
  - CRPS `0.293775`
  - CRPS_sum `0.147425`
  - sample std mean `0.428494`

ECL adaptive medium calibration:
- Output:
  `r3ddiff_analysis/ECL_336_192_adaptive_medium_calibrated`
- Budget:
  - 32 val/test queries
  - 2 samples
  - 2 sample steps
- CRPS-selected result:
  - MSE `0.142910`
  - MAE `0.241308`
  - CRPS `0.215527`
  - CRPS_sum `0.142181`
  - PICP90 `0.319306`
  - best scales: `sum_scale=2.0`, `residual_scale=0.25`
- CRPS_sum-selected result:
  - CRPS `0.227057`
  - CRPS_sum `0.142181`
  - PICP90 `0.494601`
  - best scales: `sum_scale=2.0`, `residual_scale=0.5`

Comparison:
- Adaptive smoke calibrated CRPS:
  - `0.221164`
- Adaptive medium calibrated CRPS:
  - `0.215527`
- Current ECL formal best:
  - CRPS `0.200186`
  - CRPS_sum `0.154168`

Interpretation:
- Medium adaptive training improves over smoke, so the signal is real enough to measure.
- It still does not beat the current ECL formal best on CRPS.
- It does improve CRPS_sum versus current ECL formal best on this small-budget slice (`0.142181` vs `0.154168`), but query budget differs, so this is not yet a formal replacement.
- The recurring best `residual_scale <= 0.5` shows generated independent residual variation remains too large or poorly shaped after calibration.
- Next method-side direction should not be just "more adaptive alpha"; it should improve sample distribution quality:
  - calibrate pair generation faster so medium/full evaluation is cheap, or
  - redesign the adaptive gate to output channel/time-wise reliability and not only query-wise reliability, or
  - train with low-noise objective/sampling consistency so calibration does not need to crush residual variation.

## 2026-07-09 - Element-Wise Adaptive Reliability

Goal:
- Test the hypothesis from the adaptive-medium run: query-wise reliability is too coarse, so the model should decide residual-prior strength per time/channel element.

Code changes:
- Added two new `prior_shrink_mode` values in `tools/train_r3ddiff_v0.py`:
  - `element_uncertainty`: `reliability[b,h,c] = exp(-uncertainty[b,h,c] / tau)`.
  - `element_adaptive`: element uncertainty reliability multiplied by query-level similarity concentration.
- Updated CLI choices in:
  - `tools/train_r3ddiff_v0.py`
  - `tools/calibrate_r3ddiff_sampling.py`
  - `tools/calibrate_r3ddiff_all.py`
- Verified with:
  `uv run python -m py_compile tools/train_r3ddiff_v0.py tools/calibrate_r3ddiff_sampling.py tools/calibrate_r3ddiff_all.py`

ECL medium checkpoint used:
- `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt`

Baseline query-wise adaptive calibration:
- Output:
  `r3ddiff_analysis/ECL_336_192_adaptive_medium_calibrated/sum_decomp_crps`
- Result:
  - CRPS `0.215527`
  - CRPS_sum `0.142181`
  - MSE `0.142910`
  - PICP90 `0.319306`
  - best scales: `sum_scale=2.0`, `residual_scale=0.25`

Element-adaptive calibration (`alpha=1.0`, `tau=1.5`):
- Output:
  `r3ddiff_analysis/ECL_336_192_element_adaptive_medium_calibrated/sum_decomp_crps`
- Result:
  - CRPS `0.215372`
  - CRPS_sum `0.141916`
  - MSE `0.142909`
  - PICP90 `0.319925`
  - best scales: `sum_scale=2.0`, `residual_scale=0.25`

Element-adaptive calibration (`alpha=1.5`, `tau=1.5`):
- Output:
  `r3ddiff_analysis/ECL_336_192_element_adaptive_sa1.5_medium_calibrated/sum_decomp_crps`
- Result:
  - CRPS `0.214803`
  - CRPS_sum `0.142774`
  - MSE `0.142072`
  - PICP90 `0.319475`
  - best scales: `sum_scale=2.0`, `residual_scale=0.25`

Element-adaptive calibration (`alpha=1.5`, `tau=2.5`):
- Output:
  `r3ddiff_analysis/ECL_336_192_element_adaptive_sa1.5_tau2.5_medium_calibrated/sum_decomp_crps`
- Result:
  - CRPS `0.214964`
  - CRPS_sum `0.143324`
  - MSE `0.142117`
  - PICP90 `0.318847`

Interpretation:
- Element-wise reliability gives a consistent but small improvement over query-wise adaptive:
  - CRPS `0.215527 -> 0.215372` at `alpha=1.0`.
  - CRPS_sum `0.142181 -> 0.141916` at `alpha=1.0`.
- Stronger element prior (`alpha=1.5`) improves CRPS and MSE further, but hurts CRPS_sum.
- The core remaining issue is still sample distribution quality:
  - best CRPS runs keep `residual_scale=0.25`;
  - PICP90 remains around `0.32`.
- Conclusion:
  - element-wise gate helps the residual center;
  - it does not solve under/over-shaped probabilistic residual sampling.
- Next best method-side step:
  - train with a low-noise/consistency objective or a direct residual-scale regularizer, so calibration does not need to crush residual variation after sampling.

## 2026-07-09 - Low-T and X0 Regularized Training

Goal:
- Test whether direct training regularization can reduce the need for post-hoc residual scaling.
- Motivation: previous ECL medium calibrations repeatedly selected `residual_scale=0.25`, meaning generated independent residual variation is too large or poorly shaped after sampling.

Code changes:
- Added auxiliary loss controls to `tools/train_r3ddiff_v0.py`:
  - `--x0_loss_weight`: smooth-L1 loss between predicted clean residual and true residual at the sampled timestep.
  - `--low_t_loss_weight`: extra DDPM noise loss at low-noise timesteps.
  - `--low_t_x0_weight`: extra clean-residual loss at low-noise timesteps.
  - `--low_t_max`: upper bound for auxiliary low-noise timestep sampling.
- The existing `cons` log field now reports the combined auxiliary regularizer when consistency is disabled.
- Verified with:
  `uv run python -m py_compile tools/train_r3ddiff_v0.py`
- Smoke run:
  `r3ddiff_analysis/ECL_regularizer_smoke`

Regularized ECL medium training:
- Output:
  `r3ddiff_analysis/ECL_336_192_R3DDiff_element_adaptive_regularized_medium`
- Pair cache:
  `r3ddiff_analysis/pair_cache_ecl_adaptive_medium`
- Budget:
  - 128 train queries
  - 64 val queries
  - 32 test queries
  - 1 epoch
- Settings:
  - `prior_shrink_mode=element_adaptive`
  - `shrink_alpha=1.5`
  - `prior_shrink_tau=1.5`
  - `x0_loss_weight=0.05`
  - `low_t_loss_weight=0.2`
  - `low_t_x0_weight=0.05`
  - `low_t_max=10`
- Raw result:
  - MSE `0.142072`
  - MAE `0.240554`
  - CRPS `0.294489`
  - CRPS_sum `0.148016`
  - sample std mean `0.432032`

Regularized ECL medium calibration:
- Output:
  `r3ddiff_analysis/ECL_336_192_element_adaptive_regularized_medium_calibrated`
- CRPS-selected result:
  - CRPS `0.214750`
  - CRPS_sum `0.142831`
  - PICP90 `0.321481`
  - sample std mean `0.112604`
  - best scales: `sum_scale=2.0`, `residual_scale=0.25`
- CRPS_sum-selected result:
  - CRPS `0.256026`
  - CRPS_sum `0.142831`
  - PICP90 `0.605688`
  - sample std mean `0.325928`
  - best scales: `sum_scale=2.0`, `residual_scale=0.75`

Comparison with unregularized element-adaptive (`alpha=1.5`, `tau=1.5`):
- Unregularized CRPS-selected:
  - CRPS `0.214803`
  - CRPS_sum `0.142774`
  - PICP90 `0.319475`
  - best residual scale `0.25`
- Regularized CRPS-selected:
  - CRPS `0.214750`
  - CRPS_sum `0.142831`
  - PICP90 `0.321481`
  - best residual scale `0.25`

Interpretation:
- The auxiliary low-t/x0 regularizer gives only a tiny CRPS change (`0.214803 -> 0.214750`), and CRPS_sum slightly worsens.
- The best CRPS calibration still selects `residual_scale=0.25`, so this regularizer did not fix sample distribution quality.
- Treat this as a mostly negative result.
- Next direction should be stronger than a scalar auxiliary loss:
  - explicit sample-scale/noise-scale head conditioned on retrieval uncertainty, or
  - a training objective that directly matches calibrated residual spread/coverage, or
  - separate common-vs-idiosyncratic residual diffusion components.

## 2026-07-09 - Uncertainty-Power Noise Scaling

Goal:
- Test a lightweight version of an explicit sample-scale/noise-scale head.
- Instead of changing the denoiser, modify sampling so retrieval uncertainty controls noise nonlinearly:
  `noise_scale = base_noise_scale + uncert_noise_scale * uncertainty ** uncert_noise_power`.

Code changes:
- Added `uncert_noise_power` to `ResidualDiffusion.sample` in `tools/train_r3ddiff_v0.py`.
- Added CLI/metadata support in:
  - `tools/train_r3ddiff_v0.py`
  - `tools/calibrate_r3ddiff_sampling.py`
  - `tools/calibrate_r3ddiff_all.py`
  - `tools/sweep_r3ddiff_sampling.py`
- Default is `1.0`, preserving previous behavior.
- Verified with:
  `uv run python -m py_compile tools/train_r3ddiff_v0.py tools/calibrate_r3ddiff_sampling.py tools/calibrate_r3ddiff_all.py tools/sweep_r3ddiff_sampling.py`

ECL uncertainty-power sweep:
- Checkpoint:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt`
- Output:
  `r3ddiff_analysis/ECL_336_192_uncert_power_sweep_tiny`
- Budget:
  - 16 val/test queries
  - 2 samples
  - 2 sample steps
- Fixed:
  - `prior_shrink_mode=element_adaptive`
  - `shrink_alpha=1.5`
  - `prior_shrink_tau=1.5`
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
- Swept:
  - `uncert_noise_power`: `0.5, 1.0, 1.5, 2.0`
- Validation trend:
  - Larger `uncert_noise_power` lowers sample std and improves raw CRPS.
  - PICP decreases as expected.
  - Best raw validation row was `uncert_noise_power=2.0`.

ECL power-2 calibration:
- Output:
  `r3ddiff_analysis/ECL_336_192_element_adaptive_power2_medium_calibrated`
- Budget:
  - 32 val/test queries
  - 2 samples
  - 2 sample steps
- CRPS-selected result:
  - CRPS `0.214378`
  - CRPS_sum `0.142031`
  - PICP90 `0.321417`
  - sample std mean `0.113800`
  - best scales: `sum_scale=2.0`, `residual_scale=0.25`
- CRPS_sum-selected result:
  - CRPS `0.227333`
  - CRPS_sum `0.142031`
  - PICP90 `0.495751`
  - best scales: `sum_scale=2.0`, `residual_scale=0.5`

Comparison:
- Element-adaptive power 1:
  - CRPS `0.214803`
  - CRPS_sum `0.142774`
  - best residual scale `0.25`
- Element-adaptive power 2:
  - CRPS `0.214378`
  - CRPS_sum `0.142031`
  - best residual scale `0.25`
- Regularized element-adaptive:
  - CRPS `0.214750`
  - CRPS_sum `0.142831`
  - best residual scale `0.25`

Interpretation:
- Nonlinear uncertainty-power scaling is more useful than the low-t/x0 regularizer in this medium ECL slice.
- `uncert_noise_power=2.0` improves both CRPS and CRPS_sum versus the previous element-adaptive medium result.
- It still does not solve the core issue because CRPS-selected calibration keeps `residual_scale=0.25`.
- Current best ECL medium direction:
  - element-wise adaptive residual prior;
  - stronger prior center (`alpha=1.5`);
  - nonlinear uncertainty noise with `power=2.0`.
- Next step:
  - confirm this setting at larger query/sample budget, or
  - implement a learned sample-scale head instead of a fixed power law.

## 2026-07-09 - ECL Power-2 Larger Budget Confirmation

Goal:
- Confirm the current best ECL medium direction with a larger validation/test slice and more samples.
- This is still not the final full protocol, but it is a stronger check than the 32-query/2-sample run.

Configuration:
- Checkpoint:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt`
- Output:
  `r3ddiff_analysis/ECL_336_192_element_adaptive_power2_q64_s4_calibrated`
- Budget:
  - 64 val/test queries
  - 4 samples
  - 2 sample steps
- Sampling/prior:
  - `prior_shrink_mode=element_adaptive`
  - `shrink_alpha=1.5`
  - `prior_shrink_tau=1.5`
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `uncert_noise_power=2.0`
  - `common_noise_sample=0.0`

CRPS-selected result:
- MSE `0.137411`
- MAE `0.236303`
- CRPS `0.196046`
- CRPS_sum `0.127411`
- PICP90 `0.527001`
- sample std mean `0.159634`
- best scales:
  - `sum_scale=2.0`
  - `residual_scale=0.25`

CRPS_sum-selected result:
- CRPS `0.239445`
- CRPS_sum `0.127411`
- PICP90 `0.854719`
- sample std mean `0.462823`
- best scales:
  - `sum_scale=2.0`
  - `residual_scale=0.75`

Comparison with previous ECL formal best:
- Previous:
  - MSE `0.146561`
  - MAE `0.241957`
  - CRPS `0.200186`
  - CRPS_sum `0.154168`
- Power-2 q64/s4:
  - MSE `0.137411`
  - MAE `0.236303`
  - CRPS `0.196046`
  - CRPS_sum `0.127411`

Interpretation:
- The power-2 element-adaptive setting is a real improvement on this larger slice.
- It improves point metrics, CRPS, and CRPS_sum over the previous ECL formal best, although the evaluation budget is still not the final D3U/MMPD 100-sample full-test protocol.
- CRPS-selected calibration still chooses `residual_scale=0.25`, but PICP improves from the q32/s2 run (`0.321 -> 0.527`) because more samples capture more spread.
- CRPS_sum-selected calibration reaches high coverage (`PICP90=0.855`) while preserving the same CRPS_sum.
- Next ECL step:
  - run an even stronger confirmation, e.g. 128 queries and 8 samples, before promoting this to the benchmark report;
  - if stable, update `benchmark_report.md` and `r3ddiff_results_summary`.

## 2026-07-10 - ECL Power-2 q128/s8 Confirmation

Goal:
- Strengthen the ECL power-2 confirmation before promoting it into the benchmark report.

Configuration:
- Checkpoint:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt`
- Output:
  `r3ddiff_analysis/ECL_336_192_element_adaptive_power2_q128_s8_calibrated`
- Budget:
  - 128 val/test queries
  - 8 samples
  - 2 sample steps
- Sampling/prior:
  - `prior_shrink_mode=element_adaptive`
  - `shrink_alpha=1.5`
  - `prior_shrink_tau=1.5`
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `uncert_noise_power=2.0`
  - `common_noise_sample=0.0`

CRPS-selected result:
- MSE `0.146819`
- MAE `0.241546`
- CRPS `0.193457`
- CRPS_sum `0.134049`
- PICP90 `0.633199`
- sample std mean `0.180182`
- best scales:
  - `sum_scale=2.0`
  - `residual_scale=0.25`

CRPS_sum-selected result:
- CRPS `0.283610`
- CRPS_sum `0.134049`
- PICP90 `0.962880`
- sample std mean `0.696105`
- best scales:
  - `sum_scale=2.0`
  - `residual_scale=1.0`

Comparison:
- Previous ECL formal best:
  - MSE `0.146561`
  - MAE `0.241957`
  - CRPS `0.200186`
  - CRPS_sum `0.154168`
- Power-2 q64/s4:
  - MSE `0.137411`
  - MAE `0.236303`
  - CRPS `0.196046`
  - CRPS_sum `0.127411`
- Power-2 q128/s8:
  - MSE `0.146819`
  - MAE `0.241546`
  - CRPS `0.193457`
  - CRPS_sum `0.134049`

Interpretation:
- CRPS improves further at q128/s8 and now beats the previous ECL formal best by about `0.00673`.
- CRPS_sum remains much better than the previous ECL formal best, though not as low as q64/s4.
- Point MSE is roughly tied with the previous ECL formal best; MAE is slightly better.
- This is strong enough to promote as the current ECL candidate in the benchmark report, with the caveat that it is still not full-test/100-sample final protocol.

Report update:
- Regenerated:
  - `r3ddiff_analysis/r3ddiff_results_summary.json`
  - `r3ddiff_analysis/r3ddiff_results_summary.tsv`
  - `r3ddiff_analysis/benchmark_report.md`
- Electricity now selects:
  `ECL_336_192_element_adaptive_power2_q128_s8_calibrated/sum_decomp_crps`
- Current benchmark report comparison:
  - MMPD Electricity average: MSE win, CRPS gap `+0.0025`.
  - RATD Electricity average: MSE/MAE/CRPS all win.

## 2026-07-10 - Traffic Transfer of Element-Adaptive Power Scaling

Goal:
- Test whether the ECL best sampling/prior recipe transfers to Traffic.
- Traffic previously benefited from stronger residual prior center, so it is a better transfer target than Weather.

Baseline tiny Traffic rows:
- Default calibrated:
  - Output:
    `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10_calibrated/sum_decomp_crps`
  - MSE `0.359602`
  - MAE `0.250433`
  - CRPS `0.286792`
  - CRPS_sum `0.123952`
  - PICP90 `0.628944`
- Stronger prior center, low-noise:
  - Output:
    `r3ddiff_analysis/traffic_336_192_prior_center_sa0.30_low_noise_calibrated_tiny/sum_decomp_crps`
  - MSE `0.354004`
  - MAE `0.246779`
  - CRPS `0.256759`
  - CRPS_sum `0.130140`
  - PICP90 `0.609274`

Element-adaptive power-2 transfer:
- Output:
  `r3ddiff_analysis/traffic_336_192_element_adaptive_power2_tiny_calibrated`
- Budget:
  - 32 val/test queries
  - 2 samples
  - 2 sample steps
- Settings:
  - `prior_shrink_mode=element_adaptive`
  - `shrink_alpha=1.5`
  - `prior_shrink_tau=1.5`
  - `base_noise_scale=0.75`
  - `uncert_noise_scale=1.0`
  - `uncert_noise_power=2.0`
- CRPS-selected result:
  - MSE `0.354895`
  - MAE `0.244972`
  - CRPS `0.229090`
  - CRPS_sum `0.130240`
  - PICP90 `0.422073`
  - best scales: `sum_scale=1.5`, `residual_scale=0.25`
- CRPS_sum-selected result:
  - CRPS `0.283891`
  - CRPS_sum `0.128666`
  - PICP90 `0.677499`
  - best scales: `sum_scale=2.0`, `residual_scale=0.75`

Element-adaptive power-1.5 check:
- Output:
  `r3ddiff_analysis/traffic_336_192_element_adaptive_power1.5_tiny_calibrated`
- CRPS-selected result:
  - MSE `0.354895`
  - MAE `0.244972`
  - CRPS `0.229754`
  - CRPS_sum `0.130273`
  - PICP90 `0.433292`

Interpretation:
- ECL's element-adaptive power scaling transfers positively to Traffic for CRPS:
  - Default CRPS `0.286792`
  - Prior-center low-noise CRPS `0.256759`
  - Element-adaptive power2 CRPS `0.229090`
- It also improves MAE, but MSE is slightly worse than the prior-center low-noise run.
- CRPS_sum remains a tradeoff:
  - default joint-noise CRPS_sum `0.123952` is still better than power2 CRPS_sum `0.130240`;
  - CRPS_sum-selected power2 improves to `0.128666` but still does not beat default.
- Next Traffic step:
  - confirm power2 at q64/s4 for CRPS;
  - keep a separate joint/noise-heavy calibration branch for CRPS_sum.

## 2026-07-10: ECL-192 q512 fixed-query scoring completed from part cache

Context:
- The ECL q512 fixed-query eval completed all 512 one-query test part files under:
  `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/sample_part_cache/test_sample_parts/`
- The final compressed `test_samples.npz` is invalid because the write timed out; do not use it as an authoritative cache.
- `tools/score_cached_r3ddiff_samples.py` was updated to stream part caches directly and to reuse identical test-scale evaluations across `crps` and `crps_sum` selection metrics.

Output:
- `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/sum_decomp_crps`
- `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/sum_decomp_crps_sum`

Metrics:
- MSE `0.147600`
- MAE `0.241142`
- CRPS `0.187019`
- CRPS_SUM `0.127031`
- PICP90 `0.713171`
- Selected calibration: `sum_scale=2.0`, `residual_scale=0.25`

Interpretation:
- This improves the previous ECL q128 fixed-query pilot (`CRPS 0.187198`, `CRPS_SUM 0.130359`) slightly.
- It remains fixed-query evidence and is excluded from main target tables by reporting policy.
- The conservative non-fixed ECL main-table CRPS remains `0.200186` until a full-protocol or predeclared final-budget run is available.

## 2026-07-12: OOF audit objective reconciled and frozen

Goal:
- Execute the current highest-priority OOF/cross-fitting residual audit preparation task without starting new fold training or large sampling.

Verification:
- Confirmed commit `faae0c5` already completed the ETTm1-336-192 four-fold OOF residual audit.
- Confirmed the OOF memory is complete and covers all `34033` train windows exactly once.
- Confirmed the reusable audit, fold-training, OOF export, and guarded shell entry points are tracked in Git.
- Corrected `r3ddiff_analysis/oof_residual_audit_protocol.md`, whose status section still incorrectly said the OOF bank was missing.

Evidence retained:
- OOF residual std `0.548987` vs in-sample `0.516972`.
- OOF residual absolute mean `0.374546` vs in-sample `0.357003`.
- Test base MSE `0.326715`; naive retrieval MSE is `0.572336` with the in-sample bank and `0.622349` with the OOF bank.

Decision:
- The first OOF risk audit milestone is complete and supports the paper's reliability-risk premise.
- Continue conservative residual shrink, uncertainty conditioning, and residual diffusion.
- Do not elevate the learned reliability gate to the central contribution based on this evidence.
- Do not start Weather/ECL OOF folds or a full-test sampling run without user confirmation.

## 2026-07-12: ECL-192 formal evaluation protocol frozen

Goal:
- Pre-register the nearest path to a formal baseline win before launching another long GPU sampling job.

Changes:
- Added `scripts/r3ddiff/eval_ecl_192_frozen.sh` with separate `q2048` and `full` modes.
- The entry defaults to a dry run and requires `CONFIRM_LONG_EVAL=1` before invoking CUDA sampling.
- Frozen the checkpoint, 100-sample/20-step sampling recipe, element-adaptive residual prior, validation-only calibration, cache settings, and decision thresholds.
- Added the missing `0.25` residual calibration scale used by the successful q512 result.
- Updated the shared evaluation manifest to record every calibration grid and selection mode.

Decision rule:
- q2048 CRPS below the MMPD Electricity target `0.191` passes the extended fixed-query stability gate but remains excluded from the paper-level main table.
- Only a completed full-test CRPS below `0.191` counts as a paper-level ECL win.
- Sample-mean MSE/MAE must remain within 1% of the frozen PatchTST query baseline.

Execution status:
- Configuration freeze completed without training or sampling.
- Long q2048 GPU evaluation awaits explicit user confirmation.

## 2026-07-12: ETTm1-192 core ablation status reconciled

Goal:
- Close the PatchTST / naive retrieval / oracle retrieval / no-retrieval diffusion / Full R3D evidence chain using authoritative existing artifacts before scheduling new GPU work.

Verified full-test protocol:
- Full test rows: `11329`.
- Samples: `100`; sampling steps: `20`.
- Full R3D: MSE `0.330447`, MAE `0.367874`, sample CRPS `0.286004`, D3U CRPS_SUM `0.542630`.
- No-retrieval diffusion: MSE `0.330878`, MAE `0.368405`, sample CRPS `0.304904`, D3U CRPS_SUM `0.571872`.
- MMPD: MSE `0.312078`, MAE `0.354997`, sample CRPS `0.257839`, D3U CRPS_SUM `0.546865`.

Conclusion:
- Full R3D improves over matched no-retrieval diffusion by 6.20% on sample CRPS and 5.11% on CRPS_SUM, with negligible point-metric change.
- OOF naive/oracle retrieval audits remain negative and complete the reliability-risk side of the ablation.
- R3D narrowly beats MMPD only on CRPS_SUM and loses on CRPS/MSE/MAE, so ETTm1 is mechanism evidence rather than a clean external-baseline win.
- Updated stale documents that incorrectly reported the ETTm1 full-test cache as missing.

## 2026-07-12: Traffic-192 power-2 staged protocol frozen

Goal:
- Turn the q32/s2/step2 Traffic diagnostic into a guarded sequence that can stop before expensive 862-channel sampling if the effect does not transfer.

Changes:
- Added `scripts/r3ddiff/eval_traffic_192_power2_staged.sh` with q64/s4, q128/s8, and q512/s100 stages.
- Frozen all source parameters, including `common_head_scale=0.5`, `retrieval_bank_scale=1.5`, and residual calibration scale `0.25`.
- Added durable part-cache settings and complete run manifests.
- Added promotion thresholds and kept CRPS_SUM as an explicitly separate tradeoff branch.

Execution status:
- Configuration and stopping rules are frozen.
- No GPU evaluation was launched; every stage defaults to dry-run and requires explicit confirmation.

## 2026-07-12: Weather-192 validation-only repair decision closed

Goal:
- Determine whether Weather still needs a new validation-only small-budget search before deciding on expansion.

Authoritative evidence:
- q512, 100 samples, 20 steps selected a lower common component using validation calibration.
- The frozen `sum_scale=0.5`, `residual_scale=0.5` repair was then applied unchanged to q2048.
- Repaired q2048 Full R3D: MSE `0.197057`, MAE `0.243054`, CRPS `0.210962`, CRPS_SUM `0.268209`.
- q2048 no-retrieval: MSE `0.198460`, MAE `0.249421`, CRPS `0.220241`, CRPS_SUM `0.291723`.

Decision:
- The requested validation-only repair and larger fixed-query confirmation already exist; no duplicate tuning run is needed.
- Full R3D improves over no-retrieval by about 4.21% on CRPS and 8.06% on CRPS_SUM.
- Do not launch Weather full-test now because CRPS remains above the MMPD Weather target near `0.199`.
- Require a future validation-only candidate to beat `0.205` at a smaller frozen budget before reconsidering full-test expansion.

## 2026-07-12: Probability comparison-unit audit added

Goal:
- Implement the predeclared `(dataset, pred_len, metric, baseline)` unit and 60% win-rate rule without mixing formal, paper-average, fixed-query, or diagnostic evidence.

Changes:
- Added a machine-readable 192-horizon R3D/baseline registry.
- Added `tools/audit_r3ddiff_comparison_units.py` and generated JSON/Markdown audits.
- Separated `formal_matched`, `paper_target_track`, and `protocol_mismatch` comparisons.
- Registered missing matched D3U/SimDiff values explicitly as unavailable evidence.
- Added per-result PatchTST MSE/MAE 1% non-regression checks.

Current result:
- Formal matched: 1/2 wins, 50.0%, does not pass 60%.
- All observed evidence: 4/7 wins, 57.1%; this is diagnostic and not a formal rate.
- The only formal units are ETTm1 versus locally reproduced full-test MMPD: R3D loses CRPS and narrowly wins CRPS_SUM.
- Every currently registered R3D result passes its matched PatchTST subset MSE/MAE 1% non-regression check.

Consequence:
- ECL full-test is the nearest path to adding a defensible paper-level win.
- Paper-average MMPD and RATD targets remain optimization/reference tracks, not formal matched units.

## 2026-07-12: Current 336/192 main-table readiness generated

Goal:
- Materialize the four primary datasets in one table without promoting pilot evidence to paper-level status.

Changes:
- Extended `tools/audit_r3ddiff_comparison_units.py` to generate `r3ddiff_analysis/main_table_336_192.md` from the same machine-readable registry as the win-rate audit.
- Added evidence class, point non-regression, primary reference, CRPS gap, and main-table eligibility columns.

Current readiness:
- ETTm1 is the only paper-level R3D row; it loses MMPD CRPS and narrowly wins CRPS_SUM.
- Weather and ECL remain fixed-query rows.
- Traffic remains diagnostic until the staged power-2 confirmation runs.
- Formal matched win rate remains 50%, below the required 60%.
- The table is structurally ready but not yet a completed submission main table.

## 2026-07-14: Cached calibration/scoring fast path validated

Goal:
- Remove the repeated full-metric work that made the frozen ECL q2048 56-combination calibration sweep take many hours without durable combination progress.

Changes:
- Reworked `tools/score_cached_r3ddiff_samples.py` so validation selection streams pending configurations together and computes only sample CRPS and D3U-style CRPS_SUM.
- Vectorized all 19 quantiles and reused channel-sum quantiles across residual scales with the same sum scale.
- Added cache-fingerprinted JSONL state, immediate flush/fsync, completed-combination resume, progress/elapsed/ETA output, and strict `--force_parts` streaming.
- Restricted complete metrics to validation-selected test configurations and deduplicated identical CRPS/CRPS_SUM-selected test scales.
- Removed the eager pre-scoring decompression pass over all part files and preserved the single-scale helper's lazy row-count compatibility.
- Added a synthetic benchmark tool and five lightweight tests covering legacy metric agreement, merged cache, forced part cache, interruption recovery, different selectors, selection-only sweep fields, and test-score deduplication.

Validation:
- `/root/coding/Time-Series-Library/.venv/bin/python -m unittest -v tests.test_score_cached_r3ddiff_samples` -> 5/5 passed.
- `/root/coding/Time-Series-Library/.venv/bin/python -m py_compile tools/score_cached_r3ddiff_samples.py tools/score_cached_r3ddiff_single_scale.py tools/benchmark_cached_r3ddiff_scoring.py` -> passed.
- Small synthetic cache benchmark (96 x 60 x 24 x 16, nine grid combinations): legacy-style `2.989627s`, optimized `0.802394s`, `3.73x` speedup.
- Complete old/new metrics agree within `2e-6` on identical samples and scale.

Safety and execution status:
- Did not change CRPS, CRPS_SUM, or the frozen calibration grid.
- Did not modify, move, delete, or overwrite existing large analysis caches.
- Did not terminate PID `276386` and did not launch GPU sampling, training, full-test, or a q2048 benchmark.
- The new frozen-grid `--force_parts` command is documented in `r3ddiff_analysis/fast_scoring_validation.md` but was not executed.

## 2026-07-15: Matched D3U ETTm1-336-192 launched

Goal:
- Reproduce D3U under the frozen main comparison protocol on the first selected dataset before expanding to Weather, ECL, and Traffic.

Protocol:
- ETTm1, `seq_len=336`, `pred_len=192`, features `M`, seed `2021`.
- SparseVQ condition model plus PatchDN residual diffusion.
- 100 diffusion timesteps, 100 forecast samples, 20 DPM-Solver steps.
- Full 11329-query test set.
- MSE, MAE, sample CRPS, D3U quantile CRPS, D3U-style CRPS_SUM, PICP90, and sample standard deviation.

Implementation:
- Added D3U shape compatibility for the longer history window.
- Removed test-split evaluation from condition and diffusion training loops; validation alone selects checkpoints.
- Added exact condition-checkpoint paths and corrected physical CUDA device handling.
- Added confirmation-gated staged execution that reuses completed checkpoints.
- Added checkpoint-fingerprinted, atomic, resumable per-batch metric caches without retaining full raw sample arrays.
- Added metric consistency, resume, completion, and manifest-mismatch tests.

Validation:
- Three durable-metric tests passed.
- Modified Python entry points compiled successfully; shell syntax passed.
- GPU 2 smoke covered two train batches and one validation batch for both models plus one 100-sample, 20-step test query.
- The first smoke attempt exposed D3U's late `CUDA_VISIBLE_DEVICES` mutation; it was fixed without CPU fallback, and the complete smoke then passed.

Launch:
- Commit: `dc52d6f`.
- PID: `30599`, detached session `30599`, PPID `1` after launch.
- Command: `CONFIRM_LONG_D3U=1 GPU=2 bash scripts/r3ddiff/run_d3u_ettm1_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/ETTm1/run_20260715T065737Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/ETTm1/`.
- Snapshot: condition-model epoch 3 completed; best validation loss `0.491613` at epoch 2.

Evidence boundary:
- Smoke values are diagnostic only.
- Final D3U values must come from complete full-test durable coverage.
- Official D3U `96/192` paper results remain a separate compatibility track and are not counted as matched `336/192` evidence.
- The existing ECL q2048 No-Retrieval job continues on GPU 1 and was not interrupted.

## 2026-07-15: Matched D3U ETTm1-336-192 completed

Outcome:
- Condition training early-stopped after epoch 8; best validation loss `0.486224` at epoch 5.
- Diffusion training early-stopped after epoch 35; best validation loss `0.051797` at epoch 20.
- Full-test evaluation completed `2833/2833` durable parts and exactly 11329 rows.
- Final part contained the expected one query; every row used 100 samples.

Metrics:
- MSE `0.3343842722883369`.
- MAE `0.37102055670980966`.
- Sample CRPS `0.2788572501506827`.
- Normalized D3U quantile CRPS `0.36766978587973437`.
- D3U-style CRPS_SUM `0.5726849314497441`.
- PICP90 `0.8221817480633351`.
- Sample standard deviation `0.36634753218787836`.

Verification:
- Independent post-run aggregation over all 2833 parts reproduced every final metric exactly.
- Manifest fingerprints: condition `bd03cda3d04c5fb65126caea8f34b51f045e75efd1c28e558ae7558fc1147f47`; diffusion `9c8bdd3e61899547b3a3f091139da0f53320b09b749169a47f59e38ef4a1a3dd`.
- No test split was read during condition or diffusion training.
- Wrapper PID `30599` exited normally.

Matched comparison:
- R3D vs D3U CRPS: `0.286004` vs `0.278857`; R3D loses by `0.007147` (2.56% relative to D3U).
- R3D vs D3U CRPS_SUM: `0.542630` vs `0.572685`; R3D wins by `0.030055` (5.25% relative to D3U).
- R3D also has 1.18% lower MSE and 0.85% lower MAE.
- Formal comparison rate becomes `2/4 = 50%`; the 60% gate still does not pass.

Artifacts:
- Large ignored checkpoints, metric parts, and log remain under `r3ddiff_analysis/d3u_matched_336_192/ETTm1/`.
- Lightweight result: `r3ddiff_analysis/d3u_ettm1_336_192_metrics.json`.
- Report: `r3ddiff_analysis/d3u_ettm1_336_192_result.md`.

## 2026-07-15: Matched D3U Weather-336-192 launched

Preparation:
- Generalized the validated ETTm1 wrapper across ETTm1, Weather, ECL, and Traffic while preserving official D3U per-dataset dimensions.
- Re-ran the ETTm1 smoke cache through the generic wrapper; checkpoint paths and durable manifest matched exactly.
- Weather smoke passed two train batches and one validation batch for both models plus one 100-sample, 20-step test query.
- Weather full-test contains 10348 rows under `336/192`.

Frozen Weather architecture:
- 21 channels, SparseVQ `d_model=256`, 8 heads, 2 layers, `d_ff=512`.
- PatchDN depth 1, denoising dimension 256.
- One codebook of size 256.

Launch:
- Runner commit: `7633f48`.
- PID/session: `37509`.
- Command: `CONFIRM_LONG_D3U=1 GPU=2 bash scripts/r3ddiff/run_d3u_weather_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Weather/run_20260715T073909Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/Weather/`.
- The existing ECL q2048 No-Retrieval job continues on GPU 1 without modification.

## 2026-07-15: D3U Weather blocked by physical GPU 2 failure

Observed boundary:
- Condition training early-stopped normally after epoch 7; best validation loss `0.464963` at epoch 4.
- Diffusion epoch 10 saved the best checkpoint with validation loss `0.033776`.
- Epoch 11 training completed, but validation crashed before producing a valid selection result.
- No formal Weather full-test part or metric was generated.

Failure evidence:
- Validation attempted to gather timestep index `1024023209` from a length-100 diffusion schedule.
- Concurrent NVML query reported the physical GPU 2 device handle as `Unknown Error`.
- PyTorch CUDA device count dropped from 3 to 2.
- Weather child PID `38164` became defunct under wrapper PID `37509`.

Safety response:
- Did not fall back to CPU.
- Did not restart on GPU 0 or GPU 1.
- Did not overwrite or move either Weather checkpoint.
- Did not promote the epoch-10 checkpoint as a completed formal run.
- Preserved condition hash `10e564b91832bab38cf35d6670ecf3d7970b83edb14c86c03d71bce2702126a9` and diffusion hash `cf2659fe9babec6c7d0ae71ad1389d4263644c46a4218815d18a95f7bf4c0a75`.
- Existing ECL q2048 No-Retrieval sampling on GPU 1 continued past test part 1926.

Required decision:
- Wait for physical GPU 2 recovery, explicitly choose another GPU, or choose a fresh-output restart policy. No automatic recovery is authorized after this CUDA failure.

## 2026-07-15: D3U Weather recovery launched on health-checked backup GPU

Authorization and device check:
- The user explicitly directed the task to another functioning GPU and required a pre-launch device-state check.
- PyTorch saw two usable RTX 4090 devices; `cuda:0` had about 8.15 GiB free and `cuda:1` about 11.69 GiB free.
- Selected `cuda:1`; it passed a 7 GiB allocation/touch and a finite 4096x4096 matrix multiplication. Post-test free memory was about 11.60 GiB.
- Global NVML initialization still warns because failed physical GPU 2 remains unavailable; direct PyTorch compute on `cuda:1` passed.

Memory-safe protocol adaptation:
- The original Weather batch 128 previously peaked above the free memory on the backup devices.
- Added gradient accumulation support and used micro-batch 64 with accumulation 2, preserving effective train batch 128.
- A complete smoke on `cuda:1` passed diffusion training, validation, and one 100-sample, 20-step test query before formal launch.
- Reused only the normally completed validation-selected condition checkpoint; diffusion starts from scratch.
- The failed attempt and its checkpoints remain preserved under the original Weather output root.

Formal recovery launch:
- Code commit: `88b7b81`.
- PID/session: `46259`; launch child PID: `46266`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/run_20260715T081440Z.log`.
- Fresh output: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/`.
- Snapshot: epoch 2 completed; validation improved from `0.100794` to `0.072184`; no OOM, CUDA, shape, cache, or manifest error.
- The stale failed wrapper PID `37509` was terminated after the replacement run was confirmed healthy; no artifact was deleted or overwritten.

## 2026-07-15: Matched D3U Weather-336-192 recovery completed

Training outcome:
- The recovered diffusion run trained from scratch on health-checked PyTorch `cuda:1` and early-stopped after epoch 67.
- Best validation loss was `0.0270801` at epoch 52.
- Train micro-batch 64 with gradient accumulation 2 preserved effective train batch 128.
- The normally completed condition checkpoint was reused; the failed first-attempt diffusion checkpoint was not used.

Full-test metrics:
- Coverage: `2587/2587` durable parts, exactly `10348` rows, 100 samples per row.
- MSE `0.19937625758788252`.
- MAE `0.24882336504455094`.
- Sample CRPS `0.19492751617232218`.
- Normalized D3U quantile CRPS `0.33373908991847184`.
- D3U-style CRPS_SUM `0.2833814076294936`.
- PICP90 `0.7805352406875649`.
- Sample standard deviation `0.2612179336621814`.

Verification:
- Independent aggregation over all 2587 parts reproduced every metric exactly.
- All part indices `00000` through `02586` are present; every part contains four rows.
- Manifest and file hashes match: condition `10e564b91832bab38cf35d6670ecf3d7970b83edb14c86c03d71bce2702126a9`; diffusion `755f7360aa5816e43058bfba79c68a831ae8c4c8e85f5cb38ffbea5ded98827b`.
- The test loader began only after validation-selected early stopping.
- No CUDA, OOM, row-count, cache, or manifest failure occurred in the recovered run.

Evidence boundary:
- D3U Weather is a complete matched local `336/192` full-test baseline.
- Weather R3D remains q2048 fixed-query, so D3U versus R3D is directional only and does not enter the formal 60% rate.
- Directionally, D3U wins sample CRPS (`0.194928` vs `0.210962`), while R3D wins CRPS_SUM (`0.268209` vs `0.283381`).
- Formal comparison rate remains `2/4 = 50%`.

Artifacts:
- Lightweight metrics: `r3ddiff_analysis/d3u_weather_336_192_metrics.json`.
- Report: `r3ddiff_analysis/d3u_weather_336_192_result.md`.
- Large ignored checkpoint, log, and metric parts remain under `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/`.

## 2026-07-15: Matched D3U ECL-336-192 preflight and formal launch

Preflight evidence:
- ECL dimensions are 321 channels with train/validation/test coverage `17885/2441/5069` rows.
- The frozen D3U loaders produce `4471/610/5069` batches at train batch 4 and test batch 1.
- A complete isolated smoke on PyTorch `cuda:0` passed condition training/validation, diffusion training/validation, and one 100-sample, 20-step test query.
- Smoke peak incremental memory was about 6.5 GiB; minimum free memory was about 13.2 GiB from a 19.66 GiB preflight baseline.
- A 100-batch condition benchmark measured 10.93 seconds of train-loop time; full condition epochs are estimated at 9--10 minutes including validation.
- A 100-batch diffusion benchmark measured 6.43 seconds of train-loop time; full diffusion epochs are estimated at 5--6 minutes including validation.
- Ten-query sampling produced parts at about 2.34 seconds/query after startup; 5069-query full-test is estimated at about 3.3 hours.
- Total formal runtime is estimated at 8--11 hours, with 12--14 hours reserved for later early stopping.

Launch health check:
- Immediately before launch, `cuda:0` reported about 19.66 GiB free.
- An 8 GiB allocation/touch and finite 4096x4096 matrix multiplication passed.
- The formal ECL output path was absent, so the launch used a fresh output root.
- Existing ECL q2048 No-Retrieval CPU scoring remained active and was not changed.

Formal launch:
- PID/session `71935`; condition child at launch `71940`.
- Command family: `CONFIRM_LONG_D3U=1 DATASET=ECL GPU=0 ... bash scripts/r3ddiff/run_d3u_matched_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/ECL/run_20260715T104010Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/ECL/`.
- Frozen batch policy: train 4, gradient accumulation 1, test 1.
- Launch snapshot: condition training active; about 14.00 GiB free on `cuda:0`; no OOM, CUDA, shape, or split error.

## 2026-07-15: Matched D3U ECL-336-192 completed

Training and coverage:
- Condition training early-stopped after epoch 7; the frozen `delta=0.001` rule retained the epoch-4 checkpoint with validation loss `0.1281080`.
- Diffusion training early-stopped after epoch 67; best validation loss was `0.0365732` at epoch 52.
- Full-test completed `5069/5069` contiguous durable parts and exactly 5069 rows, with 100 samples per row.
- Actual full-test sampling ran from approximately 16:40 to 19:44 UTC, close to the 3.3-hour preflight estimate.

Metrics:
- MSE `0.15056678337752788`.
- MAE `0.2463135169244124`.
- Sample CRPS `0.18847910213084393`.
- Normalized D3U quantile CRPS `0.23652095187069114`.
- D3U-style CRPS_SUM `0.14237832908372663`.
- PICP90 `0.9502822114016602`.
- Sample standard deviation `0.4569110761678591`.

Verification:
- Independent aggregation over all parts reproduced every stored metric exactly.
- Part indices are continuous from `00000` through `05068`; every part has one row and 100 samples.
- Checkpoint/manifest hashes match: condition `8a676ff0ffb139e21564278d9939b770959671a4c427c2de0dc980e4fbe86ec9`; diffusion `eeb5ddf0d59a639f308641e19b731cc100a6d1b9a3c282c7c5926e773c877454`.
- Test evaluation started only after validation-selected training completed.
- No CUDA, OOM, cache, row-count, or manifest failure occurred.

Evidence boundary:
- ECL D3U is a complete local full-test `336/192` baseline.
- ECL R3D remains q2048 fixed-query. Directionally R3D is lower on MSE, MAE, CRPS, and CRPS_SUM, but no formal unit is added.
- Formal comparison rate remains `2/4 = 50%`.

Artifacts:
- Lightweight metrics: `r3ddiff_analysis/d3u_ecl_336_192_metrics.json`.
- Report: `r3ddiff_analysis/d3u_ecl_336_192_result.md`.
- Large ignored checkpoints, log, and 5069 parts remain under `r3ddiff_analysis/d3u_matched_336_192/ECL/`.

## 2026-07-15: ECL q2048 matched No-Retrieval completed

- Validation and test sampling each completed 2048 cached parts.
- Equal-budget validation-only calibration completed all 56 scale combinations under one cache identity.
- CRPS-selected No-Retrieval scored CRPS `0.192022` and CRPS_SUM `0.127680`; Full R3D scored `0.186631` and `0.123979`.
- CRPS_SUM-selected No-Retrieval scored CRPS_SUM `0.129007`; metric-specific Full R3D scored `0.123979`.
- Full R3D therefore wins both q2048 probability units and also has lower sample-mean MSE/MAE.
- This supports the retrieval contribution at q2048 but remains fixed-query evidence.
- Report: `r3ddiff_analysis/ecl_192_q2048_no_retrieval_result.md`.

## 2026-07-16: D3U Traffic preflight paused after 2080 Ti OOM

Device transition:
- The execution host now exposes four RTX 2080 Ti GPUs rather than the prior RTX 4090 devices.
- Each card has about 10.75 GiB total and 10.60 GiB free; all four passed 1 GiB allocation and matrix-compute health checks.

Frozen Traffic configuration:
- 862 channels; SparseVQ `d_model=256`, 16 heads, 3 layers, `d_ff=256`.
- Two codebooks of size 512; PatchDN depth 1 and denoising dimension 128.
- Loader coverage: train 11753, validation 1565, test 3317 rows.
- Frozen total samples 100 and 20 DPM-Solver steps.

Smoke outcome:
- Used single-GPU micro-batch 1 and gradient accumulation 16, preserving effective batch 16.
- Condition and diffusion training/validation passed.
- The first test query OOMed while generating all 100 samples on one RTX 2080 Ti.
- PyTorch reported about 10.22 GiB in use and an additional 1012 MiB allocation request; monitored minimum free memory was about 0.377 GiB.
- No durable part was written, no formal output root was created, and no CPU fallback occurred.

Recovery boundary:
- Static inspection confirmed D3U already supports `nn.DataParallel` and built-in sample departure/chunking through `n_z_samples_depart`.
- Recommended next smoke: four-GPU global micro-batch 4 with accumulation 4, and 100-sample evaluation distributed across four GPUs.
- If primary-device overhead remains unsafe, retain 100 samples but use two 50-sample departures.
- Because CUDA OOM occurred, no further GPU attempt is allowed without user confirmation.

## 2026-07-16: D3U Traffic four-GPU recovery preflight passed

Implementation:
- Exposed `USE_MULTI_GPU`, `DEVICES`, optional sample departures, and bounded smoke limits through the matched runner without changing defaults for completed datasets.
- Added DataParallel-compatible checkpoint prefix conversion and underlying-module access for diffusion constants/configuration while preserving wrapped forward calls.
- Added sample-departure validation and durable-manifest separation when a non-default departure layout is requested.
- Added focused state-dict and sampler compatibility tests; all six durable/multi-GPU tests passed.

Validated recovery:
- Rechecked all four RTX 2080 Ti cards with actual tensor allocation and matrix computation; each reported about 10.60 GiB free.
- Ran Traffic with global micro-batch 4, accumulation 4, effective batch 16, and DataParallel devices `0,1,2,3`.
- Condition training/validation, diffusion training/validation, and one 100-sample 20-step query passed without chunking.
- Generated shape was `(100, 192, 862)` and durable coverage finalized at `1/1`.
- Minimum free memory was 4.222 GiB on primary `cuda:0` and 7.324 GiB on `cuda:1--3`, above the 1.5 GiB stop line.
- Complete smoke: `/tmp/d3u_traffic_4x2080ti_smoke_20260716T024542Z/`.

Throughput:
- Bounded 100-batch condition train loop: 24.23 seconds.
- Bounded 100-batch diffusion train loop: 18.70 seconds.
- Ten-query test completed `10/10` durable parts at a steady 13.86 seconds/query.
- Estimated full test is 12.8 hours; estimated formal end-to-end runtime is 20--27 hours, with 30 hours reserved.
- Benchmark: `/tmp/d3u_traffic_4x2080ti_benchmark_20260716T024723Z/`.

Boundary:
- No CUDA error, CPU fallback, sample-count reduction, formal output, or formal launch occurred.
- The next task is a separate user decision on the formal Traffic launch.

## 2026-07-16: Formal four-GPU D3U Traffic launched

Authorization and health gate:
- The user explicitly confirmed the formal 20--27 hour launch.
- The formal output root was absent and no D3U training process was active.
- Each of four RTX 2080 Ti GPUs reported 10.599 GiB free and passed a 1 GiB allocation/touch plus finite 2048x2048 matrix multiplication.
- The primary artifact workspace check passed and storage had ample free capacity.

Launch:
- UTC launch time: `2026-07-16T02:56:15Z`.
- Detached wrapper PID: `19963`; initial condition child PID: `19970`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Traffic/run_20260716T025615Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/Traffic/`.
- Command family: `CONFIRM_LONG_D3U=1 DATASET=Traffic MODE=full GPU=0 USE_MULTI_GPU=1 DEVICES=0,1,2,3 TRAIN_BATCH_SIZE_OVERRIDE=4 GRADIENT_ACCUMULATION_STEPS=4 NUM_SAMPLE_DEPARTURES=0 OUTPUT_ROOT=.../Traffic PYTHON=/root/coding/D3U/.venv/bin/python bash scripts/r3ddiff/run_d3u_matched_336_192.sh`.
- Frozen effective train batch is 16; test batch is 1; evaluation remains 100 samples and 20 DPM-Solver steps without chunking.

Initial health:
- Condition loaders reported train 11753 rows / 2938 batches and validation 1565 / 391.
- Active-training free memory was 7.088 GiB on `cuda:0` and 7.324 GiB on `cuda:1--3`.
- Initial scan found no CUDA, OOM, traceback, DataParallel, shape, or loader error.
- No CPU fallback occurred.

## 2026-07-16: Traffic remote acceleration audit paused after batch-16 OOM

Formal stop and thermal evidence:
- With explicit user authorization, the formal batch-4 wrapper and condition child were terminated at `03:06:33Z`, before any checkpoint was written; all existing logs and directories were preserved.
- Continuous monitoring had shown about 76--81% SM utilization, 84--90°C, and active thermal slowdown on multiple cards despite only 3.3--3.6 GiB memory use.
- After stop, all four cards cooled to 40--43°C and returned to 11010 MiB free.

Power-control limitation:
- `nvidia-smi -pl 180` failed with `Insufficient Permissions` from the container.
- The user could not access the key-protected host, so all four limits remained 260 W.

Bounded configuration tests:
- Batch 8 / accumulation 2 preserved effective batch 16 and passed condition/diffusion 100-batch loops, ten validation batches per stage, and one complete 100-sample query.
- Its condition loop took 45.73 seconds and diffusion loop 31.88 seconds; maximum temperature was 86°C and minimum free memory 4239 MiB.
- Accounting for half as many batches per full epoch, estimated improvements over batch 4 / accumulation 4 are 5.5% for condition and 14.8% for diffusion.
- Batch 16 / accumulation 1 OOMed immediately in the condition attention forward: `cuda:0` had 107.62 MiB free and could not allocate another 372 MiB.
- The failed batch-16 process group was terminated; it wrote no checkpoint or durable part. No CPU fallback occurred.

Decision boundary:
- Batch 16 is rejected.
- Batch 8 offers only modest training acceleration, does not shorten the 12.8-hour full test, and lacks sustained thermal validation.
- No formal restart or additional CUDA attempt is allowed without a new user decision after the OOM.
- Temporary benchmarks: `/tmp/d3u_traffic_4x2080ti_b8a2_20260716T031021Z/` and `/tmp/d3u_traffic_4x2080ti_b16a1_20260716T031319Z/`.

## 2026-07-16: Formal D3U Traffic restarted with batch 4

Decision and health gate:
- The user selected choice 2: restart the validated batch-4 / accumulation-4 formal configuration rather than batch 8 or deferral.
- The stopped output root contained only runtime metadata and the old log; no checkpoint or durable part existed, so no large artifact was overwritten or promoted.
- After the acceleration OOM, every GPU passed a fresh 1 GiB allocation/touch and finite 2048x2048 matrix multiplication with 10.599 GiB free and 36--39°C.

Restart:
- UTC time: `2026-07-16T03:17:50Z`.
- Wrapper PID `37168`; initial condition child PID `37185`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Traffic/run_20260716T031750Z.log`.
- A separate 30-second monitor runs as PID `37169` and writes `r3ddiff_analysis/d3u_matched_336_192/Traffic/gpu_monitor_20260716T031750Z.tsv`.
- Frozen settings: DataParallel `0,1,2,3`; batch 4; accumulation 4; effective batch 16; test batch 1; 100 samples; 20 steps; no sample departures.

Initial health:
- Condition loaders reported train 11753 rows / 2938 batches and validation 1565 / 391.
- Utilization was 77--83%, temperature 56--62°C, and free memory 7411--7653 MiB.
- No active thermal slowdown, CUDA error, OOM, traceback, or CPU fallback was observed.

## 2026-07-17: Matched D3U Traffic-336-192 completed

Training:
- Condition training early-stopped after epoch 9; validation retained the epoch-6 checkpoint with loss `0.3363525`.
- Diffusion training reached the configured epoch-100 limit; validation retained the epoch-99 checkpoint with loss `0.0522432`.
- Test evaluation began only after both validation-selected checkpoints were finalized.

Coverage and metrics:
- Durable coverage completed `3317/3317` contiguous parts, from `part_00000.npz` through `part_03316.npz`.
- Every part contains one row and records 100 samples; total rows are exactly 3317.
- MSE `0.40490272296373614`.
- MAE `0.2774721043045122`.
- Sample CRPS `0.2123588013720824`.
- D3U quantile CRPS `0.2753400528474965`.
- D3U-style CRPS_SUM `0.17184452965647354`.
- PICP90 `0.9251229625804493`; sample standard deviation `0.49957266123384025`.

Independent verification:
- A separate traversal of all 3317 parts reproduced every stored metric exactly.
- Part numbering, row counts, and sample counts all passed exact checks.
- Condition checkpoint hash `cf35f34a63a29d31231f8b7c82febe09393f053f3a363c317b4f026745a238df` matches the manifest.
- Diffusion checkpoint hash `7a5870e2fbe1f5ca96d23507644f6ef0dd09021f9ec0928c4b71a03002b86813` matches the manifest.
- The wrapper and all children exited after atomic metrics finalization at `2026-07-17T08:42Z`.

Resource caveats and evidence boundary:
- One sampling-stage snapshot showed 939 MiB free on the DataParallel primary, below the predeclared 1.5 GiB monitoring line, but no CUDA allocation failed and durable generation continued to completion.
- NVML began returning `Unknown Error` during the final minutes. This did not interrupt CUDA evaluation, but GPU health must be re-established before another GPU task.
- Traffic D3U is a complete local full-test baseline. The current R3D row remains q64/s4 diagnostic, so directional comparisons do not enter the formal 60% rate.
- Report: `r3ddiff_analysis/d3u_traffic_336_192_result.md`; lightweight metrics: `r3ddiff_analysis/d3u_traffic_336_192_metrics.json`.
- Large ignored checkpoints, metric parts, logs, and monitor output remain under `r3ddiff_analysis/d3u_matched_336_192/Traffic/`.

## 2026-07-18: Traffic-336-192 R3D full-test feasibility and protocol audit

Scope and startup checks:
- Read `AGENTS.md`, `CURRENT_STATE.md`, `NEXT_TASK.md`, and `WORKSPACE_POLICY.md` in the required order; checked `git status --short --branch`, the latest five commits, and ran `.venv/bin/python tools/check_r3ddiff_workspace.py --require-artifacts`.
- Inspected current files, Git state, Traffic archive headers, checkpoint metadata and hashes, processes, all four GPUs, host RAM, disk space, and existing experiment outputs. No training, sampling, baseline download, CUDA load test, CPU fallback, or large-artifact mutation was performed.
- The primary worktree was clean at stage start on `main` (`origin/main` ahead by 29 commits). Four RTX 2080 Ti GPUs were idle at `29/29/32/29 C`, with about `11010 MiB` free each and no compute process. Host memory was about `377.7 GiB` total / `337.4 GiB` available with no swap; disk had about `35.2 TiB` free.

Verified Traffic inputs:
- R3D checkpoint: `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10/r3ddiff_v0.pt`, `1,722,101 B`, SHA256 `6b5fe7d48c6e98c2d235b81effd29d2d97596d8d22d6fb86799c01a8113d706c`.
- Its saved architecture is horizon `192`, channels `862`, hidden width `64`, four heads, two transformer layers, 50 diffusion steps, and 422,831 state elements. It is a weak diagnostic checkpoint trained for one epoch on at most 128 train queries.
- PatchTST checkpoint SHA256 is `d031415ea296e2dad7fa30933182a6b8eb5f33fb119893cae8f9ad9f8778f299`.
- Traffic memory has train/val/test rows `11753/1565/3317`, all with `x=(N,336,862)` and `y/mu/residual=(N,192,862)` float32 members. The archives total `47,344,530,248 B` (`44.09 GiB`).
- Existing q64/s4 validation and test caches both have 64 rows, four samples, horizon 192, and 862 channels; they are diagnostics, not full-test evidence.

Retrieval, order, and protocol findings:
- The current inference path builds standardization statistics and the retrieval bank from train only. Validation/test rows are queries only; the similarity prior and element-adaptive shrink do not consume query future residuals. No direct retrieval-bank leakage was found.
- `max_queries=0`, `shuffle=False`, sequential chunks, and monotonically indexed parts preserve complete original split order. The prepared verifier additionally requires contiguous `392` validation parts and `830` test parts and exact `target`/`mu` equality against memory.
- The blocking issue is test-guided selection: on 2026-07-10, q32 Traffic test CRPS was used to prefer power 2 over power 1.5, and q64 validation/test caches were also produced before the staged protocol commit `2ee398e` on 2026-07-12. The q32 and q64 seed-2023 selections overlap in only one row, exposing at least 95 distinct test rows.
- Overall paper-level decision: **NO-GO**. A complete run of this checkpoint/recipe can only be labeled `development_seen_complete_test`; full coverage cannot restore untouched-test eligibility.

Resource and execution audit:
- Estimated pair caches are `10.3--10.6 GiB` for validation and `21.7--22.4 GiB` for test. Estimated final parts plus retained chunks are `179.65 GiB` and `380.77 GiB`, for about `593 GiB` total durable cache; the launch gate reserves at least `768 GiB`.
- Explainable pair-build memory peak is about `132 GiB`; planning peak is `160--170 GiB`, so the host gate requires at least `200 GiB` available. `--parts_only` is mandatory.
- The four-GPU plan uses one DataParallel process on devices `0,1,2,3`, query chunks of four, sample chunks of 100, and 400 trajectories per denoising call. Estimated total runtime is `34--42 h`, with a 48-hour scheduling reserve.
- Start gates require cool, idle GPUs and adequate memory/disk. Runtime monitoring fails closed on missing/malformed NVML telemetry, monitor-write failure, temperature at least `83 C`, free memory below `2048 MiB`, thermal slowdown, or CUDA failure. CPU fallback is prohibited.

Prepared safeguards and handoff:
- Added immutable validation selection support to `tools/score_cached_r3ddiff_samples.py`; test data is not loaded until a frozen selection artifact exists.
- Added strict pair/part-cache validation and SHA256-indexed per-chunk RNG to the calibration path. Pair caches bind lightweight train/query archive identities, memory settings, split/seed, and retrieval metadata; interrupted chunks/parts can resume without silent overwrite or RNG-order dependence.
- Added `scripts/r3ddiff/eval_traffic_192_full_4gpu.sh`. It defaults to a non-mutating dry run, writes only below `development_eval_192_full`, declares `paper_level_eligible=0`, and requires both `CONFIRM_LONG_EVAL=1` and `ACK_TRAFFIC_PROTOCOL_LIMITATION=1` before a long run.
- The exact independent-log/PID `nohup setsid` command, frozen settings, estimates, and go/no-go matrix are recorded in `r3ddiff_analysis/traffic_192_full_feasibility.md`. The command was not run and its output root does not exist.
- Lightweight validation covered Python compilation, 13 focused unit tests, shell syntax, a non-mutating runner dry run with memory-identity verification, workspace/artifact checks, and Git whitespace checks.
- No new large artifact was created. Existing ignored memory, checkpoints, diagnostic caches, D3U Traffic outputs, and ECL full-test outputs remain in place.

Next decision:
- Choose either the recommended diagnostic-only exclusion from the paper-level main table, with no complete Traffic R3D launch, or authorize a separately designed prospectively frozen untouched temporal holdout/retraining plan. No split redesign or long run is authorized by this completed audit.

## 2026-07-18: Traffic paper-level protocol disposition

User decision:
- The user selected a strict two-stage sequence: first train and accept a better Traffic model using the current split for diagnostic development only; after that stage is complete, begin a separate paper-level experiment workflow.
- The later paper-level workflow must use a prospectively frozen untouched temporal holdout and fresh protocol-matched retraining. It may freeze architecture/hyperparameters learned during diagnostic development, but it may not promote the diagnostic checkpoint or reuse seen-test outcomes for selection.

Permanent evidence boundary:
- Existing Traffic R3D checkpoints, q32/q64 caches, power-2 selection, and any future complete-test expansion on the current split remain `development_seen` and are ineligible for the main paper table.
- The decision does not erase the 2026-07-10 test-guided recipe selection and does not turn unqueried rows from the same already-scored test interval into an automatically untouched test set.
- Changed temporal boundaries require fresh R3D, backbone, and protocol-matched baseline training/evaluation unless a later audit proves an exact fair reuse case.

Stage action:
- This was the decision-only stage required by `NEXT_TASK.md`. No training, sampling, download, split rewrite, CUDA workload, or large-artifact mutation was performed.
- The next single stage is a read-only untouched-holdout/fairness and training-safety audit. It must issue a data-availability `GO/NO-GO`, quantify reruns/resources, and inspect test-free selection, resumability, atomic writes, and cache identity before any long launch.

## 2026-07-18: Traffic untouched-holdout, fairness, and training-safety audit

Data boundary and exposure:
- Verified `dataset/traffic/traffic.csv` SHA256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`, size `136478119 B`, and exactly 17,544 consecutive hourly rows from `2016-07-01 02:00` through `2018-07-02 01:00`; there are no gaps or duplicate timestamps.
- The standard boundary exhausts the file: train raw `0..12279`, validation targets `12280..14035`, and test targets `14036..17543`, yielding `11753/1565/3317` query windows.
- The backup Traffic CSV has the same size and SHA256 and is not new data.
- q32/q64 seed-2023 diagnostics expose 95 distinct queries whose `H=192` target union covers raw rows `14079..17526`, or 3,448 of 3,508 test target hours. The remaining 43-hour and 17-hour edges cannot form a prediction window; D3U has additionally evaluated all 3,317 test queries.
- Conclusion: local untouched formal data is **NO-GO**. No relabeling or subsetting of the current source can repair it.

Prospective protocol and fairness:
- The selected recommended fresh-validation plus full-test extension is 5,264 consecutive new hours with identical 862 sensors: fresh validation rows `17544..19299` (`2018-07-02 02:00` through `2018-09-13 05:00`, 1,565 queries) and sealed test rows `19300..22807` (`2018-09-13 06:00` through `2019-02-06 09:00`, 3,317 queries). A 3,508-hour complete-test-only extension is mechanically possible but is a weaker, non-selected design.
- Formal train becomes the complete old 17,544 hours, yielding 17,017 windows. Standardization and retrieval memory remain formal-train-only.
- The changed split requires new PatchTST/R3D checkpoints and memory plus protocol-matched reruns of Naive Retrieval, No-Retrieval diffusion, D3U, RATD, MMPD, and SimDiff. Existing checkpoints, caches, local metrics, and published averages cannot count.

Trainer and resource audit:
- `tools/train_r3ddiff_v0.py` always constructs/evaluates test, uses one GPU, lacks patience/epoch resume/atomic finalization, writes weakly identified non-atomic pair caches, and has no fail-closed telemetry.
- At the full train FFT step, its current all-at-once builder has about 206.52 GiB core arrays, 76.54 GiB retained FFT abs, a 127.57 GiB top-5 complex FFT temporary, and a retained 12.68 GiB train history feature. This conservative lower bound is about 423.31 GiB before archive copies and other workspace, versus about 337 GiB available and no swap: direct full launch is **NO-GO**.
- A future hardened path must be test-free, compact/sharded/atomic, identity-bound, lazy, four-GPU compatible, early-stopped, durably resumable, and monitored fail-closed. Provisional gated budgets are 128/64 one-epoch preflight, 2048/512 medium, then 11753/1565 full only after acceptance.
- Post-hardening estimates: medium 10--12 h; full diagnostic 48--60 h with at least 200 GiB MemAvailable and 256 GiB disk reserve. The fresh formal R3D train+sample pipeline is provisionally four to five days and requires at least 768 GiB for R3D artifacts; 1.5 TiB is recommended with baseline artifacts.
- Start gates for future work are cool idle GPUs, stable NVML, five-second monitoring, and fail-closed termination on CUDA/NVML/thermal/free-memory violations; CPU fallback remains prohibited.

Runtime state and action:
- Four RTX 2080 Ti GPUs were idle at `29--32 C` with about `11010 MiB` free each; host MemAvailable was about 337 GiB with no swap and disk free was about 35.2 TiB.
- No training, sampling, data download, split rewrite, CUDA allocation, or large-artifact mutation was performed.
- Report: `r3ddiff_analysis/traffic_192_untouched_holdout_fairness_audit.md`.
- A read-only `>=100 MiB` ignored-artifact inventory is saved at `r3ddiff_analysis/large_artifact_inventory_2026-07-18.md`; it confirms no large artifact was created in this stage.
- The next single task is resolution of the external fresh-data blocker. Until then neither requested long stage is launched.

Lightweight validation:
- `.venv/bin/python tools/check_r3ddiff_workspace.py --require-artifacts` passed in the primary worktree.
- An independent Python assertion probe reproduced the CSV hash, 17,544 rows, `11753/1565/3317` queries, 95-query q32/q64 union, 3,448 covered test hours, 43/17 uncovered edges, and 5,264-hour extension requirement.
- A separate deterministic size probe reproduced the conservative train-FFT lower bounds `17.153/84.234/423.306 GiB` for train budgets `128/2048/11753`.
- The first probe invocation contained a reversed expected value in the check for the 43-hour uncovered prefix and raised `AssertionError`; the assertion was corrected without changing data or results, and the full probe then passed.
- `git diff --check` passed.

## 2026-07-18: Local `dataset/` Traffic intake

User-supplied location:
- The user identified the current project's `dataset/` directory as the dataset location.
- Required bootstrap and workspace/artifact checks passed on clean `main`, ahead of `origin/main` by 32 commits.

Read-only tree and identity checks:
- `dataset` is a symlink resolving to `/root/coding/dataset`.
- `dataset/traffic/` contains only `.DS_Store` and `traffic.csv`; the CSV is `136478119 B` with SHA256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`.
- The CSV has 17,544 rows and 863 columns (`date` plus `0..860, OT`), from `2016-07-01 02:00` through `2018-07-02 01:00`, with zero duplicate timestamps, non-hourly intervals, malformed-width rows, empty numeric cells, or nonnumeric values. The raw header line including terminating CRLF has SHA256 `835da6ab3dfedf2c8e898eef36012e0f5efecbfa8d2a66753ffc4d0b86787cab`; sensor-unit metadata is absent.
- The only additional local candidate is `dataset/all_datasets.zip`, `1262459422 B`, SHA256 `3730ee9f111b7761c465d373cfe004756c365b28245c1c7942a590bd54a2bf7c`.
- The ZIP contains exactly one Traffic CSV member. Its uncompressed size and SHA256 exactly match the direct CSV, so it is a packaged duplicate rather than a temporal extension.
- Recursive inspection of all 30 disk CSV headers and all 30 archived CSV members found no other Traffic shard, CSV, Parquet file, compressed extension, or later timestamp range under `dataset/`.
- PEMS-SF train/test files are an incompatible 963-dimensional daily classification dataset with 144 ten-minute values and no compatible timestamps; they cannot serve as an extension.

Tool fallback and safety:
- `unzip -Z1` and `unzip -l` could not run because the host has no `unzip` binary. Python standard-library `zipfile` then listed and hashed members directly without extraction.
- No file was extracted, created, copied, modified, downloaded, moved, deleted, compressed, overwritten, or symlinked.
- Four RTX 2080 Ti cards remained idle at `29--32 C`, about `11010 MiB` free each; no experiment process or CUDA workload was active.

Conclusion:
- The project dataset is suitable for current-split diagnostic development, but it does not satisfy the fresh-data requirement for a paper-level Traffic result.
- The local extension candidate is rejected. The next single task is a user choice between a genuine source-acquisition route and diagnostic-only training with formal Traffic exclusion.
- Report: `r3ddiff_analysis/traffic_dataset_local_intake_2026-07-18.md`.

## 2026-07-18: Traffic standard-benchmark protocol disposition

User correction and decision:
- The user correctly noted that comparison papers normally use the existing Traffic benchmark split rather than acquiring a later same-sensor extension, then explicitly said to begin.
- The project now retains the standard chronological 70/10/20 split for like-for-like paper comparison. A 5,264-hour fresh extension remains optional prospective confirmation, not a prerequisite for the standard-benchmark table.
- This supersedes the earlier plan that made fresh data mandatory. It does not erase prior Traffic test exposure or convert the standard test into a prospective untouched set.

Frozen boundary and evidence labels:
- Source SHA256 remains `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`; train/validation/test raw hours remain `12280/1756/3508`, producing `11753/1565/3317` windows at `seq_len=336`, `pred_len=192`, `features=M`.
- Existing R3D checkpoints, q32/q64 caches, power-2 promotion, historical ranked configuration, and any current complete-test expansion are `legacy_development_seen`, `paper_level_eligible=0`.
- A future training output starts as `standard_benchmark_candidate_validation_only`, `test_loaded=0`.
- Only a newly trained, manifest-frozen, validation-selected result may later be labeled `standard_benchmark_frozen_retrain`, `historically_test_exposed=1`, `prospective_untouched=0` and enter a clearly footnoted standard-benchmark comparison.
- Such a result will not retroactively alter the already frozen `4/6 = 66.7%` confirmatory gate.

Selection correction:
- Training/selection may use only train and validation. Train statistics and retrieval memory remain train-only.
- Before long training, the complete candidate set, search budget, selection metric, tie-break, training seeds/aggregation, epoch limits, patience, `min_delta`, noise/power settings, and calibration grids must be committed.
- Historical Traffic test results cannot justify a unique power-2 recipe. Any candidate grid must be closed and justified from theory and/or non-Traffic evidence before Traffic validation chooses among it.
- Full R3D and No-Retrieval retain equal validation/calibration budgets; raw and calibrated metrics remain separate, and metric-specific selections must be labeled.
- Before standard-test generation, an immutable manifest must bind data/config/code/checkpoint/validation-selection identities. Identical interrupted parts may resume; test outcomes cannot trigger configuration or seed changes.

Independent static reviews:
- A protocol review issued a conditional `GO` for a disclosed standard-benchmark retrain and confirmed that it must not be called untouched/prospective evidence.
- A trainer review confirmed `tools/train_r3ddiff_v0.py:663-707` unconditionally loads/builds test and line 855 evaluates test before the checkpoint is saved. The parser has no test-free, resume, patience, bounded-batch, or multi-GPU mode.
- The current all-at-once pair builder retains unused large FFT/correlation/future fields, and the audited conservative Traffic full-build lower bound remains about 423.31 GiB versus about 337 GiB available with no swap.
- Pair caches bind a path and limited arguments rather than content/schema/code identity, are written non-atomically, and are not sharded. Best state is RAM-only until post-training test evaluation; no optimizer/epoch/RNG resume or fail-closed monitor exists.
- The existing multi-dataset wrapper and calibration path also enter test automatically and have no adequate long-job confirmation, independent PID/log, durable resume, or resource monitor, so they remain prohibited for the corrected run.

Runtime and action:
- Git was clean at `ecb63e0b29cbf527b27dbbc94d6a118ce09cd234`, with `main` ahead of `origin/main` by 33 commits before this stage.
- Four RTX 2080 Ti GPUs were idle at `30/30/32/29 C`, 0% utilization, 1 MiB used and 11010 MiB free each; no compute process was present.
- Host memory had about 337 GiB available and no swap; disk had about 36 TiB free.
- No training, sampling, calibration, baseline run, download, extraction, CUDA workload, or large-artifact mutation occurred.
- Added the disposition report `r3ddiff_analysis/traffic_standard_benchmark_disposition_2026-07-18.md` and marked `formal_config_selection_traffic_192.md` as a superseded historical artifact.
- The next single stage is test-free compact/resumable four-GPU trainer hardening plus a <=30-minute train/validation-only Traffic preflight. Medium/full training and standard-test access remain prohibited until that stage passes and prepares an exact confirmation-gated launch command.

Lightweight validation:
- A deterministic assertion probe rechecked the source SHA256, `12280/1756/3508` raw split, `11753/1565/3317` query counts, current trainer's unconditional test-load/evaluation sites, required evidence labels, superseded-config warning, and next-stage long-run prohibition.
- `.venv/bin/python -m py_compile tools/train_r3ddiff_v0.py` passed.
- `.venv/bin/python tools/check_r3ddiff_workspace.py --require-artifacts` passed in the primary worktree.
- `git diff --check` passed.

## 2026-07-18: Traffic test-free trainer hardening and bounded four-GPU preflight

Scope and safety:
- Executed only the `Traffic Test-Free Trainer Hardening and Bounded Preflight` stage. No medium/full training, standard-test access, sampling, calibration, baseline run, or download occurred.
- Required bootstrap, primary-worktree artifact check, Git status/history, process scan, and GPU/RAM/disk gates passed. At launch, all four RTX 2080 Ti cards were idle at `29/29/32/29 C`, 1 MiB used and 11010 MiB free; MemAvailable was about 337 GiB and disk free about 36 TiB.
- Computed and froze complete archive identities: train `c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650`, validation `3a613538c1867ebb2b6a74323a8d80fb2a6b8ea8a84625601092f2609e9452e2`, and setting `f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269`. The cold read-only SHA runs took `431.277 s` and `76.051 s` for train and validation respectively.

Implementation:
- Added `tools/r3ddiff_compact_cache.py`: train/validation-only, non-symlink archives, full-file identities, exact schema/query/config/code binding, train self-exclusion, train-only standardization, precomputed normalized train features, compact consumed fields, atomic uncompressed NPZ shards, corruption/order/path-traversal rejection, builder lock, and verified fast reuse.
- Added `tools/train_r3ddiff_standard.py`: four-card-only CUDA route, deterministic shard-local sampler, validation-only early stop, canonical prefix-free DataParallel state, atomic complete last/best snapshots with optimizer/history/patience/Python/NumPy/Torch/CUDA/loader RNG, finite-loss checks, and no test/sampling/scoring path.
- Added `scripts/r3ddiff/train_traffic_standard_benchmark.sh`: non-mutating preflight/full dry runs, strict confirmations and RUN_ID, frozen data/protocol hashes, global/output locks, unique log/PID/status/monitor, five-second NVML/RAM/disk/output monitoring, controlled RC75 stop plus resume, CUDA fail-closed behavior, and no CPU fallback.
- Froze `r3ddiff_analysis/traffic_standard_validation_protocol_v1.json`, SHA256 `7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b`: one recipe, seeds `2021/2022/2023`, validation early-stop budget, log-symmetric power grid `{0.5,1.0,2.0}`, unified power selection, and equal 56-row Full/No-Retrieval calibration budgets. Historical Traffic power 2 was not inherited.

Focused validation before the real run:
- `.venv/bin/python -m unittest tests.test_r3ddiff_compact_cache tests.test_train_r3ddiff_standard tests.test_train_traffic_standard_runner -v`: `22/22` passed at that point.
- The interrupted/resumed synthetic run exactly matched the uninterrupted best epoch, validation loss, and canonical best model hash.
- Python compilation, JSON parsing, Bash syntax, non-mutating dry-run, and `git diff --check` passed.

Bounded preflight:
- Command: `MODE=preflight RUN_ID=20260718T104155Z CONFIRM_BOUNDED_PREFLIGHT=1 ACK_TEST_FREE_SELECTION=1 bash scripts/r3ddiff/train_traffic_standard_benchmark.sh`.
- Output: `r3ddiff_analysis/traffic_standard_benchmark/preflight/20260718T104155Z/`; exit `0`, status reason `preflight_complete`; wall time `800.3 s` under the 1800-second cap.
- Cache identity `a041a3b12c324d1817d431e5517e535f9ca94cab1cc82111e74b5284b8c2d3a8`; complete train/validation coverage `32/16`, shards `2/1`; apparent total output `243,140,159 B` (`231.88 MiB`) below 2 GiB.
- Epoch 1 train/validation loss `0.9927882850/0.9799250960`; it atomically committed and returned controlled code `75`. A new process reused the cache and completed epoch 2 at `0.9543528557/0.9358006120`.
- Best epoch `2`; canonical best model SHA256 `43d5be9d9de0e56262052972688b181eac2ae07bccab63410311185f023f8e6e`; last/best file SHA256 `b9f1ffc7bc32ced5ebba10a0e8fc7a5f1f57228f18e566203a623cb7aea947d8` / `c305622415a7f759260bb7f6cf715ea4e285cd19dda8c702ddf1d1219750d3de`.
- Peak process-tree RSS `44.24 GiB`; minimum MemAvailable `293.25 GiB`; GPU 0--3 maximum temperature `34/33/36/32 C`, peak used memory `603/423/423/423 MiB`, and sampled maximum utilization `2/1/1/1%`; no thermal slowdown, CUDA/NVML failure, or CPU fallback.
- Cache/run/checkpoint/metrics evidence consistently says `standard_benchmark_candidate_validation_only`, `test_loaded=0`, `test_access=forbidden`, `preflight_only=1`, and `paper_level_eligible=0`.

Negative finding and repair:
- The successful wrapper log recorded actual runner PID `624977`, but the PID file and status recorded `625481` and `635701`. `BASHPID` was being expanded inside noclobber subshells.
- The final runner captures parent `RUNNER_PID` before spawning subshells and uses it consistently; full dry-run and focused tests cover the correction. Trainer/cache hashes still match the successful preflight. A second real-data preflight was not launched because the stage budget specified one; the original artifact retains this caveat.
- Final closure validation passed `23/23` focused tests plus Python compilation, JSON parsing, Bash syntax, full-mode non-mutating dry-run, complete preflight cache/checkpoint revalidation, workspace/artifact checks, and `git diff --check`.

Feasibility and disposition:
- Full compact cache estimate is `57.48 GiB`, peak RSS `52--55 GiB`, and `17.5--20 h` build time (`22 h` reserve). Training is estimated at `35--65 min/epoch`; first seed commonly `23--40 h`, worst-case `47--72 h`.
- Decision: cache/trainer and bounded preflight **GO**; seed-2021 validation-only long training **conditional GO** after commit plus explicit acceptance of an exclusive 72-hour window; Traffic test remains **NO-GO**.
- Report: `r3ddiff_analysis/traffic_standard_trainer_preflight_2026-07-18.md`; lightweight metrics: `r3ddiff_analysis/traffic_standard_trainer_preflight_metrics_2026-07-18.json`.
- Next single task: confirmation-gated Full R3D seed-2021 validation-only long training. It must use one canonical recoverable root and must not start seeds 2022/2023, No-Retrieval, validation sampling, calibration, or test work.

## 2026-07-19: Traffic Full R3D seed-2021 validation-only training

Authorization and scope:
- The user explicitly confirmed Traffic Full R3D seed 2021 and accepted the previously disclosed exclusive four-GPU window of up to 72 hours.
- Executed exactly one canonical `full_r3d/2021/2021` run. No seed 2022/2023, No-Retrieval, sampling, calibration, Traffic test access, baseline, download, dataset change, or CPU fallback occurred.
- Launch commit was clean `1fbe602053f575a756ecee866d34505a6926867f`; protocol/runner/trainer/cache-builder SHA256 values were `7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b`, `fddcc9fcce1ca65770d5fbed2bcab5463ec5b0cb82cb05822e20359fffbc8f9d`, `b983ea77fd6153e3e3e8c277da6518bfc8bad872a27b1a1e7873f30e28fe8c7a`, and `7a356bb9da13b4e3e4af62758a51aee109c6820a0abf05080632708a5b8fc2f6`.

Launch and recovery:
- Run ID `20260718T114028Z`; output `r3ddiff_analysis/traffic_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260718T114028Z/`; runner PID `673696`. Log PID, PID-file value, and live runner PID matched at launch.
- The runner built the frozen complete compact cache, committed epoch 1 atomically, received the required controlled return code `75`, and started a fresh trainer process with `--resume`. Recovery metrics verification passed.
- Final status was `exit_code=0`, reason `full_training_complete`, ending `2026-07-19T05:25:47Z`. Training stop reason was `validation_early_stop` at epoch 12 after patience reached five.

Cache and training result:
- Cache identity `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43`; complete train/validation coverage `11753/1565` in `92/13` shards; apparent bytes `61,717,768,853`; manifest SHA256 `cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73`; `test_loaded=0`.
- Completed 12 epochs, `8,808` train batches, and `1,176` validation batches. Best epoch was 7: train loss `0.7237608454`, validation loss `0.7687210439`.
- Canonical best-model SHA256 `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`; best/last checkpoint file SHA256 `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520` / `5799cf2fe1bdae52e46b8f6a1532dea43132ae45dfca20b4bbbb00287041e554`.
- Evidence remained `standard_benchmark_candidate_validation_only`, `paper_level_eligible=0`, `test_loaded=0`, and `test_access=forbidden`. This is not yet a selected, sampled, calibrated, tested, or paper-level checkpoint.

Runtime and resources:
- Runner wall time was about `63,920 s` (`17 h 45 m 20 s`); the complete cache manifest was finalized at `2026-07-19T04:46:39Z`.
- Peak process-tree RSS was `69,024,620 KiB` (`65.83 GiB`), above the `52--55 GiB` estimate but below the 200 GiB gate. Minimum MemAvailable was `284,876,832 KiB` (`271.68 GiB`); minimum disk free was `37,511,646,208 KiB`.
- GPU 0--3 maximum temperatures were `54/51/53/51 C`, maximum sampled utilization `13/4/4/3%`, and maximum used memory `793/441/441/441 MiB`. Thermal slowdown was never active; no CUDA/NVML error occurred.

Disposition:
- Seed-2021 stage **PASS**. Formal Traffic test remains **NO-GO** because two Full R3D seeds, all No-Retrieval seeds, validation sampling/selection, calibration, and immutable test-manifest work remain incomplete.
- Report: `r3ddiff_analysis/traffic_standard_full_r3d_seed2021_2026-07-19.md`; lightweight metrics: `r3ddiff_analysis/traffic_standard_full_r3d_seed2021_metrics_2026-07-19.json`.
- Next single task: confirmation-gated Full R3D seed-2022 validation-only training using the immutable complete cache. It must not be combined with seed 2023 or any later selection/test stage.

## 2026-07-19: Traffic single-seed diagnostic validation selection started

User-directed protocol change:
- The user asked to evaluate the trained model sooner and accepted that a seed-2021-only result is preliminary rather than the complete three-seed paper protocol.
- The user explicitly accepted up to 48 hours of exclusive four-GPU use and about 350 GiB of new validation artifacts.
- The formal three-seed protocol remains intact and unfinished. This diagnostic branch cannot be promoted to paper-level evidence and does not authorize Traffic test access.

Frozen diagnostic route and implementation:
- Added `r3ddiff_analysis/traffic_single_seed_diagnostic_validation_protocol_v1.json`, SHA256 `f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067`.
- The route binds the seed-2021 best checkpoint/model SHA256 `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520` / `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0` and complete compact-cache identity `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43`.
- Added a validation-only compact-shard sampler with no test or CPU-fallback argument, immutable identity-bound atomic parts, deterministic common indexed random numbers across powers, complete resume validation, and four exact RTX 2080 Ti enforcement.
- Added a validation-only selector implementing the frozen point gate, power tie rules, all 56 calibration rows, raw-row retention, and separately labeled CRPS/CRPS_SUM selections.
- Added a guarded runner with non-mutating dry-run, global/output locks, independent log/PID/status/monitor files, resource/thermal fail-closed behavior, and strict confirmations.

Preparation validation:
- New focused tests passed `6/6`; the existing compact-cache/trainer/runner suite passed `23/23`.
- Python compilation, JSON parsing, Bash syntax, protocol SHA assertion, workspace/artifact validation, non-mutating full dry-run, and `git diff --check` passed.
- The next action after committing this clean preparation state is a bounded real-data preflight at four validation queries and four samples for each power. Full 100-sample validation generation will start only if that preflight passes.

## 2026-07-20: Traffic seed-2021 single-seed diagnostic validation selection completed

Scope and execution:
- Executed only the user-authorized validation-only single-seed diagnostic route. No Traffic test access, training, seed 2022/2023, No-Retrieval, baseline, download, dataset change, or CPU fallback occurred.
- A first bounded preflight at `preflight/20260719T100223Z` fail-closed before sampling because the initial monitor treated harmless aggregate idle throttle bits as thermal slowdown. The explicit software-thermal flag repair was committed at `065eb93`; the successful repeated preflight is `preflight/20260719T100353Z`.
- A full-shape one-part probe at `full_shape_preflight/20260719T102506Z` produced `(4,100,192,862)` in `35.04 s`, used at most `3703/1183/1183/1183 MiB`, reached at most `37/35/38/34 C`, and had no CUDA, OOM, or thermal issue.
- Canonical command family: `MODE=full RUN_ID=20260719T103244Z CONFIRM_LONG_VALIDATION=1 ACK_SINGLE_SEED_DIAGNOSTIC=1 ACK_TEST_FORBIDDEN=1 bash scripts/r3ddiff/sample_traffic_single_seed_validation.sh`.
- Canonical output: `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_validation_v1/20260719T103244Z/`; launch Git `065eb93126a23937e1b26bbbb2e0a42c1a87c9cd`; final status `exit_code=0`, reason `validation_selection_complete`, ended `2026-07-20T08:53:45Z`; no process remains.

Coverage and identities:
- Each power `{0.5,1.0,2.0}` completed `1565` validation queries, `100` samples/query, and `392/392` immutable parts. The calibration sweep completed `56/56` rows.
- Protocol/checkpoint/model SHA256: `f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067`, `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520`, `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`.
- Selection/sweep SHA256: `96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb`, `47f468c8109865280b66bf869a327cce4ecee5ae642794d1b83b80dfadda37e3`.
- All completion and selection evidence says `test_loaded=0`, `test_access=forbidden`, `paper_level_eligible=0`.

Validation result:
- Backbone MSE/MAE: `0.336849318/0.237173028`.
- Raw power `0.5/1.0/2.0` sample CRPS: `0.333706966/0.317091725/0.303094774`; all passed the point gate, so the frozen primary rule selected power `2.0`.
- At power `2.0`, sample-mean MSE/MAE are `0.334788359/0.234277951`, improvements of about `0.612%/1.221%`; raw CRPS_SUM is `0.109213142` and raw PICP90 is `0.973054`.
- Both independently selected metric-specific rows happen to use `sum_scale=1.5`, `residual_scale=0.25`: validation sample CRPS `0.197436859`, D3U-style CRPS_SUM `0.106798407`. Calibrated PICP90 was not computed.

Runtime and disposition:
- Wall time was about `80,461 s` (`22 h 21 m 1 s`); canonical output about `274 GiB`, within the authorized 48-hour/about-350-GiB envelope.
- Maximum monitored GPU temperature, used memory, and utilization were `54 C`, `4217 MiB`, and `53%`; minimum MemAvailable/disk free were `350,717,264/37,659,214,848 KiB`. No thermal slowdown, CUDA/NVML error, OOM, or CPU fallback occurred.
- Stage disposition: **PASS** for seed-2021 diagnostic validation selection. Report: `r3ddiff_analysis/traffic_single_seed_diagnostic_validation_2026-07-20.md`; metrics: `r3ddiff_analysis/traffic_single_seed_diagnostic_validation_metrics_2026-07-20.json`.
- Next single stage is a lightweight frozen-test feasibility and launch-package audit. It must prepare but not launch a one-time complete diagnostic standard-test command; test work still requires separate explicit confirmation and remains non-paper-level/historically exposed.

## 2026-07-20: Traffic seed-2021 diagnostic frozen-test feasibility and launch package

Scope and safety:
- Completed only the lightweight test-feasibility/protocol-freeze stage. The Traffic test archive and targets were not opened; no test sampling, scoring, training, baseline download, CUDA workload, or large-artifact mutation occurred.
- Git started clean at `aa9c835`; the workspace/artifact check passed. No R3D process was active. Four RTX 2080 Ti GPUs were idle at `28/28/30/28 C`, 1 MiB used each; MemAvailable was about `337.6 GiB`, and disk free was about `36 TiB`.

Frozen package and isolation:
- Added test protocol `r3ddiff_analysis/traffic_single_seed_diagnostic_test_protocol_v1.json`, SHA256 `3e9dc88350d67d6a1385392234edf2c4ca91d9752039d6e46749bc2393a60164`, and a lightweight launch manifest.
- Bound validation selection/protocol SHA256 `96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb` / `f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067`, checkpoint/model SHA256 `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520` / `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`, and training-cache identity/manifest SHA256 `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43` / `cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73`.
- Added a test-only compact-cache builder and sampler. Test histories query only standardized train features; neighbor residuals come only from train memory. Test residuals are used only as scoring targets. The first authorized launch computes and freezes the full test-archive SHA256; preparation relied only on previously audited size and ZIP-directory identity.
- Added a fixed scorer with no sweep/selection path. It retains raw `(1,1)` and scores only the separately labeled validation-frozen CRPS and CRPS_SUM rows; both happen to be `(1.5,0.25)`. Test outcomes cannot change checkpoint, power, scales, seed, samples, or protocol.
- Added a guarded four-GPU runner with independent UTC output root/log/PID/status/monitor, global and output locks, exact identity checks, immutable atomic parts, same-root recovery, five-second thermal/resource monitoring, output cap, and no CPU fallback.

Resource estimate and disposition:
- Frozen coverage is `3,317` queries, `100` samples, `20` steps, query chunk `4`, and exactly `830` sample parts.
- Scaling the completed validation measurements gives about `193.4 GiB` of sample parts and `14.3 GiB` of compact test cache. Expected total is about `208 GiB`; the runner reserves/caps `240 GiB` and requires `>=320 GiB` free disk.
- Sampling is estimated at `6.8--7.1 h`; compact-cache build and two fixed scoring passes bring the expected total to `16--18 h`, with a conservative `24 h` exclusive window. Expected peak host memory is `66--80 GiB`; launch requires `>=200 GiB` available. Prior observed GPU peak was `4,217 MiB` and `54 C`; the fail-closed limit is `83 C`.
- Disposition: **conditional GO** after fresh user acceptance of `24 h`, `240 GiB`, and the evidence label `single_seed_diagnostic_standard_test`, `historically_test_exposed=1`, `prospective_untouched=0`, `paper_level_eligible=0`. No launch occurred in this stage.
- Report: `r3ddiff_analysis/traffic_single_seed_diagnostic_test_feasibility_2026-07-20.md`. Next single stage is the confirmation-gated complete diagnostic standard test and currently remains `awaiting_confirmation`.

Lightweight validation:
- Synthetic test-cache interruption/resume, train-only retrieval, archive identity failure, selection freeze, RNG, protocol, dry-run, confirmation gate, and no-CPU-fallback tests passed.
- Related compact-cache/validation/test suites passed together. Python compilation, Bash syntax, JSON parsing, non-mutating dry-run, workspace/artifact validation, and `git diff --check` passed.

## 2026-07-21: Traffic seed-2021 diagnostic standard-test launch incident

- The user authorized the disclosed single-seed diagnostic test, including the exclusive four-GPU `24 h` / `240 GiB` reserve and historically exposed, non-paper-level evidence label.
- Initial run ID `20260721T022200Z` passed Git, identity, workspace, process, GPU, RAM, disk, and confirmation gates, then failed closed before opening the test archive. Direct execution of `tools/sample_r3ddiff_compact_test.py` did not place the repository root on `sys.path`, causing `ModuleNotFoundError: No module named 'tools'`.
- Status is `exit_code=1`, reason `failed_closed`, ended `2026-07-21T02:22:05Z`. The preserved output is only `52 KiB`; no compact test cache, sample part, target load, CUDA work, or metric was produced.
- The runner now supplies the canonical repository root as an explicit `PYTHONPATH` to both sampler and scorer. A focused assertion prevents removing that execution binding. The failed root is retained as immutable audit evidence; the corrected launch must use a new UTC output root.
- Repair commit `2a5ce2c` passed sampler/scorer entrypoint help, `8/8` focused tests, Bash/JSON/dry-run checks, and launched clean corrected run `20260721T022436Z` at `2026-07-21T02:24:36Z`.
- Corrected runner PID `3039080` and sampler/cache PID `3039219` were alive after launch. The builder lock was present; sample coverage was still zero because archive identity/cache construction precedes GPU sampling. GPUs remained idle at `31/31/33/30 C` with no failure signal.

## 2026-07-22: Traffic seed-2021 diagnostic standard test completed

Coverage and immutable evidence:
- Canonical output `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_test_v1/20260721T022436Z/` completed test cache `26/26` shards and `3,317/3,317` rows, then `830/830` immutable sample parts and `3,317/3,317` rows at `100` samples/query. Validation reselection remained `0`.
- Test archive SHA256 is `f4ffa96f7079a16938d3ddb875f595ebdfd377ae9b684e0968494f4eb73a53e3`; cache identity/manifest SHA256 `69e16a0d14a36c20aeda17e9068b663f5646d4036c3c1ab7530760de35760c11` / `19ab289343a23f108fc26fd70db1bc627bab81a79d9447ca655be30c197b2df6`.
- Sample manifest/completion SHA256 are `c1a2936322248ce8b260e1e2fd129e4c9041174b1a4ed0902efcf27319b0d44b` / `f7840b8333d4b0ae9e3927bf054d53d65131c31630c30d0c56ba4289cea55446`. Raw/calibrated score SHA256 are `d22fb22c77133320e333083117dc7c2e535c324acff693c3f74d6ebd416a9448` / `89d604138821ad8a4910c654404206bde0a9c7d5f04e5bcb28c6c9b0ea3d7e79`.

Metrics:
- Raw `(1.0,1.0)`: backbone MSE/MAE `0.408751869/0.276137619`; sample-mean MSE/MAE `0.405703105/0.272876174`; sample CRPS `0.331732555`; D3U-style CRPS_SUM `0.155666291`; PICP90 `0.963228`.
- Validation-frozen `(sum=1.5,residual=0.25)`: sample CRPS `0.230028895`; CRPS_SUM `0.151042031`; PICP90 observation `0.811061`.
- Point MSE/MAE improve about `0.746%/1.181%`, so the frozen non-regression gate passes. Calibration improves CRPS/CRPS_SUM about `30.66%/2.97%` versus raw, but PICP90 shows material undercoverage.
- Test calibrated CRPS/CRPS_SUM are about `16.5%/41.4%` worse than validation; this disclosed generalization gap cannot trigger test-driven retuning.

Aggregation incident and recovery:
- The corrected runner completed cache, samples, raw scoring, and calibrated scoring, then failed closed at `2026-07-21T17:33:15Z` before final JSON because the selector records metrics as `crps`/`crps_sum` while the aggregator expected report labels `sample_crps`/`d3u_style_crps_sum`.
- Both fixed score files were already complete, immutable, and bound to identity `036c78c8ba60d6f0a0aba55c2af2ef5fc46340f70e1e2e88992501fd20486f96`. Commit `678d425` fixed only the field mapping, added exact metric-key and scale checks, and passed `8/8` focused tests.
- Recovery reused both fixed score files without recomputation, wrote final metrics SHA256 `db9b353a572d4b7bd763ac6c5eb9be21af5b34b8db73773b452332aa2c189730`, and wrote the completion marker at `2026-07-22T01:36:31Z`. The original failed status remains preserved beside an independent successful finalization status.

Runtime and disposition:
- Active wall time was about `15 h 9 m`; sampling took about `6 h 32 m`, and the two fixed scoring passes about two hours each. Apparent output is `222,927,778,885 B` (`208 GiB`).
- Maximum monitored GPU temperature/used memory/utilization were `58 C` / `4,217 MiB` / `53%`; minimum MemAvailable/disk free were `293,006,560/37,323,301,888 KiB`. No CUDA/NVML/thermal/resource failure or CPU fallback occurred.
- Evidence remains `single_seed_diagnostic_standard_test`, `historically_test_exposed=1`, `prospective_untouched=0`, `paper_level_eligible=0`. Report: `r3ddiff_analysis/traffic_single_seed_diagnostic_test_2026-07-22.md`; lightweight metrics: `r3ddiff_analysis/traffic_single_seed_diagnostic_test_metrics_2026-07-22.json`.
- Next single stage is a lightweight formal three-seed protocol resumption audit; no additional long job is authorized.

## 2026-07-22: User-directed single-seed initial-submission policy

- The user decided that the current initial paper submission will use one model-training seed for expensive learned experiments. Traffic uses the completed seed `2021` result; proactive Full R3D seeds `2022/2023` are no longer required before initial submission.
- Seeds `2022/2023` are deferred to rebuttal and should be run only if reviewers explicitly request training-seed variance or robustness evidence. Any such work remains subject to rebuttal time/compute feasibility, a fresh resource audit, explicit confirmation, and the already frozen configuration; test-driven retuning remains forbidden.
- Required paper disclosure is: results use one training seed and 100 probabilistic samples per test window; training-seed variance is not estimated. The 100 samples characterize the predictive distribution and Monte Carlo estimate, not independent training variability.
- The paper may include Traffic as disclosed single-seed standard-benchmark evidence, with historical test exposure explicitly stated. The existing artifact remains `single_seed_diagnostic_standard_test`, `historically_test_exposed=1`, `prospective_untouched=0`, `paper_level_eligible=0`; no metadata was rewritten and no multi-seed/prospective claim is allowed.
- Fairness boundaries remain: newly run learned methods should receive the same one-seed budget for protocol-matched claims; Full R3D and No-Retrieval retain equal validation/calibration budgets; published paper averages remain literature targets unless protocol matched.
- The historical `traffic_standard_validation_protocol_v1.json` is preserved unchanged. Its three-seed requirement is deferred for the initial submission rather than deleted or falsely marked complete.
- Added authoritative current policy `r3ddiff_analysis/single_seed_submission_policy_v1.json` and reporting rationale `r3ddiff_analysis/single_seed_submission_policy_2026-07-22.md`. The next single task is a lightweight submission evidence-matrix audit; no experiment was launched.

## 2026-07-22: Weather seed-2021 test-free training feasibility and launch preparation

Priority and scope:
- The user explicitly superseded the pending evidence-matrix audit with one Weather-336-192 stage: latest-flow single-seed test-free training feasibility and confirmation-gated launch preparation.
- Allowed work was read-only audit, necessary small adaptation, synthetic/unit checks, and at most one `<=30 min` train/validation-only preflight. Full training, Weather test-target loading, full-test sampling/scoring, baseline download, CPU fallback, and seed 2022/2023 remained forbidden.
- Existing unrelated worktree changes in `exp/exp_long_term_forecasting.py`, `run.py`, and deleted `models/FreqBridge.py` were preserved and not touched.

Data, memory, and artifact audit:
- Standard source `dataset/weather/weather.csv` has `52,696` ten-minute rows, 21 channels, SHA256 `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`. The frozen `336/192/M` split produces train/validation/test query counts `36,360/5,079/10,348` and raw train/validation/test target boundaries `0..36886`, `36887..42156`, and `42157..52695`.
- Existing train/validation residual archives have exact float32 shapes `x=(36360,336,21)/(5079,336,21)` and `mu/residual=(36360,192,21)/(5079,192,21)`. Train/validation SHA256 are `ce748e7fcde782700d2323ed29e1f0b476a6317e6ffd8e07f941c4e15234a950` / `2efe3984376ca45a3c187d9bdea9cc38f715396c10dc72066cef5d47d0b152e9`; setting SHA256 is `3eac3b7d65e7aab91e61077bca81efd9ef8f08408cdd4d998766d016a162b524`.
- Existing Weather R3D checkpoint/q512/q2048 and internal repair caches are historical fixed-query/development artifacts. They cannot be reused or promoted to complete full test. The incomplete 12.63 GB full-budget val cache also has no complete R3D test row. D3U is a complete matched full-test baseline but cannot select R3D settings. Traffic checkpoints are forbidden for Weather.
- The memory was historically exported with a separate test archive and therefore is not prospective untouched provenance. The new execution remains `historically_test_exposed=1`, while its operational training access is physically limited to `train.npz` and `val.npz`.

Implementation and frozen protocol:
- Generalized `tools/train_r3ddiff_standard.py` and the guarded standard runner from hard-coded Traffic channels/row counts to exact audited Traffic/Weather profiles while preserving Traffic defaults and gates.
- Added `scripts/r3ddiff/train_weather_standard_benchmark.sh`, which freezes Weather, 21 channels, `36,360/5,079` rows, seed 2021 only, batch 64, four cards, archive hashes, and the Weather protocol identity.
- Added `r3ddiff_analysis/weather_standard_validation_protocol_v1.json`, SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`. It freezes one training recipe, validation-loss early stopping, power grid `{0.5,1.0,2.0}`, equal 56-row Full/No-Retrieval calibration grids, raw-row retention, train-only retrieval/statistics, train self-exclusion, and no Weather/D3U-test configuration selection.
- Trainer/shared-runner/Weather-profile/cache-builder SHA256 values at preflight were `a3a1f0a660e2403997f570377bc1422f1a3cb7d0c8c81614aa3039e40d752921`, `c3a26b66cf78532439c2a3592950336a2c6163682159a2e94c4faa4a2419abe2`, `16e7ecbb9be3acab5f8e67008f6a2a8698defe0a64e99dea36c5681d7c6252af`, and `7a356bb9da13b4e3e4af62758a51aee109c6820a0abf05080632708a5b8fc2f6`.
- After preflight, the shared runner's only execution change aligned its global lock with the existing Traffic validation/test lock at `r3ddiff_analysis/traffic_standard_benchmark/.four_gpu.lock`; final shared-runner SHA256 is `c824dd4084d1bd5e68c69114acc05493f5438279e66c920027726fb71881d8da`. Trainer/cache/profile/protocol commands were unchanged, and the final 26-test suite passed.

Bounded preflight:
- Command: `MODE=preflight RUN_ID=20260722T022507Z OUTPUT_ROOT=r3ddiff_analysis/weather_standard_benchmark/preflight/20260722T022507Z PYTHON=.venv/bin/python PHYSICAL_GPUS=0,1,2,3 LOGICAL_GPUS=0,1,2,3 CONFIRM_BOUNDED_PREFLIGHT=1 ACK_TEST_FREE_SELECTION=1 bash scripts/r3ddiff/train_weather_standard_benchmark.sh`.
- Final status `exit_code=0`, reason `preflight_complete`, approximately `127 s`. Log/PID/status runner PID all equal `254484`; no process remains.
- Cache completed `128/64` train/validation queries in `2/1` shards, identity `fac18a6b86d0204f065cebb7b4088fb85816a25b95222b1b72cb58679185b715`. It records train-only normalization, train self-exclusion, `test_loaded=0`, and complete durable coverage.
- Epoch 1 atomically committed and returned controlled RC `75`; a fresh process resumed epoch 2. Train loss `0.997776 -> 0.957479`, validation loss `0.972507 -> 0.912229`, best model SHA256 `5f01972f06e21e5539ff5c418f27ea8f8a4dc9def339358410589b7e51bb2adf`.
- Peak process-tree RSS `4,089,320 KiB`; minimum MemAvailable/disk free `347,688,788/37,212,257,280 KiB`; maximum per-GPU temperature `35/35/38/34 C`, memory `277/13/3/3 MiB`, sampled utilization `2/1/1/1%`. No thermal slowdown, CUDA/NVML error, or CPU fallback occurred.
- Output is `29,304,675 B`, remains `preflight_only=1`, and is ignored/uncommitted.

Estimate and disposition:
- Full compact cache projects to `4.36 GiB` in `82` shards. Measured preflight shard time and the `0.2345` Weather/Traffic retrieval-work ratio both imply about four hours for cache construction.
- Extrapolated complete epoch time is about 11.4 minutes. Expected end-to-end exclusive four-card time is `6--8 h`; conservative 50-epoch reserve is `14 h`. Expected new output is `4.4--4.6 GiB`, reserve `8 GiB`; expected host RSS `4--6 GiB`, reserve `8 GiB`.
- Technical disposition is **GO**. Operational disposition remains **NO-GO pending the exact new user confirmation** for seed 2021, four cards up to 14 hours, 8 GiB, protocol SHA, no test, no CPU fallback, and no other seed.
- Report: `r3ddiff_analysis/weather_single_seed_training_feasibility_2026-07-22.md`; metrics: `r3ddiff_analysis/weather_single_seed_training_feasibility_metrics_2026-07-22.json`.
- The next single task is confirmation-gated Weather Full R3D seed-2021 validation-only training. No full training, validation sampling, calibration, test loading, or test scoring was launched in this stage.

## 2026-07-22: Equivalent durable sample-I/O optimization

Goal: reduce synchronous sample-part compression and write stalls without changing any scientific protocol or launching a long experiment.

- Added opt-in stored-NPZ sample parts and a bounded one-worker asynchronous atomic writer to the compact validation and diagnostic-test samplers.
- Preserved atomic rename, `fsync`, post-write validation, SHA256 recording, ordered commits, strict manifests, and legacy defaults.
- Added explicit `PART_IO_MODE=optimized` command rendering to the guarded Traffic runners; existing output roots cannot silently mix modes.
- A temporary one-query `(1,100,192,862)` Traffic-shape benchmark measured `4.3716 s` and `63,154,293 B` for DEFLATE versus `0.2430 s` and `68,188,642 B` for stored NPZ: `17.99x` isolated write speedup for `7.97%` more bytes. Reloaded arrays were elementwise identical.
- Nine focused writer/validation safety tests passed. Python compilation, Bash syntax, dry-run rendering, and diff checks passed.
- No training, GPU sampling, scoring over large caches, or large-artifact mutation occurred. End-to-end impact remains unmeasured and requires a separately authorized bounded preflight.
- Integrated linked-worktree commit `dbd526e8` after the Weather feasibility stage. Its paths do not overlap the user's pending changes in `exp/exp_long_term_forecasting.py`, `models/FreqBridge.py`, or `run.py`; those changes remain untouched.
- The optimization changes validation/test sample-part persistence only. It does not touch the compact cache builder, the model trainer, the Weather profile, or the frozen Weather protocol, and therefore does not revise the Weather `6--8 h` expected / `14 h` reserve training estimate.
- Integration re-ran the 2 new writer tests, 7 validation-safety tests, 5 sampling-resume safety tests, and 9 diagnostic-runner tests (`23/23` total), plus Python and Bash syntax checks. No Weather training, validation sampling, test access, or large-artifact mutation was performed.
- Integration found and repaired a stale `EXPECTED_SAMPLER_SHA256` in the guarded Traffic diagnostic runner. A new unit test binds that lock to the merged sampler, so full mode remains usable for a separately authorized new output root while historical roots still fail closed on manifest mismatch.

Primary report: `r3ddiff_analysis/equivalent_sample_io_optimization_2026-07-22.md`.

## 2026-07-22: Weather Full R3D seed-2021 authorized launch

- The user sent the complete frozen confirmation for one Weather-336-192 Full R3D seed-2021 validation-only, test-free run: exclusive GPUs `0,1,2,3` for at most `14 h`, at most `8 GiB` new output, no Weather test/full-test sampling/scoring, no CPU fallback, no other seed, protocol SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`.
- Immediate prelaunch gates passed at Git `85f6ef33bb1b95880a227419fae6d83c98792cbe`. Frozen trainer/cache/shared-runner/Weather-profile/protocol SHA256 were `a3a1f0a660e2403997f570377bc1422f1a3cb7d0c8c81614aa3039e40d752921`, `7a356bb9da13b4e3e4af62758a51aee109c6820a0abf05080632708a5b8fc2f6`, `c824dd4084d1bd5e68c69114acc05493f5438279e66c920027726fb71881d8da`, `16e7ecbb9be3acab5f8e67008f6a2a8698defe0a64e99dea36c5681d7c6252af`, and the protocol identity above.
- Only Weather `train.npz`, `val.npz`, and `setting.txt` were identity-checked; hashes matched `ce748e7fcde782700d2323ed29e1f0b476a6317e6ffd8e07f941c4e15234a950`, `2efe3984376ca45a3c187d9bdea9cc38f715396c10dc72066cef5d47d0b152e9`, and `3eac3b7d65e7aab91e61077bca81efd9ef8f08408cdd4d998766d016a162b524`. Weather `test.npz` was not opened.
- Start resources: four idle RTX 2080 Ti cards at `30--33 C`, `1 MiB` used each, no compute process or thermal slowdown; MemAvailable `351,533,300 KiB`; disk free `37,212,107,776 KiB`; the cross-flow lock was free.
- Exact prepared `nohup setsid` form launched run ID `20260722T030325Z` at `2026-07-22T03:03:25Z`. Canonical output is `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/`; bootstrap is `/tmp/weather_standard_full_r3d_seed2021_20260722T030325Z.bootstrap.log`; runner/launcher/PID-file value is `303331` and the first controlled-stop child is `303421`.
- The runner manifest freezes `allowed_splits=train,val`, `test_access=forbidden`, seed `2021`, batch `64`, all code/archive/protocol identities, and launch Git. The cross-flow lock is busy as expected; canonical log and five-second GPU monitor are live. The runner writes its noclobber status only on exit.
- Shared cache identity is `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`. It targets train/validation `36,360/5,079` in `72/10` shards, uses `train.x_only` standardization and train self-exclusion, and records `test_loaded=0`. At `03:07Z`, the first train shard was durable (`1/72`, `512` rows); validation was `0/10`.
- Initial monitored temperatures were `29--33 C`, used GPU memory at most `3 MiB`, utilization `0%` during CPU cache retrieval, process-tree RSS roughly `4.0--5.5 GiB`, and no CUDA/NVML/thermal/RAM/disk failure or CPU fallback occurred.
- Training remains running. No second root, validation sampling, calibration, test loading/scoring, No-Retrieval run, or seed 2022/2023 was started. At the user's explicit request, this launch snapshot is committed while the original runner continues with its in-memory frozen manifest. If manual recovery becomes necessary, the primary worktree must first return to launch commit `85f6ef3` with identical code/protocol/archive identities before resuming the same output root.

## 2026-07-22: ICASSP multi-file LaTeX manuscript draft

Scope and template:
- Created the dedicated manuscript directory `paper/icassp2027_r3ddiff/` in a linked worktree; no ignored experiment artifacts were required or copied.
- Verified that ICASSP 2027 had published its call for papers and retained the 4 technical pages plus optional fifth-page rule, but had not yet published a new Paper Kit.
- Used the latest complete official ICASSP 2026 LaTeX kit. Local/remote SHA256 identities match exactly: `spconf.sty` `dc5d632639040cb183f2ab62780f314845aa021be73048c8a9ec9c2072d64a86`; `IEEEbib.bst` `7e6ca0c8b72158d504a12bb091f817c07032a021ba41ca783cca4c2dd80d570b`.

Draft contents and claim boundary:
- Added `main.tex`, metadata/macros, separate abstract/introduction/related-work/method/experiments/conclusion/compliance sections, main and retrieval-audit tables, BibTeX, README, and an author checklist.
- Added non-compiled working tables for all-dataset evidence status and complete-test configurations so later authors can reuse current progress without accidentally promoting ineligible evidence.
- The formal table includes only complete-test ETTm1 and ECL R3D evidence. Weather remains fixed-query development evidence; Traffic remains `single_seed_diagnostic_standard_test`, `historically_test_exposed=1`, `prospective_untouched=0`, and `paper_level_eligible=0`.
- The draft reports the external matched comparison rate as `4/6 = 66.7%`, separates ETTm1 No-Retrieval as an internal ablation, discloses one training seed / 100 forecast samples / no training-seed variance estimate, and retains ECL PICP90 undercoverage as a material limitation.
- The learned reliability gate is not claimed as a contribution. The paper-facing method centers on train-only residual retrieval, disagreement/concentration-based conservative shrink, uncertainty conditioning, and residual diffusion.
- Added an explicit AI-assistance acknowledgment and an author-responsibility checklist because current ICASSP/IEEE guidance requires review, verification, and disclosure of AI-generated manuscript content.

Verification and safety:
- Static LaTeX checks passed: abstract length `144` words, balanced braces, no missing BibTeX citation keys, and exact official-style-file identities.
- Per user instruction, no LaTeX compilation/rendering and no PDF generation occurred.
- No training, validation sampling, test loading/scoring, baseline download, GPU job, or large-artifact mutation occurred. The pre-existing user changes in `exp/exp_long_term_forecasting.py`, `run.py`, and `models/FreqBridge.py` were preserved exactly.
- The manuscript source was content-merged into the primary working tree. Per the user's explicit commit request, `main` now advances beyond Weather launch commit `85f6ef3` while the original runner continues with its frozen in-memory manifest; any manual recovery must first return the primary worktree to that launch commit.

## 2026-07-22: ICASSP manuscript evidence-boundary and method expansion

Scope:
- Continued writing only in `paper/icassp2027_r3ddiff/`; no LaTeX compilation, PDF generation, experiment launch, validation sampling, calibration run, test access, or large-artifact mutation was performed.
- Preserved the running Weather seed-2021 process and frozen experiment files. At the read-only `05:54Z` snapshot, runner/child PIDs `303331/303421` were live and the train cache had durable shards `0--57` (`58/72`, `29,696/36,360` rows); validation was `0/10`, temperatures were `28--31 C`, and `test_loaded=0` remained recorded.

Writing changes:
- Qualified the ETTm1 OOF mechanism evidence as a fixed 512-query diagnostic in the abstract, introduction, audit caption, and experiment discussion. The diagnostic `0.433 -> -0.125` correlation reversal and `90.5%` naive-retrieval MSE increase are no longer presented as full-test results.
- Changed the `4/6 = 66.7%` statement to a provisional rate over the six currently completed matched units and enumerated the four wins. Missing SimDiff/RATD and broader matched coverage remain explicit.
- Expanded the method with train-statistics history standardization, L2/cosine top-k retrieval, train self-exclusion, disagreement/concentration definitions, global/query-adaptive/element-adaptive shrink, per-channel residual normalization, 50-step cosine DDPM training, 20-step deterministic inference, prior recentering, and the sum/residual calibration equation.
- Corrected the paper-facing configuration distinction: ETTm1 uses global shrink at train/inference; the ECL checkpoint trains with query-adaptive `alpha=1.0` and the frozen full evaluation uses element-adaptive `alpha=1.5`. Added the actual diffusion training-pair and epoch budgets rather than implying a uniform recipe.
- Expanded the protocol with ETTm1/ECL split counts, one-seed/100-sample disclosure, ensemble CRPS equation, calibration budget statement, and the 1% point non-regression gate.
- Added PICP90 to the main table. R3D/NR rows are explicitly labeled as validation-only spread calibrated; ECL `0.739` undercoverage remains visible next to D3U `0.950`.
- Expanded related work around diffusion decoupling, retrieval trust, proper scoring, and calibration; expanded limitations to cover two datasets, one horizon, one seed, heterogeneous training budgets, historical Traffic exposure, and missing baselines.

Static verification:
- Checked 14 TeX files without compiling: braces balanced; all `8` labels and `5` references resolve; all `16` citation uses have BibTeX keys; `git diff --check` passed.
- Revised abstract length is `151` words.
- Only the intentional author/funding/compliance TODOs remain. No new unresolved technical placeholder was added.

## 2026-07-22: TikZ architecture figure and Weather NVML fail-closed discovery

Paper-only figure work:
- Added `paper/icassp2027_r3ddiff/figures/model_architecture.tex`, an editable full-width TikZ architecture figure included at the start of Method.
- The solid deployment graph shows history to PatchTST point anchor, train-only standardized cosine top-k retrieval, retrieved residual summary `(bar_r,u,c)`, reliability-constrained prior `p`, residual Transformer denoising, 20-step sampling, point-anchor addition, and validation-only sum/residual spread calibration.
- A separate dashed OOF/q512 branch is explicitly diagnostic-only, preventing the figure from implying that the cross-fit audit bank is used by deployed inference.
- Added TikZ dependencies `arrows.meta`, `backgrounds`, `fit`, and `positioning`; updated README and author checklist.
- Per user instruction, no LaTeX compilation, render, PDF, raster image, or experiment action was performed. Static checks covered 15 TeX files: 9 labels, 7 references, 13 inputs, 16 citation uses, balanced braces, and clean Git whitespace.

Concurrent Weather state discovered during required handoff audit:
- The authorized Weather runner stopped fail-closed at `2026-07-22T06:02:45Z` while still constructing the compact cache. Final status is `exit_code=1`, `reason=runtime_safety_stop`.
- The monitor logged `NVML runtime monitoring failed`; an immediate post-stop `nvidia-smi` independently returned `Failed to initialize NVML: Unknown Error`.
- Former runner/child PIDs `303331/303421` exited. No CPU fallback, epoch, checkpoint, validation sampling, calibration, test access, No-Retrieval run, or other seed occurred.
- Durable atomic cache coverage is train `61/72` shards and `31,232/36,360` rows, validation `0/10`, identity `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`, `state=building`, `test_loaded=0`.
- No recovery was attempted. The next task is a read-only GPU/NVML and cache-integrity audit followed by an explicit user decision on same-root recovery and the remaining/new wall-time allowance.

## 2026-07-22: AI-generated architecture figure integration

- Copied the generated publication-style architecture image into `paper/icassp2027_r3ddiff/figures/r3ddiff_architecture_ai.png`; the project copy preserves SHA256 `283c710c171fe6a682b9d77e3e624f541bbb0f079475b26d17403d1624193104`.
- Added `figures/model_architecture_ai.tex` with the full-width `figure*`, paper caption, and the existing `fig:architecture` label; Method now includes this wrapper.
- Replaced the active TikZ dependency with `graphicx`. The previous `figures/model_architecture.tex` remains tracked as an editable fallback but is no longer included by the manuscript.
- The active image presents the deterministic PatchTST anchor, train-memory top-$K$ retrieval, residual prior and disagreement, reliability shrink, conditional residual diffusion, forecast addition, validation-only calibration, and a dashed OOF reliability-audit branch marked diagnostic-only.
- No LaTeX compilation, PDF generation, experiment action, test access, or large-artifact mutation was performed.

## 2026-07-22: Weather Full R3D seed-2021 confirmed same-root recovery

- The user explicitly confirmed recovery in the original canonical root `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/`, using only the original authorization remainder of `11 h 00 m 40 s` active time and the original cumulative `8 GiB` artifact cap. A second canonical output root, Weather test access, validation/full-test sampling or scoring, CPU fallback, No-Retrieval training, and other seeds remain forbidden.
- Before launch, three repeated all-card NVML plus bounded CUDA-compute checks passed after the Pod restart. No competing R3D process or held global/output lock remained. All `61` preserved train shards (`31,232` rows) independently passed SHA256, NPZ/zip, manifest ordering, offset/query continuity, self-exclusion, and `test_loaded=0` checks; Weather test targets were not opened.
- Exact identities were retained: launch Git `85f6ef33bb1b95880a227419fae6d83c98792cbe`, protocol SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`, and cache identity `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`. A detached lightweight Git identity supplies the launch commit to the guarded runner while the primary worktree executes byte-identical frozen files and preserves later paper commits; no large artifact was moved, copied, or symlinked.
- Same-root recovery ID `20260722T075743Z` launched at `2026-07-22T07:57:43Z`. Canonical runner/PID-file value is `28783`; its controlled-stop child was PID `28870` at verification. The runner passed workspace and four-GPU CUDA preflight, acquired the existing locks, and reported `allowed_splits=train,val`, `test_access=forbidden`, then continued cache construction from the preserved boundary.
- The runner's five-second fail-closed GPU/NVML/resource monitor is live. An additional independent recovery-budget watchdog, PID `30846`, counts from the actual recovery start and terminates the runner at `39,640` active seconds or cache-plus-canonical-output size above `8,388,608 KiB`. Its first valid measurement was `3,444,141 KiB`. An initial watchdog counter-format error produced blank diagnostic rows, was detected before any cap approach, and was immediately replaced by the validated counter; the replacement retains the original recovery start time.
- At handoff, four GPUs were `27--30 C`, each used `3 MiB`, sampled utilization was `0%` during CPU cache construction, and both runner and watchdog were live. No epoch/checkpoint, validation sampling/scoring, calibration, Weather test operation, CPU fallback, No-Retrieval run, or other seed had started.

## 2026-07-22: Weather Full R3D seed-2021 training completion audit

- A read-only progress check found that same-root recovery `20260722T075743Z` had already completed normally at `2026-07-22T09:03:19Z`, with final `exit_code=0` and `reason=full_training_complete`. Runner, child, GPU monitor, and recovery-budget watchdog exited; the cross-flow, output, and cache-build locks are free.
- Compact cache identity `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf` is complete at train `72/72` shards (`36,360` rows) and validation `10/10` shards (`5,079` rows), with `state=complete` and `test_loaded=0`.
- Training completed epochs `1--9`, `5,112` train batches and `720` validation batches, then stopped by validation early stopping. Best epoch is `1`, best validation loss is `0.3520563137146356`, and the metrics-recorded model-state identity is `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`.
- Serialized checkpoint SHA256 values are `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f` for `best.pt` and `148004a60f69302c588a28f4e1a0601cef723d9bd4347e968cd35150f2c14655` for `last.pt`. Training metrics SHA256 is `446ae8c68f4ebbc3efe8ac66be6e2d0fb09a3c09f7059f909d9be2bf0f5d0117`; recovery status SHA256 is `6ef3ffd553be6d60d37daec471935cceb5486495b4cd7ae3f480c7fa4c401889`.
- Recovery consumed `3,935 s` (`1 h 05 m 35 s`) of the confirmed `11 h 00 m 40 s` remainder. Final cache-plus-canonical-output usage was `4,577,154 KiB`, below the cumulative `8,388,608 KiB` cap. The last active GPU rows were `49--52 C`, `481--557 MiB`, with no thermal slowdown; post-completion cards were idle at `28--31 C` and `1 MiB`.
- Exact launch Git `85f6ef33bb1b95880a227419fae6d83c98792cbe`, protocol SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`, `allowed_splits=[train,val]`, `test_access=forbidden`, `test_loaded=0`, seed `2021`, and `paper_level_eligible=0` were independently verified. No validation sampling/scoring, calibration, Weather test operation, CPU fallback, No-Retrieval run, or other seed occurred.
- The next single objective is a read-only feasibility audit and new confirmation gate for validation-only power selection/calibration. Training completion does not authorize that execution.

## 2026-07-22: Weather seed-2021 validation selection feasibility audit

- Audited the completed Weather Full R3D seed-2021 checkpoint for the frozen validation-only power/calibration stage. Technical disposition is `GO`; operational disposition is `NO-GO pending a new exact confirmation`. No real validation sample, score, calibration row, or output root was produced, and Weather test targets were not opened.
- Frozen checkpoint/model/cache/protocol identities are `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`, `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`, `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`, and `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`. Cache manifest SHA256 is `a97e0d2739531a2686ad29c281d481319351a2f188c4245126c56d782cdd8350`.
- Generalized the compact validation sampler/selector's dataset, evidence-class, and result-schema labels while preserving Traffic defaults. Added a Weather profile for `5,079` queries, powers `{0.5,1.0,2.0}`, `100` samples/query, common random numbers, optimized asynchronous stored-NPZ parts, exact identities, and the frozen `8×7` calibration grid.
- Added fail-closed wall/output caps to the guarded shared runner. Weather freezes `21,600 s`, `32 GiB`, minimum `64 GiB` available host memory/disk, maximum `80 C`, four RTX 2080 Ti, independent UTC root/log/PID/status/five-second monitor, shared/output locks, clean Git, and no CPU fallback.
- A synthetic checkpoint-only four-card benchmark sampled `(4×100,192,21)` for 20 steps in `2.095824 s`, returned finite output, peaked at allocated VRAM `137.31/88.08/88.08/88.08 MiB`, and reached at most `35 C`. It read no train/validation/test examples and wrote no experiment artifact.
- Exact stored-array projection is `25,311,582,504 B` (`23.57 GiB`) across `3,810` parts. Synthetic sampling projects to `2.22 h`; Traffic-scaled streaming selection/calibration to `1.04 h`; expected total is about `3.81 h`, with `6 h / 32 GiB` reserved.
- `42/42` focused validation, atomic-I/O, resume, cache, and scoring tests passed, plus Python compilation, Bash syntax, Weather dry-run rendering, Git whitespace, workspace/artifact, checkpoint/cache/protocol, NVML, and synthetic CUDA checks.
- A current-flow Weather No-Retrieval checkpoint does not exist and No-Retrieval training is not authorized. The later ablation must receive a separate authorization and equal calibration budget; this Full R3D launch cannot satisfy or impersonate it.
- Report: `r3ddiff_analysis/weather_single_seed_validation_feasibility_2026-07-22.md`; metrics: `r3ddiff_analysis/weather_single_seed_validation_feasibility_metrics_2026-07-22.json`.

## 2026-07-22: Weather seed-2021 validation selection authorized launch

- The user supplied the complete frozen confirmation for Weather-336-192 Full R3D seed-2021 validation-only power selection/calibration: four RTX 2080 Ti for at most `6 h`, at most `32 GiB`, `100` samples, powers `{0.5,1.0,2.0}`, frozen `8×7` calibration grid, optimized durable I/O, and explicit prohibitions on Weather test, checkpoint retraining, No-Retrieval training, CPU fallback, and other seeds.
- Immediate gates passed at Git `4e1164149088fffed2ad789f09f3735afe43acb2`: clean worktree; exact checkpoint/model/cache/cache-manifest/protocol/profile/runner/sampler/selector identities; complete `test_loaded=0` compact cache; four-card CUDA compute; no GPU process or held lock; `353,210,468 KiB` MemAvailable and `37,184,155,648 KiB` disk free.
- Launched run ID `20260722T154003Z` in the unique UTC root `r3ddiff_analysis/weather_standard_benchmark/single_seed_validation/seed_2021/20260722T154003Z/` using `nohup setsid`. Runner/launcher/PID-file value is `106612`; bootstrap is `/tmp/weather_seed2021_validation_20260722T154003Z.bootstrap.log`.
- The immutable runner manifest records dataset `Weather`, `allowed_split=val`, `test_access=forbidden`, `5,079` queries, `100` samples, all exact identities, `21,600 s`, `32 GiB`, optimized I/O, and the Weather selection schema/evidence class. Shared and output locks are busy as expected; the five-second GPU monitor is live.
- The first stored atomic part independently passed schema, finite-value, shape `(4,100,192,21)`, split, order, identity, and test-free checks. At handoff, power `0.5` had `7/1,270` durable parts (`28/5,079` rows); output was `11,693 KiB`. GPU temperatures were `31--35 C`, used memory `485--591 MiB`, and no thermal slowdown was active.
- No Weather test target, test sampling/scoring, checkpoint retraining, No-Retrieval training, CPU fallback, or other seed was started.

## 2026-07-23: Weather validation monitor fail-closed progress audit

- A read-only progress check found that run `20260722T154003Z` had stopped at `2026-07-22T15:54:19Z` with `exit_code=70`, `reason=failed_closed`. Former runner PID `106612`, sampler/selector children, and the monitor have exited; the checked global and output locks are free. No automatic recovery was attempted.
- Power `0.5` and `1.0` each completed all `1,270` durable parts and `5,079` ordered Weather validation rows. Their completion SHA256 values are `55d19928871fad03cc44a565c0cdc450f1816cbc4a0e1f96e70d3ee336b1a6aa` and `3e18e8ee4a6031ba271f9e8697b4cba9abb5b4693db717573d820c04f9c126c4`; both retain `test_access=forbidden` and `test_loaded=0`.
- Power `2.0` was never created. No `validation_selection.json`, calibration sweep state, calibration index, validation-selected power, or calibrated metric exists, so this stage has not produced a selection result and no partial result is promoted.
- The five-second monitor ended at `15:48:36Z` during power `1.0`; power `1.0` reached atomic completion at `15:54:18Z`, and the runner wrote its fail-closed status at `15:54:19Z` before entering power `2.0`. A later independent `nvidia-smi` returned `Failed to initialize NVML: Unknown Error`, but subsequent audit found the runner's exact immediate error at log line `1441`: `du` raced an atomic temporary NPZ rename. The NVML attribution is superseded for this selection stop.
- The monitor has `396` data rows. Maximum recorded temperature, GPU memory, and utilization were `73 C`, `591 MiB`, and `40%`; minimum MemAvailable and disk free were `351,258,712 KiB` and `37,174,723,584 KiB`, and no thermal slowdown was recorded. The run root uses `16,518,923 KiB` (about `15.75 GiB`), below `32 GiB`.
- Manifest creation to final status spans about `14 m 16 s`, leaving approximately `5 h 45 m 44 s` of the original `6 h` wall authorization and about `16.25 GiB` of the original `32 GiB` output cap. These are cumulative ceilings, not authority to restart.
- Next objective is a read-only NVML/Kubernetes and cache-integrity audit plus preparation of a confirmation-gated same-root recovery. Existing caches must remain in place; no Weather test, test sampling/scoring, checkpoint retraining, No-Retrieval training, CPU fallback, other seed, replacement output root, or artifact mutation is authorized.

## 2026-07-23: Weather validation selection confirmed same-root recovery

- The user reported that the GPU driver had recovered and directed the experiment to continue without another GPU-failure investigation. This was treated as confirmation to resume only the interrupted validation-only stage in the original root, with the original cumulative `6 h / 32 GiB` caps and every prior prohibition unchanged.
- A minimal fail-closed launch gate was retained because CPU fallback is forbidden: NVML reported four idle NVIDIA GeForce RTX 2080 Ti cards at `28--30 C`, `1 MiB`, and `0%`; bounded CUDA matrix compute passed on all four cards. Host MemAvailable was `352,847,436 KiB`, disk free `37,147,845,632 KiB`, and the primary workspace artifact check passed.
- Same-root recovery ID `20260723T014935Z` launched in `r3ddiff_analysis/weather_standard_benchmark/single_seed_validation/seed_2021/20260722T154003Z/`. Runner PID is `15329`; current cumulative-budget watchdog PID is `80213`; its power-2 sampler child at handoff was PID `23772`.
- A detached lightweight identity worktree `/root/coding/Time-Series-Library-launch-4e1` supplies exact launch Git `4e1164149088fffed2ad789f09f3735afe43acb2`; execution and all ignored artifacts remain in the primary worktree. Frozen sampler/selector/checkpoint/cache/protocol identities match the original immutable runner manifest.
- The sampler read-validated and skipped all existing power `0.5` and `1.0` parts without resampling or rewriting. It then entered the missing power `2.0`; at `01:54:44Z`, durable coverage was `111/1,270` parts.
- The original runner consumed about `856 s`, leaving `20,744 s`. An independent five-second watchdog enforces that recovery remainder and the original total-root ceiling `33,554,432 KiB`; its initial rows report `action=ok`. The runner also retains its independent log, PID, status, five-second GPU monitor, shared/output locks, optimized atomic stored-NPZ I/O, and fail-closed behavior.
- At handoff, four-card temperature was `37--45 C`, used memory at most `591 MiB`, utilization at most `39%`, thermal slowdown inactive, MemAvailable `351,232,372 KiB`, and disk free `37,147,334,656 KiB`.
- Initial watchdog PID `16928` exited after `du` raced deletion of an atomic temporary NPZ name. The runner and its GPU/resource monitor remained live, elapsed/output were far below their caps, and no part was restarted. Replacement PID `80213` preserves the existing watchdog log, reads the runner's actual elapsed time, retries transient `du` races, and continues enforcing `20,744 s / 33,554,432 KiB`.
- No Weather test target, test sampling/scoring, checkpoint retraining, cache rebuild, No-Retrieval training, CPU fallback, replacement output root, or other seed was started.

## 2026-07-23: Weather validation monitor race repair and second recovery

- Recovery `20260723T014935Z` completed missing power `2.0` at `1,270/1,270` parts and `5,079/5,079` rows, preserving `test_access=forbidden` and `test_loaded=0`, but its monitor stopped during sampling. After the child committed the completion, the runner ended at `02:00:52Z` with `exit_code=70` before power selection.
- The exact recovery log error is `du: cannot access ...part_00570.npz.tmp...: No such file or directory`. GPU/NVML remained healthy and sampling continued normally; this reproduces and explains the original selection runner's `du` error at log line `1441`. Both phase-boundary stops were optimized-I/O filesystem races, not evidence of a driver failure at those exact boundaries.
- Commit `750ea96` adds five bounded `du` retries and fail-closed handling to the shared validation monitor, updates the Weather wrapper identity, and adds a regression assertion. Bash syntax, Git whitespace, and all `9/9` focused validation tests passed. Shared runner/profile SHA256 values are `d0cbf5c8138b1a007b9f999ad4a8f2f6d456b96cc35ea67f2b8cb010b028acd2` and `d524ae9cc65276953144e66800edd905bb8430f7d5813d0d2dabb9c9a2b87c68`.
- Second same-root recovery `20260723T020148Z` launched after the cards cooled to `40--42 C`; runner PID is `143181`, cumulative-budget watchdog PID is `144308`, and the original root/caps/prohibitions remain unchanged. The watchdog uses the conservative remaining `20,096 s` and total `33,554,432 KiB` ceiling.
- It read-validated and skipped all three complete power caches without rewriting them. The patched monitor remained live across all three phase transitions, and frozen `validation_selection` began at about `02:07:40Z` with selector PID `155138`. At handoff, root usage was about `24,778,800 KiB`, watchdog action was `ok`, and no test/checkpoint/retraining/CPU/other-seed operation occurred.

## 2026-07-23: Weather seed-2021 validation selection completion

- Final same-root recovery `20260723T020148Z` ended normally at `02:41:28Z` with `exit_code=0`, `reason=validation_selection_complete`. Runner, selector, monitor, and cumulative-budget watchdog exited.
- All three powers have `1,270/1,270` durable parts, `5,079/5,079` validation rows, and `100` samples/query. Completion SHA256 values for powers `0.5/1.0/2.0` are `55d19928871fad03cc44a565c0cdc450f1816cbc4a0e1f96e70d3ee336b1a6aa`, `3e18e8ee4a6031ba271f9e8697b4cba9abb5b4693db717573d820c04f9c126c4`, and `118c0585a596b56b707e64a064a27ee7c3813a99e65867d547edf0cf328cb825`.
- The validation selector chose power `0.5`. Raw sample CRPS for powers `0.5/1.0/2.0` is `0.2653969412/0.2710254163/0.2804920114`; raw CRPS_SUM is `0.5432499637/0.5550664810/0.5625787002`. All three pass the point gate.
- Selected sample-mean MSE/MAE are `0.4567749256/0.3239459188` versus backbone `0.4593079549/0.3265226640`, improvements of about `0.551%/0.789%`.
- All `56/56` frozen calibration rows completed. CRPS separately selects `(sum=3.0,residual=0.5)` with validation value `0.2621827961`; CRPS_SUM separately selects `(sum=1.5,residual=0.75)` with `0.5244418896`. The raw row is retained and the two optima must not be conflated.
- Validation selection/calibration/status SHA256 values are `51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3`, `95730ae959aa0bd6ec5bb8bf61c228c2241624bf1823267f60125f4123fd6b11`, and `5dd57bd6bae6c14a4d883673c759a40c4f1ff9d78b02d9a74131a72e8874673f`.
- Conservative cumulative active time was about `3,822 s` (`1 h 03 m 42 s`); final root usage was `24,779,002 KiB` (about `23.63 GiB`). Successful-recovery max temperature/utilization/GPU memory were `43 C/1%/159 MiB`; minimum MemAvailable/disk free were `352,121,640/37,139,424,256 KiB`; no thermal slowdown occurred.
- Every final artifact records `test_access=forbidden`, `test_loaded=0`, seed `2021`, and `paper_level_eligible=0`. No Weather test, retraining, No-Retrieval training, CPU fallback, or other seed occurred.
- Report: `r3ddiff_analysis/weather_single_seed_validation_result_2026-07-23.md`; metrics: `r3ddiff_analysis/weather_single_seed_validation_result_metrics_2026-07-23.json`.

## 2026-07-23: End-to-end experiment execution preference

- The user requested that future training, validation selection/calibration, and final testing be treated as one continuous experiment rather than separate confirmation stops.
- Future launch audits must therefore present one plain-language end-to-end authorization covering cumulative time, disk, GPU, test access, samples, seed, recovery, and stop conditions. After the user confirms that complete scope, normal phase transitions continue automatically.
- This preference does not broaden an earlier restricted authorization. A pipeline still stops on fail-closed errors, CUDA/NVML failure, leakage/fairness risk, identity mismatch, resource-limit risk, configuration change, or an operation outside the confirmed scope.
- The completed Weather validation authorization explicitly prohibited Weather test access, so it cannot be retroactively extended. The next audit will prepare one confirmation covering the complete remaining Weather test workflow.

## 2026-07-23: Weather seed-2021 standard-test feasibility and launch audit

- Completed a read-only launch audit for the validation-frozen Weather-336-192 Full R3D seed-2021 standard test. Technical disposition is `GO`; execution disposition is `NO-GO pending exact confirmation`. No Weather test array/target was loaded, no test output root was created, and no sampling or scoring process was started.
- Frozen checkpoint/model/cache/validation-selection identities are `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`, `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`, `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`, and `51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3`.
- Added standard-test protocol `weather_single_seed_standard_test_protocol_v1`, SHA256 `92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835`. It freezes `10,348` queries, `100` samples/query, power `0.5`, raw scales `1.0/1.0`, CRPS scales `3.0/0.5`, CRPS_SUM scales `1.5/0.75`, and forbids validation reselection, retraining, No-Retrieval training, CPU fallback, and other seeds.
- Generalized the previously Traffic-fixed sampler/scorer while retaining Traffic defaults. Weather now receives distinct dataset/schema/evidence labels and separate fixed scoring caches for the two metric-specific calibration choices.
- Added a Weather-only confirmation-gated runner. It checks exact source/artifact identities before test access, requires a clean worktree and four idle RTX 2080 Ti cards, uses train-only retrieval and train-only statistics, and runs test-cache construction, sampling, and scoring continuously after one confirmation. Atomic shards/parts, resume validation, independent UTC root/log/PID/status/five-second monitor, global/output locks, and fail-closed `8 h / 32 GiB / 80 C` gates are included.
- Exact sample payload is about `15.54 GiB`; expected total new output is `18--22 GiB`, capped at `32 GiB`. Expected four-card time is `3--5 h`, capped at `8 h`. Audit resources were four idle cards at `27--30 C`, `352,832,168 KiB` MemAvailable, and `37,126,296,576 KiB` free disk.
- Evidence remains `historically_test_exposed=1`, `prospective_untouched=0`, `paper_level_eligible=0`; training-seed variance is not estimated. The next single task is confirmation-gated execution of the complete standard test, without an intermediate phase stop.
- Report: `r3ddiff_analysis/weather_single_seed_standard_test_feasibility_2026-07-23.md`; metrics: `r3ddiff_analysis/weather_single_seed_standard_test_feasibility_metrics_2026-07-23.json`.

## 2026-07-23: Weather seed-2021 continuous standard-test launch

- The user supplied the exact full authorization for the continuous Weather-336-192 Full R3D seed-2021 standard test: all `10,348` test windows, `100` samples/query, four RTX 2080 Ti for at most `8 h`, at most `32 GiB` new output, frozen power `0.5`, CRPS scales `3.0/0.5`, CRPS_SUM scales `1.5/0.75`, and no intermediate confirmation between test-cache, sampling, and scoring.
- Launch gates passed on clean Git `89a8f2c163e977d489ec58f25ab17c73ad194876`: exact protocol/checkpoint/model/cache/selection/code identities, workspace artifacts, four idle cards, no competing process, host memory, disk, and temperature.
- Run/attempt ID `20260723T061914Z` launched with `nohup setsid` in `r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z/`. Runner PID is `239337`; sampler/cache child at verification is `239482`; bootstrap log is `/tmp/weather_seed2021_standard_test_20260723T061914Z.bootstrap.log`.
- Initial phase is `test_cache_and_sampling`. The five-second monitor is live; initial readings are `27--30 C`, `3 MiB`, `0%`, no thermal slowdown, `352,124,004 KiB` or more MemAvailable, and output `36 KiB`.
- The execution permanently records `historically_test_exposed=1`, `prospective_untouched=0`, `paper_level_eligible=0`, and training-seed variance not estimated. Validation reselection, retraining, No-Retrieval training, CPU fallback, and other seeds remain prohibited.

## 2026-07-23: Weather seed-2021 standard-test completion and QQ notification

- Run `20260723T061914Z` ended normally at `2026-07-23T07:52:35Z` with
  `exit_code=0`, `reason=standard_test_complete`. Former runner PID `239337`
  and all children exited; runner/cache locks are free.
- Exact durable coverage is train-only test cache `81/81` shards and
  `10,348/10,348` rows, plus `2,587/2,587` immutable sample parts,
  `10,348/10,348` queries, and `100` samples/query. `completion.json` is
  `state=complete`; its sample part indices are contiguous `0..2586`, each with
  `4` rows. `COMPLETE` binds the actual metrics SHA256
  `1713d942a99e2bfa07ecb94178e6bf58527d2b6e7be3599ffa357e4f0851160c`.
- Raw sample CRPS/CRPS_SUM/PICP90 are
  `0.2030117570/0.2723558310/0.7678835`. The validation-frozen CRPS-specific
  configuration `(sum=3.0,residual=0.5)` gives test sample CRPS
  `0.1985570374` and PICP90 `0.7738612`. Separately, the CRPS_SUM-specific
  configuration `(sum=1.5,residual=0.75)` gives D3U-style CRPS_SUM
  `0.2631095840` and PICP90 `0.7176214`; these configurations cannot be
  conflated.
- Sample-mean MSE/MAE are `0.1937339907/0.2415351763` versus backbone
  `0.1953742229/0.2418370368`, relative changes `-0.8395%/-0.1248%`; the 1%
  point gate passes. Undercoverage remains material.
- Conservative launch-to-end time was about `1 h 33 m 21 s`; final root size
  is `18,368,427,278 B` (about `17.11 GiB`), within `8 h / 32 GiB`. GPU maxima
  were `70/56/58/56 C`, used memory `591/485/485/485 MiB`, utilization
  `40/38/37/35%`, with no recorded thermal slowdown.
- No validation reselection, test-driven retuning, checkpoint retraining,
  No-Retrieval training, CPU fallback, or other seed occurred. Labels remain
  `historically_test_exposed=1`, `prospective_untouched=0`,
  `paper_level_eligible=0`; training-seed variance is not estimated.
- A verified completion message was delivered through the bound official QQ
  robot. An external-to-repository daemon now runs in tmux session
  `training-completion-monitor`, polling registered exact task identities every
  `30 s`, retrying failed QQ delivery every `300 s`, and deduplicating terminal
  notifications. Current state is under
  `/root/.local/state/qqbot-training-monitor/`; future tasks require exact
  registration at launch.
- Report:
  `r3ddiff_analysis/weather_single_seed_standard_test_result_2026-07-23.md`.
- Large ignored root left uncommitted:
  `r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z/`.

## 2026-07-23: Weather closure and four-dataset evidence-matrix audit

- Re-verified the Weather standard-test root directly. Status is
  `exit_code=0`, `reason=standard_test_complete`, ended
  `2026-07-23T07:52:35Z`; `COMPLETE`, completion, manifest, metrics, checkpoint,
  validation-selection, and test-protocol identities all agree.
- Coverage is `81/81` compact test-cache shards, `10,348/10,348` queries,
  `2,587/2,587` sample parts, and `100` samples/query. Checkpoint, protocol, and
  validation-selection SHA256 values are `017574d...f3f`,
  `927532...8835`, and `51d884...b3`.
- Final Weather values are MSE `0.1937339907`, MAE `0.2415351763`, sample CRPS
  `0.1985570374`, and D3U-style CRPS_SUM `0.2631095840`. CRPS uses validation
  scales `3.0/0.5`; CRPS_SUM separately uses `1.5/0.75`.
- All related PIDs are exited, relevant locks are free, and no temporary sample
  part remains. No validation reselection, test-driven retuning, checkpoint
  retraining, CPU fallback, other seed, or resource overrun was found.
- Generated lightweight Weather metrics
  `weather_single_seed_standard_test_metrics_2026-07-23.json`, four-dataset
  evidence matrix `r3ddiff_evidence_matrix_336_192_2026-07-23.md`, and main
  baseline matrix `baseline_coverage_matrix_336_192_2026-07-23.md`.
- All four datasets have a complete 100-sample Full R3D test measurement, but
  only ETTm1/ECL retain paper-level eligibility. Weather/Traffic remain complete
  historically test-exposed non-paper-level evidence.
- ETTm1 has the only complete matched No-Retrieval full test. ECL No-Retrieval
  is q2048 only; current-flow Weather and Traffic No-Retrieval checkpoints and
  results are absent. ETTm1/ECL older flows remain usable under their existing
  labels but carry status/completion/protocol-binding and reproduction risk.
- Recomputed strict paper-level matched units: Full R3D wins `6/8=75.0%` when
  the ETTm1 internal No-Retrieval control is included. The external-only rate is
  unchanged at `4/6=66.7%`. Complete protocol-matched observations including
  non-paper-level Weather/Traffic are `8/12=66.7%` and do not alter the formal
  denominator.
- PatchTST and D3U cover all four datasets. Naive Retrieval, No-Retrieval,
  RATD, MMPD, and SimDiff do not provide full four-dataset matched probability
  coverage; published averages remain targets only. Overall paper experiment
  completeness is therefore NO-GO despite the probability win-rate gate passing.
- Selected the latest-flow Weather No-Retrieval control as the next single
  experiment. Frozen end-to-end protocol SHA256 is
  `2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5`.
  Proposed cumulative budget is four RTX 2080 Ti cards, `12 h`, `40 GiB`, seed
  `2021`, full validation and test, and `100` samples/query. Execution remains
  confirmation-gated; no training, sampling, test access, baseline download, or
  additional seed was started during this audit.

## 2026-07-23: Weather No-Retrieval end-to-end authorization and launch preparation

- The user explicitly authorized the previously frozen continuous scope:
  Weather `336→192`, No-Retrieval, seed `2021`, four RTX 2080 Ti cards,
  training → all `5,079` validation queries with `100` samples and the full
  `8×7=56` calibration grid → immutable validation freeze → all `10,348` test
  queries with `100` samples, under cumulative `12 h / 40 GiB`.
- The protocol remains byte-immutable at SHA256
  `2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5`.
  No CPU fallback, test-driven retuning, seed `2022/2023`, baseline download, or
  large-artifact relocation is authorized.
- Added guarded entry point
  `scripts/r3ddiff/run_weather_no_retrieval_end_to_end.sh`. It binds the exact
  code and protocol, reuses the complete test-free compact cache, propagates
  checkpoint/model hashes across phases, writes an immutable validation freeze
  before test access, enforces cumulative wall/output/temperature/memory/disk
  limits, and resumes only in the same canonical root.
- Generalized the existing validation and test samplers conservatively. Their
  defaults retain the historical Full R3D behavior; the new wrapper explicitly
  requires checkpoint identity `(prior_mode=zero, shrink_alpha=0,
  joint_uncert_weight=0)`. No-Retrieval uses one placeholder power `1.0` and
  labels power selection not applicable, while retaining the same 56-row
  validation calibration budget.
- Shell syntax, Python syntax, non-mutating dry-runs, protocol identity checks,
  frozen-selection synthetic checks, and the existing Weather/Traffic runner
  regression tests passed. One initial test exposed a legacy literal-hash
  interface expectation; the runner was adjusted to preserve it and the rerun
  passed. The directly relevant suite passed `64/64`. Repository-wide discovery
  also reached two pre-existing D3U import errors (`utils.durable_metrics`
  absent and `adapt_state_dict_for_model` unavailable); these are outside this
  Weather control and were not modified.
- Preparation-time resources were four idle RTX 2080 Ti cards at
  `28/28/31/28 C`, `1 MiB` used and `11,010 MiB` free per card, about `334 GiB`
  MemAvailable, and about `35 TiB` disk free. No relevant experiment process was
  active. Training/test access had not yet started at this preparation boundary.

## 2026-07-23: Weather No-Retrieval continuous launch

- Preparation code was committed as `8c7e809242ecc11c9afaf1c7e54cc2da7b92b4ae`
  with Chinese message `准备 Weather 无检索连续对照实验`.
- Run/attempt ID `20260723T090404Z` launched with `nohup setsid`; canonical root
  is
  `r3ddiff_analysis/weather_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T090404Z/`,
  outer PID is `710326`, and bootstrap log is
  `/tmp/weather_no_retrieval_end_to_end_20260723T090404Z.bootstrap.log`.
- Exact launch command supplied all five frozen acknowledgements:
  `MODE=full`, complete train/validation/test authorization, historical test
  exposure acknowledgement, `12H_40G`, protocol SHA256
  `2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5`,
  and physical GPUs `0,1,2,3`.
- Outer manifest binds the preparation Git and exact train/validation/test
  runner, sampler, selector, and scorer hashes. The nested training manifest
  confirms `variant=no_retrieval`, batch `64`, test access forbidden, and the
  existing complete compact cache root.
- At launch verification, outer runner `710326`, training runner `710377`, and
  trainer `710565` were alive. The trainer command explicitly contained
  `--prior_mode zero --shrink_alpha 0.0 --joint_uncert_weight 0.0`.
  Four-card CUDA preflight passed; sampled utilization was `10/6/7/6%`, memory
  `493/481/481/481 MiB`, temperature `34/34/37/33 C`, with no thermal
  slowdown. Test remains unopened during the active training phase.

## 2026-07-23: Weather No-Retrieval same-root training recovery

- Initial attempt `20260723T090404Z` completed epoch 1 atomically: `568` train
  batches, `80` validation batches, train loss `0.22906408`, validation loss
  `0.1180927750`, `test_access=forbidden`, and `test_loaded=0`.
- It then fail-closed at `2026-07-23T09:06:13Z` with
  `reason=resume_failed`. The cause was not CUDA, data, or model failure:
  documentation-only commit `7ea3ce8` changed Git HEAD between the controlled
  epoch and resume, so the trainer correctly rejected a generated manifest that
  differed from the immutable epoch-1 manifest.
- Durable epoch-1 identities were verified before recovery: run manifest
  `9c0298...108f`, last checkpoint `8304c4...513`, best checkpoint
  `e596ea...a6c`, and training metrics `8809f2...46f`. No file was overwritten,
  moved, deleted, or relabeled.
- Same-root recovery attempt `20260723T090826Z` was launched while the worktree
  temporarily pointed at the exact preparation commit `8c7e809`, allowing the
  trainer to verify the original immutable manifest. The branch was restored to
  `codex/worktree` after resume entered CUDA training; no code/config difference
  exists between the two commits.
- Recovery outer/training/trainer PIDs are `723289/723336/723536`. The resumed
  trainer explicitly uses `--resume` with the frozen No-Retrieval arguments and
  is active on all four GPUs. Test remains unopened.
- Completion monitoring registered exact PID identity, recovery status file, and
  canonical `COMPLETE` marker as
  `weather-no-retrieval-20260723T090404Z`; its first classification is
  `running`.

## 2026-07-23: Weather No-Retrieval training completion and transition fix

- Same-root recovery training `20260723T090826Z` ended normally at
  `2026-07-23T09:29:33Z` with `exit_code=0` and
  `reason=full_training_complete`. Validation early stopping ended at epoch
  `36`; best epoch is `31` with validation loss `0.06129900941621203`.
  Coverage is `20,448` train batches and `2,880` validation batches.
- The completed training remained test-free: the run manifest and metrics keep
  `test_access=forbidden` and `test_loaded=0`. Best checkpoint SHA256 is
  `c7658d6390fc3c9c8ee2290996075d675f1573a472d9856ac18a9ecbce2177d4`;
  it binds seed `2021` and
  `(prior_mode=zero, shrink_alpha=0, joint_uncert_weight=0)`.
- The outer recovery stopped fail-closed at `2026-07-23T09:29:45Z`, phase
  `validation`, before validation artifacts or test access. The validation
  wrapper's correct independent-launch gate requires idle GPUs below `45 C`;
  the continuous outer runner called it immediately after training while cards
  were about `47--50 C` and provided no cooldown/retry. Thus the warning was a
  phase-transition orchestration bug, not abnormal training.
- The outer runner now waits up to `900 s` for the unchanged `<45 C`, low-use,
  no-process, no-thermal-slowdown gate before both validation and frozen test.
  Waiting remains fail-closed, never falls back to CPU, and counts against the
  original experiment's manifest-based cumulative `12 h / 40 GiB` budget.
- Recovery may skip training only after checking exactly one successful
  `full_training_complete` status, train/validation-only split identity, full
  batch counts, early-stop metrics, seed and No-Retrieval arguments, model
  identity, and the exact checkpoint SHA256. Shell syntax, six focused tests,
  non-mutating dry-run, `git diff --check`, and artifact-aware workspace check
  passed. The user explicitly requested the fix and continuation; the next
  attempt will reuse the canonical root and continue from validation without
  retraining or changing the frozen protocol.

## 2026-07-23: Weather No-Retrieval validation continuation

- Transition fix commit is `9786545` with Chinese message
  `修复 Weather 连续流程阶段冷却恢复`.
- Same-root attempt `20260723T101738Z` launched under outer PID `862904` with
  the already confirmed full end-to-end acknowledgements and
  `SKIP_COMPLETED_TRAINING=1`. It retains canonical run ID
  `20260723T090404Z`, protocol SHA256
  `2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5`,
  seed `2021`, four GPUs, `100` samples/query, and the original cumulative
  `12 h / 40 GiB` limits.
- The recovery verifier accepted exactly one successful training status and
  confirmed the frozen manifest, metrics, model arguments, internal model
  identity, and checkpoint SHA256
  `c7658d6390fc3c9c8ee2290996075d675f1573a472d9856ac18a9ecbce2177d4`.
  Training was skipped rather than rerun.
- All four cards passed the unchanged phase-start gate at `28/28/30/28 C`,
  `0%` utilization, `1 MiB` used, and no thermal slowdown. Validation runner
  `863384` and sampler `863597` entered the complete `5,079 × 100` validation
  stage; no test access had occurred at this launch snapshot.
- Completion monitor registration
  `weather-no-retrieval-20260723T090404Z` was replaced to bind outer PID
  `862904`, status `end_to_end_20260723T101738Z.status`, and the canonical
  `COMPLETE` marker.

## 2026-07-23: Weather No-Retrieval outer-monitor root-cause fix

- Continuation attempt `20260723T101738Z` stopped at
  `2026-07-23T10:22:25Z` after durably preserving `779/1,270` validation
  parts and covering `3,116/5,079` queries. Test remained unopened.
- The exact terminal line was `du: cannot access ...part_00778.npz.tmp...`.
  This is an expected race between directory traversal and the sampler's
  durable `temporary write → fsync → atomic rename` sequence. GPU temperature
  reached at most `71 C` against an `80 C` cap, no thermal slowdown occurred,
  output was about `4.9 GiB` against `40 GiB`, and no model/CUDA/data/resource
  identity failed.
- The previously repaired inner validation monitor already retries `du`.
  Audit found two independent raw `du` calls in the newer outer end-to-end
  runner. Under `set -euo pipefail`, one transient nonzero pipeline status
  exited the outer shell before its intended `bad`-health handling. This
  explains why the prior inner fix did not protect the nested outer layer.
- The outer runner now centralizes output measurement, excludes uncommitted
  `*.tmp.*` paths, retries five times, and retains fail-closed behavior for
  persistent failures. Both cooldown/resource checks and active phase
  monitoring use the same helper. Outer TERM/INT/HUP now exits with status
  `143` instead of potentially recording success.
- A regression test continuously writes and atomically renames synthetic part
  files while repeatedly measuring the directory. It also asserts that no
  direct outer `output=$(du ...)` call remains. Shell syntax, all `22` focused
  Weather No-Retrieval, shared validation, and Weather standard-test tests,
  `git diff --check`, and the artifact-aware workspace check passed.
- The frozen shared validation runner was not changed: its exact hash is bound
  by the Weather wrapper and changing it would create protocol drift. Its
  historical `exit_code=0/reason=failed_closed` display under external SIGTERM
  is diagnostic-only; the authoritative outer status remains nonzero.

## 2026-07-23: Weather No-Retrieval atomic-monitor recovery

- Fix commit `7ad2447` launched same-root attempt `20260723T123751Z` under
  outer PID `951607`, validation runner `951844`, and sampler `952288`.
- It reverified checkpoint
  `c7658d6390fc3c9c8ee2290996075d675f1573a472d9856ac18a9ecbce2177d4`,
  skipped completed training, and passed the unchanged four-GPU cool/idle
  gate. No protocol, model, seed, resource cap, or test-access boundary changed.
- The sampler read-verified and skipped all `779` prior durable parts, resumed
  new writes, and reached at least `840/1,270` parts (`3,360/5,079` validation
  queries). This crosses the prior `du` race point under real asynchronous
  atomic writes; the corrected outer monitor remained active.
- Completion registration `weather-no-retrieval-20260723T090404Z` now binds
  PID `951607`, status `end_to_end_20260723T123751Z.status`, and the canonical
  `COMPLETE` marker.
- The same attempt subsequently completed all `1,270/1,270` validation parts
  and `5,079/5,079` validation queries with `100` samples/query. Its completion
  metadata retains `test_access=forbidden` and `test_loaded=0`. The workflow
  automatically launched validation-only selection and the 56-row calibration
  sweep; the test boundary remained unopened at this snapshot.

## 2026-07-23: User-authorized numeric temperature-cap removal

- The user explicitly requested no GPU temperature upper limit after being
  shown the original `<45 C` phase-start gate and `<80 C` runtime gate.
- Attempt `20260723T123751Z` was intentionally sent TERM while its validation
  selector had loaded `4,078/5,079` source rows. It ended at
  `2026-07-23T13:05:40Z` with authoritative outer `exit_code=143`, phase
  `validation`. All `1,270/1,270` validation sample parts and completion
  metadata are preserved; test remains unopened.
- Added tracked amendment
  `weather_no_retrieval_temperature_policy_amendment_2026-07-23.json`,
  SHA256 `29b0ccbb27888d3821017a8f6c8d439627f0b33f951078626db0fb4b787e815f`.
  It removes only the software numeric runtime ceiling. Temperature telemetry,
  the `<45 C` phase-start idle/exclusivity check, and fail-closed hardware
  thermal-slowdown detection remain. CPU fallback, model/data/seed, `100`
  samples/query, validation-before-test, `12 h`, and `40 GiB` remain unchanged.
- The original protocol and root runner manifest are not overwritten. Recovery
  requires explicit `ACK_NO_NUMERIC_GPU_TEMP_CAP=1` and writes an additive
  immutable record binding the amendment and effective test-runner SHA256.
- The Weather test runner now supports the acknowledged amendment while keeping
  its default `80 C` behavior for all non-amended invocations. The outer and
  test monitors skip only the numeric comparison when amended; NVML failure and
  hardware thermal slowdown still stop the run.
- Code/policy commit `e77a9de` launched amended same-root attempt
  `20260723T131040Z` under outer PID `1074796` and validation runner `1074949`.
  It verified and skipped completed training, passed the unchanged phase-start
  idle gate, and wrote an immutable run-root amendment binding
  `numeric_gpu_temperature_cap_c=none`, policy SHA256
  `29b0ccbb27888d3821017a8f6c8d439627f0b33f951078626db0fb4b787e815f`,
  and effective test-runner SHA256
  `7663aeb322ddfe00d94f5806ced22333d26d67a2a58a46687432e5ab4aa481cf`.
  It is read-verifying the complete validation cache before resuming selection;
  test remains unopened.

## 2026-07-23: Standard-test reporting policy clarification

- The user clarified that R3D-Diff should follow the conventional
  time-series-forecasting reporting rule. A result is valid standard-test
  evidence when model fitting, checkpoint/hyperparameter choice, retrieval
  selection, and probability calibration use train/validation only; the
  configuration is frozen before complete testing; and test outcomes do not
  drive retuning.
- Prior project awareness of benchmark-level metrics alone no longer
  disqualifies a result or controls paper eligibility. Reports must not
  characterize an otherwise isolated, protocol-matched standard evaluation
  using the superseded exposure terminology.
- Existing large artifacts and embedded metadata were not rewritten. Older
  restrictive fields remain only as immutable audit history. Fixed-query,
  diagnostic, incomplete, protocol-mismatched, and published-average results
  retain their separate limitations.
- Added authoritative policy
  `r3ddiff_analysis/standard_test_reporting_policy_v1.json` and explanatory
  text `r3ddiff_analysis/standard_test_reporting_policy_2026-07-23.md`.
  Updated the single-seed submission policy, `CURRENT_STATE.md`, and
  `NEXT_TASK.md` accordingly.
- The same-root Weather No-Retrieval attempt `20260723T162945Z` is recorded as
  complete: `10,348/10,348` test queries, `2,587/2,587` parts, `100`
  samples/query, MSE/MAE `0.1953742227/0.2418370366`, sample CRPS
  `0.1882700491`, and D3U-style CRPS_SUM `0.2600227709`. It used
  validation-frozen scales `(sum=3.0,residual=2.0)` and ended with
  `exit_code=0`, `reason=end_to_end_complete`.
- The old evidence-matrix denominator is superseded. The next task is a
  lightweight, no-GPU refresh of the four-dataset and baseline matrices under
  the current reporting rule.

## 2026-07-23: Four-dataset evidence refresh and Traffic protocol audit

- No training, validation sampling, full-test sampling/scoring, baseline
  download, additional seed, CUDA workload, or large-artifact mutation was
  performed.
- Bootstrap checks passed in the canonical primary worktree: clean `main`
  worktree at the start, required artifacts visible, no experiment process,
  four idle RTX 2080 Ti cards, about 333 GiB MemAvailable, and about 35 TiB
  disk free.
- Weather Full R3D was reverified at
  `weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z`:
  checkpoint `017574…f3f`, validation selection `51d884…84b3`,
  `2,587/2,587` parts, `10,348/10,348` rows, shape
  `(B,100,192,21)`, `validation_reselection=0`, and metrics
  MSE/MAE/CRPS/CRPS_SUM
  `0.193733991/0.241535176/0.198557037/0.263109584`.
- Weather No-Retrieval was reverified at
  `weather_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T090404Z`:
  final attempt `20260723T162945Z`, `exit_code=0`,
  `reason=end_to_end_complete`, checkpoint `c7658d…17d4`, validation
  selection `2ad255…3fbc`, complete `5,079`-query validation and
  `10,348`-query test, 100 samples/query, and metrics
  `0.195374223/0.241837037/0.188270049/0.260022771`.
- Full and No-Retrieval both completed the same applicable 56-row calibration
  grid over all 5,079 validation queries. Full additionally selected among
  three retrieval powers; this dimension is not applicable when retrieval
  uncertainty is identically zero.
- Weather Full wins MSE and MAE, while No-Retrieval wins sample CRPS and
  D3U-style CRPS_SUM. The two latest-flow internal probability units are both
  R3D losses.
- Traffic Full R3D was audited from checkpoint through final metrics. It has
  `3,317/3,317` test queries, `830/830` parts, 100 samples/query,
  test-free retraining, validation-only power and 56-row calibration choice,
  `validation_reselection=0`, train-only retrieval memory, no CPU fallback,
  and no protocol drift. The post-score aggregation repair reused immutable
  scores and did not resample, reselect, or retune. The old diagnostic name is
  metadata only; current-policy main-table disposition is GO.
- Refreshed legal probability units are `8/14=57.1%`; external-only matched
  units are `6/10=60.0%`. Published averages, fixed-query rows, and
  protocol-mismatched values remain outside the formal denominator.
- Main-table Full R3D rows are now GO for ETTm1, Weather, ECL, and Traffic,
  with one-seed and undercoverage disclosures. Overall baseline/ablation
  completeness remains NO-GO because the all-unit 60% target is missed and
  primary baseline coverage is incomplete.
- The next unique experiment is Traffic latest-flow No-Retrieval. Frozen
  protocol SHA256 is
  `532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d`.
  The prepared end-to-end budget is four RTX 2080 Ti cards, seed 2021,
  32--40 h expected / 48 h hard, 300--325 GiB expected / 400 GiB hard,
  full 1,565-query validation with 56-row calibration, then frozen
  3,317-query test, both at 100 samples/query. No numeric temperature ceiling
  is set; telemetry remains active and hardware thermal slowdown fails closed.
  Execution remains confirmation-gated and has not started.

## 2026-07-23: Traffic latest-flow No-Retrieval continuous run started

- The user explicitly confirmed protocol SHA256
  `532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d`,
  four RTX 2080 Ti cards, `48 h / 400 GiB` hard limits, the frozen test-access
  boundary, same-root recovery, and all fail-closed conditions.
- Added the Traffic-specific continuous runner and No-Retrieval validation
  wrapper. The generic Traffic trainer gained a protocol-controlled option to
  omit the numeric runtime temperature comparison while retaining telemetry,
  phase-start idle checks, NVML failure detection, free-memory checks, and
  hardware thermal-slowdown fail-closed behavior.
- Shell syntax, Git whitespace, dry-run/non-mutation, identity, validation
  schema, freeze-before-test, temperature-policy, and existing Traffic runner
  regression checks passed (`14/14`). Implementation commit is `891961b`.
- Start preflight passed exact protocol and reusable compact-cache identities
  (`6c108575…68f43`, manifest `cd69019d…6a73`), clean Git, workspace artifacts,
  four idle RTX 2080 Ti cards at `27--30 C`, approximately `333 GiB`
  MemAvailable, and approximately `35 TiB` disk free.
- Canonical run `20260723T231750Z` is running at
  `r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T231750Z/`
  under outer PID `1617953`. It is in the controlled first training epoch;
  test access remains forbidden and no validation/test sample artifact exists.
  Completion-monitor job `traffic-no-retrieval-20260723T231750Z` is bound to
  the exact PID, command, status file, and `COMPLETE` marker.

## 2026-07-24: Traffic calibration flow intentionally stopped before test

- The user stated that the training/evaluation flow has changed: validation
  tuning/calibration is to be removed and evaluation should use raw-to-raw
  metrics. The user then explicitly confirmed stopping the currently running
  script.
- Before stopping, training had completed normally after 12 epochs with
  validation early stopping. Best epoch was 7, best validation loss was
  `0.763455665301972`, checkpoint SHA256 was
  `3d19a48ebf6e15ae1600050cae824dd2250dcab4e824933d3b9d054092637003`,
  and model SHA256 was
  `b674ea53e0145a81fc4a748194c78ca978b7876c391fcb849e9dad28fe0d754d`.
- Validation sampling had completed all `1,565/1,565` queries in `392/392`
  parts with 100 samples/query and `test_loaded=0`. The selector was actively
  computing the 56-row calibration grid but had not written
  `validation_selection.json` or `validation_freeze.json`.
- After exact PID/command verification, outer PID `1617953` received `TERM`.
  The authoritative outer status is `exit_code=143`,
  `reason=failed_closed`, `phase=validation`, ended
  `2026-07-24T02:59:39Z`. Selector and all related child/log processes exited,
  all GPUs are free, and the completion monitor reported the expected failed
  terminal outcome.
- Traffic test was never opened; no test directory, sample part, score,
  metrics, or completion marker exists. Approximately `100 GiB` of training
  and complete validation-sample artifacts remain preserved and were not
  moved, deleted, compressed, or overwritten.
- The new raw-to-raw direction is not yet an immutable protocol and conflicts
  with the still-current equal validation/calibration requirements in
  `AGENTS.md` and the single-seed policy. No new test execution is authorized
  until raw scales, checkpoint compatibility, Full R3D/No-Retrieval fairness,
  metrics, resources, and test boundaries are explicitly frozen.

## 2026-07-24: Primary protocol changed to raw-to-raw

- User authority: directly update the relevant memory, training-flow,
  reporting, audit, and manuscript files so the primary evaluation is
  raw-to-raw.
- Added `raw_to_raw_reporting_policy_v1.json` and
  `raw_to_raw_training_and_evaluation_flow_v1.md`. Formal scoring fixes
  `(sum_scale,residual_scale)=(1.0,1.0)` and uses one 100-sample ensemble for
  MSE, MAE, sample CRPS, D3U-style CRPS_SUM, and PICP90.
- Checkpoint/model/retrieval selection remains train/validation-only and
  frozen before test. No-Retrieval may skip full probabilistic validation when
  it has no probability hyperparameter to select. Post-hoc and metric-specific
  calibration are supplementary only and cannot enter the main table or 60%
  comparison-unit denominator.
- Historical protocols, calibrated reports, checkpoints, samples, and caches
  remain immutable. Existing training is not invalidated; identity-matched raw
  samples may be rescored without retraining.
- The comparison registry now records evaluation mode, and the audit requires
  raw on both sides. Weather Full raw is
  MSE/MAE/CRPS/CRPS_SUM
  `0.193733991/0.241535176/0.203011757/0.272355831`; Traffic Full raw is
  `0.405703105/0.272876174/0.331732555/0.155666291`.
- The superseded calibrated-vs-raw rate `8/14=57.1%` is no longer formal.
  Current registered raw-to-raw D3U comparisons are `2/4=50.0%`: R3D loses
  CRPS and wins CRPS_SUM on both Weather and Traffic. ETTm1/ECL raw rescoring
  remains pending, so overall evidence is NO-GO.
- Updated the manuscript to report raw-only primary results and remove the
  former calibrated ETTm1/ECL superiority claims. No new training, sampling,
  test access, artifact mutation, or long computation occurred.
- Lightweight validation commands:
  `.venv/bin/python tools/audit_r3ddiff_comparison_units.py` and
  `.venv/bin/python -m unittest tests.test_audit_r3ddiff_comparison_units -v`;
  both completed successfully (`2/2` tests).
- Traffic No-Retrieval run `20260723T231750Z` remains stopped before test.
  Its approximately `100 GiB` ignored checkpoint/validation artifacts are
  preserved; a new immutable raw-test protocol and explicit authorization are
  still required before full Traffic test sampling.

## 2026-07-24: Cached Full R3D raw-to-raw migration completed

- At the user's direction to continue, reused only the existing immutable
  complete-test Full R3D sample-part caches. No training, sample generation,
  calibration, new test-target access, GPU work, or large-artifact rewrite
  occurred.
- Extended `tools/verify_r3ddiff_full_parts.py` so a standalone cached score
  can omit a historical primary-score comparison, while enforcing checkpoint
  SHA256 and recording a content hash for every sample part. Existing
  comparison behavior remains available.
- ETTm1 verification passed `89/89` contiguous parts,
  `11,329/11,329` queries, shape `(B,100,192,7)`, checkpoint SHA256
  `27180cd4...0a49`, and exact target/backbone order against authoritative
  memory. Raw MSE/MAE/CRPS/CRPS_SUM/PICP90 are
  `0.330447380/0.367873332/0.292549904/0.544464730/0.876082`.
- ECL verification passed `317/317` contiguous parts, `5,069/5,069`
  queries, shape `(B,100,192,321)`, checkpoint SHA256
  `21af4b59...a0c0`, and exact target/backbone order. Raw
  MSE/MAE/CRPS/CRPS_SUM/PICP90 are
  `0.147320531/0.241160422/0.279625271/0.138548902/0.980318`.
- Both point forecasts pass the frozen 1% MSE/MAE non-regression gate. The
  tracked provenance is in
  `ettm1_full_r3d_raw_metrics_2026-07-24.json` and
  `ecl_full_r3d_raw_metrics_2026-07-24.json`; ignored resumable verification
  summaries remain beside the source caches.
- Refreshed the four-dataset registry, JSON/Markdown comparison audit,
  readiness table, and manuscript main table. Against raw D3U on all four
  datasets and raw MMPD on ETTm1, Full R3D wins all five CRPS_SUM units and
  loses all five marginal CRPS units: `5/10=50.0%`, so the 60% gate is
  **NO-GO**.
- The result is materially negative for raw marginal calibration: ECL changes
  from historical calibrated CRPS/PICP90 `0.185989/0.739346` to raw
  `0.279625/0.980318`. Historical calibrated artifacts remain unchanged and
  supplementary only.
- Lightweight verification:
  `.venv/bin/python -m unittest tests.test_verify_r3ddiff_full_parts
  tests.test_score_cached_r3ddiff_samples` (`11/11`) and
  `.venv/bin/python tools/audit_r3ddiff_comparison_units.py`.

## 2026-07-24: Cached No-Retrieval raw migration completed

- Reused the existing complete ETTm1 and Weather No-Retrieval test sample
  caches only. No training, resampling, calibration, new test access, GPU
  execution, or large-artifact rewrite occurred.
- ETTm1 passed `89/89` parts and `11,329/11,329` queries with exact
  checkpoint, shape, per-part sample hash, and archive `y`/`mu` order.
  Raw MSE/MAE/CRPS/CRPS_SUM/PICP90 are
  `0.330878196/0.368404809/0.301584099/0.602948335/0.542407`.
- Weather initially failed closed because its part target did not have the
  exact hash of directly stored archive `y`. Read-only diagnosis showed that
  the parts exactly store `float32(mu+residual)`, as frozen by the compact
  cache, while direct `y` differs only by a maximum `1.1920929e-7` due to
  float32 addition order. The verifier gained an explicit
  `--memory_target_source mu_plus_residual` mode; exact matching then passed
  all `2,587/2,587` parts and `10,348/10,348` queries.
- Weather raw MSE/MAE/CRPS/CRPS_SUM/PICP90 are
  `0.195374223/0.241837037/0.203363161/0.289229211/0.478214`.
  Independent metrics reproduce the historical raw score within `2.4e-8`.
- Full R3D beats raw No-Retrieval on both CRPS and CRPS_SUM for ETTm1 and
  Weather. Registering these four internal units changes the strict
  all-baseline rate from `5/10=50.0%` to `9/14=64.3%`, passing the 60%
  threshold. External-only remains `5/10=50.0%`; ECL/Traffic raw
  No-Retrieval and matched SimDiff/RATD remain incomplete.
- Tracked provenance:
  `ettm1_no_retrieval_raw_metrics_2026-07-24.json`,
  `weather_no_retrieval_raw_metrics_2026-07-24.json`, and
  `cached_no_retrieval_raw_migration_2026-07-24.md`.
- Validation passed:
  `.venv/bin/python -m unittest tests.test_verify_r3ddiff_full_parts
  tests.test_score_cached_r3ddiff_samples
  tests.test_audit_r3ddiff_comparison_units` (`14/14`), JSON parsing,
  workspace artifact check, Git whitespace, and static TeX
  brace/reference/citation checks over 17 files. No PDF was rendered.

## 2026-07-24: Traffic No-Retrieval direct raw-test launch package frozen

- Completed the confirmation-gated preparation stage only. The Traffic test
  archive was not opened, no output root was created, and no long CPU/GPU
  process, sampling, scoring, training, calibration, or artifact relocation
  occurred.
- Audited the stopped run `20260723T231750Z`. Its preserved best checkpoint
  SHA256 is `3d19a48e...7003`, embedded model SHA256 is
  `b674ea53...754d`, and its configuration is Traffic `336 -> 192`, seed
  `2021`, zero prior, shrink alpha `0`, and joint uncertainty weight `0`.
  The complete reused compact-cache identity is `6c108575...8f43`, manifest
  SHA256 `cd69019d...f6a73`, with `test_loaded=0`.
- Froze `traffic_no_retrieval_raw_test_protocol_v1.json`, SHA256
  `ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c`.
  It fixes noise power `1`, raw scales `(1,1)`, 100 samples, 20 steps, seed
  2021, all 3,317 ordered test queries, and same-ensemble MSE, MAE, sample
  CRPS, D3U-style CRPS_SUM, and PICP90. Validation calibration/sweep and
  test-driven changes are forbidden.
- Added a raw compatibility contract with no validation value, no calibration
  grid, and zero validation queries used for metric selection. Its two
  identity rows are both predeclared `(1,1)`; it allows reuse of the verified
  generic sampler/scorer without treating validation as a selector.
- Added a dedicated fail-closed runner with exact checkpoint/cache/archive/
  code/protocol bindings, a clean-worktree gate, four-device CUDA/no-CPU
  checks, atomic immutable parts, same-root recovery, attempt-specific
  PID/log/status/monitor files, global GPU locking, and five-second resource
  monitoring.
- Matching completed Traffic sampling measured about `15 h 9 m` and `208
  GiB`. The new expectation is `14--17 h` and `208--220 GiB`; the frozen hard
  limits are four exclusive RTX 2080 Ti cards, `24 h`, and `240 GiB`. Start
  gates are `200 GiB` MemAvailable and `320 GiB` disk free; runtime floors are
  `64 GiB` each, with an `83 C` temperature cap and thermal-slowdown stop.
- Read-only resource preflight found four idle RTX 2080 Ti cards at `28--31
  C`, about `333 GiB` MemAvailable, and about `35 TiB` free disk.
- Bash syntax, JSON parsing, non-mutating dry-run, raw-contract compatibility,
  workspace/artifact validation, and Git whitespace passed. Related raw and
  historical Traffic/Weather test suites passed `37/37`.
- The exact launch command and required confirmation statement are in
  `traffic_no_retrieval_raw_test_launch_package_2026-07-24.md`. The next
  action is immediate launch only after the user confirms the new protocol
  SHA and its resource/test-access boundary.

## 2026-07-24: Traffic No-Retrieval direct raw full-test started

- The user explicitly confirmed protocol SHA256
  `ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c`,
  four exclusive RTX 2080 Ti cards, `24 h` / `240 GiB` hard limits, test
  access, same-root recovery, and the frozen stop conditions.
- Started canonical run `20260724T043008Z` from launch implementation commit
  `05cc33eb30cf0281b0396dc5d68b148a089b2eb3`. Root:
  `r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_raw_test/seed_2021/20260724T043008Z/`.
  Outer PID is `2250014`; initial sampler PID is `2250249`.
- A first plain `nohup` launcher PID was reaped by the command session before
  it created any canonical output, opened test, or used CUDA. The exact same
  frozen run ID and command were then detached successfully with an
  independent session; this caused no partial artifact or protocol change.
- The successful runner passed the clean-worktree, protocol/contract,
  checkpoint/model, train-only cache, source archive, implementation,
  workspace, four-device CUDA, GPU idle/cool, memory, and disk gates. Its
  immutable manifest binds Git `05cc33e`, checkpoint `3d19a48e...7003`,
  model `b674ea53...754d`, raw `(1,1)`, power `1`, seed `2021`, 100 samples,
  20 steps, 3,317 queries, and expected 830 parts.
- At `2026-07-24T04:30:57Z`, phase `test_cache_and_sampling` was active.
  GPU temperatures were `29/29/31/29 C`, used memory `3 MiB` each while the
  CPU-side cache builder initialized, utilization `0%`, and thermal slowdown
  inactive. MemAvailable was `349,044,004 KiB`; disk free was
  `36,890,755,072 KiB`. No fail-closed status existed.
- Normal transition into four-GPU sampling and then raw scoring remains
  continuously authorized. The runner must stop on the frozen hardware,
  identity, leakage, configuration, `24 h`, `240 GiB`, memory, or disk
  conditions.

## 2026-07-24: ICASSP manuscript revised for four-dataset raw evidence

- Completed a paper-only revision while the separately authorized Traffic
  No-Retrieval raw-test run remained active. No experiment code, frozen
  protocol/configuration, checkpoint, sample part, cache, or other bound
  artifact was modified.
- Rewrote the abstract to 151 words and aligned the claims with the
  authoritative raw-to-raw evidence: Full R3D is complete on ETTm1, Weather,
  ECL, and Traffic; the available all-baseline registry is `9/14=64.3%`;
  external-only evidence is `5/10=50.0%`; the recurring gain is on
  CRPS_SUM while marginal CRPS remains weaker than matched external methods.
- Added the raw ETTm1 and Weather No-Retrieval rows to the main table and
  retained ECL/Traffic No-Retrieval as unavailable pending complete raw
  evidence.
- Expanded the configuration table to all four datasets. Corrected the method
  text to disclose dataset-specific hidden sizes/layer counts, shrink modes,
  common-head usage, training budgets, and raw `(1,1)` evaluation scales.
- Added RAFT to related work and the bibliography as a deterministic
  retrieval-augmented point forecaster. It is not counted as a CRPS or
  CRPS_SUM comparison unit; a matched point-forecast RAFT row remains future
  work.
- Revised the architecture-figure caption so that direct raw sampling is the
  primary evaluation path, validation-only calibration is optional
  supplementary analysis, and OOF reliability is diagnostic only.
- Added all four split sizes, pair budgets, the single-seed limitation,
  protocol-exposure disclosure, and the currently missing matched baselines
  to the experiment section and author checklist.
- Static verification passed over 17 TeX sources: balanced braces, valid
  active inputs/graphics, complete references/citations, authoritative metric
  transcription, 151-word abstract, raw-to-raw table labeling, and
  `git diff --check`. Per user instruction, no LaTeX compilation or PDF
  rendering was performed.
- At the read-only `2026-07-24T05:25:35Z` snapshot, Traffic No-Retrieval outer
  PID `2250014` and sampler PID `2250249` remained active; the cache manifest
  was `building` with shards `0--2` and `384/3317` represented queries, with
  no failure or completion status.

## 2026-07-24: ICASSP manuscript compiled and layout-checked

- Installed the system LaTeX build dependencies because the workspace had no
  LaTeX engine: `latexmk`, TeX Live LaTeX base/recommended/extra packages,
  recommended fonts, and `poppler-utils`. The first package download exposed
  stale Ubuntu indices and returned 404 for six TeX binary packages; after
  `apt-get update`, the same installation completed normally.
- Built from `paper/icassp2027_r3ddiff/` with
  `latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error
  -outdir=build main.tex`, including BibTeX and the required repeated
  pdfLaTeX passes.
- Split the reliability-map display across two lines and rephrased the
  dataset-count and dense result sentences without changing claims or
  numbers. This removed all three initial overfull-box warnings.
- Final output is `paper/icassp2027_r3ddiff/build/main.pdf`: five pages,
  Letter size, `1,301,205` bytes, SHA256
  `df80736049ec0673dbb14ee6144aabe1dac5b7f46b30723e65c7ab22e283998a`.
  No fatal error, undefined citation/reference, multiply defined label, or
  overfull box remains. One harmless underfull bibliography line remains.
- Extracted text and rasterized all five pages for inspection. The
  architecture figure, equations, tables, bibliography, and page geometry
  render correctly. Author/affiliation, funding, dataset-license, conflict,
  and final conference wording placeholders remain unresolved because their
  factual values are unavailable.
- Compilation did not modify experiment code or artifacts. At
  `2026-07-24T06:19:43Z`, the separate Traffic No-Retrieval run remained
  active under PIDs `2250014/2250249`, with compact-cache shards `0--8`,
  `1152/3317` represented queries, and no failure/completion status.

## 2026-07-24：主 baseline 从 MMPD 切换为 NsDiff，并保留事后变更审计

### 用户决策与证据边界

- 用户明确要求放弃 MMPD，并选择 NsDiff 作为当前论文的主 baseline。
- 该决策发生在 MMPD 结果已经可见之后，因此不能把新 baseline 集合下的胜率描述成预注册或预定义门槛的通过，也不能删除既有 MMPD 证据。
- 当前处理方式：
  - MMPD 从论文正文、主结果表、当前正式 baseline 分母中移除；
  - MMPD 原始记录继续保留在 comparison-unit registry 中，标记为 `historical_external / historical_excluded`，仅用于可追溯审计；
  - NsDiff 加入当前 baseline 集合，但在完成冻结协议下的 raw 100-sample 同协议评估前，不计为已完成 comparison unit。

### NsDiff 适配性核查

- 官方论文：NsDiff, *Non-stationary Diffusion for Probabilistic Time Series Forecasting*, ICML 2025 Spotlight。
- 官方方法以条件均值/方差估计器与 uncertainty-aware noise schedule 处理非平稳概率预测，与 R3D-Diff 的概率预测任务和 diffusion 路线直接相关，作为方法级 baseline 比以损失函数为主要关联点的 MMPD 更容易形成清晰、公平的比较。
- 本地官方仓库：`/root/coding/NsDiff`，提交 `dd7b97a`，工作树干净。
- 仓库支持 100-sample 输出以及 CRPS/CRPSsum 指标，但现成脚本主要覆盖 ETTm1/ETTh；尚无冻结四数据集、`seq_len=336`、`pred_len=192`、raw 100-sample 的完整同协议结果。
- 本阶段没有下载、训练或测试 NsDiff；后续必须先完成协议适配和 validation-only 配置冻结，才能进入正式表格。

### Comparison-unit 与论文修改

- `AGENTS.md` 当前主 baseline 改为 D3U、RATD、NsDiff、SimDiff，并加入“结果可见后变更 baseline”不得追溯制造门槛通过的约束。
- `comparison_units_192_inputs.json` 新增 baseline policy 元数据；MMPD 行保留为历史排除项；NsDiff 登记为当前缺失 baseline。
- 审计工具支持 `historical_excluded`，并将汇总列改为中性的 `Rate >= 60%`。
- 新增单元测试，验证历史排除行可见但不进入正式完成单元。
- 当前所选集合的结果为：
  - 全部已完成 raw comparison units：`8/12 = 66.7%`，仅作事后变更后的描述性统计；
  - 外部 D3U-only comparison units：`4/8 = 50.0%`；
  - 含历史 MMPD 的原始登记审计仍为 `9/14`，外部为 `5/10`，不被删除或覆写。
- 论文 abstract、related work、experiments、conclusion、主表、参考文献和 author checklist 已同步：
  - 删除当前正文和主表中的 MMPD；
  - 引入 NsDiff 官方 ICML 2025 引用；
  - 明示 NsDiff 尚待 protocol-matched raw evaluation；
  - 删除“已通过预定义 60% gate”或广义外部优越性表述。
- 模型结构图固定在第二页顶部，Method 紧随其后。

### 验证与编译

- 审计命令：
  - `.venv/bin/python tools/audit_r3ddiff_comparison_units.py`
- 单元测试：
  - `.venv/bin/python -m unittest tests.test_audit_r3ddiff_comparison_units`
  - 结果：`3/3` 通过。
- LaTeX：
  - `latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex`
  - 输出：5 页 Letter，无 fatal、undefined reference/citation 或 overfull warning；仅有 underfull warning。
  - PDF：`paper/icassp2027_r3ddiff/build/main.pdf`
  - 大小：`1,300,902` bytes
  - SHA256：`304a41f5aafb275c603c635127613fc5954df7710f5f84cdd2481e75116e37be`

### Traffic No-Retrieval fail-closed 事实

- 在本阶段只读核查中发现 Traffic No-Retrieval raw full-test 已于 `2026-07-24T06:21:38Z` fail-closed：
  - `exit_code=86`
  - `reason=failed_closed`
  - `phase=test_cache_and_sampling`
  - GPU 监控最终报错：`Failed to initialize NVML: Unknown Error`
- 当前 `nvidia-smi` 同样返回 `Failed to initialize NVML: Unknown Error`。
- 已保留 compact-cache shards `0--8`，共 `9` 个 shard、`1152/3317` queries；manifest 仍为 building，尚无 sample parts、completion marker 或正式 metrics。
- 未进行 CPU fallback、自动重启、产物移动或协议修改。根据 CUDA/NVML 异常安全边界，恢复运行必须等待 GPU 健康恢复并取得用户明确确认。

## 2026-07-24：冻结包含 2026 方法的最终 baseline 结构

### 用户选择

- 用户要求将讨论后的 baseline 组合写入项目长期记忆。
- 概率主表冻结为：D3U、NsDiff、RATD、TEDM。
- 内部控制/消融冻结为：PatchTST、Naive Retrieval、Residual Diffusion without Retrieval。
- 点预测补充表冻结为：RAFT、SimDiff、SARAF。
- R3D-Diff 是待比较的本文方法。

### 角色与公平性边界

- TEDM 是所选的 ICLR 2026 概率 diffusion baseline，用于提供 2026 年方法覆盖。
- D3U、NsDiff、RATD 和 TEDM 只有在统一 `336→192`、raw 100 samples、同 split、同 sample CRPS/CRPS_SUM 实现下完成评估后，才能进入概率主表和 comparison-unit 分母。
- RAFT、SimDiff 和 SARAF 当前按点预测方法处理，只进入 MSE/MAE 补充表；不得因能够产生多个输出就自动把这些输出解释成同协议概率样本。
- PatchTST、Naive Retrieval 和 No-Retrieval 是内部证据，与外部方法分开汇总。
- MMPD 继续保留为 `historical_excluded` 审计证据，不恢复到当前论文组合。
- 该组合是在已有结果可见后冻结的，因此未来总体胜率只能作为描述性统计，不能追溯声称为预注册门槛。

### 本阶段边界

- 本阶段只修改长期记忆、当前状态、下一阶段边界和实验日志。
- 未下载 TEDM/SARAF，未修改现有外部 baseline 仓库，未训练、采样、评分或访问新的 test。
- 当前唯一执行目标仍是等待 NVML/CUDA 恢复和用户确认后，同根恢复 Traffic No-Retrieval raw full-test；baseline 执行继续禁止。

## 2026-07-24：删除未采用的备选 baseline 列表

- 用户确认不需要此前列出的“近三年备选 baseline”，该段容易被误解为后续仍计划运行更多方法。
- 从 `AGENTS.md` 删除 TMDM、TSDiff、mr-Diff、Diffusion-TS、ARMD、MA-TSD、CN-Diff、TimeBridge、RDIT 和 MiDDiR 的候选列表及启用条件。
- 当前 baseline 范围只包含已经冻结的组合：概率主表 D3U/NsDiff/RATD/TEDM，内部控制 PatchTST/Naive Retrieval/No-Retrieval，点预测补充 RAFT/SimDiff/SARAF，以及本文方法 R3D-Diff。
- 其他方法不再规划；只有用户今后明确修改 `AGENTS.md` 才能改变范围，不能根据已有 test 结果临时增删。
- 本阶段没有修改论文结果、comparison-unit registry、模型代码或外部仓库，也没有启动任何实验或 test access。

## 2026-07-24：将仓库入口清理为 R3D-Diff 论文仓库

### 清理范围

- 用户要求移除原 fork 框架的介绍和通用训练脚本，同时保留未来可能复用的模型结构。
- 删除上游 `scripts/long_term_forecast/` 下 161 个通用 benchmark
  shell/说明文件；完整保留 `scripts/r3ddiff/`。
- 删除仍专用于 TSLib 的 `README_zh.md`、`CONTRIBUTING.md`、
  `Dockerfile` 和 `docker-compose.yml`。
- 将根 `README.md` 重写为 R3D-Diff 项目说明，记录研究动机、目录结构、
  冻结评估原则、环境入口、数据安全边界和上游致谢。
- 将 `pyproject.toml` 中的项目名由 `time-series-library` 改为
  `r3d-diff`，并补全项目描述；本地忽略的 `uv.lock` 不纳入版本控制。

### 保留边界

- 保留全部 `models/`、`layers/`、`data_provider/`、`exp/`、`utils/`
  和 `run.py`，确保已有 backbone 与训练基础设施继续可用。
- 保留 `third_party/` baseline、R3D-Diff 论文/分析/工具/测试，以及所有
  大型 checkpoint、memory bank、sample cache 和运行产物。
- 保留原 THUML MIT `LICENSE` 和 README 中的派生代码致谢，满足复用源码
  时的版权与许可证要求。
- 本阶段未训练、采样、评分、访问 test、恢复 Traffic 任务或改动任何大型
  产物。

### 验证

- `git diff --check` 通过。
- `.venv/bin/python -m unittest tests.test_check_r3ddiff_workspace`：
  `3/3` 通过。
- Git 跟踪断言确认 `scripts/long_term_forecast/` 已无文件，同时
  `scripts/r3ddiff/` 和 `models/` 仍保留；新 README 中不存在已删除入口的
  残留引用。
- `.venv/bin/python tools/check_r3ddiff_workspace.py` 通过，主工作树和三个
  critical artifact roots 均保持可见。
- 下一单一目标仍为等待 NVML/CUDA 恢复及用户明确确认后，同根恢复
  Traffic No-Retrieval raw full-test。

## 2026-07-24：同根恢复 Traffic No-Retrieval raw full-test

- 用户明确要求在显卡问题恢复后快速续跑，不重复此前完整审计，并授权同根
  恢复。
- 仅执行最小恢复门：原 attempt status 仍为 `exit_code=86`、
  `reason=failed_closed`、`phase=test_cache_and_sampling`；旧进程均已退出。
  NVML 当前可见四张空闲 RTX 2080 Ti，温度 `28--31 C`、显存 `1 MiB`、
  利用率 `0%`、无 thermal slowdown；PyTorch 四卡 CUDA 检查通过。
- 使用原 canonical run `20260724T043008Z` 和新 attempt
  `20260724T075939Z` 启动同一冻结 runner。外层 PID `16218`，当前
  sampler/cache PID `16369`，阶段 `test_cache_and_sampling`，status 为
  running。
- 原 compact test cache 的 `test-00000.npz` 至 `test-00008.npz` 九个
  immutable shard 保持原位，由 runner 校验并复用；没有新建替代实验根、
  CPU fallback、协议修改、训练、validation、calibration、产物移动或删除。
- 协议 SHA256 仍为
  `ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c`，
  raw `(1,1)`、100 samples、20 steps、seed 2021 和全部 3,317 queries
  均未改变。

## 2026-07-24：Traffic No-Retrieval direct raw full-test 完成

- 同根 recovery attempt `20260724T075939Z` 于 `15:53:08Z` 正常结束，
  `exit_code=0`、`reason=raw_test_complete`；所有相关进程已退出。
- 完整覆盖 `26/26` compact-cache shards、`3,317/3,317` ordered queries、
  `830/830` immutable parts 和每 query 100 samples。`completion.json`、
  `test_metrics.json` 与 `COMPLETE` 均存在且身份闭合。
- 协议/模型/checkpoint 未改变，raw scales 为 `(1,1)`，power `1`，
  20 steps，seed 2021，`validation_reselection=0`，未执行 calibration、
  test-driven 修改或 CPU fallback。
- Raw MSE/MAE/sample CRPS/CRPS_SUM/PICP90 为
  `0.408751869/0.276137619/0.279766578/0.160700884/0.945636`；点指标相对
  PatchTST 基本相同并通过 1% non-regression gate。
- 与 Traffic Full R3D raw `0.331732555/0.155666291` 比较时，Full R3D
  输 marginal CRPS、赢 CRPS_SUM，因此该内部控制为 `1/2` mixed result。
- 注册该行后，当前完整 matched 描述性汇总为 `9/14=64.3%`；外部 D3U
  仍为 `4/8=50.0%`。项目不使用固定胜率通过门槛。
- 更新 comparison registry/audit、主表和论文叙述；Traffic 表新增
  No-Retrieval 行。大型产物约 `225 GiB`，保留在 canonical root，不提交。
- 结果与审计相关单元测试 `8/8` 通过，独立 completion 核验确认
  `26` shards、`830` parts、`3,317` queries 和 point gate。JSON 与 Git
  whitespace 检查通过。
- 尝试按既有命令重编译论文时，当前环境已不再提供 `latexmk`、
  `pdflatex` 或 `bibtex`；未自行安装软件或使用远程编译。现存 PDF
  SHA256 `304a41f5...e37be` 是加入 Traffic No-Retrieval 行之前的旧版，
  不得作为当前论文。下一单一目标是恢复现有 TeX toolchain 后本地重编译
  并验证新 PDF。

## 2026-07-24：取消固定 probability-unit 胜率目标

- 用户明确放弃使用 Codex goal 模式和固定 `60%` probability comparison-unit
  通过门槛，后续将持续优化 R3D-Diff，目标是稳健、可解释地超过尽可能多的
  baseline，而不是围绕单一固定阈值做阶段验收。
- `AGENTS.md` 保留 comparison unit 定义
  `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`，但删除
  “至少 60% 胜出”的预定义目标，并将 calibration 排除范围改写为
  raw-to-raw comparison-unit 汇总。
- `CURRENT_STATE.md` 和 raw-to-raw 训练评估流程同步改写当前权威描述：
  未来 aggregate rates 只作为描述性统计，不构成预注册或 goal-style
  pass/fail gate。
- 历史审计文件中的旧胜率与旧 gate 记录保留为 provenance；本阶段没有训练、
  采样、评分、test access、baseline 下载或大型产物改动。

## 2026-07-24：从当前长期规则移除 MMPD 痕迹

- 用户指出既然当前 baseline 已经修改，就不要在 `AGENTS.md` 继续保留
  MMPD 相关痕迹。
- 从 `AGENTS.md` 的 Baseline 范围删除 MMPD 历史说明；长期规则现在只记录
  当前冻结组合 D3U/NsDiff/RATD/TEDM、PatchTST/Naive Retrieval/No-Retrieval、
  RAFT/SimDiff/SARAF 和 R3D-Diff。
- `CURRENT_STATE.md` 当前阶段段落也去掉 MMPD 替换过程的点名描述，只保留
  “旧 excluded baselines 仅在历史审计记录中”的概括，避免新 task 从当前状态
  误读出 MMPD 仍是活跃 baseline。
- 历史日志和旧审计文件中的 MMPD 记录保留为 provenance；本阶段没有训练、
  采样、评分、test access、baseline 下载或大型产物改动。

## 2026-07-24：论文工作改为仅按用户明确指令执行

- 用户明确要求：只有用户安排编写论文时才处理论文，不得在实验完成后主动
  编写、同步或重编译论文。
- `AGENTS.md` 新增长期论文写作边界：当前 task 没有明确论文指令时，不得
  修改或编译 `paper/` 下的正文、表格、图片、参考文献或 PDF。
- `CURRENT_STATE.md` 将缺失 TeX toolchain 和旧 PDF 保留为信息性状态，
  不再把 PDF 重建视为待自动执行事项。
- `NEXT_TASK.md` 从主动重建论文 PDF 改为 matched NsDiff 可行性与协议包；
  该记录本身不授权下载、训练、采样、test access 或论文工作。
- 同步修正当前状态中两处已过时的内部控制描述：Weather Full R3D 对 raw
  No-Retrieval 赢两个概率指标；Traffic raw No-Retrieval full test 已完成且
  对 Full R3D 呈 CRPS/CRPS_SUM 一负一胜。
- 本阶段只修改规则和轻量记忆文件；未修改 `paper/`，未运行实验，未访问
  test，未移动或删除大型产物。

## 2026-07-24：matched NsDiff baseline 可行性审计与冻结协议设计

### 启动核查

- 按 `AGENTS.md` 顺序读取了 `AGENTS.md`、
  `r3ddiff_analysis/CURRENT_STATE.md`、
  `r3ddiff_analysis/NEXT_TASK.md` 和
  `r3ddiff_analysis/WORKSPACE_POLICY.md`。
- `git status --short --branch` 显示当前在 `main`，领先 `origin/main`
  6 个提交；开始编辑前工作树干净。
- 最近 5 个提交为：
  - `8db7994` 记录论文仅按明确指令处理的边界
  - `de4da59` 完成 Traffic 无检索原始测试结果登记
  - `f264d09` 移除当前基线中的 MMPD 痕迹
  - `453ffb5` 取消固定概率胜率目标
  - `53ca45e` 记录 Traffic 原始测试同根恢复
- `.venv/bin/python tools/check_r3ddiff_workspace.py` 通过，确认当前路径是
  primary worktree，能看见 `r3ddiff_memory/`、`checkpoints/` 和关键
  ECL sample cache。

### 本地 NsDiff 身份与可用产物

- 本仓库内只发现 NsDiff 论文 PDF、历史记录和 comparison registry 缺口；
  没有 vendored NsDiff 源码。
- 本地官方源码位于 `/root/coding/NsDiff`，`git status` 干净，当前提交
  `dd7b97a`，最近提交说明为 `MSE/MAE Table 6`。
- `/root/coding/NsDiff/README.md` 表明这是
  *Non-stationary Diffusion For Probabilistic Time Series Forecasting* 的
  official repo，并提示脚本会自动下载数据；本阶段未运行这些脚本。
- 浅层只读检查未发现本地 NsDiff 数据、checkpoint、result、raw sample 或
  metrics cache。R3D 项目 `.venv` 中不能 import `torch_timeseries`，因此
  不安装依赖时无法实例化 NsDiff 数据层或跑 smoke。

### 冻结协议适配结论

- 代码层面支持：
  - `windows` 对应 `seq_len`，可设为 `336`；
  - `pred_len` 是运行参数，可设为 `192`；
  - 模型参数固定 `features='M'`，使用 `dataset.num_features` 作为
    `enc_in/dec_in/c_out`；
  - 默认 `diffusion_steps=20`；
  - `configs/nsdiff.yml` 中 `testing.n_z_samples=100`；
  - `_process_val_batch` 返回 `(B,H,C,S)` 预测和 `(B,H,C)` target，并断言
    `(H,C,S)==(pred_len,num_features,n_z_samples)`，可无损转为
    `(B,S,H,C)`；
  - 内置概率指标包括 CRPS、CRPS_SUM、PICP、ProbMSE、ProbMAE、ProbRMSE。
- 现成脚本不匹配：
  - `scripts/NSDiff/ETTm1.sh` 和 `ETTm2.sh` 使用 `pred_len=24`、
    `windows=168`；
  - `ETTh1/ETTh2` 使用 `pred_len=192` 但仍是 `windows=168`；
  - 未发现 Weather、Electricity/ECL、Traffic 的 NsDiff 官方脚本；
  - stock evaluation 只聚合指标，不保存 raw sample parts、query coverage
    或 recovery/identity manifest。
- 关键公平性冲突：`NsDiffForecast.run()` 在每个 epoch 内调用 `_test()`，
  并在加载 best checkpoint 后再次 `_test()`。这会在 checkpoint 选择阶段
  访问 test split，不符合 R3D-Diff 冻结规则。
- 内置 CRPS_SUM 与项目正式 D3U-style CRPS_SUM 不完全等价；正式比较必须
  导出 raw ensemble 后用 R3D-Diff scorer 计算 MSE、MAE、sample CRPS、
  CRPS_SUM 和 PICP，不能直接采用 NsDiff 内置结果。

### GO / NO-GO

- Immediate formal execution: **NO-GO**。
  原因是缺少依赖环境、脚本可能 auto-download、stock runner 训练期访问
  test、无 raw export/manifest/recovery 包、无本地冻结协议产物。
- Code-level feasibility after adaptation: **GO subject to explicit user
  authorization**。
  NsDiff 核心生成路径具备 `336/192/M/100 samples` 的必要张量语义，适合
  通过一个 no-test adapter/exporter 进入 matched baseline 流程。

### 拟执行协议

- 下一步只能在用户明确授权后进行 validation-only smoke：
  1. 安装或复用 NsDiff 依赖前先确认环境与预算；
  2. 用本地 R3D-Diff 数据文件，禁止 NsDiff 自动下载；
  3. 写 matched wrapper，禁用 stock train-time `_test()`；
  4. 验证 ETTm1/Weather/ECL-or-Electricity/Traffic dataset mapping、split
     boundary、train-only scaler identity；
  5. 只做 import/loader/shape/tiny validation export smoke，保持
     `test_access=forbidden`；
  6. 导出 raw `(B,S,192,C)` samples 和 `(B,192,C)` target，并用现有
     R3D-Diff metric/scorer 验证可计算五个指标。
- Formal train/validation freeze 和 full-test export 必须是后续单独确认的
  阶段；任何 test access 前都必须先汇报 freeze manifest、资源预算和停止条件。

### 产物与验证

- 新增报告：
  `r3ddiff_analysis/nsdiff_feasibility_protocol_2026-07-24.md`。
- 更新 `CURRENT_STATE.md` 与 `NEXT_TASK.md`，下一单一目标改为 NsDiff
  no-test adapter smoke package，并明确该记录不授权下载、安装、长训练、
  full-test sampling 或 test access。
- 本阶段未修改 `paper/`，未下载、未安装、未训练、未采样、未访问 test，
  未移动/删除/压缩大型产物。

## 2026-07-24：NsDiff no-test adapter skeleton 与 synthetic validation smoke

### 授权边界

- 用户要求“开始执行”。根据长期规则和 `NEXT_TASK.md`，本阶段仅执行本地代码
  实现、静态检查和 synthetic validation smoke。
- 未下载、未安装依赖、未创建/修改环境、未复制/移动/新建数据 symlink、未训练、
  未运行真实 NsDiff loader、未 full validation sampling、未访问 test、未修改
  `paper/`、未移动或删除大型产物。

### 实现

- 新增 `tools/run_nsdiff_matched_336_192.py`：
  - `preflight` 记录 `/root/coding/NsDiff` 源身份、frozen protocol、本地数据
    文件 hash 和 stock runner test-access 风险；
  - `synthetic-validation-export` 将 synthetic NsDiff 形状 `(B,H,C,S)` 转成
    项目标准 `(B,S,H,C)`，写 validation-only part cache，并调用现有
    R3D-Diff scorer 从同一个 raw ensemble 计算 MSE/MAE/sample CRPS/CRPS_SUM/PICP。
  - 工具默认强制 `seq_len=336`、`pred_len=192`、`features=M`、`samples=100`、
    `diffusion_steps=20`，任何漂移 fail closed。
- 新增 `tests/test_nsdiff_matched_adapter.py` 覆盖：
  - `(B,H,C,S)` 到 `(B,S,H,C)` 转置；
  - raw ensemble shape/sample count 校验；
  - frozen protocol 漂移拒绝；
  - stock NsDiff runner 中 `_test()` 调用检测；
  - synthetic validation export 能生成有限的五项指标。

### Preflight 结果

- 保存 manifest：
  `r3ddiff_analysis/nsdiff_no_test_preflight_2026-07-24.json`。
- NsDiff 身份：
  - path `/root/coding/NsDiff`
  - commit `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`
  - branch `main`
  - status clean
  - `requirements.txt` SHA256
    `3287dcd85d743d3c9a3f89d5d91a915d1da676fb46f54f2b7511447a2a0e8206`
  - `src/experiments/NsDiff.py` SHA256
    `3c60b0b58e6df186523abe9b088e48c394fb17526401bc4b4155feff38db4820`
  - `src/experiments/prob_forecast.py` SHA256
    `37f95497271cc90e6fe002f159b275b27f9023c18ff1d0871a4a05907d019002`
  - `configs/nsdiff.yml` SHA256
    `6089f7881ba9e489460500ba3de4a80b49164a2d51f3d677fa7ef1e958612d6b`
- 本地数据文件均存在于 `/root/coding/dataset`：
  - ETTm1 -> `ETTm1`, SHA256
    `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e`
  - Weather -> `Weather`, SHA256
    `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`
  - ECL -> `Electricity`, SHA256
    `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`
  - Traffic -> `Traffic`, SHA256
    `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`
- Static test-access audit 精确定位 stock NsDiff:
  - `/root/coding/NsDiff/src/experiments/NsDiff.py:504`
  - `/root/coding/NsDiff/src/experiments/NsDiff.py:519`
  两处都在 `run()` 中调用 `_test()`，因此 stock execution 仍不可进入 matched
  formal training。

### Synthetic validation smoke

- 命令：
  `.venv/bin/python tools/run_nsdiff_matched_336_192.py synthetic-validation-export --output-root /tmp/nsdiff_synth.<temp> --rows 2 --channels 3 --seed 2021`
- 仅生成 `/tmp` 下临时 synthetic part，不提交 sample array。
- 形状：
  - synthetic NsDiff prediction `(2,192,3,100)`
  - R3D raw samples `(2,100,192,3)`
  - target `(2,192,3)`
- 同一 raw ensemble 上有限指标：
  - sample-mean MSE `0.0006462271428770489`
  - sample-mean MAE `0.020591937833362155`
  - sample CRPS `0.05995330863528783`
  - D3U-style CRPS_SUM `0.07420477425634589`
  - PICP90 `1.0`
- 这些数字只是 synthetic adapter diagnostics，不是 NsDiff baseline 结果。

### 验证

- `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`：
  `5/5` 通过。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py preflight --output r3ddiff_analysis/nsdiff_no_test_preflight_2026-07-24.json`：
  通过，`test_access=forbidden`，无 missing dataset。
- `.venv/bin/python tools/check_r3ddiff_workspace.py`：
  primary workspace 且关键 artifact roots 可见。

### GO / NO-GO

- Adapter skeleton 与 synthetic validation scoring path：**GO**。
- 真实 NsDiff import/loader smoke：当前仍 **NO-GO**，因为 `torch_timeseries`
  未安装且用户尚未明确授权安装/创建环境。
- Formal train/validation freeze：**NO-GO**，需先完成真实 no-download、
  no-test 的 loader/split/scaler smoke。
- Full-test sampling 或任何 test access：**NO-GO**，必须等 validation freeze
  manifest、资源预算和停止条件另行确认。

### 下一步

- `NEXT_TASK.md` 改为 real NsDiff validation-only loader smoke authorization：
  先向用户汇报环境方案、依赖安装来源、local dataset policy、output root、
  CPU/GPU/时间/磁盘预算和 fail-closed 条件，获得明确确认后才能安装依赖或跑
  真实 import/loader smoke。

## 2026-07-25：当前 uv 环境安装 NsDiff 依赖并确认 import 可用

### 用户授权与边界

- 用户问是否无法使用当前 uv 环境执行，并随后要求“帮我安装依赖，不要限定
  smoke，可以直接接着训练测试”。
- 本阶段按用户授权安装依赖；但根据 `AGENTS.md`，长训练、full validation
  sampling、full-test sampling 和任何 test access 仍必须先汇报完整协议、
  GPU/时间/磁盘预算、恢复方案和停止条件，并等待明确确认。
- 本阶段未训练、未采样、未访问 test、未复制/移动/新建数据 symlink、未修改
  `paper/`，未移动或删除大型产物。

### 环境事实

- `uv` 可用：`uv 0.11.14`。
- 当前 Python：`/root/coding/Time-Series-Library/.venv/bin/python`，
  version `3.14.5`。
- 当前核心栈保留：
  - `torch==2.11.0+cu128`
  - `numpy==2.1.2`
  - `pandas==2.3.3`
  - `gluonts==0.16.2`
  - `CRPS` importable

### 安装过程

- 第一条命令：
  `uv pip install torch_timeseries==0.1.10 fire linear_attention_transformer pytorchts ema-pytorch pykeops cmake opt-einsum`
  失败，因为 resolver 试图构建/降级 `pandas==1.5.3`。该降级未应用。
- 随后采用保守 no-deps 安装，避免破坏 R3D 当前环境：
  - `uv pip install --no-deps torch_timeseries==0.1.10 fire linear_attention_transformer pytorchts ema-pytorch pykeops cmake opt-einsum`
  - `uv pip install --no-deps prettytable termcolor linformer keopscore==2.3`
  - `uv pip install --no-deps holidays pybind11`
- 新增/确认包包括：
  `torch-timeseries==0.1.10`、`fire==0.7.1`、
  `linear-attention-transformer==0.19.1`、`linformer==0.2.3`、
  `pytorchts==0.6.0`、`ema-pytorch==0.8.2`、`pykeops==2.3`、
  `keopscore==2.3`、`cmake==4.4.0`、`prettytable==3.18.0`、
  `termcolor==3.3.0`、`holidays==0.101`、`pybind11==3.0.4`。

### Import 与环境检查

- 成功 import：
  `torch_timeseries`、`fire`、`linear_attention_transformer`、`pts`、
  `ema_pytorch`、`pykeops`、`keopscore`。
- 成功执行：
  `PYTHONPATH=/root/coding/NsDiff .venv/bin/python -c 'import src.experiments.NsDiff'`，
  并能访问 `NsDiffForecast`。
- `pykeops` import 时出现 CUDA/NVRTC JIT warning，包括
  `cannot find -lnvrtc`；NsDiff import 本身不受阻。若后续代码路径实际需要
  pykeops CUDA JIT，应 fail closed 并重新审计。
- `uv pip check` 仍有 4 个不兼容：
  - `timesfm` 声明 Python `<3.12`，当前是 `3.14.5`；
  - `torch-timeseries==0.1.10` 声明 `torchmetrics==1.1.1`，当前是
    `torchmetrics==1.9.0`；
  - `pytorchts==0.6.0` 声明 `numpy~=1.16`，当前是 `numpy==2.1.2`；
  - `pytorchts==0.6.0` 声明 `pandas~=1.1`，当前是 `pandas==2.3.3`。
- 没有强制解决这些不兼容，因为降级 numpy/pandas/torchmetrics 会危及当前
  R3D 环境；NsDiff 主 import 路径已经可用。

### Loader/training 风险

- 读取 `torch_timeseries` 源码确认：
  - `TimeSeriesDataset.__init__` 会调用 `download()`；
  - `SlidingWindowTS`、`ETTMLoader`、`ETTHLoader` 初始化会创建
    `test_subset/test_dataset/test_loader`；
  - 因此不能直接用 stock loader 进入 train/validation-only 阶段。
- `torch_timeseries` dataset 类期望的数据目录与当前 `/root/coding/dataset`
  布局不完全一致；直接实例化可能找错路径或触发下载。
- 下一步必须实现 local-data、no-download、no-test dataset/loader wrapper，
  并绕开 stock NsDiff `run()` 中训练期 `_test()` 调用。

### 产物

- 新增记录：
  `r3ddiff_analysis/nsdiff_uv_dependency_install_2026-07-25.md`。
- 更新 `CURRENT_STATE.md`、`NEXT_TASK.md` 和本日志。
- 本阶段没有新增 sample array、checkpoint、memory bank 或 part cache。

## 2026-07-25：NsDiff 本地无下载无测试 loader 与 ETTm1 启动协议

### 目标

在不启动训练、不采样、不访问 test 的前提下，为 matched NsDiff baseline
实现本地数据、无下载、无测试对象的 train/validation loader，并准备首个
ETTm1 正式启动协议。

### 实现

- 扩展 `tools/run_nsdiff_matched_336_192.py`：
  - 新增 ETTm1、Weather、ECL-as-Electricity、Traffic 的本地 CSV adapter；
  - 直接读取 `/root/coding/dataset` 既有文件，不调用
    `torch_timeseries` dataset constructor，因此不会触发 `download()`；
  - 使用 `TimeseriesSubset`、`MultiStepTimeFeatureSet` 和 train-only
    `StandardScaler` 构造 train/validation loaders；
  - 不实例化 `test_dataset` 或 `test_loader`，只记录 test 边界范围作为身份；
  - 新增 `loader-smoke`、`launch-protocol` 和受控 `train-val` guard。
- `train-val` 当前只是 pre-launch guard：写出 split/scaler/data 身份和
  `long_training_started=false`，不执行长训练。真实训练 loop 仍需下一阶段
  实现，且不得调用 stock `NsDiffForecast.run()`。
- 扩展 `tests/test_nsdiff_matched_adapter.py`，覆盖 ETTm1 split、local loader
  smoke 和 `train-val` guard 不训练/不访问 test。

### 四数据集 loader smoke

命令：
`.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke --dataset all --batch-size 1 --output r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`

结果：四个数据集均通过，`test_access=forbidden`，且
`test_dataset_instantiated=false`、`test_loader_instantiated=false`。

- ETTm1: data SHA256
  `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e`,
  train/val windows `34033/11329`。
- Weather: data SHA256
  `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`,
  train/val windows `36360/5079`。
- ECL: data SHA256
  `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`,
  train/val windows `17885/2441`。
- Traffic: data SHA256
  `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`,
  train/val windows `11753/1565`。

### ETTm1 启动协议

命令：
`.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`

协议记录：
`r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`。

核心设置：

- `seq_len=336`、`pred_len=192`、`features=M`、`samples=100`、
  `diffusion_steps=20`；
- seed `2021`；
- proposed epochs `50`、patience `10`、batch size `32`；
- ETTm1 初跑预算：1 张 RTX 2080 Ti，约 `6--18 h`，test 前约
  `10--40 GiB`；full-test export 需单独确认，预计额外 `10--60 GiB`。

### 当前结论

- GO：进入下一阶段实现真实 no-test NsDiff train/validation loop。
- NO-GO：直接调用 stock `NsDiffForecast.run()` 或从当前 guard 启动正式训练。
  本地源码再次确认 stock `run()` 每个 epoch 后调用 `_test()`，best checkpoint
  后再次调用 `_test()`。
- NO-GO：任何 test access、full validation sampling、full-test sampling 或长
  training，直到用户确认完整协议、资源预算、恢复设计和停止条件。

### 验证

- `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`：
  `8/8` passed。
- `.venv/bin/python -m py_compile tools/run_nsdiff_matched_336_192.py tests/test_nsdiff_matched_adapter.py`：
  passed。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke --dataset all --batch-size 1 --output r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`：
  passed。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`：
  passed。
- `torch_timeseries` 在 time feature 构造时输出 pandas `FutureWarning`，未影响
  smoke/test 通过。

### 产物

- `r3ddiff_analysis/nsdiff_local_no_test_runner_2026-07-25.md`
- `r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`
- `r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`

本阶段没有新增 sample arrays、memory banks、checkpoints 或 part caches；没有
修改 `paper/`。

## 2026-07-25：实现 NsDiff no-test train/validation loop，未启动长训练

### 用户请求与边界

- 用户要求“开始训练，然后验证选参”。
- 按 `AGENTS.md`，长训练和 full validation sampling 必须先汇报完整协议、
  GPU/时间/磁盘预算、恢复方案和停止条件，并等待明确确认。
- 因此本阶段先实现真实 no-test train/validation loop，并未启动长训练、未
  full validation sampling、未访问 test。

### 实现

- 扩展 `tools/run_nsdiff_matched_336_192.py`：
  - 新增 `build_no_test_nsdiff_forecast_class()`，创建本地 NsDiff 子类；
  - 覆写 `_init_data_loader()`，只使用本仓库本地 CSV train/validation loader；
  - 覆写 `_test()`，任何调用都会立即 `RuntimeError`；
  - 新增 `run_train_val_no_test()`，只执行 train epoch 和 validation-only
    checkpoint selection；
  - validation selection metric 固定为 `val.crps`；
  - 每 epoch 保存 run checkpoint 和 `validation_history.jsonl`；
  - 结束后加载 best validation checkpoint 并写 `validation_freeze.json`；
  - `--confirm-long-run` 才进入真实训练；
  - 长训练必须使用 CUDA，CPU 设备 fail-closed。
- 更新 `launch-protocol` 中的 ETTm1 命令，显式包含
  `--num-worker 0 --device cuda:0 --confirm-long-run`。
- 扩展 `tests/test_nsdiff_matched_adapter.py`：
  - 覆盖 no-test 子类 `_test()` hard block；
  - 覆盖 launch command 的 guarded no-test 参数；
  - 原有 loader/guard/synthetic scorer 测试继续通过。

### 当前 ETTm1 待确认协议

- Dataset: ETTm1。
- Frozen protocol: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`。
- Source: `/root/coding/NsDiff` commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`，clean `main`。
- Data: `/root/coding/dataset/ETT-small/ETTm1.csv`，SHA256
  `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e`。
- Seed `2021`。
- Training: `epochs=50`, `patience=10`, `batch_size=32`, `num_worker=0`,
  `device=cuda:0`。
- Budget: one RTX 2080 Ti，约 `6--18 h`，test 前约 `10--40 GiB`。
- Test access: forbidden；test export/scoring 需要 validation freeze 后单独确认。
- Stop conditions: `_test()` 调用、test dataset/loader 实例化、auto-download、
  hash/split/scaler mismatch、CUDA/NVML failure、资源超限、非有限 loss/metric。

### 验证

- `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`：
  `10/10` passed。
- `.venv/bin/python -m py_compile tools/run_nsdiff_matched_336_192.py tests/test_nsdiff_matched_adapter.py`：
  passed。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py train-val --dataset ETTm1 --batch-size 2 --output-root /tmp/nsdiff_train_val_guard_check --output /tmp/nsdiff_train_val_guard_check.json`：
  passed，manifest 记录 `long_training_started=false`。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py train-val --dataset ETTm1 --output-root /tmp/nsdiff_cpu_forbidden_check --confirm-long-run --device cpu`：
  fail-closed，报错 `CPU fallback is forbidden`。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke --dataset all --batch-size 1 --output r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`：
  passed。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`：
  passed。

### 产物

- 新增报告：
  `r3ddiff_analysis/nsdiff_no_test_train_val_loop_2026-07-25.md`。
- 更新：
  `r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`、
  `r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`、
  `CURRENT_STATE.md`、`NEXT_TASK.md`。

本阶段没有新增 sample arrays、memory banks、checkpoints、part caches、full
validation outputs 或 test outputs；没有修改 `paper/`。

## 2026-07-25：NsDiff ETTm1 首次 no-test 训练启动 fail-closed

### 确认与启动

- 用户明确回复：“确认按上述协议启动 NsDiff ETTm1 no-test train/validation
  长训练”。
- 启动前门禁通过：
  - `git status --short --branch` clean，`main` ahead origin by 11；
  - `.venv/bin/python tools/check_r3ddiff_workspace.py` 通过，当前为 primary
    worktree；
  - `nvidia-smi` 正常，4 张 RTX 2080 Ti 可见，GPU0 free memory 约
    `11010 MiB`；
  - `.venv` CUDA allocation on `cuda:0` 通过；
  - `/root` 可用磁盘约 `35T`。
- Run ID: `20260725T021844Z`。
- Canonical primary root:
  `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T021844Z/`。
- Outer PID: `944133`；Python child PID: `944135`；session/process group:
  `944133`。
- Preflight and ETTm1 loader smoke completed before launch.

### Fail-closed reason

- The process entered the intended no-test loop:
  - `train steps: 34033`
  - `val steps: 11329`
  - `test steps: forbidden`
  - `_test()` was not called.
- During the first epoch, before any checkpoint was written, monitoring found
  that NsDiff run files were being created under:
  `/root/coding/NsDiff/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T021844Z/...`
  rather than the canonical primary worktree.
- Cause: `run_train_val()` computed a primary-worktree `output_root` for
  launch manifests, but `build_train_val_forecast()` later resolved the
  relative `args.output_root` after `temporary_cwd('/root/coding/NsDiff')`.
- This is an output-root identity/protocol mismatch. The process group was
  stopped with TERM under fail-closed rules.

### Preserved artifacts

- Primary-worktree small launch files remain under:
  `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T021844Z/`.
- NsDiff-side small files remain preserved and were not moved or deleted:
  - `/root/coding/NsDiff/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T021844Z/runs/NsDiff4/ETTm1/w336h1s192/d744b53f4f6b0e39ec61ecf7ecee4a2a/args.json`
  - `/root/coding/NsDiff/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T021844Z/runs/NsDiff4/ETTm1/w336h1s192/d744b53f4f6b0e39ec61ecf7ecee4a2a/output.log`
- No checkpoint, sample array, memory bank, part cache, full validation output,
  or test output was produced.

### Fix and verification

- Patched `tools/run_nsdiff_matched_336_192.py` so `run_train_val()` assigns
  `args.output_root = str(Path(args.output_root).resolve())` before any
  temporary cwd change.
- Added regression test:
  `test_run_train_val_normalizes_relative_output_root_before_chdir`.
- Verification:
  - `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`:
    `11/11` passed.
  - `.venv/bin/python -m py_compile tools/run_nsdiff_matched_336_192.py tests/test_nsdiff_matched_adapter.py`:
    passed.
  - Process group `944133` has no remaining processes.

### Decision

The original launch is stopped and not valid. Relaunch should use the same
confirmed protocol but an absolute canonical output root, and requires fresh
explicit user confirmation because a fail-closed identity mismatch occurred.

## 2026-07-25：NsDiff ETTm1 绝对 output root 重启高温停止

### 确认与启动

- 用户明确回复：“确认按修复后的绝对 output root 协议重新启动 NsDiff ETTm1
  no-test train/validation 长训练”。
- Run ID: `20260725T022448Z`。
- Absolute canonical root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T022448Z/`。
- 启动命令：

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py train-val \
  --dataset ETTm1 \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T022448Z \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --num-worker 0 \
  --device cuda:0 \
  --confirm-long-run
```

- Outer PID: `954161`；Python child PID: `954165`；session/process group:
  `954161`。
- 启动前门禁通过：clean worktree、primary workspace check、NsDiff clean
  source identity、ETTm1 loader smoke、CUDA allocation on `cuda:0`、NVML 和
  磁盘检查。

### 结果

- 绝对 output root 修复生效。NsDiff 创建 run dir：
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T022448Z/runs/NsDiff4/ETTm1/w336h1s192/d744b53f4f6b0e39ec61ecf7ecee4a2a`。
- `/root/coding/NsDiff/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/`
  下没有新增 `20260725T022448Z` 目录。
- 训练进入 no-test loop：
  - `train steps: 34033`
  - `val steps: 11329`
  - `test steps: forbidden`
- 进度到 epoch 0 约 `79%`，尚未进入 validation。
- 监控发现 GPU0 温度升至 `86C`。虽然原协议只写了“resource envelope
  exceeded”而没有数值温度阈值，但出于 GPU 安全，按资源超限 fail-closed
  处理并向 process group `954161` 发送 TERM。

### 停止后核查

- `ps -o pid,ppid,sid,pgid,stat,etime,cmd --forest -g 954161`：无剩余进程。
- `nvidia-smi --query-gpu=index,temperature.gpu,memory.used,memory.free,utilization.gpu`：
  GPU0 回落到 `49C`、`1 MiB` used、`0%` util；其余 GPU idle。
- `find ... -name '*.pth' -o -name 'validation_history.jsonl' -o -name 'validation_freeze.json'`：
  未发现 checkpoint-like files。
- Run root size: `170K`。

### 产物与边界

- Primary-worktree 小型 launch/log files 保留在：
  `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T022448Z/`。
- 没有 checkpoint、sample array、memory bank、part cache、validation history、
  validation freeze、full validation sampling output 或 test output。
- 没有 test access。
- 没有修改、审阅或编译 `paper/`。

### Decision

本次 run 不可作为有效 train/validation 结果，但它验证了绝对 output root
修复。下一次启动需要改成低热负载协议，例如 `batch_size=16`、选择启动时最冷
空闲 GPU，并把 `GPU temperature >=84C` 写成硬停止条件。由于 resource
envelope 发生变化，必须再次取得用户明确确认后才能重启长训练。

## 2026-07-25：NsDiff ETTm1 四卡 DataParallel 协议更新

### 用户修正

- 用户要求：不要设置温度上限限制；服务器有四块 GPU，可以将训练分布在四张卡上。
- 本次仅修改 runner/protocol 并做轻量验证；没有启动长训练、validation
  sampling 或 test access。

### 实现

- `tools/run_nsdiff_matched_336_192.py` 新增 CUDA device request 解析：
  - 默认 `--device cuda:0,1,2,3`；
  - primary device 为 `cuda:0`；
  - manifest 记录 `parallel_device_ids=[0,1,2,3]` 和
    `parallel_mode=torch.nn.DataParallel`。
- no-test NsDiff 子类在 `_init_model()` 后对三个子模型包装
  `torch.nn.DataParallel`：
  - diffusion model；
  - conditional prediction model；
  - sigma model。
- 使用 attribute-forwarding wrapper 保持 `self.model.num_timesteps` 等属性可见。
- wrapper 的 `state_dict()` 和 `load_state_dict()` 委托到底层 module，避免
  `module.` 前缀破坏 best checkpoint、run checkpoint 和单/多卡恢复兼容性。
- 重新生成：
  `r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`。

### Revised protocol

- Dataset: ETTm1。
- Frozen protocol: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`。
- Training: `epochs=50`, `patience=10`, `batch_size=32`, `num_worker=0`。
- Device: `cuda:0,1,2,3` via `torch.nn.DataParallel`。
- Budget: four RTX 2080 Ti，约 `4--14 h`，test 前约 `10--40 GiB`。
- Test access: forbidden；validation freeze 后再单独确认 test export/scoring。
- Stop conditions:
  - `_test()` 调用；
  - test dataset/loader 实例化；
  - auto-download；
  - hash/split/scaler mismatch；
  - CUDA/NVML failure，且不回退 CPU；
  - resource envelope exceeded，但不包含数值温度硬上限；
  - 非有限 loss/metric；
  - raw output shape 不可转为 `(B,S,H,C)`。

### 验证

- `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`：
  `12/12` passed。
- `.venv/bin/python -m py_compile tools/run_nsdiff_matched_336_192.py tests/test_nsdiff_matched_adapter.py`：
  passed。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output /tmp/nsdiff_four_gpu_protocol.json`：
  passed，命令包含 `--device cuda:0,1,2,3`，manifest 记录
  `torch.nn.DataParallel [0, 1, 2, 3]`。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`：
  passed。

### Decision

四卡 DataParallel runner/protocol 支持已就绪，但正式长训练仍未启动。下一步
必须向用户呈现四卡协议、预算和停止条件，并等待明确确认后再启动
ETTm1 no-test train/validation 长跑。

## 2026-07-25：NsDiff ETTm1 四卡 no-test train/validation 启动

### 用户确认

- 用户回复：“执行训练”。
- 按上一阶段已确认的四卡协议执行；没有设置数值 GPU 温度硬停止线。
- Test access 仍然 forbidden。

### 启动前门禁

- `git status --short --branch`：clean，`main...origin/main [ahead 14]`。
- 最近提交：
  - `79524c3 支持 NsDiff 四卡训练协议`
  - `49f7a99 记录 NsDiff 绝对路径重启高温停止`
  - `5660aef 修复 NsDiff 训练输出路径守门`
  - `c290c59 实现 NsDiff 无测试训练验证循环`
  - `5ddded3 实现 NsDiff 本地无测试启动协议`
- `.venv/bin/python tools/check_r3ddiff_workspace.py`：primary worktree OK。
- NsDiff source: `/root/coding/NsDiff` clean `main` at
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`。
- `nvidia-smi`：4 张 RTX 2080 Ti 可见且空闲。
- `.venv` CUDA allocation on `cuda:0`, `cuda:1`, `cuda:2`, `cuda:3` passed。
- `/root` disk: about `35T` available。
- No existing `run_nsdiff_matched_336_192` training process was active.

### Run identity

- Run ID: `20260725T024742Z`。
- Canonical root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T024742Z/`。
- Outer PID / session / process group: `996840`。
- Command file: `launch_command.sh`。
- Logs:
  - `train_val.stdout.log`
  - `train_val.stderr.log`
- Launch record: `launch_record.json`。

### Command

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py train-val \
  --dataset ETTm1 \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T024742Z \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --confirm-long-run
```

### First health check

- Process group `996840` was alive.
- GPU check showed all four GPUs active:
  - GPU0: about `1257 MiB`, utilization `38%`
  - GPU1: about `1161 MiB`, utilization `38%`
  - GPU2: about `1161 MiB`, utilization `38%`
  - GPU3: about `1161 MiB`, utilization `37%`
- stdout confirmed:
  - `train steps: 34033`
  - `val steps: 11329`
  - `test steps: forbidden`
  - run dir under the canonical primary worktree.
- `/root/coding/NsDiff/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/`
  still contained only old failed run `20260725T021844Z`; no new NsDiff-side
  output-root leak.
- Run root size at first check: `130K`。
- No checkpoint-like files, `validation_history.jsonl`, `validation_freeze.json`,
  sample arrays, part caches, or test artifacts had been produced at
  launch-record time.

### Current status

Run `20260725T024742Z` is running. Next action is monitoring to validation
freeze or fail-closed stop. Do not start test loader/export/scoring until
validation freeze is complete and the user separately confirms the test
protocol and budget.

## 2026-07-25：NsDiff ETTm1 四卡 no-test train/validation 进度检查失败

### User request

- 用户要求：“检查进度”。

### Observed status

- Former process group `996840` has no remaining processes.
- GPUs are idle again:
  - GPU0: about `1 MiB` used, `0%` util
  - GPU1: about `1 MiB` used, `0%` util
  - GPU2: about `1 MiB` used, `0%` util
  - GPU3: about `1 MiB` used, `0%` util
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T024742Z/`
  is about `170K`.
- No checkpoint-like files were found:
  - no `*.pth`;
  - no `validation_history.jsonl`;
  - no `validation_freeze.json`.
- No sample arrays, part caches, full validation output, or test artifacts
  were produced.

### Failure details

- The run completed training epoch 0 and entered validation.
- stdout confirms:
  - `train steps: 34033`
  - `val steps: 11329`
  - `test steps: forbidden`
  - `Validating ....`
- stderr traceback:

```text
RuntimeError: The size of tensor a (32) must match the size of tensor b (8) at non-singleton dimension 0
```

- Stack:
  - `tools/run_nsdiff_matched_336_192.py`, `run_train_val_no_test`
  - `/root/coding/NsDiff/src/experiments/prob_forecast.py`, `_evaluate`
  - `/root/coding/NsDiff/src/experiments/NsDiff.py`, `_process_val_batch`
  - `/root/coding/NsDiff/src/layer/nsdiff_utils.py`, `p_sample`

### Interpretation

The current four-GPU `torch.nn.DataParallel` wrapper is not valid for NsDiff
validation sampling. Training forward/backward completed, but validation
sampling calls helper functions that directly combine full-batch tensors with
DataParallel-split model outputs. With `batch_size=32` and four GPUs, the
per-GPU chunk is `8`, causing a `32` vs `8` mismatch inside `p_sample`.

### Decision

Run `20260725T024742Z` is failed closed and not a valid validation freeze.
No test access occurred. Next step is to fix or redesign DataParallel
validation. The preferred candidate is to use DataParallel only for training
and run validation sampling on the unwrapped primary-device model, with tests
for checkpoint/state-dict compatibility, then request fresh confirmation
before relaunch.

## 2026-07-25：NsDiff DataParallel validation 修复

### 目标

- 继续处理 `20260725T024742Z` 的四卡 DataParallel validation failure。
- 本阶段只修改 runner/protocol/test，不重启长训练，不访问 test。

### 修改

- `tools/run_nsdiff_matched_336_192.py`:
  - 保留训练阶段 `torch.nn.DataParallel`；
  - 新增 `_validation_models_unwrapped()` context manager；
  - `_val()` 中临时将 diffusion model、conditional prediction model、sigma
    model 解包为 `.module`；
  - validation sampling 在 primary device `cuda:0` 上使用完整未切分 batch；
  - validation 后恢复 DataParallel wrapper；
  - manifest/protocol 记录
    `validation_sampling_mode=primary_device_unwrapped`。
- `tests/test_nsdiff_matched_adapter.py`:
  - 新增 validation unwrapping/restoration 测试；
  - launch protocol 测试检查 `validation_sampling_mode`。
- 重新生成：
  `r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`。

### 验证

- `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`:
  `13/13` passed。
- `.venv/bin/python -m py_compile tools/run_nsdiff_matched_336_192.py tests/test_nsdiff_matched_adapter.py`:
  passed。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output /tmp/nsdiff_validation_unwrap_protocol.json`:
  passed，输出 `torch.nn.DataParallel primary_device_unwrapped`。
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`:
  passed。

### Decision

修复已就绪，但未重启长训练。由于上一 run 在 validation 前失败，下一次
relaunch 仍需向用户明确呈现修复后的资源预算、验证路径和停止条件，并等待
用户确认。

## 2026-07-25：NsDiff ETTm1 修复后四卡 no-test train/validation 重启

### User request

- 用户要求“重启训练”，即按已确认的修复后绝对 output root 协议重新启动
  NsDiff ETTm1 no-test train/validation 长训练。
- 本次不启动 test loader、test export/scoring、full-test sampling、下载或
  paper 工作。

### Preflight

- 主仓库：`/root/coding/Time-Series-Library`，`main` ahead of origin by 17
  commits，最新提交 `64f68a7 修复 NsDiff 四卡验证采样`。
- Workspace check:
  `.venv/bin/python tools/check_r3ddiff_workspace.py` passed。
- NsDiff source:
  `/root/coding/NsDiff` clean `main` at
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`。
- GPU preflight: four RTX 2080 Ti GPUs were idle before launch.
- No existing real `run_nsdiff_matched_336_192` training process was active.

### Run identity

- Run ID: `20260725T030021Z`。
- Root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/`。
- PID/PGID: `1177431`。
- Command file: `launch_command.sh`。
- Logs: `train_val.stdout.log`, `train_val.stderr.log`。
- Launch record: `launch_record.json`。
- Manifest: `train_val_launch_manifest.json`。

### Command

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py train-val \
  --dataset ETTm1 \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --confirm-long-run
```

### First health check

- Process group `1177431` was alive after detached launch.
- Manifest records:
  - `parallel_mode=torch.nn.DataParallel`;
  - `validation_sampling_mode=primary_device_unwrapped`;
  - `test_access=forbidden`.
- stdout confirms:
  - `train steps: 34033`;
  - `val steps: 11329`;
  - `test steps: forbidden`;
  - running result directory under the canonical primary worktree.
- A sustained GPU check showed all four GPUs active:
  - GPU0: about `1257 MiB`, utilization `40%`;
  - GPU1: about `1161 MiB`, utilization `37%`;
  - GPU2: about `1161 MiB`, utilization `38%`;
  - GPU3: about `1161 MiB`, utilization `39%`.
- stderr contains expected pandas/torch warnings and the training progress bar;
  no traceback at first health check.
- A follow-up check showed epoch 0 training completed and validation progressed
  to at least `320/11329` rows. This passes the former first-validation-batch
  `32` vs `8` DataParallel mismatch failure point.
- `/root/coding/NsDiff/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/`
  still contained only old failed run `20260725T021844Z`; no new NsDiff-side
  output-root leak was observed.

### Current status

Run `20260725T030021Z` is running. Next action is monitoring to validation
freeze or fail-closed stop. Do not start test loader/export/scoring until
validation freeze is complete and the user separately confirms the test
protocol and budget.

## 2026-07-25：NsDiff ETTm1 no-test train/validation freeze 完成

### User request

- 用户要求“简查进度”。

### Observed status

- Former PID/PGID `1177431` has exited.
- GPUs are idle:
  - GPU0: about `1 MiB`, `0%`;
  - GPU1: about `1 MiB`, `0%`;
  - GPU2: about `1 MiB`, `0%`;
  - GPU3: about `1 MiB`, `0%`.
- Run root size: about `175M`.
- `validation_freeze.json` exists and reports
  `status=validation_freeze_complete`.
- `validation_history.jsonl` contains `13` rows.
- No `Traceback`, `RuntimeError`, `Error`, or `Exception` was found in stdout
  or stderr by lightweight scan.
- No test/sample artifacts were found by the lightweight filename scan.

### Freeze summary

- Selection metric: `val.crps`.
- Best `val.crps`: `0.40991148352622986`.
- Best validation history row/epoch index: `2`.
- Early stop: true; patience reached `10/10`.
- Final validation row metrics:
  - CRPS `0.4436362683773041`;
  - CRPS_SUM `1.768957495689392`;
  - MSE `0.6489214301109314`;
  - MAE `0.5478329658508301`.
- Best checkpoint paths recorded in `validation_freeze.json`:
  - `model.pth`;
  - `cond_pred_model.pth`;
  - `cond_pred_model_g.pth`.
- Test access remains `forbidden`.

### Decision

The repaired four-GPU train/primary-validation run completed normally and is a
valid validation-only freeze candidate for the next protocol step. The next
action is to prepare a frozen test/export/scoring protocol with command,
identity checks, recovery, metrics, resource budget, and stop conditions for
fresh user confirmation. Do not start test loader/export/scoring until the user
confirms that protocol.

## 2026-07-25：NsDiff ETTm1 frozen test 协议与 runner 准备

### User request

- 用户要求：“准备协议后直接执行，不要再询问我”。
- 本条作为对 NsDiff ETTm1 validation freeze 后 frozen test/export/scoring
  的明确连续执行授权。

### Implementation

- `tools/run_nsdiff_matched_336_192.py`:
  - added train-stat-only test loader construction;
  - added `frozen-test` subcommand;
  - added frozen checkpoint loading from `validation_freeze.json`;
  - exports NsDiff raw `(B,H,C,S)` predictions as frozen `(B,S,H,C)` test
    sample parts;
  - writes compressed atomic test parts under
    `sample_part_cache/test_sample_parts/`;
  - computes MSE, MAE, sample CRPS, D3U-style CRPS_SUM, and PICP90 from the
    same raw ensemble with `sum_scale=1.0`, `residual_scale=1.0`;
  - writes `frozen_test_manifest.json` before test execution and
    `test_metrics.json` only after full coverage succeeds.
- `tests/test_nsdiff_matched_adapter.py`:
  - covers test loader split/scaler identity;
  - covers atomic part shape validation;
  - covers frozen-test dry protocol guard.
- Dry protocol generated:
  `r3ddiff_analysis/nsdiff_ettm1_frozen_test_protocol_2026-07-25.json`.

### Protocol

- Dataset: ETTm1.
- Checkpoint selection: validation-only `val.crps`, best
  `0.40991148352622986`.
- Test rows: expected `11329`.
- Samples: `100`.
- Raw ensemble shape: `(B,S,H,C)`.
- Device: `cuda:0`.
- Batch size: `32`.
- Part rows: `128`.
- Score chunk size: `64`.
- Budget: approximately `45--90 min` sampling plus scoring, approximately
  `6--12 GiB` compressed raw part cache.
- Recovery: atomic `.npz` part writes; existing complete parts are
  shape-checked and skipped on resume; final metrics are written only after
  full coverage.

### Validation

- `.venv/bin/python -m py_compile tools/run_nsdiff_matched_336_192.py tests/test_nsdiff_matched_adapter.py`:
  passed.
- `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`:
  `16/16` passed.

### Stop conditions

- Source identity, dataset hash, frozen args, or checkpoint path mismatch.
- Auto-download attempt.
- CUDA/NVML failure; no CPU fallback.
- Raw output shape not convertible to `(B,S,H,C)`.
- Non-finite samples, targets, or metrics.
- Coverage mismatch.
- Test-time calibration or parameter change.

### Decision

Protocol and runner are ready. Because the user explicitly authorized direct
execution after protocol preparation, the next action is to start detached
frozen test/export/scoring for run `20260725T030021Z`. This does not authorize
downloads, further long training, post-hoc calibration, other datasets, or
paper work.

## 2026-07-25：NsDiff ETTm1 frozen test 启动与早期健康检查

### Startup attempts

- Unsuffixed `frozen_test.stderr.log` attempt:
  - PID/PGID `3234609`;
  - failed before any sample part was written;
  - reason: `Namespace` lacked `epochs`, because the initial `frozen-test`
    parser omitted training-object default fields.
- Attempt `20260725T180741Z`:
  - PID/PGID `3240488`;
  - failed before any sample part was written;
  - reason: `MatchedNoTestNsDiffForecast` object lacked `model`, because the
    frozen-test path had not called `_setup_run(seed)` before loading frozen
    checkpoints.
- Fix commits:
  - `cd2535d 修复 NsDiff 冻结测试启动参数`;
  - `8564103 修复 NsDiff 冻结测试模型初始化`.

### Active attempt

- Attempt ID: `20260725T181119Z`.
- PID/PGID: `3247801`; python child PID `3247806`.
- Command file:
  `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/frozen_test_20260725T181119Z_command.sh`.
- Logs:
  - `frozen_test_20260725T181119Z.stdout.log`;
  - `frozen_test_20260725T181119Z.stderr.log`.
- Runner commit recorded in launch record: `8564103`.

### First health check

- Process is alive after model setup/checkpoint load.
- GPU0 is active, about `1173 MiB` used at the check; GPUs 1--3 are idle.
- At least `3` test sample parts were written under
  `sample_part_cache/test_sample_parts/`.
- Test sample cache size at the check: about `184M`.
- No final `test_metrics.json` yet.

### Current status

Frozen test/export/scoring is running. Continue monitoring to full coverage and
metrics, or fail closed on protocol, identity, CUDA/NVML, non-finite, coverage,
or resource errors.

## 2026-07-26：NsDiff ETTm1 frozen test 完成与尺度修正

### User report

- 用户报告“运行报错了”。

### Diagnosis

- The visible error came from earlier startup attempts:
  - missing `epochs/patience` parser defaults;
  - missing `_setup_run(seed)` before checkpoint loading.
- Both failed before any sample part was written.
- Latest attempt `20260725T181119Z` completed:
  - no live frozen-test process remains;
  - GPUs are idle;
  - no traceback/error string was found in the latest attempt logs.

### Completed original export

- Attempt: `20260725T181119Z`.
- Coverage: `89` parts, `11329/11329` rows.
- Output:
  `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/test_metrics.json`.
- Original file metrics:
  - MSE `9.215728679337724`;
  - MAE `1.5913526317457145`;
  - sample CRPS `1.218215057178519`;
  - CRPS_SUM `0.22119268559488434`;
  - PICP90 `0.8057952962056921`.

### Scale correction

The original export had applied inverse transform before writing parts. This
made `test_metrics.json` an original-scale diagnostic, not comparable with the
existing matched ETTm1 D3U/R3D table. The same exported raw ensemble was
rescored in train-standardized space, using the train-only scaler:

- mean hash `712c99a937abfb9b357767fb13e64f77037f6664eff552617adfd1395cded6fd`;
- std hash `b364ba47743601035d6badfd3dbb0401618660c868a3f4870504341e51bd234a`.

No re-sampling or test-time calibration was performed.

### Formal candidate metrics

Output:
`r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/test_metrics_standardized.json`.

- Coverage: `89` parts, `11329/11329` rows.
- MSE `0.4303633092271083`.
- MAE `0.4277945608049062`.
- sample CRPS `0.3236970471450523`.
- CRPS_SUM `0.6294181708825443`.
- PICP90 `0.8057952962056921`.
- sample std mean `0.41883756493192653`.

### Decision

The ETTm1 matched NsDiff test is complete, but only
`test_metrics_standardized.json` is protocol-comparable. `test_metrics.json`
must remain clearly labeled as original-scale diagnostic. Against the existing
matched ETTm1 table, NsDiff is worse than Full R3D and D3U on both formal
probability metrics. Next work is preparing the next matched NsDiff dataset
protocol; do not start new long training or test access without a separate
confirmed budget.

## 2026-07-26：训练完成 QQ 通知监控规则固化

### User instruction

- 用户要求修改长期记忆：当前服务器存在训练失败/完成监控脚本，可通过 QQ
  机器人发送通知；以后每次启动训练脚本时也要启动这些监控脚本。

### Local monitor facts

- Existing entrypoint:
  `/root/.local/bin/training-completion-monitor`.
- Persistent tmux session name:
  `training-completion-monitor`.
- State directory:
  `/root/.local/state/qqbot-training-monitor/`.
- The monitor supports `daemon`, `register`, and `status`; registration binds
  target PID identity, command fragment, run directory, status file, and
  completion marker.
- Existing job state confirms prior Weather and Traffic jobs were registered
  and classified for QQ completion/failure notifications.

### Rule update

- `AGENTS.md` now requires every long training, long validation sampling,
  full-test sampling, or other unattended experiment launch to start or confirm
  the QQ completion monitor and register exact task identity at launch.
- Registration or daemon failure is a launch blocker for unattended long jobs.
- Future launch records must include the monitor job name, registration command
  or config path, daemon status, and the status/completion files used to
  trigger failure or completion notification.

## 2026-07-26：Git 提交节奏规则更新

### User instruction

- 用户指出当前 Git 提交过于频繁，要求只有完成阶段性任务之后再提交，例如
  完成一个数据集训练/验证/测试阶段后再提交。

### Rule update

- `AGENTS.md` now treats commits as stage-level closure, not routine progress
  bookkeeping.
- Intermediate fixes, monitor registration, status checks, and progress updates
  should remain uncommitted until the enclosing stage reaches a clear completion
  definition, unless the user explicitly requests a commit or an independent
  protocol/audit package has itself completed.
- Completed stage outcomes still must be committed before mixing with the next
  unrelated stage, using a Chinese commit message.

## 2026-07-26：Weather matched NsDiff 协议准备

### Scope

- 本阶段只做本地审计和协议准备。
- 未启动长训练、下载、post-hoc calibration、任何新的 test access 或
  `paper/` 工作。

### Bootstrap

- 按顺序读取 `AGENTS.md`、`CURRENT_STATE.md`、`NEXT_TASK.md` 和
  `WORKSPACE_POLICY.md`。
- `git status --short --branch` 显示当前在 `main`，领先 `origin/main`
  `27` 个提交。
- 最近 5 个提交为 `fd03dad`、`c90cb5e`、`2c2fab3`、`e427699`、
  `8564103`。
- `.venv/bin/python tools/check_r3ddiff_workspace.py` 通过，当前目录是
  primary artifact worktree。

### Candidate selection

- 选择 Weather 作为 ETTm1 之后的下一个 matched NsDiff 数据集。
- 理由：Weather 只有 `21` 个通道，资源风险显著低于 ECL `321` 通道和
  Traffic `862` 通道；同时 Weather 已有完整本地 R3D-Diff、D3U 和 raw
  No-Retrieval 上下文，补齐 NsDiff 后能立即增强当前概率 baseline 表。
- ECL 与 Traffic 均具备本地数据和 loader 支持，但不作为立即下一步。

### Audit artifacts

- `r3ddiff_analysis/nsdiff_next_dataset_preflight_2026-07-26.json`：
  no-test preflight 通过，四个本地数据文件均存在，NsDiff source 为干净
  `/root/coding/NsDiff` `main` commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`。原始 stock `run()` 仍在
  line `504` 和 `519` 调用 `_test()`，因此正式执行必须继续使用 matched
  no-test subclass。
- `r3ddiff_analysis/nsdiff_next_dataset_loader_audit_2026-07-26.json`：
  四数据集 train/validation-only loader smoke 通过，`test_access=forbidden`，
  未实例化 test dataset 或 test loader。
- `r3ddiff_analysis/nsdiff_weather_launch_protocol_2026-07-26.json`：
  Weather launch protocol 已生成，并将预算文字修正为 Weather-specific。
- `r3ddiff_analysis/nsdiff_weather_protocol_preparation_2026-07-26.md`：
  本阶段完整报告。

### Weather identity and protocol

- CSV: `/root/coding/dataset/weather/weather.csv`。
- CSV SHA256:
  `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`。
- Rows/channels: `52696` / `21`。
- Train range `[0,36887]`；validation range `[36551,42157]`；
  boundary-only future test range `[41821,52696]`。
- Train windows `36360`；validation windows `5079`。
- Train-only scaler mean/std SHA256:
  `14ceb9d6e98eb520dd1e1348a419eb122e828eb505615a9b31fd030332bb337e` /
  `f7ca3c64e7514182755ec9109bad4290764f91cc7227643906e432a7c492ffd0`。
- Frozen settings: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`, seed `2021`。
- Proposed training: `epochs=50`, `patience=10`, `batch_size=32`,
  `num_worker=0`, `cuda:0,1,2,3`, `torch.nn.DataParallel` training,
  primary-device unwrapped validation sampling, selection by validation-only
  `val.crps`。

### Budget and boundary

- Expected Weather no-test train/validation budget: four RTX 2080 Ti,
  `3--10 h` expected with `14 h` proposed hard stop, `8--30 GiB` expected with
  `40 GiB` proposed hard stop before any test export。
- QQ completion monitor status/registration must be confirmed at launch;
  registration failure is a launch blocker。
- Current conclusion: **GO** for Weather no-test train/validation only after
  fresh user confirmation of the complete resource envelope and monitor plan；
  **NO-GO** for starting training or any test access in this stage。

## 2026-07-26：Weather matched NsDiff no-test train/validation 启动

### User confirmation

- 用户明确说“开始训练”，视为确认启动 Weather matched NsDiff no-test
  train/validation。
- 边界仍然是不下载、不做 post-hoc calibration、不打开 Weather test 或其他
  test、不处理 `paper/`。

### Launch facts

- Run ID: `20260726T003405Z`。
- Root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z/`。
- Outer PID / session / process group: `3373767`。
- Python child PID observed: `3373771`。
- Launch script: `launch_train_val.sh`。
- Command record: `launch_command.sh`。
- Launch record: `launch_record.json`。
- stdout/stderr: `train_val.stdout.log`, `train_val.stderr.log`。
- Status file: `outer_status.env`。
- Completion marker: `validation_freeze.json`。

### Pre-launch checks

- `git status --short --branch`: clean `main`, ahead `origin/main` by `28`。
- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed, primary
  worktree。
- NsDiff source: clean `/root/coding/NsDiff` `main` commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`。
- Fresh loader smoke in the run root passed:
  - Weather train windows `36360`;
  - validation windows `5079`;
  - train-only scaler mean/std
    `14ceb9d6e98eb520dd1e1348a419eb122e828eb505615a9b31fd030332bb337e` /
    `f7ca3c64e7514182755ec9109bad4290764f91cc7227643906e432a7c492ffd0`;
  - `test_dataset_instantiated=false`;
  - `test_loader_instantiated=false`。
- Fresh preflight passed with no missing datasets. Stock NsDiff `run()` still
  contains `_test()` calls at lines `504` and `519`, so this run uses the
  matched no-test subclass and must not fall back to stock `run()`。
- CUDA allocation and NVML checks passed on all four RTX 2080 Ti cards。
- Disk free was about `35T`; MemAvailable about `334Gi`。

### Monitor registration

- The tmux session `training-completion-monitor` was absent at first, so it
  was restarted with
  `/root/.local/bin/training-completion-monitor daemon --interval-seconds 30 --retry-seconds 300`。
- Registered monitor job:
  `nsdiff-weather-trainval-20260726T003405Z`。
- Config path:
  `/root/.config/qqbot-training-monitor/jobs/nsdiff-weather-trainval-20260726T003405Z.json`。
- Registration binds actual PID `3373767`, command fragment
  `launch_train_val.sh`, run directory above, status file
  `outer_status.env`, and completion marker `validation_freeze.json`。
- `training-completion-monitor daemon --once` classified the new job as
  `running` at `2026-07-26T00:36:50Z`。

### First health check

- stdout confirms:
  - `train steps: 36360`;
  - `val steps: 5079`;
  - `test steps: forbidden`。
- First GPU check after training began showed all four GPUs active:
  `1163--1259 MiB` used, `37--38%` utilization, `40--45 C`。
- No traceback or forbidden test access was observed in the first log check。
- Current status: **running**. This is not a stage-completion commit; the
  status/log edits remain working-tree provenance until the Weather validation
  freeze succeeds or the run fails closed。

### Completion

- The run completed normally at `2026-07-26T06:32:34Z` with
  `exit_code=0` and `reason=validation_freeze_complete`。
- Monitor job `nsdiff-weather-trainval-20260726T003405Z` reached outcome
  `complete` and notification outcome `complete`。
- `validation_freeze.json` reports `status=validation_freeze_complete`,
  `test_access=forbidden`, `epochs_completed=15`, `early_stop=true`, and
  best `val.crps=0.2912599742412567`。
- Best validation epoch is `5`; validation history contains `15` rows and
  early stopping reached `10/10`。
- Best checkpoint hashes:
  - `model.pth`:
    `19dcb2a13d8d5c126e83bd43d9e27658b1d5978fb2bed538a714881ffa627adf`;
  - `cond_pred_model.pth`:
    `47c7c728beed0c626deb7864ac0d9378739fadfde9ec8e1fc94384ca45716a6b`;
  - `cond_pred_model_g.pth`:
    `d7ce984513abb32a4aae6b29f1a4824d906ebdb273eed31ab2e03cf7dda8a22c`。
- Lightweight log scan found no traceback, runtime error, exception, or
  forbidden test-loader construction; logs confirm `test steps: forbidden`。
- Run root size after train/validation is about `176M`。
- Report:
  `r3ddiff_analysis/nsdiff_weather_train_val_result_2026-07-26.md`。

### Weather frozen-test protocol prepared, not executed

- Prepared protocol file:
  `r3ddiff_analysis/nsdiff_weather_frozen_test_protocol_2026-07-26.json`。
- Protocol status: `frozen_test_protocol_requires_confirmation`。
- `test_access_authorized=false`；the command was run without
  `--confirm-test-access`, so no Weather test loader/export/scoring occurred。
- Expected frozen-test coverage is `10348` rows and `81` parts at
  `part_rows=128`。
- Estimated frozen-test budget for confirmation is `1--3 h` and `18--36 GiB`
  with proposed hard stops `3 h` and `40 GiB`。
- Next step is to wait for explicit user confirmation before Weather
  frozen-test sampling/scoring。

## 2026-07-26：Weather matched NsDiff frozen test 启动

### User confirmation

- 用户明确回复：“确认执行 Weather NsDiff frozen test。”
- Scope: Weather only, validation-frozen checkpoint, raw-to-raw metrics,
  `100` samples, `10348` test rows, expected `81` parts at `part_rows=128`。
- Still forbidden: post-hoc calibration, other dataset test access,
  downloads, CPU fallback, configuration drift, and `paper/` work。

### Pre-launch checks

- Git status was clean on `main` before launch, ahead of `origin/main`。
- Primary workspace check passed。
- NsDiff source was clean `/root/coding/NsDiff` `main` commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`。
- Frozen checkpoint files existed and matched recorded SHA256 values:
  - `model.pth`
    `19dcb2a13d8d5c126e83bd43d9e27658b1d5978fb2bed538a714881ffa627adf`;
  - `cond_pred_model.pth`
    `47c7c728beed0c626deb7864ac0d9378739fadfde9ec8e1fc94384ca45716a6b`;
  - `cond_pred_model_g.pth`
    `d7ce984513abb32a4aae6b29f1a4824d906ebdb273eed31ab2e03cf7dda8a22c`。
- No prior Weather test parts or metrics were present before launch。
- CUDA allocation on `cuda:0`, NVML, memory, and disk checks passed。

### Attempts

- Attempt `20260726T064000Z` failed before sampling due a wrapper-generation
  path quoting error. It did not create test parts, metrics, or a lingering
  process; status was recorded as
  `startup_wrapper_path_quote_error_before_sampling`。
- Corrected same-protocol attempt `20260726T064105Z` started successfully。
- Outer PID / session / process group: `1598312`。
- Script: `frozen_test_20260726T064105Z_launch.sh`。
- stdout/stderr: `frozen_test_20260726T064105Z.stdout.log`,
  `frozen_test_20260726T064105Z.stderr.log`。
- Status file: `frozen_test_20260726T064105Z_status.env`。
- Completion marker: `test_metrics_standardized.json`。
- QQ monitor job:
  `nsdiff-weather-frozentest-20260726T064105Z`。
- First monitor check classified the job as `running`。
- First concise progress check: `test parts: 0/81`, `test rows: 0/10348`,
  `metrics complete: False`。

### Default progress command

```bash
RUN=/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z
while true; do
  clear
  /root/coding/Time-Series-Library/.venv/bin/python - "$RUN" <<'PY'
from pathlib import Path
import sys
import numpy as np
run = Path(sys.argv[1])
part_dir = run / "sample_part_cache" / "test_sample_parts"
parts = sorted(part_dir.glob("part_*.npz")) if part_dir.exists() else []
rows = 0
for part in parts:
    try:
        with np.load(part) as data:
            rows += int(data["samples"].shape[0])
    except Exception:
        pass
print(f"test parts: {len(parts)}/81")
print(f"test rows: {rows}/10348")
print("metrics complete:", (run / "test_metrics_standardized.json").exists())
PY
  sleep 10
done
```

### Completion and false-failure correction

- Corrected attempt `20260726T064105Z` completed sample export and original
  scoring, but the outer wrapper initially marked the run failed:
  `exit_code=90`, `missing_test_metrics_after_success`。
- Investigation showed this was a false failure. The run had already exported
  all expected Weather test rows (`10348/10348`) across `81` part files and
  had written original-scale diagnostic metrics to `test_metrics.json`。
- Root cause: the frozen-test runner wrote only `test_metrics.json` after
  `inverse_transform=True`, while the wrapper and formal matched protocol
  expected `test_metrics_standardized.json` as the completion marker。
- Resolution command:

```bash
.venv/bin/python tools/rescore_nsdiff_frozen_test_standardized.py \
  --dataset Weather \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z \
  --expected-rows 10348 \
  --score-chunk-size 64
```

- The rescore streamed the existing part cache, reconstructed the train-only
  Weather scaler from the train subset, transformed samples/targets back to
  train-standardized space, and wrote `test_metrics_standardized.json`。
- Rescore did not resample, instantiate a test loader, start training, access
  another dataset, download data, perform post-hoc calibration, fall back to
  CPU after CUDA failure, relocate large artifacts, or touch `paper/`。
- Corrected wrapper status:
  `exit_code=0`, `reason=frozen_test_complete_after_standardized_rescore`,
  `ended_at=2026-07-26T08:23:19Z`。
- QQ monitor job `nsdiff-weather-frozentest-20260726T064105Z` reached
  `complete` with notification outcome `complete`。

Formal Weather NsDiff matched metrics from `test_metrics_standardized.json`:

| MSE | MAE | sample CRPS | CRPS_SUM | PICP90 |
| ---: | ---: | ---: | ---: | ---: |
| 0.23170585196274557 | 0.2877276140291504 | 0.2360228066607038 | 0.3012089478114434 | 0.8474969139424228 |

Original-scale `test_metrics.json` remains diagnostic only:

| MSE | MAE | sample CRPS | CRPS_SUM | PICP90 |
| ---: | ---: | ---: | ---: | ---: |
| 3196.7521988759427 | 18.955540841896447 | 17.423604502547462 | 0.06122112783044391 | 0.8474968660073874 |

- Report:
  `r3ddiff_analysis/nsdiff_weather_frozen_test_result_2026-07-26.md`。

## 2026-07-26 - ECL NsDiff next-candidate protocol preparation

### Scope

- User requested a new independent R3D-Diff stage based on completed ETTm1 and
  Weather matched NsDiff results.
- Boundaries: no training, no downloads, no post-hoc calibration, no extra
  dataset test access, and no `paper/` work.
- Required bootstrap was completed in order:
  `AGENTS.md`, `CURRENT_STATE.md`, `NEXT_TASK.md`, `WORKSPACE_POLICY.md`,
  Git status/recent commits, and
  `.venv/bin/python tools/check_r3ddiff_workspace.py`.

### Commands

```bash
git status --short --branch
git log -5 --oneline
.venv/bin/python tools/check_r3ddiff_workspace.py

.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke \
  --dataset ECL \
  --batch-size 1 \
  --output r3ddiff_analysis/nsdiff_ecl_candidate_loader_audit_2026-07-26.json

.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke \
  --dataset Traffic \
  --batch-size 1 \
  --output r3ddiff_analysis/nsdiff_traffic_candidate_loader_audit_2026-07-26.json

.venv/bin/python tools/run_nsdiff_matched_336_192.py preflight \
  --output r3ddiff_analysis/nsdiff_ecl_traffic_preflight_2026-07-26.json

.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol \
  --dataset ECL \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 8 \
  --device cuda:0,1,2,3 \
  --output r3ddiff_analysis/nsdiff_ecl_launch_protocol_2026-07-26.json
```

An initial `launch-protocol` attempt included unsupported subcommand argument
`--num-worker 0` and exited with argparse code `2`; no training or artifact
execution was started. The corrected command above generated the protocol.

### Audit outcome

- Recommended next matched NsDiff candidate: ECL.
- Rationale: ECL is the safer high-dimensional bridge after Weather:
  `321` channels versus Traffic `862`, and estimated full-test raw tensor
  volume about `116.4 GiB` versus Traffic `204.5 GiB`.
- Fresh ECL and Traffic loader smokes passed with `test_access=forbidden`,
  `test_dataset_instantiated=false`, and `test_loader_instantiated=false`.
- NsDiff source remained clean `/root/coding/NsDiff` `main`
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.

ECL identity:

- Data: `/root/coding/dataset/electricity/electricity.csv`.
- SHA256:
  `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`.
- Rows/channels: `26304` / `321`.
- Split ranges: train `[0,18412]`, validation `[18076,21044]`,
  boundary-only test `[20708,26304]`.
- Window counts: train `17885`, validation `2441`, expected future test
  `5069`.
- Train-only scaler mean/std SHA256:
  `d99420f8d697ed9d0190fbad376eeb6a96d74f9d4d365850ab62fa89a915be9e` /
  `e3fced87a54dfdd45f8a0d85c5ef58f518b039f2ea8ec0c70823173538456cd5`.

Traffic comparison:

- Data: `/root/coding/dataset/traffic/traffic.csv`.
- SHA256:
  `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`.
- Rows/channels: `17544` / `862`.
- Window counts: train `11753`, validation `1565`, expected future test
  `3317`.
- Train-only scaler mean/std SHA256:
  `aa220e7b96c38ba6b4780e9326e3a7623a581c35fc0480ae637d3d6f320a9968` /
  `9398e2310791b2e483149e65245e47c53f4f0ba09a48788b2d84588d0212d1d4`.

### Prepared ECL protocol

- `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`,
  `diffusion_steps=20`, seed `2021`.
- `epochs=50`, `patience=10`, `batch_size=8`, `num_worker=0`.
- Four-card command uses `cuda:0,1,2,3` with DataParallel training and
  primary-device unwrapped validation.
- Checkpoint selection is validation-only `val.crps`.
- Test dataset/loader/test access are forbidden before a later explicit test
  confirmation.
- Expected no-test train/validation budget: `8--24 h`, hard stop `30 h`;
  disk hard stop `40 GiB`.
- Future ECL frozen test, not authorized now: about `5069` rows, `40` parts at
  `part_rows=128`, raw tensor volume about `116.4 GiB`, proposed disk hard
  stop `180 GiB`.

### Artifacts

- `r3ddiff_analysis/nsdiff_ecl_next_protocol_preparation_2026-07-26.md`
- `r3ddiff_analysis/nsdiff_ecl_traffic_preflight_2026-07-26.json`
- `r3ddiff_analysis/nsdiff_ecl_candidate_loader_audit_2026-07-26.json`
- `r3ddiff_analysis/nsdiff_traffic_candidate_loader_audit_2026-07-26.json`
- `r3ddiff_analysis/nsdiff_ecl_launch_protocol_2026-07-26.json`

### GO/NO-GO

- Protocol preparation result: GO for ECL no-test train/validation after fresh
  user confirmation of resources, configuration, recovery, stop conditions,
  and QQ monitor registration.
- Current execution status: NO-GO to start training or any test access in
  this stage.
- No protocol conflict, data absence, NsDiff source mismatch, or leakage was
  found. Main remaining risk is ECL validation memory on an 11 GiB primary
  GPU.

## 2026-07-26 - ECL NsDiff no-test train/validation launch

### Scope

- User explicitly confirmed: `确认开始训练`.
- Launched only the prepared ECL matched NsDiff train/validation run.
- Boundaries preserved: no ECL test access, no Traffic execution, no frozen
  test sampling, no download, no post-hoc calibration, no CPU fallback, no
  artifact relocation, and no `paper/` work.

### Fresh pre-launch checks

```bash
git status --short --branch
git log -1 --oneline
.venv/bin/python tools/check_r3ddiff_workspace.py
nvidia-smi --query-gpu=index,name,memory.total,memory.used,temperature.gpu --format=csv,noheader
/root/.local/bin/training-completion-monitor status

.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke \
  --dataset ECL \
  --batch-size 1 \
  --output r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/loader_smoke.json

.venv/bin/python tools/run_nsdiff_matched_336_192.py preflight \
  --output r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/preflight.json
```

- Git at launch: `08fe254` (`准备 ECL NsDiff 匹配协议`), working tree clean
  before run-root ignored artifacts/status updates.
- Workspace check passed in primary worktree.
- Four RTX 2080 Ti GPUs were idle before launch (`1 MiB` used each).
- Fresh loader smoke passed: train windows `17885`, validation windows `2441`,
  `test_access=forbidden`, `test_dataset_instantiated=false`,
  `test_loader_instantiated=false`.
- Fresh preflight passed with no missing datasets and clean NsDiff source
  `/root/coding/NsDiff` commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.

### Launch identity

- Run id: `20260726T085514Z`.
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/`.
- Outer PID/session/process group: `1685611`.
- PID start ticks: `570644260`.
- Launch script: `launch_train_val.sh`.
- Command record: `launch_command.sh`.
- Launch record: `launch_record.json`, SHA256
  `e07148662e25bea1ffb7c962bf34c205414e9220c279350bb5bf92f7caac3eea`.
- stdout/stderr: `train_val.stdout.log`, `train_val.stderr.log`.
- Status file: `outer_status.env`.
- Completion marker: `validation_freeze.json`.

Command:

```bash
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py train-val \
  --dataset ECL \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 8 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --confirm-long-run
```

The outer script wraps this command with `timeout 30h` and a run-root disk
watchdog at `40 GiB`.

### Monitor registration

- Existing tmux session `training-completion-monitor` was present.
- Registered monitor job:
  `nsdiff-ecl-trainval-20260726T085514Z`.
- Config path:
  `/root/.config/qqbot-training-monitor/jobs/nsdiff-ecl-trainval-20260726T085514Z.json`.
- Registration binds actual PID `1685611`, command fragment
  `launch_train_val.sh`, run directory above, status file
  `outer_status.env`, and completion marker `validation_freeze.json`.
- `training-completion-monitor daemon --once` classified the new job as
  `running` at `2026-07-26T08:57:37Z`.

### Initial progress

- stdout confirms:
  - `train steps: 17885`;
  - `val steps: 2441`;
  - `test steps: forbidden`;
  - no-test run directory under the canonical Time-Series-Library root.
- First observed training progress was epoch `0` with tqdm reaching at least
  `1584/17885` train windows.

### Default concise progress command

```bash
RUN=/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z
while true; do
  clear
  /root/coding/Time-Series-Library/.venv/bin/python - "$RUN" <<'PY'
from pathlib import Path
import json, re, sys
run = Path(sys.argv[1])
hist = run / "runs" / "NsDiff4" / "Electricity" / "w336h1s192"
rows = []
for path in hist.glob("*/validation_history.jsonl"):
    try:
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    except Exception:
        pass
stderr = (run / "train_val.stderr.log").read_text(errors="ignore") if (run / "train_val.stderr.log").exists() else ""
matches = re.findall(r"([0-9]+)%\\|.*?\\|\\s*([0-9]+)/([0-9]+).*?epoch=([0-9]+), loss=([^,]+)", stderr)
if rows:
    best = min(rows, key=lambda r: r.get("val", {}).get("crps", float("inf")))
    last = rows[-1]
    print(f"completed epochs: {last.get('epoch')}")
    print(f"latest val.crps: {last.get('val', {}).get('crps')}")
    print(f"best val.crps: {best.get('val', {}).get('crps')} at epoch {best.get('epoch')}")
else:
    print("completed epochs: 0")
if matches:
    pct, done, total, epoch, loss = matches[-1]
    print(f"current train epoch: {epoch}")
    print(f"current train windows: {done}/{total} ({pct}%)")
    print(f"latest train loss: {loss}")
print("validation freeze complete:", (run / "validation_freeze.json").exists())
PY
  sleep 10
done
```

### User-requested stop before validation freeze

- On `2026-07-27`, the user asked whether the run could stop and requested
  optimization options.
- Termination commands sent SIGTERM first to the registered outer process group
  `1685611`, then to the actual training `timeout` process group `1685616`
  because the child process had its own process group.
- Final process check found no remaining matching processes.
- `outer_status.env` was updated to:
  `exit_code=143`, `reason=user_stopped_before_validation_freeze`,
  `ended_at=2026-07-27T06:26:30Z`.
- No `validation_freeze.json` exists.
- Partial progress at stop:
  - completed validation epochs: `23`;
  - latest/best observed validation-only `val.crps`:
    `0.25963670015335083` at epoch `23`;
  - last logged early-stopping counter: `3/10`;
  - summed epoch time in `validation_history.jsonl`: about `20.98 h`;
  - run root size: about `197M`.
- This partial run is timing/engineering evidence only. It is not a completed
  matched NsDiff baseline, not a validation freeze, and not a prerequisite for
  any frozen test.
- No ECL test access, Traffic execution, frozen-test sampling, download,
  calibration, CPU fallback, large artifact relocation, or `paper/` work
  occurred.

## 2026-07-27 - ECL NsDiff option A sharded validation resume

The user selected optimization option A and asked to continue the ECL matched
NsDiff run. The runner now supports four-GPU validation query sharding while
keeping the formal no-test train/validation semantics intact. Code commit:
`530d83c 实现 NsDiff 多卡验证分片`.

### Implementation

- Added `--validation-device` for `train-val`.
- Added `validation-shard` subprocess mode.
- Validation with multiple `--validation-device` entries saves the current
  epoch checkpoint, splits validation query rows into contiguous shard ranges,
  launches one single-GPU worker per shard, and aggregates per-shard metrics
  by row count before checkpoint selection and early stopping.
- Each shard records `test_access=forbidden`,
  `test_dataset_instantiated=false`, `test_loader_instantiated=false`, source
  identity, scaler identity, shard range, and shard metrics.
- Training remains DataParallel on `cuda:0,1,2,3`; validation sampling is
  distributed over `cuda:0,1,2,3`.

### Lightweight validation

- `python -m py_compile tools/run_nsdiff_matched_336_192.py`: passed.
- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed.
- Single-window `validation-shard` smoke: passed without test access.
- Four-worker concurrent validation-shard smoke: passed without test access.
  Smoke output directory:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/validation_shard_smoke_4gpu_20260727T064131Z`.

### Resume launch identity

- Resume id: `20260727T064322Z`.
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/`.
- Outer PID/process group: `742189`.
- Child `timeout` PID/process group: `742194`.
- Command record:
  `resume_train_val_sharded_20260727T064322Z_command.sh`.
- Launch script:
  `resume_train_val_sharded_20260727T064322Z_launch.sh`.
- stdout/stderr:
  `resume_train_val_sharded_20260727T064322Z.stdout.log` /
  `resume_train_val_sharded_20260727T064322Z.stderr.log`.
- Status file:
  `resume_train_val_sharded_20260727T064322Z_status.env`.
- Completion marker: `validation_freeze.json`.
- Monitor job: `nsdiff-ecl-sharded-resume-20260727T064322Z`.
- Monitor config:
  `/root/.config/qqbot-training-monitor/jobs/nsdiff-ecl-sharded-resume-20260727T064322Z.json`.

Command:

```bash
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py train-val \
  --dataset ECL \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 8 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --validation-device cuda:0,1,2,3 \
  --confirm-long-run
```

At the latest update, the run remained in epoch `23` training with
`8432/17885` train windows observed in the resume stderr log. The existing
validation history still had `23` completed rows, best/latest validation-only
`val.crps=0.25963670015335083` at epoch `23`, and no
`validation_freeze.json` yet. Run root size was about `198M`.

No ECL test access, Traffic execution, frozen-test sampling, download,
calibration, CPU fallback, large artifact relocation, or `paper/` work
occurred.

## 2026-07-27 - ECL NsDiff frozen test launch

After the sharded ECL train/validation resume completed, the user explicitly
said "训练完了，开始测试". The validation freeze was verified before test
launch: `validation_freeze.json` exists, status is
`validation_freeze_complete`, final validation history has `50` rows, selected
epoch is `46`, best validation-only `val.crps=0.24922025919155916`, and
freeze SHA256 is
`28b2694013cee8a77a7b35f4a6b0f38a839548e16c9c3427185b0402c3deb7a2`.

### Launch identity

- Test id: `20260727T222026Z`.
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/`.
- Outer PID/process group: `1027855`.
- PID start ticks: `584109550`.
- Child `timeout` PID/process group: `1027860`.
- Python PID: `1027861`.
- Launch script: `frozen_test_20260727T222026Z_launch.sh`.
- Command record: `frozen_test_20260727T222026Z_command.sh`.
- stdout/stderr:
  `frozen_test_20260727T222026Z.stdout.log` /
  `frozen_test_20260727T222026Z.stderr.log`.
- Status file: `frozen_test_20260727T222026Z_status.env`.
- Completion marker: `test_metrics_standardized.json`.
- Monitor job: `nsdiff-ecl-frozentest-20260727T222026Z`.
- Monitor config:
  `/root/.config/qqbot-training-monitor/jobs/nsdiff-ecl-frozentest-20260727T222026Z.json`.
- First monitor check: `running` at `2026-07-27T22:21:52Z`.

Command:

```bash
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py frozen-test \
  --dataset ECL \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z \
  --validation-freeze /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/validation_freeze.json \
  --seed 2021 \
  --batch-size 8 \
  --part-rows 16 \
  --score-chunk-size 16 \
  --device cuda:0 \
  --confirm-test-access
```

The wrapper runs the frozen-test export first, then runs:

```bash
/root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/rescore_nsdiff_frozen_test_standardized.py \
  --dataset ECL \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z \
  --batch-size 8 \
  --score-chunk-size 16 \
  --expected-rows 5069
```

Formal completion marker is `test_metrics_standardized.json`; the intermediate
`test_metrics.json` is original-scale diagnostic output and must not be mixed
with standardized matched comparisons. The wrapper enforces a `30h` timeout
and a `240 GiB` run-root disk limit. At launch, no ECL test parts existed.

No Traffic execution, post-hoc calibration, download, CPU fallback, large
artifact relocation, or `paper/` work occurred.

### Completion

ECL frozen test `20260727T222026Z` completed normally. `frozen_test_20260727T222026Z_status.env`
records `exit_code=0`, `reason=frozen_test_complete_after_standardized_rescore`,
and ended `2026-07-28T04:54:26Z`. QQ monitor job
`nsdiff-ecl-frozentest-20260727T222026Z` is `complete` with notification
outcome `complete`. No matching frozen-test or rescore process remains.

Coverage and artifacts:

- Raw test parts: `317`.
- Tmp parts: `0`.
- Formal coverage: `5069/5069` rows.
- Run root size: about `112G`.
- Large ignored part cache:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/sample_part_cache/test_sample_parts`.
- `test_metrics_standardized.json` SHA256:
  `c3401481c771e433f4d76c172d15cb0b5cfbf7180cbbe324bccf64cccc1ab063`.
- Original-scale diagnostic `test_metrics.json` SHA256:
  `92d2fd0960a3c8f6a91a91a19b272abb94e25028944a7c9c36644e963d30c76f`.

Formal ECL NsDiff matched train-standardized metrics from
`test_metrics_standardized.json`:

- MSE: `0.2135867707302165`.
- MAE: `0.3134204729143006`.
- sample CRPS: `0.2727794877719852`.
- D3U-style CRPS_SUM: `0.155351150306718`.
- PICP90: `0.9659281036442677`.
- sample std mean: `0.7555131511769845`.

The original-scale diagnostic metrics in `test_metrics.json` are MSE
`9772554.727101207`, MAE `305.76028977678135`, sample CRPS
`293.12834389475086`, CRPS_SUM `0.06208874260415467`, and PICP90
`0.9659280972424775`; they must not be mixed with standardized matched
comparisons.

Lightweight validation:

- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed.

No Traffic execution, post-hoc calibration, download, CPU fallback, large
artifact relocation, or `paper/` work occurred.

## 2026-07-28 - Traffic NsDiff matched protocol preparation

### Scope

This was a protocol/audit-only stage based on the completed ETTm1, Weather,
and ECL matched NsDiff results. No Traffic training, Traffic validation
sampling, Traffic frozen-test sampling, downloads, post-hoc calibration,
extra dataset test access, large artifact relocation, or `paper/` work was
started.

### Bootstrap

Read in order:

1. `AGENTS.md`;
2. `r3ddiff_analysis/CURRENT_STATE.md`;
3. `r3ddiff_analysis/NEXT_TASK.md`;
4. `r3ddiff_analysis/WORKSPACE_POLICY.md`.

Initial Git facts:

- `git status --short --branch`: `## main...origin/main [ahead 4]`.
- Recent commits: `33ba9eb`, `2d68529`, `530d83c`, `19fe316`, `c73226d`.
- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed in the primary
  artifact worktree.

### Commands

Fresh no-test preflight:

```bash
.venv/bin/python tools/run_nsdiff_matched_336_192.py preflight \
  --output r3ddiff_analysis/nsdiff_traffic_preflight_2026-07-28.json
```

Fresh no-test Traffic loader smoke:

```bash
.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke \
  --dataset Traffic \
  --batch-size 1 \
  --output r3ddiff_analysis/nsdiff_traffic_loader_audit_2026-07-28.json
```

Launch-protocol draft:

```bash
.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol \
  --dataset Traffic \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 4 \
  --device cuda:0,1,2,3 \
  --run-id '<RUN_ID>' \
  --output r3ddiff_analysis/nsdiff_traffic_launch_protocol_2026-07-28.json
```

The launch protocol JSON was then manually tightened to record Traffic-specific
budget, validation sharding, and the current GPU visibility caveat.

### Audit Results

Candidate decision: **Traffic** is the next matched NsDiff candidate because
ETTm1, Weather, and ECL have completed matched NsDiff validation freeze plus
frozen-test scoring; Traffic is the only remaining frozen-dataset NsDiff
baseline. The choice is high-risk but structurally necessary.

Fresh artifacts:

- `r3ddiff_analysis/nsdiff_traffic_preflight_2026-07-28.json`, SHA256
  `143b44f552894415c5ad5da88ec1a35fc042855f6925743abbd5a9f62dac09db`.
- `r3ddiff_analysis/nsdiff_traffic_loader_audit_2026-07-28.json`, SHA256
  `3ea56e4210efca79a9563de52d31b4a990f9a59fd1254195e91b5bdf5ee3ec9b`.
- `tools/run_nsdiff_matched_336_192.py`, SHA256
  `25ceadc80a71dffbcbb274059f009efcd9feeabe8585f61c41d2a0311e90bd3d`.

Traffic data and loader identity:

- CSV: `/root/coding/dataset/traffic/traffic.csv`.
- CSV SHA256:
  `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`.
- Rows/channels: `17544` rows, `862` channels.
- Train range: `[0,12280]`.
- Validation range: `[11944,14036]`.
- Boundary-only future test range: `[13700,17544]`.
- Train/validation windows: `11753` / `1565`.
- Expected future test windows: `3317`.
- Train-only scaler mean SHA256:
  `aa220e7b96c38ba6b4780e9326e3a7623a581c35fc0480ae637d3d6f320a9968`.
- Train-only scaler std SHA256:
  `9398e2310791b2e483149e65245e47c53f4f0ba09a48788b2d84588d0212d1d4`.
- Loader smoke recorded `test_access=forbidden`,
  `test_dataset_instantiated=false`, and `test_loader_instantiated=false`.

NsDiff identity:

- Path: `/root/coding/NsDiff`.
- Branch: clean `main`.
- Commit: `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.
- `requirements.txt` SHA256:
  `3287dcd85d743d3c9a3f89d5d91a915d1da676fb46f54f2b7511447a2a0e8206`.
- `src/experiments/NsDiff.py` SHA256:
  `3c60b0b58e6df186523abe9b088e48c394fb17526401bc4b4155feff38db4820`.
- `src/experiments/prob_forecast.py` SHA256:
  `37f95497271cc90e6fe002f159b275b27f9023c18ff1d0871a4a05907d019002`.
- `configs/nsdiff.yml` SHA256:
  `6089f7881ba9e489460500ba3de4a80b49164a2d51f3d677fa7ef1e958612d6b`.

### Prepared Protocol

Traffic no-test train/validation is prepared with:

- `seq_len=336`;
- `pred_len=192`;
- `features=M`;
- `samples=100`;
- seed `2021`;
- `epochs=50`;
- `patience=10`;
- `batch_size=4`;
- `num_worker=0`;
- intended `device=cuda:0,1,2,3`;
- `validation_device=cuda:0,1,2,3`;
- checkpoint selection by validation-only raw `val.crps`.

Proposed future command after explicit confirmation and hardware reconciliation:

```bash
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
RUN=/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/$RUN_ID
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py train-val \
  --dataset Traffic \
  --output-root "$RUN" \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 4 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --validation-device cuda:0,1,2,3 \
  --confirm-long-run
```

Future launch must register the QQ completion monitor against the actual outer
PID, PID start ticks, command fragment, run directory, status file, and
`validation_freeze.json` marker. The user-facing default progress command
after launch should report only epoch/batch or validation-shard progress; GPU,
process, and monitor diagnostics should be separate unless debugging is
requested.

### Budget And Risks

Latest ECL reference:

- ECL sharded resume validation epochs averaged about `1761.3 s` per epoch.
- ECL frozen test completed `5069/5069` rows in `317` parts.
- ECL run root is about `112G`; test part cache is about `109.7 GiB`.
- ECL raw sample tensor estimate was `116.4 GiB`.

Traffic estimate:

- Train/validation wall time: `12--36 h`, hard stop `48 h`.
- Train/validation disk: `5--30 GiB`, hard stop `50 GiB`.
- Future frozen-test raw sample tensor: about `204.5 GiB`; samples plus
  targets about `206.6 GiB`.
- Future frozen-test disk proposal: `220--280 GiB`, hard stop `320 GiB`.
- Expected future frozen-test parts: `208` at `part_rows=16`, or `415` at
  `part_rows=8`.
- Current `nvidia-smi` sees only two RTX 3090 GPUs, not four GPUs. Therefore
  the four-card Traffic command is **NO-GO** until four suitable GPUs are
  visible or the user explicitly approves a revised two-GPU protocol and
  budget.

### GO/NO-GO

Protocol preparation result: **GO for Traffic as the next candidate**.

Execution status: **NO-GO** for Traffic training, validation sampling, frozen
test, test access, downloads, post-hoc calibration, large artifact relocation,
or `paper/` work until the user explicitly confirms the relevant next stage.

No missing local data, NsDiff unsupported-loader issue, observed leakage, or
source identity mismatch was found. Active risks are Traffic's `862` channels,
time/disk scale, and the current GPU-count mismatch.

## 2026-07-28 - Traffic NsDiff two-GPU protocol revision

The user clarified: "现在就是两卡，因此允许改成两卡协议和预算". This was
treated as authorization to revise the prepared Traffic NsDiff protocol and
budget from the prior four-card request to the currently visible two-GPU
environment. It was not treated as authorization to start Traffic training,
validation sampling, frozen-test sampling, test access, downloads, post-hoc
calibration, large artifact relocation, or `paper/` work.

Bootstrap and local facts:

- `git status --short --branch`: `## main...origin/main [ahead 5]`.
- Recent commits: `c03c5d5`, `33ba9eb`, `2d68529`, `530d83c`, `19fe316`.
- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed in the primary
  artifact worktree.
- `nvidia-smi -L`: two visible RTX 3090 GPUs, `cuda:0` and `cuda:1`.
- Audit-time memory use was about `19191/24576 MiB` and `19189/24576 MiB`,
  so any future launch still needs a fresh idle/free-memory gate.

Revised Traffic no-test train/validation protocol:

- `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`.
- Seed `2021`.
- `epochs=50`, `patience=10`, `batch_size=4`, `num_worker=0`.
- `device=cuda:0,1`.
- `validation_device=cuda:0,1`.
- Checkpoint selection by validation-only raw `val.crps`.
- Test dataset, test loader, test sampling, test scoring, downloads, and
  post-hoc calibration remain forbidden.

Revised proposed command after separate long-run confirmation:

```bash
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
RUN=/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/$RUN_ID
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py train-val \
  --dataset Traffic \
  --output-root "$RUN" \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 4 \
  --num-worker 0 \
  --device cuda:0,1 \
  --validation-device cuda:0,1 \
  --confirm-long-run
```

Revised no-test train/validation budget:

- Wall time: `18--54 h` expected, hard stop `72 h`.
- Disk before any frozen-test export: `5--30 GiB` expected, hard stop
  `50 GiB`.
- QQ monitor registration remains mandatory for any future unattended long
  run and must bind the actual PID/start ticks, command fragment, run
  directory, status file, and `validation_freeze.json` completion marker.

Future Traffic frozen test remains separately unauthorized. The earlier
frozen-test raw tensor/disk estimate is unchanged: about `204.5 GiB` raw
sample tensor, about `206.6 GiB` samples plus targets, disk proposal
`220--280 GiB`, hard stop `320 GiB`; under two GPUs the future frozen-test
wall-time proposal is revised to `12--30 h`, hard stop `40 h`.

## 2026-07-28 - Traffic NsDiff switch back to RTX 2080 Ti

The user observed that RTX 3090 GPUs are persistently occupied and directed
the Traffic NsDiff protocol back to RTX 2080 Ti. This was treated as
authorization to revise the prepared protocol and budget only. It was not
treated as authorization to start Traffic training, validation sampling,
frozen-test sampling, test access, downloads, post-hoc calibration, large
artifact relocation, or `paper/` work.

Bootstrap and local facts:

- `git status --short --branch`: `## main...origin/main [ahead 6]`.
- Recent commits: `6ad960f`, `c03c5d5`, `33ba9eb`, `2d68529`, `530d83c`.
- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed in the primary
  artifact worktree.
- `nvidia-smi -L`: four visible RTX 2080 Ti GPUs.
- Audit-time GPU state:
  - `cuda:0`: `1 MiB` used, `11010 MiB` free, `0%`, `29 C`;
  - `cuda:1`: `1 MiB` used, `11010 MiB` free, `0%`, `29 C`;
  - `cuda:2`: `1 MiB` used, `11010 MiB` free, `0%`, `31 C`;
  - `cuda:3`: `1 MiB` used, `11010 MiB` free, `0%`, `28 C`.

Revised Traffic no-test train/validation protocol:

- `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`.
- Seed `2021`.
- `epochs=50`, `patience=10`, `batch_size=4`, `num_worker=0`.
- `device=cuda:0,1,2,3`.
- `validation_device=cuda:0,1,2,3`.
- Checkpoint selection by validation-only raw `val.crps`.
- Test dataset, test loader, test sampling, test scoring, downloads, and
  post-hoc calibration remain forbidden.

Revised proposed command after separate long-run confirmation:

```bash
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
RUN=/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/$RUN_ID
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py train-val \
  --dataset Traffic \
  --output-root "$RUN" \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 4 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --validation-device cuda:0,1,2,3 \
  --confirm-long-run
```

Revised no-test train/validation budget:

- Wall time: `12--36 h` expected, hard stop `48 h`.
- Disk before any frozen-test export: `5--30 GiB` expected, hard stop
  `50 GiB`.
- QQ monitor registration remains mandatory for any future unattended long
  run and must bind the actual PID/start ticks, command fragment, run
  directory, status file, and `validation_freeze.json` completion marker.

Future Traffic frozen test remains separately unauthorized. Frozen-test raw
tensor/disk estimate remains about `204.5 GiB` raw sample tensor, about
`206.6 GiB` samples plus targets, disk proposal `220--280 GiB`, hard stop
`320 GiB`; under the four-card RTX 2080 Ti environment, future frozen-test
wall-time proposal returns to `8--20 h`, hard stop `30 h`.

## 2026-07-28 - Traffic NsDiff train/validation launch

The user explicitly said "开始执行训练". This was treated as authorization to
start Traffic matched NsDiff no-test train/validation only. Traffic frozen-test
sampling, test access, downloads, post-hoc calibration, large artifact
relocation, CPU fallback, and `paper/` work remain forbidden.

### Pre-launch Checks

- `git status --short --branch`: `## main...origin/main [ahead 7]`.
- Recent commits: `2038557`, `6ad960f`, `c03c5d5`, `33ba9eb`, `2d68529`.
- `.venv/bin/python tools/check_r3ddiff_workspace.py --require-artifacts`:
  passed in the primary artifact worktree.
- NsDiff source: clean `/root/coding/NsDiff` `main` commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.
- Runner SHA256:
  `25ceadc80a71dffbcbb274059f009efcd9feeabe8585f61c41d2a0311e90bd3d`.
- Launch protocol SHA256:
  `da59d23ab860abf739eef946db9cfb55563fc7b55012189bc8041e4481248919`.
- GPU gate: four RTX 2080 Ti GPUs were visible and idle at `1 MiB` used,
  `0%` utilization, and `28--31 C`.
- Disk free: about `36.2T`; run root size before launch was about `85K`.

Fresh run-root no-test audits:

- `loader_smoke.json`: Traffic train windows `11753`, validation windows
  `1565`, `test_access=forbidden`,
  `test_dataset_instantiated=false`, `test_loader_instantiated=false`.
- `preflight.json`: local Traffic CSV present, no missing datasets, NsDiff
  source clean, formal execution still guarded by explicit long-run flag.

### Launch Identity

- Dataset: Traffic.
- Run id: `20260728T073335Z`.
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/`.
- Outer PID at launch: `24414`.
- PID start ticks: `587438464`.
- Launch script: `launch_train_val.sh`.
- Command record: `launch_command.sh`.
- Launch record: `launch_record.json`.
- stdout/stderr: `train_val.stdout.log`, `train_val.stderr.log`.
- Status file: `outer_status.env`.
- Completion marker: `validation_freeze.json`.
- Monitor job: `nsdiff-traffic-trainval-20260728T073335Z`.
- Monitor config:
  `/root/.config/qqbot-training-monitor/jobs/nsdiff-traffic-trainval-20260728T073335Z.json`.
- Monitor daemon: tmux session `training-completion-monitor`.
- First monitor check: `running` at `2026-07-28T07:36:40Z`.

Command:

```bash
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py train-val \
  --dataset Traffic \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 4 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --validation-device cuda:0,1,2,3 \
  --confirm-long-run
```

Wrapper limits:

- `48h` timeout.
- `50 GiB` run-root disk stop.
- Completion requires non-empty `validation_freeze.json`.

Initial logs:

- stdout confirms `train steps: 11753`, `val steps: 1565`, and
  `test steps: forbidden`.
- The run entered epoch `0` training.
- First observed progress after launch was about `372/11753` train batches in
  epoch `0`.

No Traffic test access, frozen-test sampling, post-hoc calibration, download,
CPU fallback, artifact relocation, or `paper/` work occurred.

## 2026-07-28 - Traffic NsDiff train/validation freeze complete

Read-only completion audit found that Traffic matched NsDiff no-test
train/validation run `20260728T073335Z` completed normally.

Run identity:

- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/`.
- `outer_status.env`: `exit_code=0`,
  `reason=validation_freeze_complete`, ended `2026-07-28T16:20:32Z`.
- `validation_freeze.json` SHA256:
  `84a742a9198e3f7a75954cf44ff63b5c328ef9534aad8b774b70f328f3842360`.
- Run-root size after completion: about `1.1G`.
- No matching Traffic train/validation process remained.
- QQ monitor job `nsdiff-traffic-trainval-20260728T073335Z` reached
  `complete` with notification outcome `complete`.

Validation selection:

- Completed epochs: `12`.
- Stop reason: validation early stop.
- Selection metric: validation-only raw `val.crps`.
- Selected epoch: `2`.
- Best `val.crps`: `0.34507987710614557`.
- Epoch-2 validation metrics include CRPS_SUM `82.77931173403805`, MAE
  `0.321674839757121`, MSE `0.4687408755191218`, and RMSE
  `0.6846465300982534`.

Frozen checkpoint SHA256:

- `model.pth`:
  `fce1a8847085a9eccd87e94279fd1228ea8b3359a8348443995a9e71dc0f0a9c`.
- `cond_pred_model.pth`:
  `336840d49c1a94952068d828fcb2ae6600e708c432ec2c333e14851f5b86659f`.
- `cond_pred_model_g.pth`:
  `2dffd3b9ecc5f9cf2690ed3c1468f05728b7738b0a9f1d7ee70ffb368ccfd907`.

Frozen-test protocol prepared, not executed:

- Protocol:
  `r3ddiff_analysis/nsdiff_traffic_frozen_test_protocol_2026-07-28.json`.
- Status: `frozen_test_protocol_requires_confirmation`;
  `test_access_authorized=false`.
- Proposed frozen-test command uses `batch_size=8`, `part_rows=16`,
  `score_chunk_size=16`, and `device=cuda:0`.
- Expected coverage is `3317` test rows in `208` parts.
- Traffic raw sample tensor estimate remains about `204.5 GiB`; samples plus
  targets about `206.6 GiB`.
- Proposed frozen-test budget is `8--20 h` and `220--280 GiB`, with hard stops
  `30 h` and `320 GiB`.

No Traffic test access, frozen-test sampling/scoring, post-hoc calibration,
download, CPU fallback, large artifact relocation, or `paper/` work occurred.

## 2026-07-28 - Traffic NsDiff frozen test launch

The user explicitly confirmed the Traffic frozen-test stage by replying
"确认". This was treated as authorization for Traffic test access only for
the validation-frozen NsDiff checkpoint and disclosed budget. Post-hoc
calibration, additional dataset test access, downloads, CPU fallback, large
artifact relocation, and `paper/` work remain forbidden.

Pre-launch checks:

- `git status --short --branch`: `## main...origin/main [ahead 8]`.
- Recent commits: `bbbe949`, `2038557`, `6ad960f`, `c03c5d5`, `33ba9eb`.
- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed.
- Traffic frozen-test protocol SHA256:
  `29319de9c27f788b4e3568fcda578a0fa050dad0d616bfde1e5a0610efcdf6eb`.
- Validation freeze SHA256:
  `84a742a9198e3f7a75954cf44ff63b5c328ef9534aad8b774b70f328f3842360`.
- Frozen checkpoint SHA256 values matched model
  `fce1a8847085a9eccd87e94279fd1228ea8b3359a8348443995a9e71dc0f0a9c`,
  condition predictor
  `336840d49c1a94952068d828fcb2ae6600e708c432ec2c333e14851f5b86659f`,
  and global condition predictor
  `2dffd3b9ecc5f9cf2690ed3c1468f05728b7738b0a9f1d7ee70ffb368ccfd907`.
- Four RTX 2080 Ti GPUs were visible and idle; `cuda:0` had `1 MiB` used,
  `11010 MiB` free, `0%` utilization, and `30 C`.
- Run-root size before frozen-test export was about `1.1G`, and no existing
  Traffic test parts were present.

Launch identity:

- Test id: `20260728T163019Z`.
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/`.
- Outer PID/session/process group: `862280`.
- PID start ticks: `590647619`.
- Launch script: `frozen_test_20260728T163019Z_launch.sh`.
- Command record: `frozen_test_20260728T163019Z_command.sh`.
- stdout/stderr:
  `frozen_test_20260728T163019Z.stdout.log`,
  `frozen_test_20260728T163019Z.stderr.log`.
- Status file: `frozen_test_20260728T163019Z_status.env`.
- Completion marker: `test_metrics_standardized.json`.

Command:

```bash
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py frozen-test \
  --dataset Traffic \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z \
  --validation-freeze /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/validation_freeze.json \
  --seed 2021 \
  --batch-size 8 \
  --part-rows 16 \
  --score-chunk-size 16 \
  --device cuda:0 \
  --confirm-test-access
```

After raw export/scoring, the wrapper runs:

```bash
/root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/rescore_nsdiff_frozen_test_standardized.py \
  --dataset Traffic \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z \
  --batch-size 8 \
  --score-chunk-size 16 \
  --expected-rows 3317
```

Wrapper limits:

- `30h` timeout.
- `320 GiB` run-root disk stop.
- Completion requires non-empty `test_metrics_standardized.json`.
- Expected coverage is `3317` rows in `208` parts at `part_rows=16`.

QQ monitor:

- Job: `nsdiff-traffic-frozentest-20260728T163019Z`.
- Config:
  `/root/.config/qqbot-training-monitor/jobs/nsdiff-traffic-frozentest-20260728T163019Z.json`.
- Registered target PID/start ticks: `862280` / `590647619`.
- First checked outcome: `running` at `2026-07-28T16:31:52Z`.

Initial status:

- `frozen_test_20260728T163019Z_status.env` reports `status=running`,
  `reason=frozen_test_running`.
- stdout confirms the runner initialized with `train steps: 11753`,
  `val steps: 1565`, and `test steps: forbidden` before the authorized
  frozen-test export path creates the test loader.
- No test part had completed at the initial post-launch check.

No post-hoc calibration, additional dataset test access, download, CPU
fallback, large artifact relocation, or `paper/` work occurred.

## 2026-07-29 - Traffic NsDiff frozen test complete

Read-only completion audit found that Traffic matched NsDiff frozen-test
export and standardized rescore finished normally.

Final status:

- Wrapper status: `exit_code=0`,
  `reason=frozen_test_complete_after_standardized_rescore`,
  `ended_at=2026-07-29T03:55:12Z`.
- Monitor job `nsdiff-traffic-frozentest-20260728T163019Z` reached
  `complete` with notification outcome `complete`.
- No matching frozen-test or rescore process remained after completion.
- Run-root usage after completion: about `193G`.

Coverage and artifacts:

- `test_metrics_standardized.json` SHA256:
  `886d412eb1df676e8845afc670f7fc88b28e0b7eef8ebb54ad401622a5a74070`.
- Original-scale diagnostic `test_metrics.json` SHA256:
  `4e697644a7bf636080b24fa67245e6b56f788387f905012c75699507f0c00270`.
- `frozen_test_20260728T163019Z_status.env` SHA256:
  `84677b6ad371e3abdeba5414a14a91eaab72860caacb452c861b278cfb321254`.
- Coverage completed exactly `3317/3317` rows in `208` parts.
- No temporary part remained under `sample_part_cache/test_sample_parts`.

Formal Traffic NsDiff matched train-standardized metrics from
`test_metrics_standardized.json`:

- MSE: `0.6670400566135615`.
- MAE: `0.3771315949270735`.
- sample CRPS: `0.38011408060167673`.
- D3U-style CRPS_SUM: `0.21911756380451192`.
- PICP90: `0.9710140010879295`.
- sample std mean: `1.0973192133104983`.

Original-scale `test_metrics.json` remains diagnostic only and must not be
mixed with standardized matched comparisons:

- MSE: `0.0010152205565445074`.
- MAE: `0.01623889070895016`.
- sample CRPS: `0.01668886897516672`.
- CRPS_SUM: `0.11848377138633363`.
- PICP90: `0.9710140010879295`.
- sample std mean: `0.04888834250581393`.

Report:
`r3ddiff_analysis/nsdiff_traffic_frozen_test_result_2026-07-29.md`.

No post-hoc calibration, additional dataset test access, download, CPU
fallback, large artifact relocation, or `paper/` work occurred. This completes
matched NsDiff frozen-test coverage for ETTm1, Weather, ECL, and Traffic.

## 2026-07-29 - RATD local matched-protocol audit

Completed the RATD matched probability baseline local protocol and
executability audit under a strict no-training/no-test/no-download/no-
calibration/no-paper boundary.

Bootstrap and workspace checks:

- Read `AGENTS.md`, `CURRENT_STATE.md`, `NEXT_TASK.md`, and
  `WORKSPACE_POLICY.md` in order.
- `git status --short --branch` in the main repository:
  `## main...origin/main [ahead 1]`.
- Recent main commits: `a803683`, `bbbe949`, `2038557`, `6ad960f`,
  `c03c5d5`.
- `.venv/bin/python tools/check_r3ddiff_workspace.py` confirmed current root
  `/root/coding/Time-Series-Library` is the primary worktree and can see
  critical artifact roots.

NsDiff four-dataset completion facts were verified from local standardized
metrics:

| Dataset | Metrics SHA256 | MSE | MAE | sample CRPS | CRPS_SUM | PICP90 | Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| ETTm1 | `f97b358686575f3c5e411eb28527f1f8ecc20866c93c2df4c8b9d65149399ef2` | `0.4303633092271083` | `0.4277945608049062` | `0.3236970471450523` | `0.6294181708825443` | `0.8057952962056921` | `11329/11329`, `89` parts |
| Weather | `c2b2aa332bfc1d5f6506ffcf5ae932d5caa8058a9ddbfa079ac198f576830675` | `0.23170585196274557` | `0.2877276140291504` | `0.2360228066607038` | `0.3012089478114434` | `0.8474969139424228` | `10348/10348`, `81` parts |
| ECL | `c3401481c771e433f4d76c172d15cb0b5cfbf7180cbbe324bccf64cccc1ab063` | `0.2135867707302165` | `0.3134204729143006` | `0.2727794877719852` | `0.155351150306718` | `0.9659281036442677` | `5069/5069`, `317` parts |
| Traffic | `886d412eb1df676e8845afc670f7fc88b28e0b7eef8ebb54ad401622a5a74070` | `0.6670400566135615` | `0.3771315949270735` | `0.38011408060167673` | `0.21911756380451192` | `0.9710140010879295` | `3317/3317`, `208` parts |

RATD repository audit:

- Path: `/root/coding/RATD`.
- Git status: `## main...origin/main` plus modified `exe_forecasting.py`.
- HEAD: `719e400` (`Update diff_models.py`).
- Local diff: default device changed from `cuda:5` to `cuda:0`.
- Stock source is an electricity-only prototype with default `seq_len=96`,
  `pred_len=168`, `target_dim=321`, hardcoded `/data/0shared/...` paths,
  mandatory test-loader construction, immediate post-training test evaluation,
  no active validation-CRPS checkpoint selection, missing
  `./dataset/TCN/ele_idx_list.pt`, and a likely
  `RATD_Forecasting.evaluate()` unpack mismatch.
- Local RATD `data/ts2vec/electricity.csv` SHA256
  `3ad8e440fe058de0b58eb28dde395dfe68cc81022e234a26cb65ddc9723ad207`,
  so it is not the R3D ECL CSV.

RATD repro pack audit:

- `r3ddiff_analysis/ratd_external_repro_pack_2026-07-28/` contains the
  manifest, adapter guide, prompt, return template, scoring tools, and NsDiff
  examples needed as design inputs.
- The NsDiff material is reusable only for phase control, artifact schema,
  shape checks, hash recording, and same-ensemble scoring. It is not a RATD
  implementation source.

Dataset audit for `seq_len=336`, `pred_len=192`, `features=M`,
`samples=100`, seed `2021`:

- ETTm1: `/root/coding/dataset/ETT-small/ETTm1.csv`, SHA256
  `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e`,
  `69680` rows, `7` channels, split ranges train `[0,34560]`, validation
  `[34224,46080]`, boundary-only test `[45744,57600]`, windows
  `34033/11329/11329`, float32 raw full-test sample size about `5.67 GiB`.
- Weather: SHA256
  `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`,
  `52696` rows, `21` channels, windows `36360/5079/10348`, raw full-test
  sample size about `15.54 GiB`.
- ECL: SHA256
  `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`,
  `26304` rows, `321` channels, windows `17885/2441/5069`, raw full-test
  sample size about `116.38 GiB`.
- Traffic: SHA256
  `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`,
  `17544` rows, `862` channels, windows `11753/1565/3317`, raw full-test
  sample size about `204.51 GiB`.

Design conclusion:

- Add a small matched runner such as `tools/run_ratd_matched_336_192.py` in
  the R3D repository and import RATD with `PYTHONPATH=/root/coding/RATD`.
- Do not call stock `exe_forecasting.py`, stock `get_dataloader()`, or
  `utils.evaluate()` in Phase 1.
- Required future smoke: no-test train/validation loader construction, one
  train-batch forward loss, tiny 100-sample validation export converted to
  `(B,100,192,C)`, target conversion to `(B,192,C)`, and same-ensemble
  standardized scoring.
- Recommended first dataset: ETTm1, due to lowest channel/disk/time risk and
  complete local D3U/NsDiff/R3D context.
- Protocol preparation: **GO**.
- Full training now: **NO-GO**.
- Frozen test now: **NO-GO**.

Reports:

- `r3ddiff_analysis/ratd_local_protocol_audit_2026-07-29.md`
- `r3ddiff_analysis/ratd_local_protocol_audit_2026-07-29.json`

No RATD source files, long training, validation sampling beyond read-only
audit, test access, frozen-test sampling, post-hoc calibration, downloads,
large artifact relocation, or `paper/` work occurred.

## 2026-07-29 - RATD ETTm1 matched wrapper smoke blocked by dependency

After the user said "开始训练", the project did not start long training because
the current task boundary required a matched RATD wrapper/smoke first and the
RATD audit had already marked stock execution as NO-GO.

Implemented `tools/run_ratd_matched_336_192.py`:

- avoids stock `exe_forecasting.py`;
- avoids stock `dataset_forecasting.get_dataloader()`;
- avoids stock `utils.evaluate()` in Phase 1;
- supports `preflight`, `loader-smoke`, and `forward-smoke`;
- binds frozen protocol `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, seed `2021`;
- constructs train/validation-only ETTm1 datasets with train-only
  `StandardScaler`;
- explicitly raises if a test split is constructed in the no-test phase;
- converts RATD model samples from `(B,S,C,L)` to intended
  `(B,S,192,C)` and targets to `(B,192,C)` in the forward-smoke path;
- uses the existing same-ensemble standardized scorer for smoke metrics.

Lightweight verification:

- `.venv/bin/python -m py_compile tools/run_ratd_matched_336_192.py` passed.
- Preflight command:
  `.venv/bin/python tools/run_ratd_matched_336_192.py preflight --dataset ETTm1 --output r3ddiff_analysis/ratd_ettm1_preflight_2026-07-29.json`
  wrote status `preflight_complete`.
- Loader smoke command:
  `.venv/bin/python tools/run_ratd_matched_336_192.py loader-smoke --dataset ETTm1 --batch-size 1 --max-rows 2 --output r3ddiff_analysis/ratd_ettm1_loader_smoke_2026-07-29.json`
  wrote status `loader_smoke_complete`.
- Forward smoke command:
  `.venv/bin/python tools/run_ratd_matched_336_192.py forward-smoke --dataset ETTm1 --batch-size 1 --max-rows 1 --smoke-config --output r3ddiff_analysis/ratd_ettm1_forward_smoke_2026-07-29.json`
  wrote status `dependency_no_go`.

ETTm1 preflight/loader facts:

- CSV SHA256:
  `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e`.
- Rows/channels: `69680` / `7`.
- Train/validation/test-boundary ranges:
  `[0,34560]`, `[34224,46080]`, `[45744,57600]`.
- Window counts: train `34033`, validation `11329`, future test `11329`.
- Train-only scaler mean/std SHA256:
  `efbb44e7d11445f1b25737c4fa7b4045edfd64e3b43a36eb4cf628f64470784c` /
  `8509f7eee3d52da66b07e2bf06e245577d9335f7e04d2cd0efe321a9a663efa0`.
- Loader smoke batch shapes:
  `observed_data`, `observed_mask`, and `gt_mask` `(1,528,7)`;
  `reference` `(1,576,7)`; `timepoints` `(1,528)`;
  `feature_id` `(1,7)`.
- `test_access=forbidden`, `test_dataset_instantiated=false`,
  `test_loader_instantiated=false`.

Forward/sampling smoke blocker:

- `RATD_Forecasting` import fails because active `.venv` lacks `diffusers`.
- Error recorded in
  `r3ddiff_analysis/ratd_ettm1_forward_smoke_2026-07-29.json`:
  `ModuleNotFoundError: No module named 'diffusers'`.
- No dependency install/download was authorized, so execution stopped
  fail-closed before forward loss, raw 100-sample export, or training.

No long training, test access, frozen-test sampling, post-hoc calibration,
download/install, large artifact relocation, or `paper/` work occurred. Future
RATD training remains **NO-GO** until dependency installation is explicitly
authorized, forward-smoke passes, and the user confirms a four-GPU
train/validation resource envelope plus QQ monitor registration.

## 2026-07-29 - RATD dependency installed and four-GPU smoke completed

After the user authorized "安装最小依赖然后开始训练", installed the minimal
missing dependency into the active `.venv`:

```bash
uv pip install --python .venv/bin/python diffusers
```

Install result:

- `diffusers==0.39.0`
- `importlib-metadata==9.0.0`
- `zipp==4.1.0`
- `safetensors` upgraded from `0.7.0` to `0.8.0`

RATD import then passed with `diffusers 0.39.0`.

Post-dependency checks:

- Preflight:
  `r3ddiff_analysis/ratd_ettm1_preflight_2026-07-29_after_deps.json`,
  status `preflight_complete`.
- Loader smoke:
  `r3ddiff_analysis/ratd_ettm1_loader_smoke_2026-07-29_after_deps.json`,
  status `loader_smoke_complete`, no test dataset or test loader.
- Forward smoke:
  `r3ddiff_analysis/ratd_ettm1_forward_smoke_2026-07-29_after_deps.json`,
  status `forward_smoke_complete`, forward loss `0.9712955951690674`, raw
  model samples `(1,100,7,528)`, converted samples `(1,100,192,7)`, target
  `(1,192,7)`, same-ensemble metrics computed.

Extended `tools/run_ratd_matched_336_192.py`:

- added `train-val`;
- added support for `cuda:0,1,2,3` parsing;
- added a matched RATD subclass to sync runtime device per DataParallel replica;
- moved RATD's non-buffer `alpha_torch` to the active replica device;
- wrapped loss and sampling modes so DataParallel can be used for both.

Validation-cost probes:

- Single-GPU 1-row train-val smoke completed under
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_trainval_20260729/`.
- Four-GPU 4-row train-val smoke completed under
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_trainval_4gpu_20260729/`.
- Four-GPU command:

```bash
.venv/bin/python tools/run_ratd_matched_336_192.py train-val \
  --dataset ETTm1 \
  --output-root r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_trainval_4gpu_20260729 \
  --device cuda:0,1,2,3 \
  --batch-size 4 \
  --val-batch-size 4 \
  --epochs 1 \
  --patience 1 \
  --validation-interval 1 \
  --max-rows 4 \
  --max-hours 0.5 \
  --progress-interval 1 \
  --confirm-long-run
```

Four-GPU smoke result:

- status `validation_freeze_complete`;
- no test access;
- selected epoch `0`;
- tiny-smoke validation CRPS `51.71669828869048`;
- checkpoint SHA256
  `b5818223b9cd38631cacd14ccef4fd22c6feef0f4cff8f967ccfea6f9c160b2e`;
- this is a smoke artifact only, not a formal baseline checkpoint.

The four-GPU smoke processed only `4` validation rows and took about four
minutes from launch to freeze. Full ETTm1 validation has `11329` rows and
requires `100` samples with `50` denoising steps per row, so direct full raw
validation CRPS every epoch is likely days-scale. Formal RATD training was not
launched because this exceeds the current confirmed resource envelope and hits
the project stop condition for resource risk. Future execution requires an
explicit decision between strict full raw-CRPS validation with resumable
multi-GPU sharding and a cheaper validation-only proxy protocol.

Report:
`r3ddiff_analysis/ratd_ettm1_dependency_and_smoke_result_2026-07-29.md`.

No formal long training, QQ monitor registration, test access, frozen-test
sampling, post-hoc calibration, large artifact relocation, or `paper/` work
occurred.

## 2026-07-29 - RATD validation sampling optimization

Optimized `tools/run_ratd_matched_336_192.py` to reduce RATD validation
sampling time before a formal launch.

Implementation:

- added vectorized sampling in the matched RATD subclass;
- merged `B * sample_chunk_size` into the batch dimension, preserving final
  sample shape `(B,S,C,L)` and downstream `(B,S,192,C)` conversion;
- retained `sample_chunk_size` as a memory/speed control;
- added `--amp` with CUDA autocast and GradScaler;
- did not modify `/root/coding/RATD` source files.

Benchmarks:

- Pre-optimization four-GPU 4-row train-val smoke: about `4 min`.
- Vectorized four-GPU 4-row smoke: `0m23.385s`.
- Vectorized b32/c100 without AMP: OOM.
- Vectorized b32/c25 without AMP: `32` rows in `1m54.708s`.
- Vectorized b16/c50 without AMP: `32` rows in `2m0.454s`.
- Vectorized b32/c100 with AMP: OOM.
- Vectorized b32/c25 with AMP: `32` rows in `1m43.197s`.
- Vectorized b64/c10 with AMP: `64` rows in `3m30.245s`.

Best stable setting so far is `val_batch_size=32`, `sample_chunk_size=25`,
`--amp`. Estimated full ETTm1 raw validation pass time is about `10h` for
`11329` rows. This is much better than the serial path but still too expensive
for raw validation every epoch. A lower-frequency strict raw-CRPS plan such as
validation every `10` epochs would have about `50h` validation budget plus
training time.

Report:
`r3ddiff_analysis/ratd_ettm1_sampling_optimization_2026-07-29.md`.

Formal long training was not launched because the optimized resource envelope
still requires explicit confirmation. No QQ monitor registration, test access,
frozen-test sampling, post-hoc calibration, large artifact relocation, or
`paper/` work occurred.

## 2026-07-29 - Unified validation proxy policy for RATD and future reproductions

The user selected the cheaper validation-only proxy direction after the RATD
raw-validation cost audit and asked whether differing validation strategies
would be unfair. The adopted rule is an information-budget rule rather than a
compute-equality rule:

- checkpoint/model selection may use only train/validation information;
- each reproduced model may use a model-appropriate validation-only proxy
  metric, such as diffusion loss or the original method's validation loss;
- the selector name, selected epoch, checkpoint hash, and validation history
  must be recorded;
- after checkpoint selection, the frozen checkpoint must receive a raw
  100-sample validation ensemble audit before any later frozen-test request;
- final frozen-test metrics remain raw-to-raw and same-ensemble
  MSE/MAE/sample CRPS/CRPS_SUM/PICP, with no post-hoc calibration.

This avoids making RATD run full 100-sample/50-step validation at every epoch
while preserving fairness at the decision boundary that matters: no model gets
test feedback or post-hoc spread tuning.

Repository changes:

- `AGENTS.md` now records the stable validation information-budget rule for
  future external probability model reproductions.
- `tools/run_ratd_matched_336_192.py` now supports
  `--checkpoint-selection proxy_loss|raw_crps`; `train-val` defaults to
  `proxy_loss`.
- `r3ddiff_analysis/NEXT_TASK.md` now points to the formal RATD ETTm1
  proxy-loss no-test train/validation launch.

No formal long training, QQ monitor registration, test access, frozen-test
sampling, post-hoc calibration, large artifact relocation, or `paper/` work
occurred during this policy/code update.

Lightweight validation:

- `.venv/bin/python -m py_compile tools/run_ratd_matched_336_192.py` passed.
- `.venv/bin/python tools/check_r3ddiff_workspace.py` passed in the primary
  worktree.
- RATD ETTm1 preflight wrote
  `r3ddiff_analysis/ratd_ettm1_preflight_proxy_policy_2026-07-29.json` with
  status `preflight_complete`.
- Four-GPU proxy smoke
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_proxy_policy_20260729_v4/`
  completed with `validation_freeze_complete`; its validation history selected
  epochs by `validation proxy diffusion loss` with no per-epoch raw metrics,
  then `validation_freeze.json` recorded the selected checkpoint's raw
  100-sample validation audit. This smoke checkpoint is ignored and is not a
  formal baseline artifact.

## 2026-07-29 - Launched RATD ETTm1 proxy-loss train/validation

Formal RATD ETTm1 no-test train/validation was launched after the proxy policy
update.

- Run directory:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053040Z/`.
- tmux session: `ratd-ettm1-trainval-20260729T053040Z`.
- Wrapper PID/start ticks: `1053415` / `595328573`.
- Python child PID: `1053418`.
- QQ monitor job: `ratd-ettm1-trainval-20260729T053040Z`.
- Monitor command used:
  `/root/.local/bin/training-completion-monitor register --name ratd-ettm1-trainval-20260729T053040Z --display-name 'RATD ETTm1 proxy train/validation 20260729T053040Z' --target-pid 1053415 --expected-command-fragment launch_train_val.sh --run-dir /root/coding/Time-Series-Library/r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053040Z --status-file /root/coding/Time-Series-Library/r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053040Z/train_val_status.json --completion-marker /root/coding/Time-Series-Library/r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053040Z/validation_freeze.json --replace`.
- Command configuration: `cuda:0,1,2,3`, `batch_size=32`,
  `val_batch_size=32`, `epochs=50`, `patience=10`,
  `validation_interval=1`, `--amp`, `sample_chunk_size=25`,
  `--checkpoint-selection proxy_loss`, `max_hours=96`.
- Initial structured progress after launch showed status `running`, phase
  `train`, epoch `0`, train batch `120/1064`, no validation metric yet.

An earlier launch attempt under
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T052848Z/`
did not enter Python, wrote empty stdout/stderr logs, and was not monitor
registered. It is an ignored failed launch directory, not a formal artifact.

No test dataset/loader/test scoring, frozen-test sampling, post-hoc
calibration, large artifact relocation, or `paper/` work occurred.

The run failed before validation freeze:

- Ended: `2026-07-29T05:35:54Z`.
- Exit code: `1`.
- Last structured phase: `validation_proxy`, epoch `0`, validation batch
  `340/355`, rows `10880/11329`.
- Cause: the final validation proxy batch had fewer rows than the four
  DataParallel devices, causing one replica to receive no `batch` argument and
  raise `RatdTaskModule.forward() missing 1 required positional argument:
  'batch'`.

Fix:

- `tools/run_ratd_matched_336_192.py` now uses a `task_forward` helper that
  keeps normal batches on DataParallel but routes undersized tail batches
  through the unwrapped primary-device module. This preserves all validation
  rows without dropping the tail batch.
- `.venv/bin/python -m py_compile tools/run_ratd_matched_336_192.py` passed.
- Tail-batch proxy smoke
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_tail_batch_proxy_20260729/`
  passed with `max_rows=5`, `batch_size=4`, `val_batch_size=4`,
  `--checkpoint-selection proxy_loss`, and status
  `validation_freeze_complete`.

No CPU fallback, test access, frozen-test sampling, post-hoc calibration, large
artifact relocation, or `paper/` work occurred.

Relaunch:

- Commit before relaunch: `09edc8c`.
- New run directory:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053845Z/`.
- tmux session: `ratd-ettm1-trainval-20260729T053845Z`.
- Wrapper PID/start ticks: `1249375` / `595377163`.
- Python child PID: `1249378`.
- QQ monitor job: `ratd-ettm1-trainval-20260729T053845Z`.
- Monitor status confirmed `running` at `2026-07-29T05:40:38Z`.
- Structured progress at `2026-07-29T05:40:54Z`: phase `train`, epoch `0`,
  train batch `380/1064`, no validation metric yet.

The relaunch keeps the same no-test proxy-loss protocol and four-GPU
configuration. These running-state notes are not a validation-freeze result.

## 2026-07-29 - SimDiff portable matched reproduction guard

Prepared a lightweight, Git-trackable guard package so SimDiff can be
reproduced on another server without drifting to the official paper/default
protocol.

Added files:

- `r3ddiff_analysis/simdiff_matched_336_192_data_manifest_v1.json`;
- `r3ddiff_analysis/simdiff_matched_336_192_protocol_v1.json`;
- `r3ddiff_analysis/simdiff_matched_336_192_portable_reproduction.md`;
- `tools/run_simdiff_matched_336_192.py`.

Scope and boundaries:

- No training, sampling, test-producing execution, downloads, paper work, or
  ignored artifact movement occurred.
- SimDiff remains point-only supplementary evidence for MSE/MAE. Its
  probability metrics remain excluded unless raw sample semantics are
  separately audited.
- The portable preflight verifies dataset SHA256, rows, channel counts,
  split ranges, window counts, this repository identity, and SimDiff source
  identity using only the Python standard library.
- The command generator forces `seq_len=336`, `pred_len=192`, `features=M`,
  and seed `2021`, overriding official-default settings such as ETTm1
  `1440/192`, Weather `1440/672`, ECL `720/168`, and Traffic `1440/168`.
- The command generator preserves the official SimDiff per-dataset main
  hyperparameters where possible while replacing only the comparison protocol
  dimensions.
- Stock SimDiff constructs a test loader inside `train()` and calls `test()`
  immediately after training. Therefore generated stock commands are labeled
  as continuous train/validation/final-test commands requiring explicit
  resource and test-access authorization, not no-test validation-only runs.

Validation:

- `python -m json.tool` passed for both new JSON files.
- `python -m py_compile tools/run_simdiff_matched_336_192.py` passed.
- Current-server preflight passed against `/root/coding/dataset` and clean
  `/root/coding/SimDiff` commit
  `36bc1514a9dc46d3d10f36053ff1675dc2b67ce7`.
- Verified window counts:
  - ETTm1 train/val/test `34033/11329/11329`;
  - Weather `36360/5079/10348`;
  - ECL `17885/2441/5069`;
  - Traffic `11753/1565/3317`.
- A generated ETTm1 command was inspected and includes matched
  `--seq_len 336 --pred_len 192 --features M` plus the official ETTm1 SimDiff
  hyperparameter profile.

## 2026-07-30 - RATD ETTm1 proxy-loss validation freeze complete

RATD ETTm1 no-test train/validation run `20260729T053845Z` completed normally.

- Run directory:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053845Z/`.
- Wrapper PID/start ticks: `1249375` / `595377163`.
- Python child PID: `1249378`.
- QQ monitor job: `ratd-ettm1-trainval-20260729T053845Z`; monitor outcome
  `complete`.
- Outer status: exit code `0`, reason `validation_freeze_complete`, ended
  `2026-07-29T16:21:19Z`.
- Completion marker: `validation_freeze.json`, ended
  `2026-07-29T16:21:14Z`.

Checkpoint selection:

- Selector: validation-only proxy diffusion loss.
- Selected epoch: `1`.
- Selection metric: `0.5509694370192709`.
- Checkpoint:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053845Z/checkpoints/best_epoch_001.pth`.
- Checkpoint SHA256:
  `c7d40d72851c7c1b4843600ddca1d5c0f91a3069a37fd765bbadaa5cdeddc9f2`.

Validation audit:

- Raw validation audit coverage: `11329/11329` ETTm1 validation windows.
- Raw sample ensemble: `100` samples, same ensemble for all reported metrics.
- MSE `1.517859638559281`.
- MAE `0.9037852971093989`.
- sample CRPS `0.8242536819487704`.
- D3U-style CRPS_SUM `1.050364318423685`.
- PICP90 `0.20694467212253426`.
- sample std mean `0.1636706419261146`.

Risk:

- The selected RATD checkpoint's raw validation audit is poor relative to the
  existing matched NsDiff ETTm1 frozen-test row and has severe undercoverage
  (`PICP90=0.2069`). This is a model/protocol quality risk to inspect before
  spending frozen-test budget, unless the user explicitly wants the raw
  protocol-matched negative baseline.

Boundary:

- `test_access_before_freeze=false`.
- No test dataset/loader/test scoring was instantiated during train/validation.
- No frozen-test sampling, post-hoc calibration, downloads, large artifact
  relocation, or `paper/` work occurred.
- Frozen test remains forbidden until separately authorized.

## 2026-07-30 - Added official-semantics audit guard for future reproductions

After inspecting RATD's suspicious ETTm1 validation audit, the project added a
stable guard to `AGENTS.md` for future external model reproductions.

New requirement:

- Before writing a matched runner or launching training, audit the official
  repository's training loss, validation/checkpoint selection,
  sampling/evaluate path, mask semantics, normalization/inverse-normalization,
  retrieval/reference/conditioning construction, seeds, and output shape.
- A runnable adapter, import success, shape smoke, or scoring script success is
  not sufficient evidence of a faithful reproduction.
- Any stock-code issue such as test leakage, hardcoded paths, unpacking errors,
  or train/inference mismatch must become an explicit adapter design decision
  and risk record before long execution.

Motivation:

- RATD exposed exactly this failure mode: the adapter reached a runnable
  four-GPU no-test train/validation freeze, but later inspection showed likely
  semantic mismatches around validation loss and reference conditioning.

No training, sampling, test access, calibration, downloads, large artifact
movement, or `paper/` work occurred for this rules update.

## 2026-07-30 - Partial RATD official-semantics repair

Started repairing the RATD matched adapter after official-code inspection showed
that the previous ETTm1 validation freeze was suspect.

Findings addressed:

- The validation proxy path had called the training forward pass by default
  (`model(batch)`, equivalent to `is_train=1`). The runner now exposes
  `mode="val_loss"` and calls `model(batch, is_train=0)` for checkpoint
  selection proxy loss, matching the official future-mask validation intent.
- Sampling now passes `reference` through the matched vectorized diffusion
  path, avoiding the previous train/sampling mismatch where training loss could
  use reference conditioning but raw sampling did not.
- Reference conditioning is now explicit via
  `--reference-mode disabled|nearest_train_history`. The runner no longer
  silently uses fixed placeholder references as the default.
- `nearest_train_history` constructs references from train-only standardized
  historical windows using cosine similarity and excludes the query itself for
  train self-reference. This is a lightweight semantic repair, not yet a
  formal scalable retrieval-cache implementation for long training.

Validation completed:

- `.venv/bin/python -m py_compile tools/run_ratd_matched_336_192.py` passed.
- `.venv/bin/python tools/check_r3ddiff_workspace.py` passed in the primary
  worktree.
- Loader smoke with `--reference-mode disabled` passed and wrote
  `r3ddiff_analysis/ratd_semantics_loader_disabled_2026-07-30.json`.
- Loader smoke with `--reference-mode nearest_train_history` passed and wrote
  `r3ddiff_analysis/ratd_semantics_loader_nearest_ref_2026-07-30.json`.

Blocked validation:

- CUDA forward smokes for both reference modes were attempted but failed before
  model construction with `RuntimeError: No CUDA GPUs are available`.
- Per project policy, no CPU fallback was used.

Boundary:

- No long training, test dataset/loader/test scoring, frozen-test sampling,
  post-hoc calibration, downloads, large artifact relocation, or `paper/`
  work occurred.
- The previous RATD ETTm1 validation freeze remains suspect and must not be
  advanced to frozen test.

## 2026-07-30 - RATD official-semantics CUDA smoke validation

CUDA recovered and the corrected RATD adapter was validated with lightweight
no-test CUDA smokes.

Forward smokes:

- `--reference-mode disabled` wrote
  `r3ddiff_analysis/ratd_semantics_forward_disabled_2026-07-30.json`.
- `--reference-mode nearest_train_history` wrote
  `r3ddiff_analysis/ratd_semantics_forward_nearest_ref_2026-07-30.json`.
- Both completed with `forward_smoke_complete`, `test_access=forbidden`,
  raw model sample shape `(1,100,7,528)`, converted sample shape
  `(1,100,192,7)`, target shape `(1,192,7)`, and same-ensemble metrics.

Corrected train/validation smokes:

- `reference_mode=disabled` with AMP completed under
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_semantics_trainval_20260730/`
  with `validation_freeze_complete`.
- `reference_mode=nearest_train_history` with AMP completed but produced NaN
  raw-audit metrics, so this configuration is not safe.
- `reference_mode=nearest_train_history` without AMP completed under
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_semantics_trainval_nearest_ref_noamp_20260730/`
  with finite raw-audit metrics.
- The runner now fail-closes on `train-val --reference-mode
  nearest_train_history --amp` until that path is separately stabilized.

No long training, test access, frozen-test sampling, post-hoc calibration,
downloads, large artifact relocation, or `paper/` work occurred. The previous
RATD ETTm1 validation freeze remains suspect and must not be advanced to
frozen test.

## 2026-07-30 - RATD official TCN reference path audit

The user rejected using `reference_mode=disabled` or the lightweight
`nearest_train_history` mode as a formal RATD reproduction. The RATD baseline
must use RATD reference conditioning, and the reference generator must follow
the official TCN path or audited official artifacts.

Official audit outputs:

- `r3ddiff_analysis/ratd_official_reference_audit_2026-07-30.md`;
- `r3ddiff_analysis/ratd_official_reference_audit_2026-07-30.json`.

Verified facts:

- RATD README points to `TCN-master/retrieval.py` with
  `python retrieval.py --type encode` and
  `python retrieval.py --type retrieval`.
- `TCN-master/config/retrieval_ele.yaml` points to encoder checkpoint
  `/root/coding/RATD/TCN-master/training/electricity__test1_20240421_163624/model.pt`,
  history vectors `./dataset/TCN/ele_hisvec_list.pt`, and reference output
  `./dataset/TCN/ele_id_list.pt`.
- The encoder checkpoint exists, but the checkpoint is pickled as
  `TCN.word_cnn.model.TCN`.
- The local `TCN-master/TCN/word_cnn/` module is absent, and import probe with
  `PYTHONPATH=/root/coding/RATD/TCN-master` fails with
  `ModuleNotFoundError: No module named 'TCN.word_cnn'`.

Additional stock-code blockers:

- `retrieval.py` imports the missing `TCN.word_cnn.model.TCN`.
- `all_retrieval()` uses undefined variable `x`.
- The main block writes `config["reitrieval"]["encoder"]` although the YAML
  key is `retrieval`.
- argparse choices include `"retrival"` but later code checks `"retrieval"`.
- The config writes `ele_id_list.pt`, while `dataset_forecasting.py` reads
  `ele_idx_list.pt`.

Runner guard:

- `tools/run_ratd_matched_336_192.py train-val` now fail-closes on full formal
  runs (`--max-rows 0`) with diagnostic-only reference modes
  `disabled` or `nearest_train_history`.
- These modes remain available only for small smokes with `--max-rows > 0`.

Conclusion:

- Formal RATD retraining remains blocked until the official TCN reference
  generator or official matched reference artifacts are restored and audited.
- The previous RATD ETTm1 validation freeze remains suspect and must not be
  advanced to frozen test.
- No long training, test access, frozen-test sampling, post-hoc calibration,
  downloads, large artifact relocation, or `paper/` work occurred.

## 2026-07-30 - RATD official artifact/checkpoint recovery attempt

The user asked to try the second recovery direction for faithful RATD
reference conditioning. This stage checked whether public official artifacts or
the existing local official checkpoint could restore a matched no-test
reference generator.

Outputs:

- `r3ddiff_analysis/ratd_official_artifact_attempt_2026-07-30.md`;
- `r3ddiff_analysis/ratd_official_artifact_attempt_2026-07-30.json`.

Public evidence checked:

- `https://github.com/stanliu96/RATD/issues/1`;
- `https://github.com/stanliu96/RATD/issues/3`;
- `https://github.com/stanliu96/RATD/issues`;
- `https://github.com/stanliu96/RATD`.

Findings:

- Public search found no usable official matched `336/192` reference artifacts.
- The official repository issue tracker instead corroborates the same blockers:
  missing `TCN.word_cnn`, missing `ele_idx_list.pt`, and reference-use
  questions remain open.
- A temporary import-compatible class map was used only to unpickle the local
  official checkpoint
  `/root/coding/RATD/TCN-master/training/electricity__test1_20240421_163624/model.pt`.
- The checkpoint root class is `TCN.word_cnn.model.TCN`, with required
  internal classes `TCN.tcn.TemporalConvNet`, `TemporalBlock`, and `Chomp1d`.
- The checkpoint top-level modules are `encoder/tcn/decoder/drop`.
- `encoder` is `torch.nn.Linear` with `encoder.weight` shape `(96,96)`;
  `decoder.weight` shape is `(96,400)`.
- For a synthetic electricity-shaped stock retrieval input `(1,321,96)`, the
  plausible encode route `encoder(x)->transpose(1,2)->tcn(...)` produces a
  finite `(1,400,321)` representation.
- This proves the local official checkpoint is tied to `L=96`; the official
  config also uses `H=168`. The frozen matched protocol requires
  `seq_len=336` and `pred_len=192`.

Conclusion:

- **NO-GO** for formal RATD matched retraining through the second recovery
  direction at this time.
- The checkpoint probe is useful evidence, but using it for 336-step histories
  would require architecture surgery, slicing/pooling, or retraining a TCN
  encoder. That would be a non-official adapter, not faithful RATD, unless
  later validated against official artifacts.
- No long training, validation sampling, test access, frozen-test sampling,
  post-hoc calibration, downloads, large artifact relocation, or `paper/` work
  occurred.

## 2026-07-30 - RATD adapter reproduction protocol and smokes

The user authorized the best-effort reproduction path: "尽可能复现这个模型，
然后开始训练吧". This explicitly selects a non-official adapter baseline,
not faithful official RATD.

Protocol files:

- `r3ddiff_analysis/ratd_adapter_reproduction_protocol_2026-07-30.md`;
- `r3ddiff_analysis/ratd_adapter_reproduction_protocol_2026-07-30.json`.

Runner changes:

- `tools/run_ratd_matched_336_192.py train-val` now allows full
  `nearest_train_history` only with `--adapter-reproduction`.
- `reference_mode=disabled` remains blocked for full formal runs.
- The adapter precomputes per-run train/validation reference-index caches with
  manifest hashes; training reads cached top-3 train-only reference indices
  instead of doing per-item retrieval.
- Launch/freeze records include `baseline_label=RATD_adapter_reproduction` and
  `official_faithful_reproduction=false`.

Lightweight validation:

- `.venv/bin/python -m py_compile tools/run_ratd_matched_336_192.py` passed.
- CUDA probe found four RTX 2080 Ti devices.
- Loader smoke passed:
  `r3ddiff_analysis/ratd_adapter_loader_smoke_2026-07-30.json`.
- Forward smoke passed:
  `r3ddiff_analysis/ratd_adapter_forward_smoke_2026-07-30.json`.
- One-epoch four-GPU train/validation smoke passed:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_adapter_trainval_20260730T_adapter/`.

Boundary:

- No test split/loader/scoring, frozen-test sampling, post-hoc calibration,
  downloads, large artifact relocation, or `paper/` work occurred.
- AMP remains disabled for the formal adapter run because the earlier
  `nearest_train_history --amp` smoke produced NaN raw-audit metrics.

## 2026-07-30 - RATD adapter ETTm1 train/validation launch

Formal ETTm1 RATD adapter no-test train/validation was launched from committed
code `a57d85e`.

Run identity:

- run directory:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260730T025958Z_adapter/`;
- tmux session: `ratd-ettm1-adapter-trainval-20260730T025958Z`;
- Python PID/start ticks: `69960` / `603061299`;
- stdout/stderr:
  `train_val.stdout.log` / `train_val.stderr.log`;
- status file: `train_val_status.json`;
- completion marker: `validation_freeze.json`;
- QQ monitor job: `ratd-ettm1-adapter-trainval-20260730T025958Z`.

Configuration:

- dataset `ETTm1`, `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, seed `2021`;
- devices `cuda:0,1,2,3`;
- `batch_size=32`, `val_batch_size=32`;
- `epochs=50`, `patience=10`, `validation_interval=1`;
- `checkpoint_selection=proxy_loss`;
- `reference_mode=nearest_train_history`;
- `--adapter-reproduction`;
- `sample_chunk_size=25`;
- no AMP;
- no test access, frozen-test sampling, or post-hoc calibration.

Launch notes:

- A first empty background launch
  `ratd-ettm1-adapter-trainval-20260730T025838Z` exited before writing status;
  its monitor job was disabled to avoid a false notification.
- The tmux launch entered training. Initial status at
  `2026-07-30T03:01:15Z` showed phase `train`, epoch `0`, train batch
  `320/1064`, average train loss `0.2846252789022401`, and no validation
  metric yet.

## 2026-07-31 - RATD adapter ETTm1 validation freeze and frozen-test smoke

The ETTm1 RATD adapter train/validation run completed:

- run directory:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260730T025958Z_adapter/`;
- completion marker: `validation_freeze.json`;
- status: `validation_freeze_complete`;
- selected epoch: `1`;
- selector: validation-only proxy diffusion loss;
- selection metric: `0.41501096658088366`;
- checkpoint SHA256:
  `1a99c93e22b5f8a7288d76eae98f32f6595c920b9c0f69293488d0a26abfad3f`;
- QQ monitor outcome: `complete`.

Raw validation audit from the selected checkpoint:

- MSE `1.1894382410921822`;
- MAE `0.7594895133223207`;
- sample CRPS `0.6884665867516572`;
- D3U-style CRPS_SUM `0.8074173960735807`;
- PICP90 `0.23196612202564845`.

The user then authorized frozen test access by saying "进行测试". The RATD
adapter runner was extended with a `frozen-test` command that:

- requires `--confirm-test-access`;
- loads only the validation-frozen checkpoint;
- keeps `baseline_label=RATD_adapter_reproduction`;
- builds a test loader only after explicit authorization;
- retrieves train memory for test queries only;
- writes resumable raw part caches under
  `sample_part_cache/test_sample_parts`;
- computes MSE, MAE, sample CRPS, D3U-style CRPS_SUM, and PICP from the same
  raw 100-sample ensemble;
- forbids AMP and post-hoc calibration.

Lightweight checks:

- `.venv/bin/python -m py_compile tools/run_ratd_matched_336_192.py` passed.
- CUDA probe found four RTX 2080 Ti devices.
- Two-row frozen-test smoke passed under
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_frozen_test_adapter_20260731/`
  with coverage `2/2`.

Launch correction:

- Initial full-test launch attempt
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260731T004524Z_adapter_frozen_test/`
  inherited the smoke default `max_rows=2`, so it was a diagnostic 2-row
  launch, not a full frozen test.
- That tmux run was stopped before being treated as a formal result, and its
  QQ monitor job `ratd-ettm1-adapter-frozentest-20260731T004524Z` was disabled.
- `tools/run_ratd_matched_336_192.py` was fixed so `frozen-test` defaults to
  full coverage (`max_rows=0`); future smokes must pass `--max-rows`
  explicitly.

## 2026-07-31 - RATD adapter ETTm1 full frozen-test launch

Formal full ETTm1 RATD adapter frozen test was launched from committed code
`11a7e79`.

Run identity:

- run directory:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260731T004749Z_adapter_frozen_test/`;
- tmux session: `ratd-ettm1-adapter-frozentest-20260731T004749Z`;
- Python PID/start ticks: `2356012` / `610908399`;
- stdout/stderr:
  `frozen_test.stdout.log` / `frozen_test.stderr.log`;
- status file: `frozen_test_status.json`;
- completion marker: `test_metrics.json`;
- QQ monitor job: `ratd-ettm1-adapter-frozentest-20260731T004749Z`.

Configuration:

- validation freeze:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260730T025958Z_adapter/validation_freeze.json`;
- dataset `ETTm1`, `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, seed `2021`;
- `--max-rows 0`, expected rows `11329`, expected parts `355`;
- devices `cuda:0,1,2,3`;
- `batch_size=32`;
- `reference_mode=nearest_train_history`;
- `--adapter-reproduction`;
- `sample_chunk_size=25`;
- no AMP;
- raw-to-raw scoring, no post-hoc calibration.

Initial status at `2026-07-31T00:50:25Z` showed phase
`frozen_test_sampling`, part `1/355`, rows `32/11329`, skipped rows `0`.

## 2026-07-31 - RATD adapter ETTm1 completion and Weather launch

The ETTm1 RATD adapter frozen test completed under
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260731T004749Z_adapter_frozen_test/`.
Coverage is `11329/11329` rows in `355` parts. Same-raw-ensemble metrics are
MSE `0.9555176697319944`, MAE `0.7334442388245296`, sample CRPS
`0.6631295612963539`, D3U-style CRPS_SUM `1.0927050170782353`, and PICP90
`0.21710066926850183`. This remains `RATD_adapter_reproduction`, not a
faithful official RATD result; no calibration was used.

Weather matched support was added and audited:

- CSV `/root/coding/dataset/weather/weather.csv`, SHA256
  `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`;
- `52696` rows and `21` channels;
- train/validation/test ranges `[0,36887]`, `[36551,42157]`,
  `[41821,52696]`;
- windows `36360/5079/10348` at `336/192/M`;
- runner float64 train-only scaler mean/std hashes
  `7796a7bad42925747c2c2fe7d6d7fb92f820da719c5655d41b8e44f3804b9160` /
  `0c07fbdc2b0d1cd44e4139a70afc46484ffdab7b7a2a30447631c0cab7a7494f`.

The runner now fail-closes on data shape/window mismatches, invalid
reference-index cache shapes/hashes, and frozen-test dataset/protocol/scaler/
reference identity mismatches. Lightweight outputs:

- `r3ddiff_analysis/ratd_weather_preflight_2026-07-31.json`;
- `r3ddiff_analysis/ratd_weather_loader_smoke_disabled_2026-07-31.json`;
- `r3ddiff_analysis/ratd_weather_loader_smoke_nearest_ref_2026-07-31.json`;
- `r3ddiff_analysis/ratd_weather_forward_smoke_2026-07-31.json`;
- one-epoch four-GPU no-test smoke
  `r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/smoke_adapter_trainval_20260731/`.

All smokes passed without AMP or test construction. The forward smoke
produced `(1,100,192,21)` samples and `(1,192,21)` targets. The one-epoch
smoke completed a validation-only proxy selection and finite raw 100-sample
audit; it is diagnostic only.

The end-to-end resource and transition contract is
`r3ddiff_analysis/ratd_weather_end_to_end_protocol_2026-07-31.json`. It records
train/validation expected `24--40 h` with `48 h` hard limit, frozen test
expected `12--24 h` with `30 h` / `24 GiB` hard limits, four RTX 2080 Ti
devices, seed `2021`, no AMP, no calibration, train restart/reference-cache
recovery semantics, and resumable frozen-test parts.

Formal no-test train/validation launch:

- root:
  `r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260731T174727Z_adapter/`;
- command: `train-val --dataset Weather`, `cuda:0,1,2,3`, batch/val batch
  `32`, epochs `50`, patience `10`, proxy-loss selector,
  `nearest_train_history`, sample chunk `25`, no AMP, test forbidden;
- PID/start ticks `2462944/617037958`;
- tmux `ratd-weather-adapter-trainval-20260731T174727Z`;
- QQ job `ratd-weather-adapter-trainval-20260731T174727Z`, confirmed running;
- runner SHA256
  `8157558554d9d6a6b90106d733682ef0805fcc9f0495a187de2fc32ac0d9a3a1`.

A fail-closed handoff supervisor was also launched with PID/start ticks
`2668836/617096181`, tmux
`ratd-weather-adapter-end-to-end-20260731T174727Z`, and a separately registered
QQ monitor job. It waits for the training PID identity to end, validates the
Weather freeze plus finite raw validation metrics and exact runner identity,
then and only then launches the authorized frozen test under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260731T174727Z_adapter_frozen_test/`.
The frozen test will receive its own QQ registration and is guarded by NVML,
CUDA, disk, timeout, raw-to-raw, no-AMP, no-calibration, and train-only
retrieval checks.

## 2026-08-01 - Weather RATD validation-audit OOM recovery launch

The formal Weather RATD adapter run completed its training/validation proxy
selection but failed closed during the final selected-checkpoint raw
100-sample validation audit:

- training root:
  `r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260731T174727Z_adapter/`;
- `12` validated epochs, early stopping `10/10`;
- selected epoch `1` by validation-only proxy diffusion loss
  `0.15040459290666125`;
- checkpoint SHA256
  `f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`;
- original raw-audit compute: validation batch `32`, sample chunk `25`;
- failure: GPU 0 OOM requesting `2.12 GiB` with `1.96 GiB` free;
- no `validation_freeze.json`, no test access, and no frozen-test directory.

The original end-to-end supervisor stopped with code `92` and reason
`training_stopped_without_validation_freeze`. QQ monitor records successful
failed/stopped notifications at `2026-07-31T21:12:48Z/21:12:49Z`. All four
GPUs later passed NVML and CUDA checks.

At the user's direction, recovery keeps the selected checkpoint and does not
retrain. `tools/run_ratd_matched_336_192.py` now provides a guarded,
no-test `validation-audit` command. It verifies the original launch/history,
checkpoint hash, train-only reference-cache index hashes, data/scaler/protocol
identity, and writes resumable raw validation sample parts before same-ensemble
scoring. Test data is not instantiated.

Smokes:

- two-row primary-device audit, batch `2`, sample chunk `5`:
  `smoke_validation_audit_recovery_20260801`, complete;
- eight-row four-GPU audit, batch `8`, sample chunk `10`:
  `smoke_validation_audit_recovery_4gpu_20260801`, complete;
- four-GPU smoke used about `2251--2261 MiB` per card, versus the original
  OOM path's roughly `8.79 GiB` process usage on GPU 0.

Formal recovery protocol:
`r3ddiff_analysis/ratd_weather_validation_audit_recovery_protocol_2026-08-01.json`.
It freezes batch `8`, sample chunk `10`, four RTX 2080 Ti GPUs, no AMP,
`5079` validation rows, raw `100` samples, test forbidden, expected
`16--22 h`, `30 h` timeout, about `8 GiB` expected and `12 GiB` hard disk
limit. Parts are resumable in the same training root.

Launch identity:

- started `2026-08-01T00:56:09Z`;
- wrapper PID/start ticks `2384293/619598242`;
- tmux `ratd-weather-validation-audit-recovery-20260801T005455Z`;
- QQ job `ratd-weather-validation-audit-recovery-20260801T005455Z`, confirmed
  `running` at `2026-08-01T00:56:42Z`;
- progress `validation_audit_recovery_status.json`;
- outer status `validation_audit_recovery_outer_status.env`;
- completion marker `validation_freeze.json`.

This recovery does not automatically enter Weather test. The memory-safe
configuration's frozen-test runtime must be reassessed after validation
freeze against the previously recorded `30 h` test limit.

While Weather continued, a CPU-only static capacity audit instantiated the
unchanged formal RATD model for `21`, `321`, and `862` channels. Parameter
counts were `10,807,569`, `10,812,369`, and `10,821,025` (all about `41 MiB`),
so weights are not the high-dimensional bottleneck. Source audit of
`ReferenceModulatedCrossAttention` confirms feature-axis `K x K` attention.
For FP32 batch 1, the combined `sim`, `attn`, and `context_attn` tensors across
four residual blocks have approximate size lower bounds `0.01 GiB` for
Weather, `2.36 GiB` for ECL, and `17.01 GiB` for Traffic, before other
activations and gradients. Therefore ECL and Traffic each require a dedicated
batch-1 forward/backward CUDA memory smoke after the Weather runner identity
is released. This audit did not use a GPU, instantiate test data, or modify
the running runner; it is a resource-risk gate, not an observed OOM result.

## 2026-08-01 - Weather RATD validation freeze and frozen-test resource gate

The checkpoint-only Weather raw validation-audit recovery completed under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260731T174727Z_adapter/`.
It exported `5079/5079` rows as `635` contiguous parts and wrote the canonical
`validation_freeze.json` at `2026-08-01T19:35:33Z`. The outer wrapper exited
code `0`; QQ job
`ratd-weather-validation-audit-recovery-20260801T005455Z` recorded
`outcome=complete`, `notified_outcome=complete`.

Freeze identity and boundary:

- label `RATD_adapter_reproduction`, not faithful official RATD;
- selected epoch `1` by validation-only proxy diffusion loss
  `0.15040459290666125`;
- checkpoint SHA256
  `f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`;
- raw `100` samples, no AMP, no post-hoc calibration;
- validation query retrieval is train-only; scaler is train-only;
- no retraining; `test_access_before_freeze=false`.

Same-raw-ensemble validation metrics:

- MSE `1.0020101489998756`;
- MAE `0.5632928832118542`;
- sample CRPS `0.46186410856905175`;
- D3U-style CRPS_SUM `1.0162963661114872`;
- PICP90 `0.46860487238145243`.

After freeze, a diagnostic two-row test-access resource smoke ran under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260801T193700Z_adapter_frozen_test_smoke_rows2_b2_c50/`.
It used one GPU, batch `2`, sample chunk `50`, no AMP, and the exact frozen
checkpoint. Coverage was `2/2`; its metrics are explicitly ignored for model,
checkpoint, or sampling-configuration selection. Peak observed GPU memory was
`9709 MiB/11264 MiB`; manifest start to part write was about `95.4 s`. QQ job
`ratd-weather-frozentest-smoke-b2c50-20260801T193700Z` recorded and notified
`complete`.

Four-GPU batch `8`, chunk `50` has the same two-row per-GPU sampling load.
For `10348` test rows it would require `1294` parts, projecting to about
`34.3 h` before reference-cache/scoring margin. This exceeds the frozen
Weather contract's `30 h` hard limit. The original batch `32`, chunk `25`
path is known to OOM, while increasing the per-GPU sample product beyond the
smoke leaves less than a safe margin from the 11 GiB device ceiling. The
projected full cache remains within the `24 GiB` disk hard limit.

The full Weather frozen test was therefore **not launched**. No CPU fallback,
AMP, post-hoc calibration, download, large-artifact relocation, or `paper/`
work occurred. Continuing requires explicit authorization to expand the hard
time budget (recommended at least `38 h`) or a separately authorized
throughput plan.

## 2026-08-01 - ECL transition stopped by CUDA/NVML failure

The user approved deferring Weather frozen test and proceeding to the next
dataset, ECL. Before any ECL registry restoration, CUDA capacity smoke, or
training launch, the mandatory GPU health gate failed at
`2026-08-01T22:39:20Z`:

- `nvidia-smi` exited `255` with
  `Failed to initialize NVML: Unknown Error`;
- PyTorch `2.11.0+cu128` reported `cuda_is_available=false` and device count
  `0`;
- a direct `cuda:0` tensor allocation failed with
  `RuntimeError: No CUDA GPUs are available`;
- `/dev/nvidia0..3` remained present, which is insufficient to establish a
  healthy CUDA runtime.

Execution failed closed as required. No ECL code expansion after the gate,
reference-cache build, CUDA forward/backward smoke, long training, test
access, CPU fallback, post-hoc calibration, download, artifact relocation, or
`paper/` work occurred. ECL may resume only after both NVML and a direct
PyTorch CUDA allocation pass.

## 2026-08-02 - ECL dual-RTX-3090 capacity gate and formal training launch

The server changed to two RTX 3090 GPUs with `24576 MiB` each. `nvidia-smi`,
PyTorch CUDA discovery, and direct tensors on both devices passed. The QQ
completion daemon was absent after the server transition, so tmux session
`training-completion-monitor` was recreated. A direct QQ connectivity message
returned `message_sent=ok`. The later ECL two-GPU smoke completed normally and
the daemon log explicitly recorded `QQ notification sent`, verifying the
completion path end to end.

ECL preflight and disabled/nearest-reference loader audits were regenerated
against runner SHA256
`c641477b413438f00369d11ff21e74b2d4a7c1840423a06198b6f0165794ea08`.
They bind data SHA256
`7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`,
`26304` rows, `321` channels, `17885/2441/5069` windows, train-only scaler
hashes, train self-reference exclusion, validation retrieval from train only,
and no test construction.

Real-config no-AMP capacity results:

- batch-1 forward/backward peak allocated `9446.99 MiB`;
- batch-2 forward/backward peak allocated `18769.50 MiB`, reserved
  `21058 MiB`;
- one-row raw 100-sample forward with chunk `4` completed in `15m37.9s`,
  peak allocated `14717.01 MiB`, shape `(1,100,192,321)`;
- a two-GPU one-epoch train/validation raw-audit smoke completed in about
  `15m51s`, with no test access and QQ completion notification;
- an exact total-batch-4 proxy-only smoke completed in `43.5s` and wrote
  `training_complete.json` without a false validation freeze.

Because extrapolated full ECL raw validation is roughly `10--13 days` and
about `60 GiB`, the runner now supports
`--defer-raw-validation-audit` only with proxy-loss checkpoint selection.
This writes a training-only completion manifest and requires the existing
resumable part-cache `validation-audit` command before validation freeze. It
does not change samples, model semantics, checkpoint selection, or test
access.

Formal ECL training launched at `2026-08-02T00:01:12Z` under
`r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260802T000030Z_adapter_trainval_dual3090/`.
Configuration: `RATD_adapter_reproduction`, `336/192/M`, seed `2021`, raw
samples `100` reserved for the later audit, `cuda:0,1`, batch/validation batch
`4`, `50` epochs, patience `10`, validation-only proxy diffusion-loss
selection, nearest-train-history reference, no AMP, no test access, and a
`96 h` hard training limit. Wrapper PID/start ticks are `51483/749146877`,
Python PID `51486`, tmux session
`ratd-ecl-trainval-dual3090-20260802T000030Z`, QQ job of the same name, outer
status `outer_status.env`, and completion marker `training_complete.json`.
The monitor confirmed `running`; reference-cache progress reached
`15360/17885` train rows at `2026-08-02T00:01:44Z`. No ECL test access,
post-hoc calibration, CPU fallback, download, artifact relocation, or
`paper/` work occurred.

## 2026-08-05 - ECL server-reboot failure and fast-recovery preparation

The ECL run above was terminated by a server reboot, not by a model-reported
failure. Live verification at `2026-08-05T02:02Z` found system boot time
`2026-08-05T00:02:58Z`, no wrapper/Python process, no training or monitor tmux
session, two idle RTX 3090 GPUs, and no `training_complete.json` or
`validation_freeze.json`. The training status stopped updating at
`2026-08-04T23:55:49Z` during epoch `15` validation, batch `320/611`, rows
`1280/2441`. Epoch `15` is partial and excluded. The last complete selected
checkpoint is epoch `14`, full-50-step validation proxy loss
`0.15893922633247656`, checkpoint SHA256
`f233faa3ec7f5443bc18799a13293da001b2b5b1d0ae966311819a9f864d87fb`.
The stale outer/QQ `running` state is not authoritative because both the job
and daemon vanished in the reboot. No OOM, NaN, CUDA/NVML, CPU fallback, test
access, calibration, download, relocation, or paper work occurred.

The user requested continued training with a faster strategy. Inspection
showed that every epoch validated all `2441` rows in `611` batches and RATD's
official validation loss executed all `50` diffusion timesteps for every
batch. Validation consumed roughly three quarters of each `4.4--4.9 h` epoch.
The matched runner now supports a validation-only
`balanced_single` timestep proxy. It uses fixed validation noise and
`t=((batch_no-1)*17+2021)%50`; because 17 and 50 are coprime, every consecutive
50 batches cover every diffusion step once. It retains the future mask, full
validation row coverage, train-only retrieval, no test access, and no AMP,
but is explicitly a cheaper adapter selector rather than faithful official
RATD full-timestep validation. The warm-start checkpoint is rescored under the
new proxy before comparisons, so old and new proxy values are not mixed.

A real dual-RTX-3090 four-row benchmark using the epoch-14 checkpoint measured
warmed `balanced_single` batches at `0.291/0.288 s`, versus `12.500 s` for the
same batch under all 50 timesteps, about `43x` validation speedup. Three
standard-library unit tests cover full timestep coverage, requested-timestep
forwarding, and atomic training-state writes. Syntax, JSON, Git whitespace,
and workspace checks pass. The runner now writes an atomic state after every
completed epoch containing model, Adam, scheduler, scaler, best selection,
early-stop counter, and next epoch, and supports exact same-root loading of
that state.

The user explicitly confirmed the changed protocol. Frozen recovery file:
`r3ddiff_analysis/ratd_ecl_fast_recovery_protocol_2026-08-05.json`. It uses a
model-only warm start from epoch `14` because the interrupted run did not save
Adam/scheduler state, then permits epochs `15--24`, patience `5`, LR `3e-4`,
batch `4`, validation batch `4`, two RTX 3090 GPUs, seed `2021`, no AMP, test
forbidden, and raw 100-sample validation audit deferred. Expected time is
`11--15 h`, hard `18 h`; expected output is below `1 GiB`, hard `2 GiB`.
Failure gates include non-finite loss, OOM, CUDA/NVML, identity/cache mismatch,
and resource limits. Launch and QQ registration follow after committing the
lightweight implementation.

The implementation and accumulated lightweight RATD adapter audit package were
committed as `ff88ec5` with Chinese message
`完善 RATD adapter 多数据集执行与 ECL 快速恢复`. Pre-launch gates passed from
the primary worktree: clean Git state, artifact-aware workspace check, exact
epoch-14 checkpoint SHA, complete `17885/2441` reference indices, train self
exclusion, validation-to-train-only retrieval, no conflicting process, two
idle RTX 3090 GPUs, direct CUDA allocation on both devices, about `117 GiB`
available RAM, and about `34 TiB` free NFS space.

The persistent QQ daemon was recreated in tmux
`training-completion-monitor`; a direct sender check returned
`message_sent=ok`. It correctly reclassified and notified the rebooted source
job as `stopped`. Fast recovery launched at `2026-08-05T02:23:56Z`:

- root:
  `r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260805T022256Z_adapter_fast_recovery_dual3090/`;
- wrapper PID/start ticks `12002/845995`;
- timeout PID `12007`, Python PID `12012`;
- tmux `ratd-ecl-fast-recovery-20260805T022256Z`;
- outer status `outer_status.env`;
- completion marker `training_complete.json`;
- QQ job `ratd-ecl-fast-recovery-20260805T022256Z`, checked `running`;
- exact monitor binding includes wrapper PID/start ticks, command fragment,
  run directory, outer status, and completion marker.

The wrapper enforces an outer `18 h` timeout and active `2 GiB` run-root disk
watchdog in addition to runner fail-closed checks. The epoch-14 comparable
`validation_proxy_balanced_single` rescore completed over all `2441` rows in
about three minutes with proxy loss `0.15871378314908935`. The job then entered
epoch `15` training at batch `1/4472`; wrapper/Python identities remained
correct, both GPUs were active, and QQ status remained `running`. No test
loader, raw 100-sample audit, AMP, calibration, CPU fallback, download,
relocation, or paper work was started.

## 2026-08-06 - RATD submission-deadline resource protocol

The ECL fast-recovery run was interrupted by another server reboot after
complete epoch `18`. Live inspection found no RATD process or training tmux;
the stale status stopped at partial epoch `19`, train batch `1440/4472`, at
`2026-08-05T07:52:16Z`. Partial epoch `19` is excluded. Completed comparable
balanced-proxy rows selected epoch `16` at `0.157357888904792`; epochs `17/18`
were worse at `0.16181733188297964/0.1610641287570489`. Selected checkpoint
SHA256 is
`7f2d5201361b3b6e5d5831996a098bbea6882d7829b6e96727383a875b7ed36c`.
Exact future continuation remains possible from atomic state SHA256
`e815df8201ed66488ec07fd058ac897e9b3f7ec2893268c200c2ec1159722d2b`,
but the user approved stopping at epoch `16` for the submission deadline.

Measured ECL raw-100 sampling is about `15m37.9s` per query on one RTX 3090.
Full validation/test therefore project to roughly `13.25/27.5` ideal
dual-3090 days and `56.0/116.4 GiB` of raw float32 samples. The user approved
the resource-capped plan in
`r3ddiff_analysis/ratd_submission_deadline_protocol_2026-08-06.json`:

- ETTm1 remains the completed formal result;
- Weather remains the only pending formal RATD full test, with a current
  dual-3090 gate and `48 h` hard test limit;
- ECL uses a predeclared `64/2441` raw-100 validation diagnostic and, only
  after its completion, a predeclared `128/5069` raw-100 test diagnostic;
- Traffic receives only a no-test batch-1 capacity gate and records resource
  NO-GO on failure rather than changing semantics or accessing test;
- the total expected/hard resource envelope is `72--96/120 h`, at most
  `40 GiB` of new artifacts, `cuda:0,1`, no AMP, no calibration, and no CPU
  fallback.

ECL validation/test query IDs were frozen before test-value access using the
midpoint of `64/128` equal-width bins. Validation int64 query SHA256 is
`25336eb21b7c9dd3efa2182eeac29a83c0910badd2baf01864a2b4933ea4a877`;
test SHA256 is
`e71fce72d8ed4949a28cd5c013b11b5eb3307021f3919e2c5a64c2cc8c46f1f3`.
Both evidence classes are permanently `fixed_query_diagnostic`, with
`paper_level_eligible=false` and `comparison_unit_eligible=false`; neither may
be promoted to full-test or enter the probability comparison denominator.

The matched runner now validates fixed-query file schema/count/hash, maps
local loader positions to actual split query IDs, preserves actual IDs in
sample parts, computes test references only for predeclared test queries, and
writes separate `diagnostic_validation_complete.json` /
`diagnostic_test_metrics.json` markers. It also resolves the fast-recovery
run's external read-only full train/validation reference cache. A real no-test
loader check covered all `64` selected validation IDs in `32` batches with
shapes `(2,528,321)` / `(2,576,321)`, exact query hash, train-only references,
and `test_dataset_instantiated=false`. Python compilation, six unit tests,
JSON parsing/hash checks, Git whitespace validation, and workspace policy
checks passed. No long diagnostic, ECL test, Weather test, Traffic training,
AMP, calibration, artifact relocation, or paper work started in this
preparation stage.

After the user confirmed the complete resource envelope, pre-launch gates
passed: commit `a90c925`, clean tracked worktree, exact epoch-16 checkpoint and
query hashes, complete read-only train/validation reference cache, two idle
RTX 3090 GPUs with direct CUDA allocations, about `33.9 TiB` free disk, and no
conflicting RATD process. The server reboot had removed the QQ completion
daemon; it was restored in tmux `training-completion-monitor`. A direct QQ send
returned `message_sent=ok id_present=yes`.

The ECL fixed-q64 raw-100 validation diagnostic launched at
`2026-08-06T03:05:32Z`:

- run root:
  `r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260806_deadline_validation_diagnostic_q64_dual3090/`;
- wrapper SHA256:
  `24bca979324bc12bb8e0cf694e02cbf3b0bd890f21995f184f6231ef828bd777`;
- wrapper PID/start ticks `107011/6910317`, timeout PID `107019`, Python PID
  `107021`;
- tmux `ratd-ecl-deadline-valdiag-q64-20260806T030358Z`;
- QQ job `ratd-ecl-deadline-valdiag-q64-20260806T030358Z`, first checked
  `running` with exact process identity and marker bindings;
- dual RTX 3090, batch `2`, sample chunk `4`, raw `100`, 50 diffusion steps,
  no AMP, no calibration, test forbidden;
- expected `8--11 h`, hard `14 h`; expected `1.6 GiB`, hard `3 GiB`;
- immutable NPZ resume, NVML/disk/timeout/process/marker watchdogs;
- completion marker `diagnostic_validation_complete.json`, never
  `validation_freeze.json`.

Initial status is `initializing` until the first two-query part completes.
Both GPUs entered active finite sampling; no CUDA, OOM, NaN, identity, disk,
or monitor error was observed. No ECL test, Weather test, Traffic training,
CPU fallback, calibration, artifact relocation, or paper work started.

The ECL fixed-q64 validation diagnostic completed normally at
`2026-08-06T11:13:59Z`; the outer wrapper ended at `11:14:14Z` with exit `0`
and QQ notified completion at `11:14:21Z`. Coverage is exactly `32/32` parts,
`64/64` queries, IDs `19..2421` matching frozen int64 SHA256
`25336eb21b7c9dd3efa2182eeac29a83c0910badd2baf01864a2b4933ea4a877`.
The output occupies about `1.6 GiB`, below the `3 GiB` hard gate. Completion
marker SHA256 is
`a0794b21724c2d7ee34ca76ef7beff76875be7ecf5d3d266b1e203646051b4e8`.

Same raw-100 ensemble diagnostic metrics:

- sample-mean MSE `0.2550170003191828`;
- sample-mean MAE `0.327717152711387`;
- sample CRPS `0.281264781377521`;
- D3U-style CRPS_SUM `0.1732313555343799`;
- PICP90 `0.37273529781606957`;
- mean sample standard deviation `0.10563961219193407`.

Independent completion verification loaded all parts, checked shape
`(B,100,192,321)`, finite samples/targets, exact actual query order, epoch-16
checkpoint/query/reference/scaler identities, validation-to-train-only
retrieval, `test_access=forbidden`, `test_dataset_instantiated=false`,
`paper_level_eligible=false`, and `comparison_unit_eligible=false`. This is not
a full validation freeze. It authorizes only the test query set that was
predeclared before test-value access; it cannot be promoted to a formal
comparison unit. No ECL test value had been read at this completion boundary.

The completed validation-diagnostic stage was committed as `8163b71` with
Chinese message `记录 ECL 固定查询验证诊断完成`. Before diagnostic test access,
the exact validation marker SHA, epoch-16 checkpoint SHA, frozen 128-query
int64 SHA, runner identity, two RTX 3090 CUDA allocations, about `33.8 TiB`
free disk, QQ sender, and persistent monitor daemon all passed. Direct QQ send
again returned `message_sent=ok id_present=yes`.

The ECL fixed-q128 raw-100 test diagnostic launched at
`2026-08-06T11:19:17Z`:

- root:
  `r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260806_deadline_test_diagnostic_q128_dual3090/`;
- wrapper SHA256:
  `7ea2a43756bec595457d3bafb41c2f70f3431c7225f9162dce0e4883eacf53f1`;
- wrapper PID/start ticks `237861/9872862`, timeout PID `237872`, Python PID
  `237874`;
- tmux `ratd-ecl-deadline-testdiag-q128-20260806T111821Z`;
- QQ job `ratd-ecl-deadline-testdiag-q128-20260806T111821Z`, checked running
  with exact process/status/completion bindings;
- access is restricted to the predeclared `128/5069` test query IDs with
  int64 SHA256
  `e71fce72d8ed4949a28cd5c013b11b5eb3307021f3919e2c5a64c2cc8c46f1f3`;
- raw `100`, 50 steps, dual RTX 3090, batch `2`, chunk `4`, seed `2021`, no
  AMP, no calibration, train-only retrieval;
- expected `16--22 h`, hard `28 h`; expected `3.2 GiB`, hard `6 GiB`;
- immutable NPZ resume and NVML/disk/timeout/process/marker watchdogs;
- completion marker `diagnostic_test_metrics.json`, never `test_metrics.json`.

The query-restricted test reference cache completed `128/128` using train
memory only, the QQ monitor first checked `running`, and both GPUs entered
sampling without CUDA, OOM, NaN, identity, disk, or monitor error. The result
is permanently fixed-query diagnostic and ineligible for paper-level/full-test
or comparison-unit promotion.

The ECL fixed-q128 test diagnostic completed normally. Its marker was written
at `2026-08-07T03:29:45Z`; the outer wrapper ended at `03:30:15Z` with
`exit_code=0` and `reason=diagnostic_test_complete`. No matching wrapper,
timeout, Python, or RATD process remains. QQ job
`ratd-ecl-deadline-testdiag-q128-20260806T111821Z` classified it `complete`
and sent the completion notification at `03:29:51Z`.
Launch-to-marker time was about `16 h 10 m 28 s`. The completed run root is
`3,250,434,938` bytes (about `3.03 GiB`), within the `28 h / 6 GiB` hard
limits.

Independent verification loaded all `64` contiguous NPZ parts. Coverage is
exactly `128/128` rows with shape `(B,100,192,321)`; every sample and target is
finite. Actual query IDs are 128 unique frozen IDs from `19` through `5049` in
the declared order, and their int64 SHA256 is exactly
`e71fce72d8ed4949a28cd5c013b11b5eb3307021f3919e2c5a64c2cc8c46f1f3`.
Part metadata consistently records `RATD_adapter_reproduction`,
`fixed_query_diagnostic`, `raw_to_raw`, and the test split. Checkpoint SHA256
`7f2d5201361b3b6e5d5831996a098bbea6882d7829b6e96727383a875b7ed36c`
and validation marker SHA256
`a0794b21724c2d7ee34ca76ef7beff76875be7ecf5d3d266b1e203646051b4e8`
match the frozen identities. Retrieval and scaling remain train-only; no AMP,
post-hoc calibration, CPU fallback, or extra test query was used.

Same raw-100 ensemble diagnostic metrics are:

- MSE `0.32688054414553064`;
- MAE `0.39241554581116295`;
- sample CRPS `0.3426926794799813`;
- D3U-style CRPS_SUM `0.28740059396648815`;
- PICP90 `0.3058699214693666`;
- mean sample standard deviation `0.109495141919652`.

Both `paper_level_eligible` and `comparison_unit_eligible` are false. This
result cannot be promoted to a full test or enter a formal probability
comparison unit. The next approved action is only the no-test Traffic batch-1
capacity gate from the submission-deadline protocol.

## 2026-08-07 - Traffic RATD no-test capacity gate resource NO-GO

Traffic registry support was added to the matched RATD runner using the
verified local CSV SHA256
`cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`,
`17544` rows, `862` channels, train/validation/test window counts
`11753/1565/3317`, and float64 train-only scaler mean/std SHA256
`3145d51d6a77cdf7b725424d7dcd51ee8e135795563951eb903eed8a14090b47` /
`99c48fc8bcf36467bef05bcf176c6e37c2fc22c84b6aa209403eea49750bce8e`.
Preflight, a train/validation-only batch-1 loader check, Python compilation,
and six focused unit tests passed. The loader audit explicitly recorded
`test_access=forbidden`, `test_dataset_instantiated=false`, and
`test_loader_instantiated=false`.

The submission-deadline protocol's Traffic gate launched at
`2026-08-07T03:39:50Z` under
`r3ddiff_analysis/ratd_matched_336_192/Traffic/seed_2021/20260807T033922Z_capacity_gate_dual3090/`.
It used the full RATD adapter configuration, `nearest_train_history`, train
batch `1`, one exact forward/backward attempt on `cuda:0`, no AMP, skipped
sampling, and did not train. Wrapper PID/start ticks were
`503745/15756176`; wrapper/runner SHA256 were
`16351b2497ed370194c4ebfe1fd7ef3a6af722e69e2eb28ed9616a9f2cb88e24` /
`c1bf7bd8f9698e332424fae89e12f6e7e57b1947636cbe81f33c84160f39dfea`.
QQ job `ratd-traffic-capacity-20260807T033922Z` first checked running, then
classified and notified failure.

The gate failed at `2026-08-07T03:40:59Z` with exit `1`, reason
`resource_no_go`. The traceback is an actual `torch.OutOfMemoryError` at RATD
RMA feature-axis attention `einsum`. GPU 0 capacity was `23.69 GiB`; the
process had `22.70 GiB` in use, PyTorch had allocated `22.13 GiB`, only
`1008.44 MiB` remained free, and the next allocation requested `1.42 GiB`.
No result marker, checkpoint, validation sample, or test artifact was written.
No training or test access occurred. Both RTX 3090 devices returned idle with
about `24.25 GiB` free.

Disposition is resource **NO-GO** for Traffic RATD adapter at the frozen
feature interactions even at batch `1`. Per protocol, there will be no retry
with AMP, CPU, changed feature interactions, reduced semantics, training, or
Traffic test access. Lightweight result:
`r3ddiff_analysis/ratd_traffic_capacity_gate_result_2026-08-07.json`.

## 2026-08-07 - Weather dual-3090 frozen-test throughput gate

After the user requested launch, the exact Weather validation freeze, epoch-1
checkpoint SHA256
`f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`,
Weather CSV/scaler/reference identities, primary worktree, current runner,
two idle RTX 3090 cards, CUDA/NVML, disk, process exclusivity, and QQ daemon
were reverified. The runner was hardened so any `--max-rows > 0` frozen-test
gate writes `resource_gate_metrics.json`, evidence class
`frozen_test_resource_gate`, and both eligibility flags false; only
`max_rows=0` may be labeled full/paper/comparison eligible.

The gate launched under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T034654Z_adapter_frozen_test_gate_rows8_b8_c50_dual3090/`
with dual RTX 3090, batch `8`, chunk `50`, raw `100`, 50 steps, no AMP or
calibration, and exact train-only reference conditioning. QQ job
`ratd-weather-gate-20260807T034654Z` first checked running and later completed
and notified normally. Coverage is one finite part, `8/8` rows, shape
`(8,100,192,21)`. The gate result is diagnostic resource evidence only.

Outer wall time was `203 s` (`03:48:01Z--03:51:24Z`); runner-active wall was
`190 s`. Peak observed memory was `19787/19649 MiB`, peak temperature
`80/78 C`, and utilization `100/100%`; no OOM, non-finite value, NVML, CUDA,
or thermal-slowdown error occurred. Gate root size is only `13,315,623` bytes.

The full test needs `ceil(10348/8)=1294` parts. Direct projection is
`72.96 h` from outer wall or `68.29 h` from runner-active wall, before a
conservative full scoring margin. This exceeds the authorized `48 h` hard
limit, so the full test was not launched. Disposition is throughput NO-GO
under the current envelope, not a model or memory failure. A new explicit
authorization expanding the hard limit to a recommended `80 h` is required;
the disk hard cap can remain `24 GiB`. Result:
`r3ddiff_analysis/ratd_weather_dual3090_frozen_test_gate_result_2026-08-07.json`.

## 2026-08-07 - Weather validation-only acceleration gate launched

The user authorized a bounded `3 h / 1 GiB` dual-RTX-3090 validation-only
equivalence gate, with test access forbidden. Sixty-four Weather validation
query IDs were frozen by equal-width bins before execution in
`r3ddiff_analysis/ratd_weather_acceleration_validation_queries_2026-08-07.json`;
their int64 SHA256 is
`71b6300d1439b5634759cf6aa7065c968e56ca389e074bde7a6a76f704b2993c`.

The suite started at `2026-08-07T04:03:58Z` under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T040334Z_validation_acceleration_gate_q64_dual3090/`.
Wrapper PID/start ticks are `506449/15900981`; tmux is
`ratd-weather-accel-q64-20260807T040334Z`. QQ job
`ratd-weather-accel-q64-20260807T040334Z` is bound to the exact PID, start
ticks, command fragment, run directory, suite status, and completion marker,
and checked `running`. The suite sequentially compares eager FP32, compiled
FP32, and compiled TF32 while preserving raw 100 samples, 50 diffusion steps,
epoch-1 checkpoint SHA256
`f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`,
seed 2021, batch 8/chunk 50, train-only retrieval, and no AMP/calibration.
Compile variants perform one validation-only warm-up and reset all RNG seeds
before measured sampling. Acceptance requires `>=1.52x` speedup and `<=1%`
relative difference for each of MSE, MAE, CRPS, and CRPS_SUM. All outputs are
`validation_acceleration_gate`, ineligible for paper/comparison units, and do
not authorize test. This is a running record, not a completed stage result.

### Failure and verified disposition

The eager FP32 control completed at `2026-08-07T04:33:41Z`: `8/8` parts and
`64/64` frozen validation queries, all finite, with exact query int64 SHA256
`71b6300d1439b5634759cf6aa7065c968e56ca389e074bde7a6a76f704b2993c`.
Sampling wall was `1770.2055980839941 s`. Same-ensemble diagnostic metrics are
MSE `0.8619653724488758`, MAE `0.5418221988375225`, sample CRPS
`0.4451777315518213`, and CRPS_SUM `0.9529023654836731`. They remain
validation acceleration evidence only.

The suite failed closed at `2026-08-07T04:34:06Z` when `compile_fp32` entered
its first compile warm-up. The compiled RATD `diff_RATD` module was replicated
through `nn.DataParallel`; replica 0 then raised `AttributeError: 'diff_RATD'
object has no attribute 'input_projection'`. No compile-FP32 sample part was
written and compile-TF32 never started. This is a `torch.compile` plus
`nn.DataParallel` compatibility failure, not CUDA OOM or non-finite output.
No test data were accessed. Total suite wall was `1807.423965718015 s`, output
size was `106,366,706` bytes, and both GPUs returned idle. QQ reported and
notified `stopped` after the wrapper exited, while the suite status file
authoritatively records `failed`. No backend passed or was selected. A new
long retry is not authorized; a corrected design should compile inside
independent one-GPU worker processes and first pass a short validation-only
smoke. Lightweight result:
`r3ddiff_analysis/ratd_weather_validation_acceleration_gate_failure_2026-08-07.json`.

## 2026-08-07 - Corrected two-process Weather acceleration gate launched

After the user explicitly approved a retry with independent single-GPU
workers under the same `3 h / 1 GiB` validation-only boundary, a new suite
started at `2026-08-07T04:57:46Z` under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T045712Z_validation_acceleration_gate_q64_twoprocess_dual3090/`.
Wrapper PID/start ticks are `509271/16223810`; tmux and QQ job are
`ratd-weather-accel-twoproc-q64-20260807T045712Z`. The monitor is bound to the
exact PID, start ticks, command fragment, run directory, suite status, and
completion marker, and checked `running` at `04:58:15Z`.

The corrected design uses one process per RTX 3090 and never wraps a compiled
module in `nn.DataParallel`. It first runs compile FP32 on 4 validation queries
per GPU at the exact formal per-worker batch 4/chunk 50 shape. Only if both
smokes complete will it rerun all three q64 controls in the same two-process
architecture: each worker receives a contiguous 32-query shard, and aggregate
scoring streams both workers' parts without copying them. Compile caches count
toward the shared 1 GiB cap. Raw 100, 50 steps, seed 2021, epoch-1 checkpoint,
train-only retrieval, no AMP/calibration, test forbidden, and `1.52x / 1%`
acceptance remain unchanged. No full test is authorized by this run. This is a
running record, not a completed result.

### Corrected run interruption and recoverable evidence

Both exact-shape compile-FP32 smoke workers completed normally at
`05:03:22Z/05:03:28Z`. Compile warm-up took `177.53/177.28 s`; formal 4-query
sampling took `152.75/146.33 s`, with finite raw-100 output. This proves the
independent-process correction avoids the earlier `nn.DataParallel` failure.
The small smoke suggests roughly `1.48--1.55x` speedup relative to the eager
q64 per-part rate, but is not sufficient for backend acceptance.

The eager-FP32 q64 control then completed normally: both workers covered their
exact frozen `32/32` shards in 8 parts each, for combined `64/64` and 16 finite
parts. Worker sampling walls were `1808.1099600309972` and
`1687.3233837390144 s`. After repairing the aggregator, existing-cache scoring
gave MSE `0.864040073894319`, MAE `0.5403328131115626`, sample CRPS
`0.4437735403151739`, and CRPS_SUM `0.9525224359111107`.

At `2026-08-07T05:34:05Z`, before either compile q64 variant started, the suite
failed in lightweight aggregation because the aggregator read device metadata
from `marker["audit"]`; worker completion markers omit `audit`, while their
manifests contain it. The resulting `KeyError: audit` stopped the wrapper. The
aggregator now binds each worker manifest and successfully aggregated the
existing eager cache without resampling. QQ classified/notified `stopped`;
suite status is authoritatively `failed`. GPUs are idle, test remained
forbidden, root size is `205,574,083` bytes, and elapsed suite wall is
`2178.2408893530082 s`. No backend is selected. Explicit approval is required
to resume only compile-FP32 and compile-TF32 q64 under the remaining original
cumulative `3 h / 1 GiB` budget. Lightweight result:
`r3ddiff_analysis/ratd_weather_twoprocess_acceleration_partial_2026-08-07.json`.

### Remaining q64 variants resumed

The user explicitly approved reuse of the completed smoke/eager caches and
execution of only compile FP32 and compile TF32 q64 under the original
cumulative `3 h / 1 GiB` cap. The resume started at
`2026-08-07T06:05:25Z`, charging prior elapsed
`2178.2408893530082 s`. Wrapper PID/start ticks are `512532/16629632`; tmux
and QQ job are `ratd-weather-accel-resume-20260807T060456Z`. QQ is bound to
the exact PID, start ticks, command fragment, shared run root, distinct
`acceleration_gate_resume_status.json`, and final
`acceleration_gate_complete.json`; it checked `running` at `06:06:00Z`.
Resume preflight confirmed both GPUs idle, the eager aggregate and both smoke
markers complete with exact epoch-1 checkpoint identity, compile q64 roots
absent, final marker absent, and test forbidden. Compile FP32 is the active
variant. This remains a running record and does not authorize full test.

### Acceleration gate completed and backend frozen

The resume completed at `2026-08-07T06:45:06Z`; QQ job
`ratd-weather-accel-resume-20260807T060456Z` reports and notified `complete`.
Cumulative wall was `4559.341823680996 s` versus the `10800 s` cap; final root
size was `588,047,673` bytes versus `1 GiB`. Both GPUs returned idle. Test
access remained forbidden throughout.

Independent verification streamed all 16 parts for each of eager FP32,
compile FP32, and compile TF32. Every variant has exact `64/64` q64 coverage,
finite `(B,100,192,21)` samples and `(B,192,21)` targets, exact query int64
SHA256 `71b6300d1439b5634759cf6aa7065c968e56ca389e074bde7a6a76f704b2993c`,
and checkpoint SHA256
`f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`.
Worker manifests confirm `cuda:0/cuda:1`, train-only references, no test
dataset/loader, no AMP/calibration, and TF32 enabled only for compile TF32.
Independent metric recomputation exactly equals the aggregate markers.

Eager sampling wall was `1808.1099600309972 s`. Compile FP32 took
`1341.064011594979 s`, speedup `1.348265216572729x`, and failed the frozen
`1.52x` speed threshold; its maximum metric delta was only
`3.507335685345939e-7`. Compile TF32 took `715.3707999699982 s`, speedup
`2.5275143465554186x`, and projected full outer time `28.8663 h`. Relative
metric deltas versus eager were MSE `6.61236e-5`, MAE `2.42194e-5`, CRPS
`1.12219e-5`, and CRPS_SUM `1.66145e-5`; the maximum is `0.006612%`, far below
the frozen 1% threshold. Compile TF32 is therefore the validation-selected
Weather inference backend. Marker SHA256 is
`9c013c3029242cec2c0e5615b9874fa0b51352c211436376e5200adc8627b0ee`.
Backend freeze:
`r3ddiff_analysis/ratd_weather_inference_backend_freeze_2026-08-07.json`.
This result does not authorize or launch full test.

## 2026-08-07 - Weather compile-TF32 full frozen test launched

The user explicitly authorized the full Weather raw-100 frozen test with the
validation-selected compile-TF32 two-process backend, seed 2021, 50 steps, no
AMP/calibration, and hard `48 h / 24 GiB`. Post-authorization preflight bound
Weather data SHA256
`34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`,
train-only scaler hashes, canonical validation freeze SHA256
`9faa44491f9b2108ac28c2e21cacd51ff075225e83863629f670638d44d75cf7`,
backend freeze SHA256
`b090c21fc0fcb6c0bd334e7665e8ac773f6d8cf63a0798c6538e5f4e80e522b3`,
and checkpoint SHA256
`f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`.
Both RTX 3090 cards were idle with about `24.25 GiB` free, disk had about
`33.7 TB` available, the primary worktree/artifacts passed, and QQ daemon was
healthy. The post-authorization identity preflight read the canonical Weather
CSV but did not invoke stock RATD or sample before the formal workers.

The run started at `2026-08-07T08:16:59Z` under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T081538Z_adapter_frozen_test_compile_tf32_dual3090/`.
Wrapper PID/start ticks are `517964/17419027`; worker PIDs `517977/517978` are
bound to `cuda:0/1`. Tmux and QQ job are
`ratd-weather-full-compiletf32-20260807T081538Z`; QQ checked `running` at
`08:17:56Z`. The two immutable query shards contain contiguous global IDs
`[0,5174)` and `[5174,10348)`, with SHA256
`c0e34ae1a518c789c68e1ca01d54aa6f136b844272ce8c79346a8ac70f5bc647` /
`98200f7a79e97663aa341a9e05bdf3511e79b80f64d93d71bc9df41db605ecd1`.
Each worker writes 1294 raw-100 parts. Every part includes its post-sampling
CUDA RNG state; resume restores it before generating the next missing part,
preserving seed trajectory. Final scoring streams both caches without copying
sample arrays and writes one full/paper/comparison-eligible `test_metrics.json`
only after exact global coverage. Runner/orchestrator SHA256 are
`c863c3ed79e9ffa40ff56cc85ad598fc4ff041403c37591af167e7bf43fd8450` /
`8a85184ba2031555276546c37749b25f266e1642674c3fca3f8aadec1b8ee9c7`;
wrapper SHA256 is
`b944d32e59f69971cdc09e24dd126dd427af31913c86f3b6c21a19cea2a05cd1`.
Launch record:
`r3ddiff_analysis/ratd_weather_compile_tf32_full_test_launch_2026-08-07.json`.
This is a running record, not a completed result.

## 2026-08-08 - Weather compile-TF32 full frozen test completed

The authorized two-worker Weather raw-100 full test completed normally at
`2026-08-08T15:53:27Z`. Both workers wrote `1294/1294` parts and
`5174/5174` queries; global coverage is `2588/2588` parts and `10348/10348`
ordered query IDs `0..10347`, SHA256
`0b8cf42d5ff303bcc6ec7760377fc4b5794304d7279b87b7968b8bcfe44757cc`.
The run used the frozen epoch-1 checkpoint, two independent compile-TF32
single-GPU workers, batch 4/chunk 50, raw 100 samples, 50 diffusion steps,
seed 2021, train-only retrieval, no AMP, and no calibration. Cumulative wall
was `113788.70573008398 s` (`31.61 h`) and final recorded disk usage was
`17,356,914,722` bytes, within the frozen `48 h / 24 GiB` envelope. QQ job
`ratd-weather-full-compiletf32-20260807T081538Z` classified and notified
`complete`; all worker and wrapper stderr logs are empty.

`tools/verify_ratd_weather_compiled_full_test.py` independently opened all
2588 NPZ files and checked exact filenames, shapes, dtypes, finite arrays,
query order, per-part CUDA RNG state, fixed-query hashes, checkpoint/data/
scaler identities, train-only references, backend, TF32, and no-AMP flags. It
then independently streamed the same raw ensemble through the standard metric
implementation. All metric deltas against the completion marker are exactly
zero. Final metrics are MSE `0.49937491502918135`, MAE
`0.4599649909069541`, sample CRPS `0.36348831049020774`, D3U-style CRPS_SUM
`0.6131784374283747`, PICP90 `0.5094123078380302`, and mean sample standard
deviation `0.2752338401869613`. The result is raw/full/paper/comparison-unit
eligible, labeled `RATD_adapter_reproduction`, not faithful official RATD.
Lightweight result:
`r3ddiff_analysis/ratd_weather_compile_tf32_full_test_result_2026-08-08.json`.
## 2026-07-30 - Completed SimDiff matched 336/192 point baseline

Completed and verified the SimDiff matched supplementary point baseline for
all four frozen datasets. These results are point-only MSE/MAE evidence and
remain excluded from sample CRPS and CRPS_SUM because SimDiff raw sample
probabilistic semantics were not audited.

Matched protocol:

- `seq_len=336`, `pred_len=192`, `features=M`, seed `2021`;
- datasets: ETTm1, Weather, ECL, Traffic;
- data root: `/home/epoc/coding/dataset`;
- clean SimDiff source was made from commit
  `36bc1514a9dc46d3d10f36053ff1675dc2b67ce7` rather than relying on the dirty
  original `/home/epoc/coding/SimDiff` worktree;
- no SimDiff official-default horizon such as ETTm1 `1440/192`, Weather
  `1440/672`, ECL `720/168`, or Traffic `1440/168` was used.

Final verified metrics:

| Dataset | Run directory | Coverage | MSE | MAE |
| --- | --- | ---: | ---: | ---: |
| ETTm1 | `r3ddiff_analysis/simdiff_matched_336_192/ETTm1/seed_2021/20260729T113146Z_fullcoverage_test/` | `11329/11329` | 0.32941296696662903 | 0.35957810282707214 |
| Weather | `r3ddiff_analysis/simdiff_matched_336_192/Weather/seed_2021/20260729T142430Z_point_test/` | `10348/10348` | 0.19371134042739868 | 0.23237276077270508 |
| ECL | `r3ddiff_analysis/simdiff_matched_336_192/ECL/seed_2021/20260730T090600Z_stream_point_test/` | `5069/5069` | 0.15649972559592437 | 0.2539099246660722 |
| Traffic | `r3ddiff_analysis/simdiff_matched_336_192/Traffic/seed_2021/20260729T144300Z_b4/` | `3317/3317` | 0.4151488070911861 | 0.2713382745723193 |

Verification:

- Each final run has a zero exit marker, empty stderr, full `test shape`, a
  final stdout MSE/MAE line, and a `metrics.npy` whose first two values match
  MAE and MSE.
- ECL and Traffic used stream point-test recovery from the selected checkpoint
  and wrote no `pred.npy` or `true.npy`; only `metrics.npy` is authoritative.
- ETTm1 and Weather retain stock-style `pred.npy`/`true.npy` from earlier
  point-test recovery, but those arrays are ignored large artifacts and are
  not probability samples.
- `/home/epoc/coding/SimDiff/.venv/bin/python tools/check_r3ddiff_workspace.py`
  executed from the primary worktree; it warned that unrelated ignored
  R3D-Diff artifacts such as `r3ddiff_memory/` and `checkpoints/` are missing,
  which does not affect this SimDiff point-baseline verification.

No CPU fallback, paper edits, official SimDiff script promotion, CRPS/CRPS_SUM
scoring, additional baseline download, or large artifact relocation occurred.

## 2026-08-01 - RAFT matched protocol preparation and bounded CUDA audit

Started the requested reproduction of arXiv `2505.04163`, identified as the
ICML 2025 deterministic point forecaster RAFT. Downloaded the paper to
`papers/RAFT_ICML2025_2505.04163.pdf` and cloned the official source to
`/home/epoc/coding/RAFT`. PDF and source identities are recorded in
`r3ddiff_analysis/raft_matched_336_192_protocol_v1.json`.

The official execution path was rejected for formal use because it creates
test retrieval before training, evaluates test every epoch, and materializes
retrieval tensors that exceed the current 9.7 GiB RAM on ECL/Traffic. Added
`tools/run_raft_matched_336_192.py`, which performs exact float32 Pearson
top-m search in resumable blocks, persists only indices/scores/weights,
reconstructs retrieved train futures per batch, separates train/validation
from frozen test, and streams point metrics without prediction arrays.

Validation completed without training or test access:

- all four data/source/PDF preflight checks pass;
- syntax and fail-closed gate tests pass;
- synthetic CUDA retrieval matches the official implementation at
  `rtol/atol=2e-5`;
- ETTm1 2-query/1,024-candidate validation retrieval and forward pass in
  about 0.62 seconds with finite `(2,192,7)` predictions;
- Traffic 32-query/full-11,753-candidate validation benchmark and forward pass
  in about 11.24 seconds with finite `(4,192,862)` predictions.

The proposed continuous envelope is up to 12 hours, 5 GiB, one exclusive RTX
5070, seed 2021, sequential four-dataset validation freeze and post-freeze
point test, no CPU fallback, and QQ monitor registration. Long execution has
not started and test access has not occurred; it awaits explicit confirmation.

Follow-up launcher preparation added a guarded four-dataset campaign
supervisor with campaign/child QQ registrations, time/disk watchdogs, and a
structured progress command. Unit tests pass. A real dry preflight found the
RTX 5070 idle with no compute process and reconfirmed every RAFT identity, but
failed closed on the monitor: the current `epoc` user cannot traverse `/root`
to execute `/root/.local/bin/training-completion-monitor`, passwordless `sudo`
is unavailable, and no user-local monitor copy exists. No campaign directory,
training process, or test access was created.

## 2026-08-01 - Started RAFT matched four-dataset campaign

The user explicitly confirmed that QQ monitoring is provided only on another
server, waived it for this server, and instructed training to start. The
launcher now supports an explicit `--monitor-disabled` path that records
`disabled_by_explicit_user_instruction_for_this_server`; the 12-hour and
5-GiB watchdogs, exact PID/start-tick provenance, structured progress, CUDA-only
execution, validation freeze, and test gates remain enforced. Eight focused
launcher/protocol tests passed.

Attempt `20260731T181649Z` stopped before data loading or test access because
the shared runner preflight accessed the preflight-only argparse `output`
field from the `train-val` namespace. It failed with exit code 1 after about
31 seconds and wrote no checkpoint. The field access was made optional and a
regression test was added.

Replacement campaign `20260731T181812Z` started under
`r3ddiff_analysis/raft_matched_336_192/campaign_20260731T181812Z` with campaign
PID `5259` (start ticks `229519`) and initial ETTm1 child PID `5262`. Launch
preflight found one NVIDIA GeForce RTX 5070, no compute process, 1,340 MiB
used, 2% utilization, and 39 C; all four dataset hashes, clean RAFT commit
`bfe2320f5d719d1e2a024330de3410b370bbb2a9`, and paper identity passed. Initial
runtime verification observed ETTm1 train retrieval at 28,160/34,033 candidates
(82.7%), live CPU/GPU activity, empty stderr, and no opened test split. The
campaign then continued without intervention across every validation freeze
and frozen test.

Campaign `20260731T181812Z` completed normally at
`2026-07-31T19:01:36Z` with `reason=four_dataset_frozen_test_complete`. Total
elapsed time was `2,604.3137278556824 s`; total campaign size was `64,444,263`
bytes. All eight train/test stderr logs are empty, every checkpoint SHA256
matches its validation freeze and test metrics, all test windows are covered,
and no raw prediction arrays were written. Final MSE/MAE are ETTm1
`0.3302930948/0.3668812807`, Weather `0.2218382756/0.2734715486`, ECL
`0.1502317113/0.2473502142`, and Traffic
`0.4130432003/0.2870521770`. Full provenance and artifact hashes are in
`r3ddiff_analysis/raft_matched_336_192_result_2026-08-01.{md,json}`.

## 2026-08-01 - SARAF matched protocol preparation and CUDA audit

Prepared the requested SARAF KDD 2026 point-baseline reproduction. Downloaded
arXiv `2606.04135` to `papers/SARAF_KDD2026_2606.04135.pdf` and cloned the
official source to `/home/epoc/coding/SARAF` at clean commit
`d3eee1b9542af29799847c2718ec7fc5ae7e07ea`. All paper, source, and four-dataset
manifest identities pass.

Protocol findings:

- SARAF is deterministic and authorized only for MSE/MAE.
- The paper uses look-back 720 and three seeds; matched execution forces
  `336/192`, `features=M`, seed `2021`.
- Weather is absent from the paper and is explicitly an out-of-paper extension
  using public parser defaults.
- Stock code prepares test retrieval during model construction and scores test
  after every epoch; it is ineligible for formal execution.

Added a guarded, memory-controlled adapter and campaign launcher. Retrieval is
exhaustive float32 Pearson plus time-aligned Top-100, followed by official
stochastic MMR and adaptive Gaussian weighting. Top candidates and final
indices/weights are resumable; retrieved futures are reconstructed per batch.
Train/validation cannot instantiate test, and frozen test requires a completed
validation freeze plus two explicit confirmations.

Validation completed without long training or test access:

- nine focused protocol/launcher tests pass;
- synthetic CUDA output matches official retrieval at `rtol/atol=2e-5`;
- ETTm1 validation smoke produces finite `(2,192,7)` output;
- Traffic full-memory validation probe produces finite `(2,192,862)` output;
- launcher preflight found the RTX 5070 idle and recorded the user's existing
  server-specific QQ-monitor exception.

The proposed continuous envelope is four sequential datasets, 10 epochs each,
exclusive RTX 5070, seed 2021, validation freeze then full point test, 12-hour
and 5-GiB watchdogs, resumable blocks/epochs, and no CPU fallback. It awaits
explicit confirmation. No SARAF long process or test access occurred.

## 2026-08-01 - Started SARAF matched four-dataset campaign

The user confirmed the previously reported continuous envelope and instructed
execution to start. Launched campaign `20260801T011132Z` under
`r3ddiff_analysis/saraf_matched_336_192/campaign_20260801T011132Z` with
supervisor PID `11502`, PID start ticks `2627724`, 12-hour and 5-GiB watchdogs,
and the explicit server-specific monitor status
`disabled_by_explicit_user_instruction_for_this_server`.

The campaign will run ETTm1, Weather, ECL, and Traffic sequentially, each with
seed `2021`, 10 epochs, validation checkpoint freeze, then one full frozen
test. Initial ETTm1 child PID is `11503`. Post-launch verification observed
train retrieval at `5632/34033` candidates (`16.5%`), active RTX 5070 compute,
empty campaign/child stderr logs, and no test access yet.

Campaign `20260801T011132Z` completed normally at
`2026-08-01T02:31:08Z` with reason
`four_dataset_frozen_test_complete`. Total elapsed time was
`4,775.097671985626 s`; campaign size was `170,377,927` bytes. Final matched
MSE/MAE are ETTm1 `0.3314226610107/0.3712304693403017`, Weather
`0.21821966411817542/0.27462236857309064`, ECL
`0.14502059139647464/0.24215342797160735`, and Traffic
`0.41196416484786474/0.2902283767498154`.

Completion audit recomputed every selected checkpoint SHA256 and matched it to
both validation freeze and test records. All four train/validation and test
status markers are complete; coverage is `11329/11329`, `10348/10348`,
`5069/5069`, and `3317/3317`; all nine stderr logs are empty; no `pred.npy`,
`true.npy`, probability arrays, campaign process, or child process remains.
Weather is retained as an explicitly labeled out-of-paper extension. Full
tracked result package:
`r3ddiff_analysis/saraf_matched_336_192_result_2026-08-01.{md,json}`.

## 2026-08-01 - Audited TEDM hardware and reproduction feasibility

Performed a read-only audit of the official ICLR 2026 TEDM implementation and
the current host. No TEDM clone, dependency install, dataset access, training,
validation sampling or test sampling occurred.

Hardware snapshot at `2026-08-01T11:39:33+08:00`: RTX 5070 with `12,227 MiB`
VRAM and `10,554 MiB` free, i5-12400 6C/12T, `9.7 GiB` RAM with `8.8 GiB`
available, `8.0 GiB` swap, and `820 GiB` free ext4 space. Current project
PyTorch is `2.11.0+cu128`; TEDM pins `torch==2.0.1`.

Official source inspection confirmed that TEDM uses one denoiser call per
forecast rollout step, not a conventional inner multi-step DDPM chain, and
uses a diagonal noise schedule. The stock probabilistic sampler repeats the
whole input by `n_tracks`; the evaluator then repeatedly `np.row_stack`s all
predictions. It is therefore unsuitable for ECL/Traffic on 9.7 GiB RAM without
query/track chunking and streaming part caches.

Verdict: official H=96 ETTm1/Weather is GO after a compatibility smoke;
frozen `336/192`, 100-sample ETTm1/Weather is GO with an adapter; ECL and
Traffic are conditional GO pending a bounded CUDA/throughput benchmark. Raw
float32 frozen test ensembles total about `342.1 GiB`; retaining one raw
validation ensemble for all four datasets raises this to about `507.9 GiB`,
which fits the current disk only under a no-duplication, resumable part policy.
Full audit:
`r3ddiff_analysis/tedm_hardware_feasibility_audit_2026-08-01.md`.

## 2026-08-01 - Completed bounded TEDM no-test compatibility preflight

The user authorized the previously proposed envelope: at most two hours,
15 GiB new disk, about 30 GPU minutes, seed 2021, H=192, 100 tracks, ETTm1 and
Traffic smokes, no test access and no CPU fallback.

Cloned the official source to `/home/epoc/coding/TEDM` and pinned clean commit
`1d65888cc1ead587f738a0081a150d3c15d97b17`. Created its ignored isolated
Python 3.10 environment with `torch 2.7.0+cu128`; the official
`torch==2.0.1` pin was not installed because it predates RTX 5070. An actual
compute-capability-12.0 CUDA matrix kernel and TEDM imports passed. Source plus
environment uses `7,189,511,455` bytes.

Added `tools/run_tedm_matched_336_192.py`, protocol JSON and eight focused
tests. The adapter has no test split option, stops CSV value loading at the
validation boundary, fits sklearn scaling on train only with pinned hashes,
duplicates only the first observed context point for `past_k=0,padding=1`, and
produces raw `(B,100,192,C)` float32 parts. Existing parts are verified and
loaded before sampling. A namespace-package collision with this repository's
`models` package was found and fixed without modifying official source.

Final one-query CUDA measurements after one optimizer step:

- ETTm1 official LinearNet: train `0.417 s`, `18.44 MiB` VRAM; H192/100-track
  sample `0.358 s`, `34.22 MiB` VRAM; shape `(1,100,192,7)`.
- Traffic official custom-template UNet resource smoke: train `0.840 s`,
  `108.43 MiB` VRAM; H192/100-track sample `10.373 s`, `2,157.43 MiB` VRAM;
  shape `(1,100,192,862)`.
- Traffic track chunk 10 took `44.28 s` at `288.70 MiB`; one 100-track chunk
  is substantially faster and safely fits.

Independent part scoring matched adapter MSE/MAE/sample CRPS/CRPS_SUM within
`5.19e-8` for ETTm1 and `4.12e-7` for Traffic. Metrics themselves are not
scientific results because the models received only one optimizer step.
Ignored preflight artifacts total `201,741,277` bytes; total new footprint is
about 7.39 GB, within authorization. No GPU process remains.

At query batch 1, Traffic linear extrapolation is about 9.6 hours for 3,317
test rollouts and 4.5 hours for 1,565 validation rollouts, before I/O. No test
access or formal training occurred. Report:
`r3ddiff_analysis/tedm_matched_336_192_preflight_result_2026-08-01.{md,json}`.

## 2026-08-01 - Prepared TEDM formal four-dataset continuous campaign

After the user selected full ETTm1/Weather/ECL/Traffic reproduction, prepared
the formal protocol without starting long training or accessing test.

ETTm1 and Weather inherit official dataset configs. Official `past_k=8` is
preserved by prefixing nine copies of the first observed context point, keeping
exactly 336 real observed steps and zero target input. ECL and Traffic use the
official custom UNet template as explicit out-of-paper extensions. The
selector is full-validation denoising loss under a fixed noise seed; the
selected EMA checkpoint must complete a raw 100-sample validation audit before
test is accessible.

Extended `tools/run_tedm_matched_336_192.py` with deterministic batch cursors,
resumable model/EMA/optimizer/scheduler/CPU-CUDA-RNG checkpoints, structured
progress, formal protocol hash binding, checkpoint-bound parts, per-query
sampling seeds, independent streaming scoring, disk/deadline guards and dual
test confirmation. Added `tools/launch_tedm_four_dataset_campaign.py` for the
sequential continuous run. Fifteen tests pass.

During recovery testing, two real issues were found and fixed: checkpoint
payloads initially stored the preflight rather than formal protocol hash, and
CUDA map-location moved CPU RNG state onto the GPU. Checkpoints now bind the
formal hash, load on CPU, migrate optimizer state explicitly, and restore RNG
correctly. ETTm1 restart reproduced the same best checkpoint SHA256.

All four 2-step formal protocol smokes completed and selected checkpoints under
formal protocol SHA256
`1895b38286dd0e45d243b588167938b17b4110ef429a8805ebddb81ddbf896a1`.
All four then generated and independently scored one checkpoint-bound raw
100-track H=192 validation part. Smoke freezes remain
`raw_validation_audit_complete=false`, are paper-ineligible and cannot unlock
formal sampling or test.

Final checkpoint SHA256 values are ETTm1 `d3ee29db975713fcab90e5df84c2ef3672ec58041ff7510f0d7a527729448c15`,
Weather `256271960477149d6f34bed7c454cd708e7d84dfb1380dabf202cf17f711f2c5`,
ECL `b2f532fbe65ef0dea11078ae39d1d2c33dc0d362adb7e2c321da929556c5f137`
and Traffic `a68ab9586d51090f4fe482b4bf4b53b11680071b8e6825886a1daf18087feeb7`.
ETTm1 resume reproduced the same final hash. A fresh-directory v4 smoke found
that the disk guard called `disk_usage` before the run directory existed; it
now checks the nearest existing parent, with a regression test.

Measured training batches: ETTm1 128 `0.354 s/22.89 MiB`, Weather 256
`0.876 s/2655.37 MiB`, ECL 128 `0.743 s/2033.79 MiB`, Traffic 128
`0.785 s/3291.44 MiB`. Raw rollout linear estimate is 50.84 h; training is
about 3.7 h. Raw validation plus test storage is approximately 507.94 GiB.

Proposed confirmation envelope: 60-72 h expected, 96 h hard deadline, 550 GiB
campaign cap, stop below 250 GiB filesystem free, exclusive RTX 5070, seed
2021, raw 100 samples, same-dataset validation audit before staged test,
resumable checkpoints/parts, no CPU fallback or calibration, and fail-closed
CUDA/NVML/non-finite/identity/leakage/fairness/time/disk conditions. QQ monitor
is disabled under the user's explicit server exception; PID/log/status
tracking remains. Formal launch is awaiting explicit confirmation.

## 2026-08-01 - Started TEDM matched four-dataset campaign

The user explicitly confirmed the complete envelope with
`确认按上述范围启动`. Started campaign `20260801T055500Z` in tmux session
`tedm-four-20260801T055500Z`, launcher PID/start ticks `25352/4231483`, under
`r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z`. The initial
ETTm1 train child was PID/start ticks `25355/4231485`. The exact command,
authorization, protocol SHA, status file, completion marker, logs and disabled
QQ-monitor exception are recorded in `campaign_launch_record.json`.

The launcher enforces the confirmed 96-hour deadline (ending
`2026-08-05T13:55:17+08:00`), 550-GiB campaign cap, 250-GiB free-space floor,
no CPU fallback and automatic validation-audit-before-test gate. It sequences
ETTm1, Weather, ECL and Traffic through train/validation, raw validation and
frozen test without further prompts unless a fail-closed condition occurs.

Initial audit: ETTm1 completed all `1560` optimizer steps and `16` fixed-noise
validation checks in `17.53 s`. Best step was `1560`, proxy loss
`0.7400230777969701`, checkpoint SHA256
`2e2ceed299fda90f38037c7262b701080d70c71afe2c8518da4978812aa3a79b`.
The campaign then entered raw validation; at
`2026-08-01T13:56:35+08:00`, coverage was `176/11329` query parts, each with
100 raw samples. Test had not yet been accessed.

At `2026-08-01T14:24:22+08:00`, the ETTm1 raw-validation child failed closed
with `RuntimeError: non-finite TEDM samples`. It had completed `7070/11329`
valid parts; query index `7070` uses deterministic validation seed `12191` and
did not write `part_07070.npz`. The launcher recorded
`status=failed_closed`, exited, and left no process or tmux session. Validation
freeze remains `raw_validation_audit_complete=false`; test was not accessed.

Read-only triage verified that query `7070` context `(1,345,7)` and target
`(1,192,7)` are finite, the preceding checkpoint-bound part `07069` is fully
finite, and checkpoint SHA256 remains
`2e2ceed299fda90f38037c7262b701080d70c71afe2c8518da4978812aa3a79b`.
The non-finite therefore arose inside the official stochastic TEDM rollout,
not from a non-finite input, target, cached part or changed checkpoint. No
retry, query skip, seed change, non-finite replacement, sampler modification
or test access was performed. A validation-only same-seed trace replay is
awaiting explicit user authorization under the fail-closed policy.

The user then authorized the same-seed no-write trace. Query `7070`, seed
`12191`, reproduced the first non-finite operation at rollout step `132`,
track `26`, channel `6`. Immediately before the denoiser, sampler `x_cur`,
scale, cumulative variance/std, delta terms and stochastic noise were finite.
The official preconditioner received an exact zero at its first temporal
position for that track/channel. Its data-dependent noise schedule computes
`mean / mean[..., :1]`, producing `0/0`; LinearNet then propagated the NaN to
all `336` positions in the affected channel. Wrapping the official single
`scale()` call confirmed the exact bad input and output without adding a
duplicate model computation.

The trace wrote no sample part, modified no checkpoint/cache, and accessed no
test data. A minimal exact-zero denominator fallback to a neutral finite scale
ratio is proposed but not applied. Query skipping, seed changes, retry-until-
finite and post-hoc NaN replacement remain forbidden. Evidence:
`r3ddiff_analysis/tedm_ettm1_nonfinite_diagnosis_2026-08-01.{md,json}`.

The user explicitly confirmed applying the exact-zero guard and resuming the
campaign. Implemented `tedm_exact_zero_neutral_scale_v1` in the matched runner
without modifying `/home/epoc/coding/TEDM`. The guard substitutes a neutral
ratio only where the first cumulative mean is exactly zero, then applies the
unchanged frozen scale bounds. Nonzero denominators retain the original
formula exactly. Numerical-guard identity is recorded in checkpoints,
validation freezes, sampling status/results and the resumed campaign manifest.

CUDA no-write verification with the frozen ETTm1 checkpoint and 100 tracks
showed query `7069` finite with zero preconditioner/sampler guard hits. Query
`7070`, seed `12191`, completed all `192` steps finitely with two
preconditioner guard hits and zero sampler hits. No part or test artifact was
written. Added regression coverage for zero/nonzero scale behavior and for
preserving the original campaign deadline across resume; 18 focused tests
pass. The launcher will reuse deadline `1785909317.4176855` rather than issue
a fresh 96-hour window.

Resumed the same campaign directory at `2026-08-01T14:44:13+08:00` in tmux
session `tedm-four-20260801T055500Z-r1`, launcher PID/start ticks
`27068/4501040`. The raw-validation child PID/start ticks are
`27118/4502060`. Manifest `resume_count=1` retains the original deadline and
records `tedm_exact_zero_neutral_scale_v1`; QQ monitoring remains disabled
under the user exception.

The resumed train-val identity pass retained the selected checkpoint hash and
added numerical-guard provenance to the freeze. Raw validation reused the
existing `7070` finite parts, generated `part_07070.npz` under the guard, and
continued to `7151/11329`. The formerly failing part is finite with shape
`(1,100,192,7)`, query index `7070`, finite target and the frozen checkpoint
SHA. Test remained unaccessed. Original failure logs are preserved; resume
launcher logs use `campaign.resume1.{stdout,stderr}.log`.

ETTm1 raw validation then completed all `11329/11329` parts and an independent
streaming rescore from the same raw 100-sample ensemble. Metrics are MSE
`1.8658862302054673`, MAE `1.0028471790322042`, sample CRPS
`0.8163555574578436`, sample-form CRPS_SUM `2.021922177401933`, D3U-style
quantile CRPS `0.965535690727432`, D3U-style quantile CRPS_SUM
`0.5990079696181165`, and mean sample standard deviation
`0.5439943600648153`. Metrics/result SHA256 values are
`be1881c474106335a74b88fd5d6c39a28c11227638580047f8448d14dc133e98` and
`73ffeb50ef0bafbb9b7332f42036f475b8b1eab89bea9e5fa68d352dc802eb66`.

The validation freeze records the same selected checkpoint SHA256 and
`tedm_exact_zero_neutral_scale_v1`, with the raw validation audit complete
before any test access. The launcher therefore entered ETTm1 frozen test using
both confirmation gates. Frozen-test child PID/start ticks are
`28273/4683310`; structured progress reached `472/11329` at this audit. The
campaign remains under the original deadline and no new resource envelope was
issued.

ETTm1 frozen test later completed all `11329/11329` raw parts and an
independent streaming rescore. Validation and test filenames are each exactly
the contiguous range `part_00000.npz` through `part_11328.npz`; each part
contains 100 samples. Final test metrics are MSE `1.5452194679462319`, MAE
`0.9187032390372071`, sample CRPS `0.7628017912686597`, sample-form CRPS_SUM
`1.943904909953003`, D3U-style quantile CRPS `0.9896412133658288`, D3U-style
quantile CRPS_SUM `0.8184320929502032`, and mean sample standard deviation
`0.49604884624186574`.

The test metrics/result SHA256 values are
`e0eb47d91517cc387a13be9928e68d8661849a1eebb935f05d15a09d98638b09` and
`75868583b80903a0410fe857227977dbea950fbdb6917f56745e2a87a56b3665`.
The checkpoint file, freeze, validation result and test result all bind
checkpoint SHA256
`2e2ceed299fda90f38037c7262b701080d70c71afe2c8518da4978812aa3a79b`
and the formal outputs record `tedm_exact_zero_neutral_scale_v1`.

The continuous launcher advanced to Weather train/validation with child
PID/start ticks `31217/5193259`; Weather test remains unaccessed. Its stderr
contains only PyTorch's official `padding='same'` convolution performance
warning. ETTm1 raw validation and test parts, checkpoint and caches remain
ignored large artifacts and were not selected for Git.

Weather subsequently completed all `4000` optimizer steps and `16`
fixed-noise full-validation proxy checks in `3227.10 s`. The selected final
step `4000` has proxy loss `0.32116209910854293`; checkpoint SHA256
`e8d000ff1a1dd9ac5073815ec7964c7c84b466f04e8b23e2f3b44659859608f2`
matches the frozen checkpoint file. The freeze records the formal protocol,
train-only scaler hashes and `tedm_exact_zero_neutral_scale_v1`, with
`raw_validation_audit_complete=false` and `test_accessed=false`.

The launcher entered Weather raw validation with child PID/start ticks
`32816/5509869`. The audit covers `5079` validation queries with 100 raw
samples each. Initial sustained throughput was roughly six queries per minute,
slower than the one-query preflight extrapolation, before later returning to
about 12 queries per minute. No deadline, disk, CUDA or non-finite violation
occurred, and Weather test remained inaccessible until the audit and score
completed.

Weather raw validation completed all `5079/5079` contiguous parts and an
independent streaming rescore from the same 100-sample ensemble. Metrics are
MSE `1.204608010781225`, MAE `0.7629589193745624`, sample CRPS
`0.667622825693331`, sample-form CRPS_SUM `3.5178561011995186`, D3U-style
quantile CRPS `1.1931446899134355`, D3U-style quantile CRPS_SUM
`0.8445653456255643`, and mean sample standard deviation
`0.24911681219321677`. Metrics/result SHA256 values are
`59f1868d920cf45de097ba8bdeaa8a2b40a5d3af6e423251aa6a179f1b872f0a` and
`f71225db12c892f01c8ad501f915a887f7106e4393e5dc51fb536512a4e84cfd`.

The validation freeze records `raw_validation_audit_complete=true`, the same
selected checkpoint SHA256 and `tedm_exact_zero_neutral_scale_v1`, while the
raw-validation result records `test_accessed=false`. The launcher then legally
entered Weather frozen test using both test confirmation gates. Frozen-test
child PID/start ticks are `45828/8657552`; the test covers `10348` queries
with 100 raw samples per query.

## 2026-08-02 - Paused TEDM campaign after Weather sampling

The user explicitly requested abandoning Codex goal-based process monitoring
and returning to one-dataset-at-a-time execution, pausing for instruction after
each dataset. At that point Weather frozen-test sampling had reached complete
coverage: exactly `10348/10348` contiguous raw parts with 100 samples per
query. The independent streaming score was still running in child PID/start
ticks `45828/8657552`; final Weather test metrics/result were not yet present
and are therefore not claimed as complete.

The campaign launcher PID `27068` was terminated. Its child had been created
with `start_new_session=True`, so the Weather scorer remained alive and was
reparented to PID `332`; the launcher tmux session exited. ECL did not exist
and was not started. No further Codex monitoring loop will run. After the
Weather child exits, the workflow remains paused until the user explicitly
requests the next action; the next action must first audit Weather before any
separately authorized ECL launch.

The user immediately clarified that only Codex goal polling should stop; the
background experiment itself must continue. The apparent GPU idle interval was
the independent CPU scorer, not a stalled diffusion process: parent PID
`45828` waited in `do_sys_poll` for scorer PID `73397`, which used about one CPU
core and no GPU. The scorer exited normally and the parent wrote final output
at `2026-08-02T21:39:03+08:00`.

Weather test has exactly `10348/10348` contiguous raw parts with 100 samples
per query. Final metrics are MSE `0.9473873997238429`, MAE
`0.725524872457496`, sample CRPS `0.6558547997175657`, sample-form CRPS_SUM
`2.268669924312553`, D3U-style quantile CRPS `1.094957485575592`, D3U-style
quantile CRPS_SUM `0.37627563131307656`, and mean sample standard deviation
`0.18463305426814502`. Metrics/result SHA256 values are
`5064a2eab137d5f8778900e1c5ca596e58e7b0c6f3d088c2ecfd08a921f128f8` and
`1877a78f1366981cf582704a70e9e78a3a5a13ad2caa76b37fcf0bbbe383d63e`.

The checkpoint, validation freeze, validation/test result and every reusable
part traversal bind checkpoint SHA256
`e8d000ff1a1dd9ac5073815ec7964c7c84b466f04e8b23e2f3b44659859608f2`, the
train-only scaler hashes and `tedm_exact_zero_neutral_scale_v1`. Independent
scoring read all raw parts. All coverage, metric identity, test-gate and source
identity checks passed; each of the three stderr logs contains only the same
319-byte official convolution performance warning. ECL remained unstarted at
the stage audit. The next action is to resume the detached campaign without
Codex goal polling.

To avoid another CPU-only traversal and rescore of all completed ETTm1 and
Weather parts, the campaign launcher gained `--start-dataset`. A non-first
start fails closed unless every skipped dataset has matching freeze/checkpoint,
raw validation/test result and metric payloads, 100 samples, numerical-guard
identity, test-gate state, and exact contiguous validation/test filenames.
Twenty focused tests pass. A real read-only prelaunch validation accepted both
ETTm1 and Weather and selected only `(ECL, Traffic)` for the resumed loop.

The same campaign resumed at `2026-08-02T21:45:10+08:00` in detached tmux
session `tedm-four-20260801T055500Z-r2`, using `--start-dataset ECL` and the
original deadline `2026-08-05T13:55:17+08:00`. Launcher PID/start ticks are
`74603/15144632`; ECL train/validation child PID/start ticks are
`74606/15144688`. Resume logs are `campaign.resume2.{stdout,stderr}.log`, with
stderr empty at launch. Initial ECL progress reached step `41/1000`; test is
unaccessed. QQ monitoring remains disabled by the server-specific user
exception, and Codex goal polling is disabled; detached PID, atomic status and
stage logs remain available while ECL and Traffic continue automatically.

## 2026-08-02 - Paused TEDM ECL for inference-rule diagnosis

After reviewing the large gap between the formal matched raw SDE results and
the paper's mainly deterministic H=96 results, the user explicitly requested
pausing ECL and opening a clean continuation task. The actual identities were
re-read rather than trusting stale documentation: launcher PID/start ticks
`74603/15144632`, ECL raw-validation child PID `74824`, dataset `ECL`, split
`val`, and campaign `20260801T055500Z`.

ECL training had already finished all `1000` steps and ten validation checks
in `169.45 s`. The validation-selected checkpoint has proxy loss
`0.7146704039188839` and SHA256
`e670f5bfaf4c40ff37962b348c03b1e64254cdf573f3ed5e98b5dceff146beae`;
its freeze records the formal protocol, train-only scaler hashes,
`tedm_exact_zero_neutral_scale_v1`, and `test_accessed=false`.

At `2026-08-02T22:04:26+08:00`, `SIGTERM` was sent only to the verified child
process group. The launcher observed `ECL raw_validation failed with exit -15`,
wrote its normal fail-safe status and exited; the tmux server closed. No TEDM
experiment process remains. This was an intentional user pause, not a CUDA,
non-finite, leakage or protocol failure.

Exactly `144/2441` raw ECL validation parts are preserved as the contiguous
range `part_00000.npz` through `part_00143.npz` (`5.899%`). The final two parts
were opened and verified finite with samples shape `(1,100,192,321)`, target
shape `(1,192,321)`, query identity and checkpoint binding. No part was moved,
deleted, overwritten or regenerated. ECL test was never accessed and Traffic
was not started. The stale child sampling file says `running` because it was
last atomically written before termination; process and artifact facts take
precedence. Disk has about `775 GiB` free and the official TEDM source remains
clean at commit `1d65888cc1ead587f738a0081a150d3c15d97b17`.

The next stage is a bounded ETTm1/Weather validation-only comparison of the
existing stochastic SDE behavior against official deterministic ODE inference
using the frozen checkpoints and matched query indices. It must not access
test, calibrate outputs, replace formal raw metrics, edit the paper or resume
ECL/Traffic. Its purpose is to decide whether the remaining out-of-paper
extensions should resume unchanged after the inference-rule mismatch is
quantified.

## 2026-08-02 - Completed bounded TEDM SDE-versus-ODE validation diagnostic

The official deterministic path was verified in clean TEDM source commit
`1d65888cc1ead587f738a0081a150d3c15d97b17`: the same
`training.sampler.TEDM.sample()` uses its deterministic probability-flow ODE
branch when `deterministic=true`, while the formal raw runner uses the
stochastic Euler-Maruyama branch with 100 tracks. Official deterministic
`Trainer.evaluate()` uses dataset dataloader batches 128 for ETTm1 and 256 for
Weather. Official configs use `window=96`, `horizon=96` and deterministic
inference; the repository's corrected H=96 MSE/MAE rows are
`0.4596/0.4288` for ETTm1 and `0.2711/0.2802` for Weather.

The new tool `tools/run_tedm_sde_ode_validation_diagnostic.py` is restricted
to ETTm1/Weather and validation only. It has no test or split argument, loads
only data truncated through validation, validates source/checkpoint/formal
protocol/train-only-scaler identities, requires a separate output root, and
reuses exact frozen SDE validation parts. ODE parts bind checkpoint, target,
query index and query-plan hash and are resumable. Twenty-five focused tests
passed before GPU inference.

Each final comparison used 512 uniform `linspace` validation indices including
both endpoints. ETTm1 query-plan SHA256 is
`c11cdf8b8d6d1ffcb27511740b3fc0da14258952176daadb68a6064426612851`;
Weather is
`e6613abe55c6016ff935efc78cda6a7d755e101c408e2dc3d9926c279907def5`.
ETTm1 same-query SDE MSE/MAE/sample CRPS/CRPS_SUM are
`1.8645269732/1.0025931527/0.8162013242/0.5984026452`; ODE MSE/MAE are
`0.7053046746/0.5531655232`, improving `62.17%/44.83%`. Weather SDE values
are `1.1998972083/0.7633882638/0.6679605555/0.8465889348`; ODE gives
`0.9226731310/0.5634907614`, improving `23.10%/26.19%`.

The first Weather serial attempt was stopped after nine committed parts when
the measured 35--45 minute extrapolation exceeded the initially stated short
bound. No formal file was touched. A batch-16 benchmark then took `8.22 s` for
16 queries, and a batch-256 benchmark took `13.85 s` for 256 queries. Because
nine common batch-1/batch-16 predictions differed by up to `0.01842698`, the
final authoritative diagnostic was rerun with official evaluation batching.
Final ODE sampling time was `1.46 s` for ETTm1 and `10.29 s` for Weather.
Independent streaming aggregation reproduced ODE metrics exactly and SDE
metrics within `5.6e-9`; targets matched exactly. The whole ignored diagnostic
root is about `63 MiB`.

No test data was accessed, no post-hoc calibration was performed, no formal
raw part/metric/freeze/protocol was modified, and no ODE probability metric was
invented. The ECL checkpoint remains
`e670f5bfaf4c40ff37962b348c03b1e64254cdf573f3ed5e98b5dceff146beae`
with exactly `144/2441` preserved validation parts; ECL test is unaccessed and
Traffic unstarted. No TEDM process or tmux session remains.

Disposition evidence: deterministic ODE is a major but incomplete explanation
of the paper/current gap. It cannot replace raw SDE probability evidence, and
ECL/Traffic have no official configs or paper rows. The recommended action is
therefore to terminate the paused ECL/Traffic campaign under its current
deadline while preserving artifacts. Completing it remains technically
possible only as a newly authorized negative-coverage campaign with a new
resource deadline. Report:
`r3ddiff_analysis/tedm_sde_ode_validation_diagnostic_2026-08-02.{md,json}`.

## 2026-08-02 - Resumed TEDM ECL/Traffic for complete negative coverage

The user explicitly selected continuation and asked to inspect baseline
metrics only after all datasets finish. A new resource statement was provided
and confirmed: resume ECL at part 144, complete its gated test, then train,
validate and test Traffic; expected remaining time `36--44 h`, approximately
`471.83 GiB` new parts, deadline `2026-08-05T13:55:17+08:00`, campaign cap
`550 GiB`, minimum filesystem free `250 GiB`, RTX 5070, seed `2021`, raw 100
samples, staged ECL/Traffic test access, resumable artifacts and no CPU
fallback. Pre-launch disk free was about `775 GiB`; estimated final free space
is about `302 GiB`. QQ monitoring and Codex goal tracking are disabled.

Preflight found no TEDM/tmux process, verified ECL checkpoint SHA256
`e670f5bfaf4c40ff37962b348c03b1e64254cdf573f3ed5e98b5dceff146beae`,
exactly `144/2441` existing parts, clean source commit `1d65888`, and successful
1-GiB CUDA allocation on the RTX 5070. Resume 3 launched at
`2026-08-02T22:33:25+08:00` in tmux
`tedm-four-20260801T055500Z-r3`. Launcher PID/start ticks are
`77536/15421905`; initial raw-validation child PID/start ticks are
`77587/15423010`. The manifest now has `resume_count=3` while preserving the
original deadline and all protocol identities.

The launcher verified the completed ECL training freeze, reused the first 144
parts and began at the first missing part. The first progress audit reached
`147/2441`, latest `part_00146.npz`; ECL test remained unaccessed. Logs are
`campaign.resume3.{stdout,stderr}.log`, status is `campaign_status.json`, and
full launch provenance is in ignored `resume3_launch_record.json`.

## 2026-08-04 - Resumed Traffic frozen test on E-drive overflow storage

The resumed campaign completed ECL validation/test and Traffic
training/validation, then stopped during Traffic frozen test when the Windows C
drive filled. WSL ext4 reported about `362 GiB` logical free, but `/mnt/c` had
only about `3.2 GB` physical free; the ext4 value was therefore not a safe host
capacity estimate. `/mnt/e` had about `168.2 GiB` free and passed a temporary
write plus same-directory atomic-rename probe.

The stale sampling status reported `2319/3317`. Full size inspection found the
last three nominal files, `part_02316.npz` through `part_02318.npz`, were zero
bytes and could not be loaded. The valid reusable prefix is exactly
`2316/3317`, ending at `part_02315.npz`; its tail has samples shape
`(1,100,192,862)`, target shape `(1,192,862)`, correct query indices and
checkpoint SHA256
`793e58b5961d797521532ce70e72ffd2ff72e59cbf363db187875f752bbe113c`.
The three zero-byte canonical files were preserved as failure evidence.

After explicit user confirmation, an external parts layout was prepared at
`/mnt/e/r3ddiff_artifacts/tedm_matched_336_192/campaign_20260801T055500Z/Traffic/seed_2021/raw_test_parts/`.
It contains lightweight links for the 2316 valid canonical files; no existing
sample was moved or copied. New files begin at `part_02316.npz` and are written
atomically on E. The runner now accepts an explicit physical `--parts-dir`,
checks the free space of that filesystem, and records the storage path in
status/result provenance. A dedicated fail-closed wrapper enforces the original
deadline, a combined `550 GiB` artifact cap and an E-drive `100 GiB` reserve.
Estimated remaining physical output is about `60.5 GiB`. Twenty-five focused
adapter/launcher/external-storage tests passed; official source commit
`1d65888cc1ead587f738a0081a150d3c15d97b17`, source cleanliness, data identity,
formal protocol and checkpoint identity passed before launch.

The recovery launched in tmux `tedm-traffic-external-20260804` at
`2026-08-04T08:57:50+08:00`. Wrapper PID/start ticks are `2612/116410`; child
PID/start ticks are `2639/122603`. Initial linked-cache traversal reached
`257/3317`; it is validation of reusable samples rather than regeneration, and
no E-drive physical part is expected until index 2316. Wrapper and child stderr
were empty, CUDA/NVML was healthy on the RTX 5070, and QQ/Codex goal monitoring
remains disabled by explicit instruction. Baseline metrics remain intentionally
uninspected until all four datasets finish.

## 2026-08-04 - Completed TEDM four-dataset frozen reproduction

The Traffic external-storage recovery completed normally at
`2026-08-04T17:06:57+08:00`. `campaign_status.json` now records
`four_dataset_frozen_test_complete`; no TEDM launcher, child or tmux session
remains. The campaign reports `484,429,301,526` canonical physical bytes and
`66,931,780,916` external physical bytes, or `551,361,082,442` combined.

The external Traffic part view contains 2316 symlinks to the valid canonical
prefix and 1001 newly generated physical files, giving a continuous logical
sequence of `3317/3317` parts. The three zero-byte canonical files
`part_02316.npz` through `part_02318.npz` remain preserved as failure evidence
and are not part of the completed external view. The final Traffic result binds
checkpoint SHA256
`793e58b5961d797521532ce70e72ffd2ff72e59cbf363db187875f752bbe113c`,
100 raw SDE samples and 3317 rows.

The existing campaign result files report the following raw test rows as
MSE/MAE/sample CRPS/D3U-style CRPS_SUM: ETTm1
`1.5452194679/0.9187032390/0.7628017913/0.8184320930`, Weather
`0.9473873997/0.7255248725/0.6558547997/0.3762756313`, ECL
`1.3084061618/0.9232632475/0.7047624213/0.7708173226`, and Traffic
`1.6905333316/0.8894965164/0.6719955222/0.8192679507`. These were read from
the run's own frozen result files. At the user's explicit instruction, no raw
part reaggregation or independent metric audit was performed. No calibration,
protocol change, CPU fallback or paper work occurred.

## 2026-08-04 - Staged the Traffic reproduction transfer on F drive

After the user authorized Traffic only, the F-drive path
`/mnt/f/r3ddiff_transfer_20260804/Traffic/` passed a same-directory atomic
rename probe with `355.8 GiB` initially available. The transfer was generated
as a read-only source traversal with GNU tar, zstd level 3 and 20-GiB split
volumes. It contains the exact Traffic CSV and complete Traffic artifacts for
SimDiff, RAFT, SARAF and TEDM. No ETTm1, Weather or ECL artifact was staged.

The TEDM package view excludes the canonical raw-test directory as a direct
source and replaces it with the completed external logical view: 2316 links to
the valid canonical prefix plus 1001 physical E-drive parts. The three
zero-byte canonical failure files are included separately under
`Traffic/artifacts/TEDM/failure_evidence/zero_byte_canonical_test_parts/`.
Campaign-level metadata is included under TEDM campaign metadata. No source
artifact was moved, deleted or overwritten.

The final archive has 15 volumes, 14 at `21,474,836,480` bytes and one tail at
`714,745,024` bytes, totaling `301,362,455,744` bytes (`280.666 GiB`). All 15
volume SHA256 values are in `SHA256SUMS` and `MANIFEST.json`; SHA256 of
`SHA256SUMS` is
`5871809804492e171adbaf486d72a07febbf4a0c3d1bb6021c7ec9a92f0a61e0`.
All three pipeline stderr logs are empty and no partial volume remains. A
lightweight check confirmed manifest/file count, every name and size, checksum
index equality and zstd magic without re-reading every volume. Final F-drive
free space is `80,626,880,512` bytes (`75.090 GiB`).

Source inspection found RAFT `bfe2320`, SARAF `d3eee1b` and TEDM `1d65888`
clean, so their GitHub source trees were not packaged. SimDiff `36bc151` is
dirty. The required change for large matched reruns is the streaming test
implementation in `exp/exp_long_term_forecasting.py`; environment and launcher
adaptations are also present, while caches/checkpoints/results are runtime
artifacts. The user was informed that the required code/environment changes
should later be preserved as a dedicated SimDiff commit or patch. This stage
did not modify or commit the external SimDiff repository.

## 2026-08-04 - Staged ETTm1 and Weather reproduction transfers on F drive

After additional F-drive space became available, the user explicitly requested
the two remaining dataset packages that fit. The operation copied and
compressed ETTm1 and Weather without removing or changing any canonical source
artifact. ECL was not touched. Each package contains its exact CSV, complete
SimDiff/RAFT/SARAF/TEDM artifacts, TEDM campaign metadata and all corresponding
SDE/ODE diagnostic cache directories. GitHub source repositories were not
packaged.

ETTm1 completed at
`/mnt/f/r3ddiff_transfer_20260804/ETTm1/` with two 10-GiB split volumes totaling
`11,385,650,593` bytes (`10.604 GiB`). SHA256 of its `SHA256SUMS` is
`7a8801555f6e0a6a06d205dff3c856f6ab4f0bd3bb7d76c34efc16a5c4d7cd83`.
Weather completed at `/mnt/f/r3ddiff_transfer_20260804/Weather/` with three
split volumes totaling `22,555,726,775` bytes (`21.007 GiB`). SHA256 of its
`SHA256SUMS` is
`0f5782cbddd1e19b030fe5430cdded6a25aed89624930f5d83517ea39b3944bd`.

All five volume SHA256 values were calculated. All six tar/zstd/split stderr
logs are zero bytes, no partial volume remains, and lightweight checks matched
manifest volume counts, names, sizes, checksum indexes and zstd magic. Final
F-drive free space is `83,713,830,912` bytes (`77.962 GiB`). A complete ECL
package still needs about `161--163 GiB` compressed and cannot fit on the
current F drive.

## 2026-08-04 - Deleted source artifacts preserved in verified F packages

The user explicitly requested deleting the already copied source files to free
space. Before deletion, the three F-drive manifests were re-read, every exact
target was constrained to the R3D artifact root or the TEDM external E-drive
root, no ECL path was present, and no experiment process was running. A
user-owned read-only `watch` process observing the old Traffic result path was
left untouched.

The removed WSL-root targets were the ETTm1, Weather and Traffic dataset
directories beneath the completed SimDiff, RAFT, SARAF and TEDM campaigns,
plus the ignored TEDM SDE/ODE diagnostic cache directory. Their measured total
was `298,131,994,764` apparent bytes (`277.7 GiB`). The external TEDM Traffic
directory on E was also removed; it measured `66,932,102,060` bytes
(`62.3 GiB`) and contained the linked canonical prefix plus physical
continuation already dereferenced into the verified Traffic package.

Post-delete checks found no deletion target remaining. All ECL artifact roots,
the three exact CSV files, shared TEDM campaign status, and all three F-drive
manifests remain present. Root free space is now `695,301,443,584` bytes
(`647.5 GiB`), E free space is `143,529,050,112` bytes (`133.7 GiB`), and F
remains unchanged at `83,713,830,912` bytes (`77.962 GiB`) free. The deletion
is not locally reversible; recovery is through the F-drive split archives and
their SHA256 manifests. No ECL artifact, source repository, CSV, paper file,
PID file or F-drive package was modified.

## 2026-08-05 - Staged the complete ECL package on Windows C desktop

After Windows C was expanded, the user explicitly requested continuing the
remaining ECL copy. Initial `/mnt/c` available space was `316,748,439,552`
bytes. The destination was
`/mnt/c/Users/shann/Desktop/r3ddiff_transfer_20260804/ECL/`; source traversal
was read-only and no ECL artifact was moved, deleted or overwritten.

The package contains the exact ECL CSV plus complete ECL artifacts for
SimDiff, RAFT, SARAF and TEDM, along with TEDM campaign metadata and tracked
SDE/ODE diagnostic reports. It consists of 17 volumes totaling
`172,416,130,577` bytes (`160.575 GiB`): 16 full 10-GiB volumes and a
`617,438,737`-byte tail. SHA256 of `SHA256SUMS` is
`a9f7a77852c4dfd6ac8c870fa9160d6a89d71d231895e295ae141a3b0274e389`.

The packaging process reread every final volume for SHA256. Final checks
confirmed count/name/size/digest consistency across the manifest, checksum
index and actual files; the first volume has zstd magic `28b52ffd`; no partial
volume remains; and tar/zstd/split/wrapper stderr logs are empty. Final C-drive
available space is `144,224,063,488` bytes (`134.319 GiB`). The reused script's
legacy `f_drive_free_bytes*` fields mean the C destination filesystem in this
run; the tracked script was generalized afterward to emit `destination_*`.

The four ECL source roots remain present with apparent sizes SimDiff
`11,731,594`, RAFT `6,047,602`, SARAF `29,486,757`, and TEDM
`187,149,089,066` bytes. They remain protected until the user separately
confirms main-server verification and explicitly requests deletion. Report:
`r3ddiff_analysis/ecl_transfer_to_c_desktop_result_2026-08-05.md`.

## 2026-08-05 - Deleted ECL sources preserved in the verified desktop package

The user clarified that all source artifacts already copied into verified
transfer packages should be deleted locally, including ECL. Before deletion,
the desktop ECL package was rechecked as `complete`, with 17 volumes totaling
`172,416,130,577` bytes. SHA256 of its `SHA256SUMS` remained
`a9f7a77852c4dfd6ac8c870fa9160d6a89d71d231895e295ae141a3b0274e389`.
No experiment process was running, and none of the deletion targets contained
a Git-tracked file.

The four removed targets were the ECL directories beneath the completed
SimDiff, RAFT, SARAF and TEDM matched reproduction roots. Their measured total
was `187,196,355,019` apparent bytes (`174.340 GiB`). All four paths were
verified absent afterward. Root-filesystem available space became
`881,597,026,304` bytes (`821.051 GiB`).

The deletion did not touch the ECL desktop package, ECL CSV, shared TEDM
campaign metadata, source repositories, SimDiff modification bundle, F-drive
packages or user-owned PID files. Local recovery now requires extracting the
verified split archive. Report:
`r3ddiff_analysis/ecl_transferred_source_cleanup_result_2026-08-05.md`.

## 2026-08-08 - Merged external reproductions and restored artifacts

The completed `simdiff-matched-preflight` branch was audited from merge base
`08f93b6` through tip `e7d0d9f`. Its 19 commits cover the completed SimDiff,
RAFT, SARAF, and TEDM matched reproductions plus transfer/cleanup records. The
full diff added the RAFT/SARAF/TEDM runners and launchers, eight focused test
modules, protocols, audits, lightweight result summaries, and two method
PDFs. The only semantic conflicts were the current state, next task, and
append-only experiment log. The newer main state/next-task and canonical path
`/root/coding/Time-Series-Library` were preserved; both histories were retained
in this log. Isolated integration commit `e0cf75b` and final main merge commit
`d41c392` preserve the source branch as a second-parent history.

Syntax checks and `git diff --check` on text files passed. The imported
standard-library suite ran 48 tests: 46 passed, while two retrieval-equivalence
tests could not import the explicitly un-packaged source paths
`/home/epoc/coding/RAFT/models/RAFT.py` and
`/home/epoc/coding/SARAF/models/SARAF.py`. This is a missing external-source
environment limitation, not a merged-code assertion failure. The transfer
manifests explicitly state that source repositories were not packaged.

The user authorized restoring the already verified split packages without
repeating archive hashes. A resumable restore read the 37 volumes totaling
`507,719,963,689` compressed bytes and mapped each package's staged layout into
the canonical per-model campaign roots. The first process
`582535/28846939` failed closed during ETTm1 placement because the temporary
tree merger attempted a duplicate `rmdir` after its recursive call had already
removed that directory. SimDiff/RAFT/SARAF/TEDM ETTm1 directories had already
been moved without overwrite. The restore logic was made idempotent and resumed
under `582845/28880464`; it accepted already placed ETTm1 targets, then
completed Weather, ECL, and Traffic. No archive was re-read for SHA256 and no
existing artifact directory was overwritten.

Completion marker `/root/coding/r3ddiff_transfer_20260804/RESTORE_COMPLETE.json`
was written at `2026-08-08T18:34:07Z`; outer exit is `0`. QQ job
`r3ddiff-restore-20260808` classified/notified `complete` at `18:34:32Z`.
All 16 model/dataset directories exist, temporary staging is absent, and all
37 source volumes plus four manifests remain. Apparent restored sizes are:

- SimDiff: `606,730,299` bytes at
  `r3ddiff_analysis/simdiff_matched_336_192/`;
- RAFT: `64,440,658` bytes at
  `r3ddiff_analysis/raft_matched_336_192/campaign_20260731T181812Z/`;
- SARAF: `170,374,156` bytes at
  `r3ddiff_analysis/saraf_matched_336_192/campaign_20260801T011132Z/`;
- TEDM: `551,361,134,403` bytes at
  `r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z/`;
- TEDM SDE/ODE diagnostic cache: `57,463,297` bytes at
  `r3ddiff_analysis/tedm_sde_ode_validation_diagnostic_2026-08-02/`.

Lightweight record:
`r3ddiff_analysis/external_baseline_restore_result_2026-08-08.json`. Large
restored checkpoints, sample arrays, raw parts, caches, logs, and the source
transfer volumes remain ignored and uncommitted.

## 2026-08-09 - Prepared one-day Traffic RATD resource-capped diagnostic

The user judged full RATD reproduction infeasible without a usable official
repository/package and explicitly authorized the strongest reasonable Traffic
diagnostic inside `24 h / 12 GiB / two RTX 3090`. The frozen design retains all
862 channels, `336/192/M`, seed 2021, raw 100 samples, 50 diffusion steps and
train-only nearest-history references, while limiting coverage to evenly
spaced train q512, validation q16 and test q32. It is permanently ineligible
for paper-level or probability comparison-unit use.

The existing full-materialization batch-1 gate was repeated with BF16 and with
`expandable_segments`; both failed at the stock RMA's unused second quadratic
softmax. The latter had 1.39 GiB free before a 1.42-GiB request. No test loader
was created. The matched runner gained opt-in exact axis chunking with
checkpoint recomputation. It preserves the returned attention equation and
removes only `context_out`, which stock RATD computes but discards. A focused
unit test matches full-materialization outputs and input gradients.

Real Traffic q1 BF16 forward/backward then completed with finite loss
`0.9941451549530029` and about `15141.28 MiB` peak allocated memory. An initial
two-GPU smoke exposed instance-bound monkey-patch replication onto cuda:1; the
runtime patch was corrected at class scope. The retry completed one q2 training
epoch, balanced validation proxy selection and atomic checkpoint/training-state
output. Query manifests and hashes were validated. The next action is the
no-test q1 raw-100 validation throughput gate; long training and test access
have not started.

The q1 raw-100 validation throughput gate subsequently completed at
`2026-08-09T03:32:31Z`. Sampling took `1409.0267 s` for one 862-channel query,
wrote one finite `68,190,466`-byte part, and preserved test access as forbidden.
QQ monitor `ratd-traffic-q1-gate-20260809T030000Z` classified and notified
complete. Two-GPU projections are `3.13 h` for validation q16 and `6.26 h` for
test q32. Together with the 10-hour training cap, the expected continuous flow
is `19--21 h`, passing the 24-hour gate. The q1 metrics are throughput evidence
from the q2 smoke checkpoint only and are not the final diagnostic row.

The continuous q512/q16/q32 chain launched at `2026-08-09T03:36:45Z` from
commit `c5e3a39`. Root, wrapper PID/start ticks and tmux are respectively
`r3ddiff_analysis/ratd_matched_336_192/Traffic/seed_2021/20260809T033500Z_resource_capped_q512_q16_q32/`,
`601278/33017696`, and `ratd-traffic-q512-q16-q32-20260809T033500Z`.
Training uses two RTX 3090 GPUs, batch 2, 256 batches/epoch, at most 10 epochs,
patience 3 and a 10-hour internal cap. Complete q16 validation is required
before the wrapper can instantiate q32 test.

The first monitor registration incorrectly classified the running wrapper as
complete because its outer status included `exit_code=0`. This caused one false
completion notification but did not affect the experiment. The corrected job
`ratd-traffic-q512-q16-q32-continuous-20260809T033500Z` binds the same PID and
final marker through an independent running status; it reports running, and a
small watcher will propagate the authoritative outer failure or final success.

## 2026-08-10 - Completed one-day Traffic RATD diagnostic

The q512 training, q16 validation and q32 frozen diagnostic test chain completed
normally. It ran from `2026-08-09T03:36:45Z` to `19:02:30Z`, about
`15 h 25 m 45 s`, and used `3,706,933,726` bytes, within the frozen
`24 h / 12 GiB / two RTX 3090` envelope. The wrapper and synchronized monitor
status both ended `complete`, reason `diagnostic_test_complete`, exit `0`.
The corrected monitor job classified the outcome complete, although its
notification field remained null; the original misregistered job had already
sent one false early completion notification. Neither monitoring issue changed
the experiment process or artifacts.

Training selected epoch `8` by balanced single-timestep validation proxy loss
`0.24451249967023614`. Checkpoint SHA256 is
`666aba32a4912b7b2a434a9c9455ed2b76508e001d379c0916516f1a1d67cca9`.
Raw validation completed `8/8` parts and `16/16` frozen queries before test
access. Its same-ensemble metrics are MSE `182.52555605245945`, MAE
`6.529047683515202`, sample CRPS `4.585001377893434`, D3U-style CRPS_SUM
`7.588717373710849`, and PICP90 `0.7016797932376256`.

The diagnostic test completed `16/16` parts and `32/32` frozen queries out of
the full split's 3317. Same raw-100 ensemble metrics are MSE
`630.3032132153905`, MAE `17.150108390507178`, sample CRPS
`11.586202181102873`, D3U-style CRPS_SUM `19.809898020415822`, PICP90
`0.6112221985571346`, and mean sample standard deviation
`19.5976930221475`. Marker SHA256 is
`c9db51b587b05d88fed187979de98eb877805c27b71eff755e61695e2b187dbc`.

Independent streaming verification loaded all 8 validation and 16 test NPZ
parts. Samples had shape tail `(100,192,862)`; every sample, target and stored
mean was finite; stored means matched raw sample means. Ordered query IDs
exactly matched the predeclared files and int64 SHA256 values
`73870e4fc9888a903e79d7aef6669d67ce2da59e751f2a282c38b59397eb5ae2`
and `65a3590db6f08c42ca7f9f2734b27c876f37a9d06cc45e9f3caf5e8ebed3a4c8`.
Retrieval and scaling remained train-only; no CPU fallback or calibration was
used. This result remains permanently `fixed_query_diagnostic`,
`paper_level_eligible=false`, and `comparison_unit_eligible=false`; it cannot
enter the formal probability comparison denominator. Lightweight record:
`r3ddiff_analysis/ratd_traffic_resource_capped_diagnostic_result_2026-08-10.json`.

## 2026-08-10 - Reconciled all frozen baseline reproductions

The user explicitly instructed that an incomplete reproduction should still
count as reproduced. A read-only inventory checked current tracked summaries,
actual restored campaign roots, completion/test markers, and the authoritative
state. No training, sampling, test access, scoring, artifact movement, download,
or paper work occurred.

At method level, all `10/10` frozen baselines now count as reproduced: D3U,
NsDiff, RATD, TEDM, PatchTST backbone, Naive Retrieval, Residual Diffusion
without Retrieval, RAFT, SimDiff, and SARAF. Across the four datasets, `37/40`
method-dataset cells contain local evidence. Only Naive Retrieval lacks Weather,
ECL, and Traffic cells.

The evidence-class audit remains stricter than the user's method-level count.
D3U and NsDiff have complete raw-100 full tests on all four datasets. RATD is
an adapter reproduction with full ETTm1 and Weather rows, ECL q128 diagnostic,
and Traffic q32 diagnostic; the latter two remain explicitly ineligible. TEDM
has restored full raw-100 campaigns on all four datasets, but its result fields
leave `paper_level_eligible=null`, so reproduction is complete while formal
registry eligibility remains unresolved. PatchTST covers all four datasets as
a deterministic point anchor. No-Retrieval has full ETTm1/Weather/Traffic rows
and ECL q2048 fixed-query evidence. RAFT, SimDiff, and SARAF have full point
MSE/MAE coverage on all four datasets and remain excluded from probability
units. Naive Retrieval has only the completed ETTm1 OOF/fixed-query harm
diagnostic.

The complete matrix, provenance, counting rule, and boundaries are recorded in
`r3ddiff_analysis/baseline_reproduction_completeness_336_192_2026-08-10.md`.
