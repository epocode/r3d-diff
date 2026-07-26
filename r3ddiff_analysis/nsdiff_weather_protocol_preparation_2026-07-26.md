# NsDiff Weather matched protocol preparation - 2026-07-26

## Scope

This was a no-training, no-download, no-test, no-calibration, no-paper protocol
preparation stage. It audited the next matched NsDiff dataset candidate after
the completed ETTm1 NsDiff result and prepared a train/validation-only launch
package for separate user confirmation.

## Bootstrap checks

- Read in order: `AGENTS.md`, `r3ddiff_analysis/CURRENT_STATE.md`,
  `r3ddiff_analysis/NEXT_TASK.md`,
  `r3ddiff_analysis/WORKSPACE_POLICY.md`.
- `git status --short --branch`: `## main...origin/main [ahead 27]` before
  this stage's new files.
- Recent commits:
  - `fd03dad` `调整阶段性 Git 提交节奏`;
  - `c90cb5e` `固化训练完成 QQ 监控规则`;
  - `2c2fab3` `记录 NsDiff ETTm1 冻结测试结果`;
  - `e427699` `记录 NsDiff 冻结测试启动`;
  - `8564103` `修复 NsDiff 冻结测试模型初始化`.
- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed; current root
  is the primary artifact worktree `/root/coding/Time-Series-Library`.

## Candidate decision

Recommended next matched NsDiff dataset: **Weather**.

Rationale:

- Weather is the closest safe follow-up after ETTm1: 21 channels versus ETTm1
  7, avoiding the much larger validation-memory risk of ECL 321 channels and
  Traffic 862 channels.
- Weather already has complete local R3D-Diff, D3U, and raw No-Retrieval
  context, so a matched NsDiff row immediately improves the active probability
  baseline table.
- Local data, split, train-only scaler, and no-test loader smoke already pass
  under the same adapter used for the completed ETTm1 run.
- Traffic should remain later because high dimensionality makes NsDiff
  validation sampling the most likely resource bottleneck. ECL is feasible but
  higher risk than Weather and has an unresolved internal raw No-Retrieval
  completeness gap that makes it less clean as the immediate next NsDiff step.

## Local audit facts

NsDiff source identity:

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

Current no-test preflight:

- File: `r3ddiff_analysis/nsdiff_next_dataset_preflight_2026-07-26.json`.
- Status: `no_test_preflight_complete`.
- Missing local datasets: none.
- Stock runner risk remains present at NsDiff `run()` `_test()` calls on
  lines `504` and `519`; matched execution must continue to use the local
  no-test subclass rather than stock `NsDiffForecast.run()`.

Current loader audit:

- File: `r3ddiff_analysis/nsdiff_next_dataset_loader_audit_2026-07-26.json`.
- Status: `all_loader_smokes_complete`.
- Test access: `forbidden`.
- Test dataset instantiated: `false` for all audited datasets.
- Test loader instantiated: `false` for all audited datasets.

Candidate data identities:

| Dataset | NsDiff type | CSV | SHA256 | Rows | Channels | Train windows | Val windows |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Weather | Weather | `/root/coding/dataset/weather/weather.csv` | `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63` | 52696 | 21 | 36360 | 5079 |
| ECL | Electricity | `/root/coding/dataset/electricity/electricity.csv` | `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad` | 26304 | 321 | 17885 | 2441 |
| Traffic | Traffic | `/root/coding/dataset/traffic/traffic.csv` | `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16` | 17544 | 862 | 11753 | 1565 |

Weather split/scaler facts:

- Train subset range: `[0, 36887]`.
- Validation subset range: `[36551, 42157]`.
- Boundary-only test range recorded for future identity checks:
  `[41821, 52696]`; no test loader/dataset was built in this stage.
- Train-only scaler mean SHA256:
  `14ceb9d6e98eb520dd1e1348a419eb122e828eb505615a9b31fd030332bb337e`.
- Train-only scaler std SHA256:
  `f7ca3c64e7514182755ec9109bad4290764f91cc7227643906e432a7c492ffd0`.

## Weather no-test train/validation protocol

- Dataset: Weather.
- Frozen protocol: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`.
- Seed: `2021`.
- Training: `epochs=50`, `patience=10`, `batch_size=32`, `num_worker=0`.
- Device: `cuda:0,1,2,3`.
- Parallel mode: `torch.nn.DataParallel`.
- Validation sampling mode: unwrap to primary `cuda:0` during `_val()`.
- Loader: local CSV train/validation only; no stock download path.
- Checkpoint selection: validation-only `val.crps`.
- Test dataset, test loader, test sampling, and test scoring: forbidden until a
  later explicit test-access confirmation after validation freeze.
- Protocol file:
  `r3ddiff_analysis/nsdiff_weather_launch_protocol_2026-07-26.json`.

Planned command after separate confirmation:

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py train-val \
  --dataset Weather \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/<RUN_ID> \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --confirm-long-run
```

Recommended pre-launch checks in the same run root:

```bash
.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke \
  --dataset Weather \
  --output /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/<RUN_ID>/loader_smoke.json

.venv/bin/python tools/run_nsdiff_matched_336_192.py preflight \
  --output /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/<RUN_ID>/preflight.json
```

Before launching a confirmed long run, also confirm/register the QQ completion
monitor:

```bash
/root/.local/bin/training-completion-monitor status
```

The actual registration command must bind the launched outer PID, PID start
ticks, command fragment, run directory, status file, and completion marker
after the process exists. Registration or daemon failure is a launch blocker.

## Recovery and freeze design

- Write preflight, loader smoke, launch command, launch record, and
  train/validation manifest before training.
- Save checkpoint state after each epoch under the same run root.
- Append `validation_history.jsonl` after every validation pass.
- Stop after patience and load the validation-best checkpoint.
- Write `validation_freeze.json` only after the best checkpoint is loaded and
  `val.crps` selection is complete.
- Same-root resume may skip completed epoch/checkpoint work only after exact
  verification of source identity, runner hash, dataset hash, split ranges,
  train-only scaler hashes, frozen args, and completed checkpoint files.
- Test access remains forbidden during recovery.

## Budget estimate

ETTm1 completed no-test train/validation used 13 validation rows/epochs and
recorded about 5.5 GiB for the final root after later ETTm1 test artifacts were
also present. Weather has a similar train-window count (`36360` versus ETTm1
`34033`) and fewer validation windows (`5079` versus `11329`), with 21 channels
instead of 7.

Conservative Weather no-test train/validation estimate:

- GPU: four RTX 2080 Ti for training; primary `cuda:0` during validation
  sampling.
- Wall time: `3--10 h` expected, hard stop proposal `14 h`.
- Disk before any test export: `8--30 GiB` expected, hard stop proposal
  `40 GiB`.
- CPU memory: normal adapter overhead plus Weather tensors; no current risk
  signal found in local smoke.
- Test export: not authorized; later Weather full-test cache would require a
  separate budget and confirmation.

## Stop conditions

- Any `_test()` call.
- Any test dataset or test loader instantiation.
- Any auto-download attempt.
- NsDiff source identity mismatch.
- Runner hash mismatch unless explicitly accepted before launch.
- Weather CSV hash mismatch.
- Weather split range or train-only scaler hash mismatch.
- Output root outside `/root/coding/Time-Series-Library`.
- CUDA/NVML failure; no CPU fallback.
- QQ monitor daemon/registration failure for unattended launch.
- Non-finite training loss or validation metric.
- Validation output shape not convertible from `(B,H,C,S)` to `(B,S,H,C)`.
- Resource envelope exceeded.

## GO/NO-GO

Protocol preparation result: **GO for Weather no-test train/validation after
fresh user confirmation of the complete resource envelope and monitor
registration plan**.

Current execution status: **NO-GO to start training/test now**. This stage did
not start long training, downloads, post-hoc calibration, other dataset test
access, or paper work.
