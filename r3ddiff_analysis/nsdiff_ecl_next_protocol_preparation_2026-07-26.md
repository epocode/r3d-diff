# NsDiff ECL next protocol preparation - 2026-07-26

## Scope

This was a no-training, no-download, no-test-access, no-calibration, no-paper
protocol preparation stage. It used the completed ETTm1 and Weather matched
NsDiff results to choose the next dataset candidate between ECL and Traffic,
then prepared a train/validation-only ECL launch protocol for later explicit
confirmation.

## Bootstrap checks

- Read in order: `AGENTS.md`, `r3ddiff_analysis/CURRENT_STATE.md`,
  `r3ddiff_analysis/NEXT_TASK.md`,
  `r3ddiff_analysis/WORKSPACE_POLICY.md`.
- `git status --short --branch`: `## main...origin/main [ahead 33]` before
  this stage's edits.
- Recent commits:
  - `7c81cfb` `修正 Weather NsDiff frozen test 状态`;
  - `a121057` `记录 Weather NsDiff 验证冻结`;
  - `dc7f663` `明确默认显示批次进度`;
  - `0ddad1a` `细化训练实时进度追踪规则`;
  - `bf0cdc5` `记录训练实时追踪命令规则`.
- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed; current root
  is the primary artifact worktree `/root/coding/Time-Series-Library`.

## Candidate decision

Recommended next matched NsDiff candidate: **ECL**.

Rationale:

- ETTm1 and Weather matched NsDiff train/validation plus frozen test are now
  complete, so the remaining immediate candidates are ECL and Traffic.
- Both ECL and Traffic passed fresh no-test train/validation loader smoke, but
  ECL is the smaller high-dimensional step: `321` channels versus Traffic
  `862` channels.
- ECL has more expected validation/test windows than Traffic, but the raw
  ensemble tensor size is dominated by channels. Expected full-test raw tensor
  volume is about `116.4 GiB` for ECL versus `204.5 GiB` for Traffic before
  compression/container overhead.
- ECL already has complete matched D3U and Full R3D context. Traffic has
  useful context too, but its 862-channel NsDiff validation and frozen-test
  sampling are the larger OOM/time/disk risk on 11 GiB RTX 2080 Ti GPUs.
- Therefore ECL is the next best risk-managed step; Traffic should follow only
  after ECL exposes whether the current NsDiff adapter scales beyond Weather.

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

Audit artifacts:

- Preflight:
  `r3ddiff_analysis/nsdiff_ecl_traffic_preflight_2026-07-26.json`,
  SHA256 `c4e13a64961351d3cce0fdd40433f66dcd36e16da5510150619be3ef6c2e17f4`.
- ECL loader audit:
  `r3ddiff_analysis/nsdiff_ecl_candidate_loader_audit_2026-07-26.json`,
  SHA256 `003ccef9318726d94eaa4c3543d14953223be331eaa53a0d43628afe13c38ed5`.
- Traffic loader audit:
  `r3ddiff_analysis/nsdiff_traffic_candidate_loader_audit_2026-07-26.json`,
  SHA256 `4a33bb3cfebaa07ddeab266131953b466b46b371932ff35dcdb078d65229ab62`.
- ECL launch protocol:
  `r3ddiff_analysis/nsdiff_ecl_launch_protocol_2026-07-26.json`,
  SHA256 `c9bb0fdcdb98e8e3013c96a44bce9ff2ec5bfed6acedc71127bc4285842359b6`.

Fresh loader audits used `test_access=forbidden`; neither ECL nor Traffic
instantiated a test dataset or test loader.

| Dataset | CSV | SHA256 | Rows | Channels | Train range | Val range | Test boundary | Train windows | Val windows | Expected test windows | Scaler mean SHA256 | Scaler std SHA256 |
| --- | --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| ECL | `/root/coding/dataset/electricity/electricity.csv` | `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad` | 26304 | 321 | `[0,18412]` | `[18076,21044]` | `[20708,26304]` | 17885 | 2441 | 5069 | `d99420f8d697ed9d0190fbad376eeb6a96d74f9d4d365850ab62fa89a915be9e` | `e3fced87a54dfdd45f8a0d85c5ef58f518b039f2ea8ec0c70823173538456cd5` |
| Traffic | `/root/coding/dataset/traffic/traffic.csv` | `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16` | 17544 | 862 | `[0,12280]` | `[11944,14036]` | `[13700,17544]` | 11753 | 1565 | 3317 | `aa220e7b96c38ba6b4780e9326e3a7623a581c35fc0480ae637d3d6f320a9968` | `9398e2310791b2e483149e65245e47c53f4f0ba09a48788b2d84588d0212d1d4` |

`test_boundary` and expected test-window counts are recorded only for future
identity and budget planning; this stage did not build test datasets/loaders.

## ECL no-test train/validation protocol

- Dataset: ECL / NsDiff `Electricity`.
- Frozen protocol: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`.
- Seed: `2021`.
- Training: `epochs=50`, `patience=10`, `batch_size=8`, `num_worker=0`.
- Device: `cuda:0,1,2,3`.
- Parallel mode: `torch.nn.DataParallel`.
- Validation sampling mode: primary-device unwrapped on `cuda:0`.
- Checkpoint selection: validation-only raw `val.crps`.
- Test dataset, test loader, test sampling, test scoring, and post-hoc
  calibration: forbidden.

Proposed command after separate confirmation:

```bash
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
RUN=/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/$RUN_ID
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py train-val \
  --dataset ECL \
  --output-root "$RUN" \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 8 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --confirm-long-run
```

Recommended same-root pre-launch checks after confirmation:

```bash
/root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py loader-smoke \
  --dataset ECL \
  --batch-size 1 \
  --output "$RUN/loader_smoke.json"

/root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py preflight \
  --output "$RUN/preflight.json"
```

When the future long run is actually launched, QQ completion monitor
registration is mandatory and must bind the actual outer PID, PID start ticks,
command fragment, run directory, status file, and `validation_freeze.json`
completion marker. Registration failure is a launch blocker.

## Validation freeze and recovery design

- Write run-root preflight, loader smoke, command, launch record, and
  `train_val_launch_manifest.json` before training.
- Save checkpoint and optimizer state after each epoch.
- Append validation metrics to `validation_history.jsonl` after every
  validation pass.
- Use only validation `val.crps` for best checkpoint selection.
- Write `validation_freeze.json` only after best checkpoint reload succeeds.
- Same-root resume must verify source identity, runner hash, dataset hash,
  split ranges, train-only scaler hashes, frozen args, existing checkpoint
  files, and completed validation history before continuing.
- Test access remains forbidden during resume.

## Budget estimate

Current hardware facts from this audit: four idle RTX 2080 Ti GPUs with
`11264 MiB` each, and about `34T` available under `/root`.

ECL no-test train/validation estimate:

- GPU: four RTX 2080 Ti via DataParallel for training; primary `cuda:0` for
  validation sampling.
- Wall time: `8--24 h` expected; proposed hard stop `30 h`.
- Disk before any frozen test export: `5--25 GiB` expected; proposed hard stop
  `40 GiB`.
- Memory risk: moderate/high because ECL has `321` channels and validation is
  unwrapped to one 11 GiB primary GPU. The proposed `batch_size=8` is a
  conservative reduction from Weather's `32`; changing this batch size later
  should be treated as a new confirmed configuration choice.

Future ECL frozen-test estimate, not authorized now:

- Expected rows: `5069`.
- Expected parts at `part_rows=128`: `40`.
- Raw sample tensor volume before container/compression overhead:
  approximately `116.4 GiB`.
- Disk budget proposal: `120--160 GiB`, hard stop `180 GiB`.
- Wall time proposal: `3--8 h`, hard stop `10 h`.

Traffic deferred estimate:

- Expected rows: `3317`.
- Expected parts at `part_rows=128`: `26`.
- Raw sample tensor volume before container/compression overhead:
  approximately `204.5 GiB`.
- Traffic has fewer rows but far larger per-row tensors, so it is the larger
  immediate NsDiff memory/disk risk.

## Stop conditions

- Any `_test()` call before a later explicit test confirmation.
- Any test dataset or test loader instantiation.
- Any auto-download attempt.
- NsDiff source identity mismatch.
- Runner hash mismatch unless explicitly accepted before launch.
- ECL CSV hash, split range, or train-only scaler hash mismatch.
- Output root outside `/root/coding/Time-Series-Library`.
- CUDA/NVML failure; no CPU fallback.
- QQ monitor daemon or registration failure for unattended execution.
- Resource envelope exceeded.
- Non-finite train loss or validation metric.
- Validation output shape not convertible from `(B,H,C,S)` to `(B,S,H,C)`.

## Later confirmations required

- Starting ECL no-test train/validation with the proposed `8--24 h` expected
  time, `30 h` hard stop, `40 GiB` train/validation disk stop, four RTX 2080
  Ti GPUs, seed `2021`, `samples=100`, `batch_size=8`, and QQ monitor
  registration.
- Any change to batch size, devices, seed, checkpoint-selection metric,
  diffusion steps, samples, or stop conditions.
- Any ECL frozen-test access after validation freeze.
- Any Traffic training or test access.
- Any post-hoc calibration, download, large artifact relocation, or `paper/`
  work.

## GO/NO-GO

Protocol preparation result: **GO for ECL no-test train/validation after fresh
user confirmation of the resource envelope, configuration, recovery behavior,
and QQ monitor registration plan**.

Current execution status: **NO-GO to start training or any test access in this
stage**. No protocol conflict, missing local data, NsDiff source mismatch, or
train/test leakage was found in the local no-test audit. The main remaining
risk is ECL validation memory on an 11 GiB primary GPU.
