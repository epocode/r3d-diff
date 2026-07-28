# Traffic NsDiff matched protocol preparation - 2026-07-28

## Scope

This was a protocol/audit-only stage. It did not start Traffic training,
Traffic validation sampling, Traffic frozen-test sampling, downloads,
post-hoc calibration, extra dataset test access, large artifact relocation, or
`paper/` work.

## Bootstrap checks

- Read in order: `AGENTS.md`, `r3ddiff_analysis/CURRENT_STATE.md`,
  `r3ddiff_analysis/NEXT_TASK.md`, and
  `r3ddiff_analysis/WORKSPACE_POLICY.md`.
- `git status --short --branch`: `## main...origin/main [ahead 4]` before
  this stage's edits.
- Recent commits:
  - `33ba9eb` `记录 ECL NsDiff frozen test 完成`;
  - `2d68529` `记录 ECL NsDiff 分片恢复运行`;
  - `530d83c` `实现 NsDiff 多卡验证分片`;
  - `19fe316` `记录 ECL NsDiff 训练中止`;
  - `c73226d` `记录ECL NsDiff启动并补充论文上下文`.
- `.venv/bin/python tools/check_r3ddiff_workspace.py`: passed; current root
  is the primary artifact worktree `/root/coding/Time-Series-Library`.

## Candidate decision

Recommended next matched NsDiff candidate: **Traffic**.

Rationale:

- ETTm1, Weather, and ECL matched NsDiff have completed validation freeze and
  frozen-test scoring. Among the frozen four datasets, Traffic is now the only
  missing NsDiff matched baseline.
- Fresh local preflight found the Traffic CSV present and NsDiff source clean.
- Fresh no-test loader smoke constructed Traffic train/validation loaders
  without instantiating a test dataset or test loader.
- Traffic is the highest-risk remaining dataset because it has `862` channels,
  but delaying it would leave the four-dataset NsDiff block structurally
  incomplete.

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

Fresh audit artifacts:

- Preflight:
  `r3ddiff_analysis/nsdiff_traffic_preflight_2026-07-28.json`,
  SHA256 `143b44f552894415c5ad5da88ec1a35fc042855f6925743abbd5a9f62dac09db`.
- Loader audit:
  `r3ddiff_analysis/nsdiff_traffic_loader_audit_2026-07-28.json`,
  SHA256 `3ea56e4210efca79a9563de52d31b4a990f9a59fd1254195e91b5bdf5ee3ec9b`.
- Launch protocol draft:
  `r3ddiff_analysis/nsdiff_traffic_launch_protocol_2026-07-28.json`,
  SHA256 `da59d23ab860abf739eef946db9cfb55563fc7b55012189bc8041e4481248919`.

Traffic dataset:

| Item | Value |
| --- | --- |
| CSV | `/root/coding/dataset/traffic/traffic.csv` |
| CSV SHA256 | `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16` |
| rows | `17544` |
| channels | `862` |
| frequency | `h` |
| train range | `[0, 12280]` |
| validation range | `[11944, 14036]` |
| boundary-only future test range | `[13700, 17544]` |
| train windows | `11753` |
| validation windows | `1565` |
| expected future test windows | `3317` |
| train-only scaler mean SHA256 | `aa220e7b96c38ba6b4780e9326e3a7623a581c35fc0480ae637d3d6f320a9968` |
| train-only scaler std SHA256 | `9398e2310791b2e483149e65245e47c53f4f0ba09a48788b2d84588d0212d1d4` |

The future test range and expected test-window count are recorded only for
identity and budget planning. This stage kept `test_access=forbidden`,
`test_dataset_instantiated=false`, and `test_loader_instantiated=false`.

## No-test train/validation protocol

- Dataset: Traffic / NsDiff `Traffic`.
- Frozen protocol: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`.
- Seed: `2021`.
- Training: `epochs=50`, `patience=10`, `batch_size=4`, `num_worker=0`.
- Device request for the user-directed four-card RTX 2080 Ti run:
  `cuda:0,1,2,3`.
- Parallel mode: `torch.nn.DataParallel`.
- Validation sampling: query-sharded across `cuda:0,1,2,3` with contiguous
  validation ranges and weighted metric aggregation.
- Checkpoint selection: validation-only raw `val.crps`.
- Test dataset, test loader, test sampling, test scoring, and post-hoc
  calibration: forbidden.

Proposed command after separate long-run confirmation and a fresh four-GPU
RTX 2080 Ti idle/free-memory gate:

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

Recommended same-root pre-launch checks after confirmation:

```bash
/root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py loader-smoke \
  --dataset Traffic \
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

The future launch report must include a short progress-only command. Preferred
form:

```bash
RUN=/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/<RUN_ID>
grep -aE 'epoch=|validation shard|val\\.crps|early' "$RUN/train_val.stderr.log" "$RUN/train_val.stdout.log" | tail -n 40
```

GPU/process/monitor diagnostics should be reported separately only when
debugging is requested.

## Validation freeze and recovery design

- Write run-root preflight, loader smoke, command, launch record, stdout,
  stderr, PID identity, status file, and monitor registration record before or
  during launch.
- Save model, condition predictor, global condition predictor, and optimizer
  checkpoint state after each epoch.
- Append validation metrics to NsDiff run-local `validation_history.jsonl`
  after every completed validation pass.
- Use only validation `val.crps` to update the best checkpoint.
- Write `validation_freeze.json` only after best checkpoint reload succeeds.
- Same-root resume must verify NsDiff source identity, runner hash, dataset
  hash, split ranges, train-only scaler hashes, frozen args, checkpoint files,
  and completed validation history before continuing.
- Test access remains forbidden during resume.

Identity hash inputs for the future run should include:

- Traffic CSV SHA256
  `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`.
- NsDiff commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.
- Runner SHA256
  `25ceadc80a71dffbcbb274059f009efcd9feeabe8585f61c41d2a0311e90bd3d`.
- Protocol tuple:
  `Traffic,seq_len=336,pred_len=192,features=M,samples=100,seed=2021,batch_size=4,device=cuda:0,1,2,3,validation_device=cuda:0,1,2,3,select=val.crps,no_test`.

## Budget estimate

Latest ECL reference:

- ECL sharded resume validation epochs averaged about `1761.3 s` per epoch
  for `17885` train windows and `2441` validation windows.
- ECL frozen test completed `5069/5069` rows in `317` parts at
  `part_rows=16`; the run root is about `112G`, with `109.7 GiB` under
  `sample_part_cache/test_sample_parts`.
- ECL raw sample tensor volume estimate was `116.4 GiB`.

Traffic no-test train/validation estimate:

- GPU request: four visible RTX 2080 Ti GPUs via DataParallel for training
  and four validation shards. The user directed the protocol back to 2080 Ti
  after observing persistent RTX 3090 occupancy.
- Current hardware caveat: the latest 2080 Ti audit saw all four requested
  GPUs idle, but launch remains blocked until a fresh idle/free-memory CUDA
  gate passes immediately before the long run.
- Wall time on four RTX 2080 Ti GPUs: `12--36 h` expected; proposed hard stop
  `48 h`. The range is wider than ECL because Traffic has `862` channels, and
  NsDiff validation cost scales strongly with output dimensionality and sample
  generation.
- Disk before any frozen-test export: `5--30 GiB` expected; proposed hard
  stop `50 GiB`.
- Memory risk: high. `batch_size=4` is the conservative proposed reduction
  from ECL's `8`.

Future Traffic frozen test estimate, not authorized now:

- Expected rows: `3317`.
- Expected parts at `part_rows=16`: `208`; at `part_rows=8`: `415`.
- Raw sample tensor volume before container/compression overhead:
  approximately `204.5 GiB`; samples plus targets about `206.6 GiB`.
- Disk budget proposal: `220--280 GiB`, hard stop `320 GiB`.
- Wall time proposal: `8--20 h`, hard stop `30 h` under the four-card
  RTX 2080 Ti environment.
- Frozen-test sharding should be investigated before launch, but any test
  export still requires later explicit test authorization after validation
  freeze.

## Protocol-preserving optimizations

- Keep ECL's committed validation sharding and use the user-directed four-card
  RTX 2080 Ti request (`--validation-device cuda:0,1,2,3`) for Traffic from
  the first launch.
- Add or verify safer part progress logging before Traffic frozen test so the
  default progress command can report `part/query/sample` coverage directly.
- Consider a no-test Autoresearch-style micro-benchmark before long launch:
  one or two train batches plus a one-window validation shard, using the real
  Traffic train/validation loaders, no test split, no checkpoint selection,
  and no persistent large sample cache. This would measure memory and
  per-step timing without test access.
- Frozen-test sharding is allowed only as an engineering design until the user
  separately authorizes Traffic test access.

## Stop conditions

- Four requested CUDA devices are not visible for the four-card RTX 2080 Ti
  command.
- Fresh CUDA/NVML idle/free-memory gate fails on any requested RTX 2080 Ti.
- Any `_test()` call before later explicit test confirmation.
- Any test dataset or test loader instantiation.
- Any auto-download attempt.
- NsDiff source identity mismatch.
- Runner hash mismatch unless explicitly accepted before launch.
- Traffic CSV hash, split range, or train-only scaler hash mismatch.
- Output root outside `/root/coding/Time-Series-Library`.
- CUDA/NVML failure; no CPU fallback.
- QQ monitor daemon or registration failure for unattended execution.
- Resource envelope exceeded.
- Non-finite train loss or validation metric.
- Validation output shape not convertible from `(B,H,C,S)` to `(B,S,H,C)`.

## Later confirmations required

- Starting Traffic no-test train/validation with the revised four-card
  RTX 2080 Ti proposed `12--36 h` expected time, `48 h` hard stop, `50 GiB`
  train/validation disk stop, seed `2021`, `samples=100`, `batch_size=4`,
  four-card DataParallel plus four-card validation sharding, and QQ monitor
  registration.
- Any Traffic frozen-test access after validation freeze.
- Any change to batch size, devices, seed, checkpoint-selection metric,
  diffusion steps, samples, validation sharding, or stop conditions.
- Any post-hoc calibration, download, large artifact relocation, or `paper/`
  work.

## GO/NO-GO

Protocol preparation result: **GO for Traffic as the next matched NsDiff
candidate**.

Current execution status: **NO-GO to start Traffic training or any test
access in this stage**. Fresh no-test local audit found no missing data,
NsDiff source mismatch, unsupported loader, or observed leakage. The active
risks are Traffic's 862-channel memory/time/disk scale and the need for a
fresh four-GPU RTX 2080 Ti idle/free-memory gate before any long launch.

## Two-GPU revision - 2026-07-28

The user clarified that the current machine is a two-GPU environment and
allowed revising the prior four-card Traffic plan to a two-card protocol and
budget. The prepared command, launch protocol, and next-task boundary now use
`device=cuda:0,1` and `validation_device=cuda:0,1`.

Revised no-test train/validation budget:

- GPU: two visible RTX 3090 GPUs, pending fresh idle/free-memory gate.
- Wall time: `18--54 h` expected, hard stop `72 h`.
- Disk before frozen-test export: `5--30 GiB` expected, hard stop `50 GiB`.
- Batch size and seed remain `batch_size=4`, seed `2021`.

This revision authorizes protocol and budget updates only. It does not start
Traffic training, validation sampling, frozen-test sampling, test access,
downloads, post-hoc calibration, large artifact relocation, or `paper/` work.

## Switch back to RTX 2080 Ti - 2026-07-28

The user observed that the RTX 3090 GPUs are persistently occupied and
directed the protocol back to RTX 2080 Ti. A fresh local GPU audit saw four
visible RTX 2080 Ti cards:

- `cuda:0`: `1 MiB` used, `11010 MiB` free, `0%`, `29 C`.
- `cuda:1`: `1 MiB` used, `11010 MiB` free, `0%`, `29 C`.
- `cuda:2`: `1 MiB` used, `11010 MiB` free, `0%`, `31 C`.
- `cuda:3`: `1 MiB` used, `11010 MiB` free, `0%`, `28 C`.

Current prepared command, launch protocol, and next-task boundary now use
`device=cuda:0,1,2,3` and `validation_device=cuda:0,1,2,3`.

Revised no-test train/validation budget:

- GPU: four RTX 2080 Ti GPUs, pending fresh idle/free-memory gate immediately
  before launch.
- Wall time: `12--36 h` expected, hard stop `48 h`.
- Disk before frozen-test export: `5--30 GiB` expected, hard stop `50 GiB`.
- Batch size and seed remain `batch_size=4`, seed `2021`.

This revision authorizes protocol and budget updates only. It does not start
Traffic training, validation sampling, frozen-test sampling, test access,
downloads, post-hoc calibration, large artifact relocation, or `paper/` work.
