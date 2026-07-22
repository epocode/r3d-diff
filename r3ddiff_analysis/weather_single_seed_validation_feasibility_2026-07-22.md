# Weather Seed-2021 Validation Selection Feasibility

Date: `2026-07-22`

## Decision

Technical disposition is **GO** for one Full R3D Weather-336-192 seed-2021 validation-only power/calibration selection. Operational disposition is **NO-GO until a new explicit user confirmation**. This audit did not sample or score a real validation query, did not calibrate, and did not open Weather test targets.

The launch covers Full R3D only. A current-flow Weather No-Retrieval checkpoint does not exist and No-Retrieval training is not authorized. The frozen equal-calibration-budget rule remains binding for a later No-Retrieval ablation, but that ablation cannot be claimed complete or silently substituted with the Full R3D checkpoint.

## Frozen inputs and scope

- Completed Full R3D checkpoint: `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/trainer/best.pt`.
- Checkpoint SHA256: `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`.
- Canonical model-state SHA256: `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`.
- Complete compact cache identity: `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`; manifest SHA256 `a97e0d2739531a2686ad29c281d481319351a2f188c4245126c56d782cdd8350`.
- Frozen protocol SHA256: `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`.
- Validation coverage: `5,079` queries, `100` samples/query, `20` steps, query chunk `4`, and `1,270` atomic parts per power.
- Power grid: `{0.5,1.0,2.0}` with indexed common random numbers. One power is shared across reported metrics and selected by raw validation sample CRPS subject to the frozen point non-regression gate and tie order.
- Calibration grid: `8` sum scales by `7` residual scales (`56` rows), raw `(1.0,1.0)` retained, with CRPS- and CRPS_SUM-specific selections explicitly separated.

Only the compact `val` split can be opened. The sampler has no test-split argument, validates a complete `test_loaded=0` cache, binds the checkpoint to dataset `Weather`, and rejects paths containing a test token. Retrieval and standardization are already frozen in the compact cache to train memory and train statistics.

## Necessary small adaptation

The previous durable validation flow was Traffic-profiled even though its tensor operations were channel-generic. The audit:

- added a Weather profile with exact checkpoint/cache/protocol identities and `5,079` validation queries;
- made sampler and selector dataset/evidence/schema labels explicit while preserving Traffic defaults;
- retained common random numbers, atomic resumable parts, strict manifest checks, validation-only scoring, and the 1% point gate;
- selected optimized bounded asynchronous stored-NPZ parts;
- added a fail-closed six-hour wall limit and `32 GiB` output limit to the guarded runner;
- retained the shared four-GPU lock, independent UTC root/log/PID/status/five-second GPU monitor, no CPU fallback, and clean-worktree gate.

The Weather profile freezes code SHA256 values: profile `a962c55bc0e3b84220fa43dea153839602a874b16dc2cb80d858e602932a8146`, shared runner `d9022daad256463ed000abc9f5560fd14725ee72f90bbdc0963cf68936e4b061`, sampler `dc15b5f82dbdf13b421d5d6e9114003059c27892d6db7509ca38f3fe9dc6b242`, and selector `4be464d1bb3ddaa880b7223a43a4bf3437099095e31de37a6678ea8c6564aeea`.

## Measured resource basis

Traffic validation selection produced `274 GiB` over three powers and took `22 h 21 m`; sampling phases took about `3.3--3.5 h` each and streaming selection/calibration about `12.1 h`. It peaked at `4,217 MiB` GPU memory and `54 C`.

A test-free synthetic benchmark loaded the frozen Weather checkpoint and sampled one representative `(4 queries × 100 samples, 192, 21)` part for 20 steps on four RTX 2080 Ti cards. It took `2.0958 s`, returned finite output, used peak allocated memory `137/88/88/88 MiB`, and reached at most `35 C`. It read no train, validation, or test examples and wrote no experiment artifact.

For stored NPZ, the three powers project to `25,311,582,504 B` (`23.57 GiB`) from exact array shapes. The synthetic sampling projection is `2.22 h`; Traffic-scaled streaming scoring is `1.04 h`. With initialization, writing, validation, and variance reserve, expected total time is about `3.8 h` and the fail-closed reservation is `6 h`.

Frozen launch caps:

- exclusive GPUs `0,1,2,3`, exactly four RTX 2080 Ti;
- wall time `21,600 s` (`6 h`);
- new output `32 GiB`;
- expected host RAM below `16 GiB`, launch requires at least `64 GiB` available;
- expected VRAM below `2 GiB/card` for Weather, with no CPU fallback;
- launch requires at least `64 GiB` free disk;
- thermal stop at `80 C` or any software thermal slowdown/NVML failure.

## Prepared launch

The exact audit commit is supplied in the stage handoff and must equal clean `HEAD` at launch. The command below is prepared but was not executed:

```bash
cd /root/coding/Time-Series-Library
test "$(git rev-parse HEAD)" = "AUDIT_COMMIT_FROM_HANDOFF"
test -z "$(git status --porcelain)"
run_id=$(date -u +%Y%m%dT%H%M%SZ)
output_root="r3ddiff_analysis/weather_standard_benchmark/single_seed_validation/seed_2021/${run_id}"
bootstrap="/tmp/weather_seed2021_validation_${run_id}.bootstrap.log"
( umask 077; set -o noclobber; : > "${bootstrap}" )
nohup setsid env \
  MODE=full RUN_ID="${run_id}" OUTPUT_ROOT="${output_root}" \
  PYTHON=.venv/bin/python PHYSICAL_GPUS=0,1,2,3 PART_IO_MODE=optimized \
  MAX_WALL_SECONDS=21600 MAX_OUTPUT_GIB=32 \
  MIN_HOST_AVAILABLE_GIB=64 MIN_DISK_FREE_GIB=64 MAX_TEMP_C=80 \
  CONFIRM_LONG_STANDARD_VALIDATION=1 ACK_SINGLE_SEED_VALIDATION=1 \
  ACK_TEST_FREE_SELECTION=1 \
  ACK_PROTOCOL_SHA256=415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e \
  bash scripts/r3ddiff/sample_weather_single_seed_validation.sh \
  </dev/null >>"${bootstrap}" 2>&1 &
printf 'launcher_pid=%s run_id=%s output_root=%s bootstrap=%s\n' "$!" "${run_id}" "${output_root}" "${bootstrap}"
```

The output is resumable only in that same UTC root. A CUDA/NVML/resource failure stops fail-closed; it must not fall back to CPU or create a replacement root without a new decision.

## Required confirmation

The user must send the following with `AUDIT_COMMIT_FROM_HANDOFF` replaced by the commit reported with this audit:

> 我确认启动 Weather-336-192 Full R3D seed 2021 的 validation-only power selection 和 calibration；允许独占四张 RTX 2080 Ti 最多 6 小时并新增最多 32 GiB；使用 100 samples、power grid `{0.5,1.0,2.0}`、冻结的 8×7 calibration grid、optimized durable part I/O、checkpoint SHA256 `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`、cache identity `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`、协议 SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e` 与 audit Git `AUDIT_COMMIT_FROM_HANDOFF`；只允许 Weather validation sampling/scoring/calibration，禁止访问 Weather test、test sampling/scoring、checkpoint retraining、No-Retrieval 训练、CPU fallback 和其他 seed。

## Verification

- `42/42` focused validation/I/O/resume/cache/scoring tests passed.
- Python compilation, Bash syntax, Weather dry-run rendering, Git whitespace, checkpoint/cache/protocol identities, four-card NVML, and the synthetic four-card sample passed.
- Real validation queries sampled/scored during this audit: `0`; Weather test targets opened: `0`; output root created: `0`.
