# Weather-336-192 Single-Seed Test-Free Training Feasibility

Date: `2026-07-22`

## Decision

**GO, confirmation-gated.** The latest compact/resumable R3D-Diff training path now supports Weather's 21 channels and exact train/validation shapes, enforces train/validation-only access, runs on four RTX 2080 Ti cards without CPU fallback, and passed the one authorized bounded real-data preflight including an atomic epoch stop and fresh-process resume.

This GO applies only to **Weather Full R3D seed 2021 validation-only training**. It does not authorize validation sampling, calibration, Weather test loading, full-test sampling/scoring, another training seed, or promotion of existing fixed-query evidence. The full training remains blocked until the user sends the exact confirmation text below.

## Standard data and boundary audit

- Source: `dataset/weather/weather.csv`, `52,696` data rows, SHA256 `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`.
- Columns: one date column plus `21` numeric channels; `features=M`, `seq_len=336`, `pred_len=192`.
- The source cadence is ten minutes. Standard `Dataset_Custom` uses a `70%/10%/20%` temporal split and fits its `StandardScaler` on raw train rows only.
- Train raw rows: `0..36886`, timestamps `2020-01-01 00:10:00` through `2020-09-13 05:10:00`; `36,360` query windows.
- Validation target rows: `36887..42156`, timestamps `2020-09-13 05:20:00` through `2020-10-19 19:30:00`; validation includes the preceding 336-row history overlap and yields `5,079` queries.
- Standard test target rows: `42157..52695`, timestamps `2020-10-19 19:40:00` through `2021-01-01 00:00:00`; the known count is `10,348` queries. This audit used source identity and date-only boundary metadata; it did not decode or load test target arrays.

The PatchTST backbone is Weather-specific, seed `2021`, and has SHA256 `61448c490ce876a482b4ccfc53cae9b6bbf6d8f85191aaff76e8a37cda9759f8`. A Traffic checkpoint is structurally and semantically ineligible and is never an input to this protocol.

## Weather residual-memory disposition

The existing Weather memory is suitable for an operationally test-free train/validation run:

| Input | Shape relevant to training | Bytes | SHA256 |
| --- | --- | ---: | --- |
| `train.npz` | `x=(36360,336,21)`, `mu/residual=(36360,192,21)` | 2,208,114,305 | `ce748e7fcde782700d2323ed29e1f0b476a6317e6ffd8e07f941c4e15234a950` |
| `val.npz` | `x=(5079,336,21)`, `mu/residual=(5079,192,21)` | 296,288,134 | `2efe3984376ca45a3c187d9bdea9cc38f715396c10dc72066cef5d47d0b152e9` |
| `setting.txt` | Weather/PatchTST/336/192/M/seed-2021 identity | 1,161 | `3eac3b7d65e7aab91e61077bca81efd9ef8f08408cdd4d998766d016a162b524` |

The historical export directory also contains a separate `test.npz`, and its old `setting.txt` records that all three archives were exported. Therefore this is **not prospective untouched provenance** and all later evidence must retain `historically_test_exposed=1`. That does not force the new trainer to open test: the compact builder accepts only ordinary non-symlink files physically named `train.npz` and `val.npz`; its successful preflight never inspected `test.npz` metadata or contents.

The compact path derives history mean/std only from `train.x`, derives residual mean/std only from selected train residuals, retrieves train and validation queries only against train memory, and sets the train query's own candidate score to negative infinity before stable top-k selection. It validates the self-exclusion result again before writing an atomic shard.

## Existing artifact classification

| Artifact | Verified status | Permitted use |
| --- | --- | --- |
| Legacy Weather Full R3D checkpoint, SHA256 `84bd27...` | Two-epoch development model; its metrics object contains test fields and its configuration was selected during historical Weather test exposure | Diagnostic history only; **not reusable** for the new checkpoint |
| `frozen_eval_192_q512/weather_336_192_best_full` | Exactly 512 validation and 512 test queries, 100 samples, 20 steps; about 2.53 GB | Fixed-query diagnostic only; not a full-test result |
| `frozen_eval_192_q2048/weather_336_192_best_full` | Exactly 2,048 validation and 2,048 test queries, 100 samples, 20 steps; about 10.12 GB | Stronger fixed-query diagnostic only; not a full-test result |
| `weather_internal_eval_q512/q2048` | Fixed-query Full/No-Retrieval repair and comparison caches; about 4.70/18.79 GB | Diagnostic ablation only |
| Matched D3U Weather | Complete `10,348/10,348` full test, seed 2021, 100 samples; diffusion checkpoint SHA256 `755f736...` | Protocol-matched baseline, but **not** configuration-selection evidence for R3D |
| Incomplete historical full-budget Weather cache | `val_samples.npz` only, about 12.63 GB; no complete R3D full-test row | Incomplete diagnostic artifact; cannot be promoted |

No existing Weather R3D artifact is a complete, independently trained latest-flow full-test result. The old q512/q2048 metrics must never be described as such.

## Frozen single-seed protocol

The authoritative new protocol is `weather_standard_validation_protocol_v1.json`, SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`.

- One model-training seed: `2021`. Seeds 2022/2023 are not planned for the initial submission and cannot pass the runner gate.
- Required disclosure: one training seed; 100 probabilistic samples per later test window; training-seed variance not estimated.
- Full R3D has one architecture/training recipe, transferred from the latest Traffic test-free flow without selecting on Weather or D3U test outcomes. Weather uses batch 64 to amortize four-way DataParallel overhead for 21 channels.
- Checkpoint selection is deterministic complete-validation diffusion loss only: at most 50 epochs, minimum 5, patience 5, `min_delta=1e-4`, earlier epoch retained on ties.
- Later power selection is validation-only over `{0.5,1.0,2.0}` with one selected power shared by reported metrics and the MSE/MAE 1% admissibility gate.
- Later Full R3D and No-Retrieval calibration receive the same `8 x 7 = 56` validation-only grid. Raw `(1,1)` is retained and CRPS/CRPS_SUM metric-specific selections must be labeled separately.
- Training, early stopping, checkpoint selection, power selection, and calibration are forbidden from consuming Weather test or D3U test results.

## Bounded real-data preflight

The sole authorized real-data preflight ran at:

`r3ddiff_analysis/weather_standard_benchmark/preflight/20260722T022507Z/`

It used 128 train and 64 validation queries, batch 64, two epochs, two train batches and one validation batch per epoch. The runner wrote independent log/PID/status/monitor files and held both the global four-GPU lock and output lock.

- Status: `exit_code=0`, reason `preflight_complete`; runner PID `254484` matches log, PID file, and status.
- Wall time: about `127 s`, well below the 1,800-second hard limit.
- Compact cache: complete `2/2` train shards and `1/1` validation shard; identity `fac18a6...`; `test_loaded=0`.
- Epoch 1 committed atomically and returned the expected controlled RC `75`; a fresh trainer process resumed and completed epoch 2.
- Train loss `0.997776 -> 0.957479`; validation loss `0.972507 -> 0.912229`; best model SHA256 `5f01972...`.
- Output: `29,304,675 B` (`27.95 MiB`). Peak process-tree RSS `4,089,320 KiB` (`3.90 GiB`); minimum MemAvailable `347,688,788 KiB` (`331.58 GiB`).
- Maximum GPU temperatures `35/35/38/34 C`; used memory `277/13/3/3 MiB`; sampled utilization `2/1/1/1%`. All four cards showed positive sampled utilization; no thermal slowdown, NVML/CUDA error, or CPU fallback occurred.
- Every cache, checkpoint, run manifest, status, and metrics object remains `preflight_only=1`, `paper_level_eligible=0`, `test_loaded=0`, and `test_access=forbidden` where applicable.

After the preflight, the shared runner's only execution change aligned its global lock path with the already deployed Traffic validation/test flows (`r3ddiff_analysis/traffic_standard_benchmark/.four_gpu.lock`). The trainer, cache builder, Weather profile, protocol, model command, resource guards, and recovery behavior were unchanged; the final 26-test suite covers the resulting runner.

## Full-training resource estimate

Current audit resources were four idle RTX 2080 Ti cards at `31--34 C`, each with about `11,010 MiB` free; host MemAvailable was about `334 GiB`, no swap was configured, and disk free was about `38.1 TB`.

The compact format consumes approximately `112,924 B/query`; full train+validation coverage therefore projects to `4.36 GiB` in `72+10=82` shards at shard size 512. The preflight's two later 64-query shards took about 22 seconds each, implying roughly 4 hours for full retrieval/cache construction. This agrees with the Weather/Traffic retrieval-FLOP ratio `0.2345` applied to the measured Traffic cache time.

The preflight measured about 11.4 minutes per extrapolated complete train+validation epoch. A normal validation early-stop is expected to make the end-to-end run about **6--8 exclusive four-card hours**; the conservative 50-epoch envelope is **14 hours**. The runner holds the exclusive four-card lock during CPU cache construction as well.

Budget:

- New disk expected `4.4--4.6 GiB`; reserve `8 GiB`.
- Host RSS expected `4--6 GiB`; reserve `8 GiB` (start/runtime gate remains 200 GiB MemAvailable).
- GPU memory expected below `512 MiB/card`; launch requires at least `8,192 MiB/card` free and runtime fails closed below `2,048 MiB` free.
- Expected temperatures are below `55 C`, based on Weather preflight and the larger Traffic full run; start gate is `45 C` and runtime fails closed at `83 C` or any thermal-slowdown flag.

## Exact full launch command — prepared, not executed

This command tolerates the unrelated existing user edits by requiring cleanliness only for the frozen training files. It creates a unique UTC output root, bootstrap log, canonical log/PID/status/five-second GPU monitor, global/output locks, a resumable shared compact cache, and atomic best/last checkpoints.

```bash
cd /root/coding/Time-Series-Library

frozen_files=(
  tools/train_r3ddiff_standard.py
  tools/r3ddiff_compact_cache.py
  scripts/r3ddiff/train_traffic_standard_benchmark.sh
  scripts/r3ddiff/train_weather_standard_benchmark.sh
  r3ddiff_analysis/weather_standard_validation_protocol_v1.json
)
git diff --quiet -- "${frozen_files[@]}" || { echo 'refuse: unstaged frozen-file drift' >&2; exit 2; }
git diff --cached --quiet -- "${frozen_files[@]}" || { echo 'refuse: staged frozen-file drift' >&2; exit 2; }
.venv/bin/python tools/check_r3ddiff_workspace.py --require-artifacts || exit 2

test "$(sha256sum tools/train_r3ddiff_standard.py | awk '{print $1}')" = a3a1f0a660e2403997f570377bc1422f1a3cb7d0c8c81614aa3039e40d752921 || exit 2
test "$(sha256sum tools/r3ddiff_compact_cache.py | awk '{print $1}')" = 7a356bb9da13b4e3e4af62758a51aee109c6820a0abf05080632708a5b8fc2f6 || exit 2
test "$(sha256sum scripts/r3ddiff/train_traffic_standard_benchmark.sh | awk '{print $1}')" = c824dd4084d1bd5e68c69114acc05493f5438279e66c920027726fb71881d8da || exit 2
test "$(sha256sum scripts/r3ddiff/train_weather_standard_benchmark.sh | awk '{print $1}')" = 16e7ecbb9be3acab5f8e67008f6a2a8698defe0a64e99dea36c5681d7c6252af || exit 2
test "$(sha256sum r3ddiff_analysis/weather_standard_validation_protocol_v1.json | awk '{print $1}')" = 415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e || exit 2

run_id=$(date -u +%Y%m%dT%H%M%SZ)
canonical_out="r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/${run_id}"
bootstrap="/tmp/weather_standard_full_r3d_seed2021_${run_id}.bootstrap.log"
test ! -e "${canonical_out}" || { echo 'refuse: output root exists' >&2; exit 2; }
( umask 077; set -o noclobber; : > "${bootstrap}" ) || exit 2

nohup setsid env \
  MODE=full VARIANT=full_r3d TRAIN_SEED=2021 CACHE_SEED=2021 \
  RUN_ID="${run_id}" OUTPUT_ROOT="${canonical_out}" \
  PYTHON=.venv/bin/python PHYSICAL_GPUS=0,1,2,3 LOGICAL_GPUS=0,1,2,3 \
  CONFIRM_LONG_WEATHER_TRAIN=1 ACK_TEST_FREE_SELECTION=1 \
  ACK_FROZEN_PROTOCOL_SHA256=415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e \
  bash scripts/r3ddiff/train_weather_standard_benchmark.sh \
  </dev/null >>"${bootstrap}" 2>&1 &
launcher_pid=$!

printf 'launcher_pid=%s\ncanonical_output=%s\nbootstrap_log=%s\n' \
  "${launcher_pid}" "${canonical_out}" "${bootstrap}"
printf 'canonical_log=%s\ncanonical_pid=%s\ncanonical_status=%s\ncanonical_monitor=%s\n' \
  "${canonical_out}/train_full_${run_id}.log" \
  "${canonical_out}/train_full_${run_id}.pid" \
  "${canonical_out}/train_full_${run_id}.status" \
  "${canonical_out}/gpu_monitor_full_${run_id}.tsv"
```

The runner's global lock is the existing cross-flow `r3ddiff_analysis/traffic_standard_benchmark/.four_gpu.lock`; its output lock is `${canonical_out}/.r3ddiff_standard_runner.lock`. Immediately after launch, verify that the live parent PID, canonical PID file, log header, and bootstrap launcher PID agree. Do not interpret the bootstrap PID alone as success.

### Exact same-root recovery form

Use only after a failed/interrupted confirmed run. Keep the original canonical output root; the shared cache resumes atomic shards and `trainer/last.pt` resumes the next epoch. Code, protocol, archives, seed, and immutable runner manifest must remain identical.

```bash
cd /root/coding/Time-Series-Library
canonical_out='<ORIGINAL_CANONICAL_OUTPUT_ROOT>'
resume_id=$(date -u +%Y%m%dT%H%M%SZ)
bootstrap="/tmp/weather_standard_full_r3d_seed2021_${resume_id}.resume.log"
( umask 077; set -o noclobber; : > "${bootstrap}" ) || exit 2

nohup setsid env \
  MODE=full VARIANT=full_r3d TRAIN_SEED=2021 CACHE_SEED=2021 \
  RUN_ID="${resume_id}" OUTPUT_ROOT="${canonical_out}" \
  PYTHON=.venv/bin/python PHYSICAL_GPUS=0,1,2,3 LOGICAL_GPUS=0,1,2,3 \
  CONFIRM_LONG_WEATHER_TRAIN=1 ACK_TEST_FREE_SELECTION=1 \
  ACK_FROZEN_PROTOCOL_SHA256=415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e \
  bash scripts/r3ddiff/train_weather_standard_benchmark.sh \
  </dev/null >>"${bootstrap}" 2>&1 &
```

## Confirmation required to launch

Send exactly:

> 我确认启动 Weather-336-192 Full R3D seed 2021 的 validation-only、test-free 完整训练；允许独占四张 RTX 2080 Ti 最多 14 小时并新增最多 8 GiB 产物；禁止访问 Weather test、禁止 full-test sampling/scoring、禁止 CPU fallback、禁止启动其他训练 seed，并使用协议 SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`。

Without that new confirmation, the launch remains **NO-GO operationally** even though technical feasibility is GO.

## Ignored/uncommitted large Weather artifacts

No existing large artifact was moved, deleted, compressed, overwritten, or symlinked. The main ignored roots are:

- `r3ddiff_analysis/weather_internal_eval_q2048/` — `18,786,972,603 B`.
- `r3ddiff_analysis/full_budget_eval_192/weather_336_192_best_full/` — `12,627,896,644 B`.
- `r3ddiff_analysis/frozen_eval_192_q2048/weather_336_192_best_full/` — `10,121,714,452 B`.
- `r3ddiff_analysis/weather_internal_eval_q512/` — `4,698,346,233 B`.
- `r3ddiff_memory/long_term_forecast_weather_336_192_PatchTST_R3DStrongBackbone/` — `2,811,411,195 B`.
- `r3ddiff_analysis/frozen_eval_192_q512/weather_336_192_best_full/` — `2,529,509,352 B`.
- `r3ddiff_memory/smoke_weather_336_192_PatchTST_val/` — `296,286,634 B`.
- `r3ddiff_analysis/d3u_matched_336_192/Weather/` — `78,123,608 B`.
- `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/` — `58,715,378 B`.
- New bounded preflight: `r3ddiff_analysis/weather_standard_benchmark/preflight/20260722T022507Z/` — `29,304,675 B`.

The legacy Weather R3D checkpoint directories are each about 3.1 MB and also remain ignored/uncommitted, but they are not large caches and are not inputs to the new run.
