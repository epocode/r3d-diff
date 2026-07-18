# Traffic-336-192 Test-Free Trainer Hardening And Bounded Preflight

Date: `2026-07-18`

## Decision

| Scope | Decision | Reason |
| --- | --- | --- |
| Compact cache and standard trainer | **GO** | Train/validation-only path, strong identities, atomic shards/checkpoints, deterministic epoch-boundary resume, validation-only early stopping, and four-card DataParallel all passed focused tests and the bounded real-data run. |
| Bounded real-data preflight | **GO with disclosed runner-metadata caveat** | It finished in `800.3 s < 1800 s`, stayed below all resource limits, resumed after the controlled stop, and reached all four GPUs. The original PID/status metadata was inconsistent; the final runner fixes that wrapper-only bug and focused tests cover the fix. |
| Later seed-2021 Full R3D validation-only training | **Conditional GO** | Hardware, RAM, disk, cache format, and recovery path are feasible, but it requires a clean committed code/protocol state, explicit user confirmation, and an exclusive window of up to 72 hours. |
| Traffic standard-test sampling/scoring | **NO-GO** | No complete three-seed validation selection, calibration selection, or immutable test manifest exists. This stage did not access test data. |

The independent artifact review agreed that the cache and trainer evidence is valid, but recommended repeating the bounded run because the old wrapper wrote incorrect PID metadata and the final wrapper hash changed. This stage does not automatically run a second real-data preflight because `NEXT_TASK.md` authorized one bounded real-data run. The original run is retained with the defect disclosed; only the small wrapper changed afterward. The trainer and cache hashes still exactly match the successful artifact.

## Frozen Input And Selection Protocol

- Source CSV SHA256: `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`.
- Train archive: `33,438,091,819 B`, SHA256 `c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650`.
- Validation archive: `4,461,708,479 B`, SHA256 `3a613538c1867ebb2b6a74323a8d80fb2a6b8ea8a84625601092f2609e9452e2`.
- Memory setting SHA256: `f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269`.
- Frozen protocol: `r3ddiff_analysis/traffic_standard_validation_protocol_v1.json`, SHA256 `7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b`.
- Fixed task: Traffic, `seq_len=336`, `pred_len=192`, `features=M`, 862 channels, `top_k=5`.
- Training recipe has no architecture grid. Required seeds are `2021/2022/2023`; no best-seed selection is allowed.
- Early stop: deterministic complete-validation diffusion loss, maximum 50 epochs, minimum 5, patience 5, `min_delta=1e-4`; ties retain the earlier epoch.
- Sampling power grid is `{0.5,1.0,2.0}`, symmetric around linear power 1 in log2 space. Historical Traffic power 2 is not reused as evidence; it is only one predeclared endpoint.
- Full R3D and No-Retrieval each receive the same `8 x 7 = 56` validation calibration rows per seed. Raw `(1,1)` results remain present and metric-specific calibration must be labeled.
- Existing Traffic checkpoints, q32/q64 caches, and test-guided selections remain `legacy_development_seen` and are not inputs to the new checkpoint.

## Implementation Evidence

The new route consists of:

- `tools/r3ddiff_compact_cache.py`: accepts only ordinary, non-symlink `train.npz` and `val.npz`; rejects test-related configuration/fields, unsafe shard paths, corrupt/incomplete/reordered shards, archive/schema/code/config/query drift, and mutable residual-stat copies. It precomputes normalized train features once and writes only fields consumed by training through fsync plus atomic replace.
- `tools/train_r3ddiff_standard.py`: has no test argument or evaluation path; uses shard-local deterministic random sampling, four-card DataParallel, finite-loss checks, canonical prefix-free weights, atomic last/best checkpoints, complete best snapshots, optimizer/history/patience/RNG state, and validation-only early stopping.
- `scripts/r3ddiff/train_traffic_standard_benchmark.sh`: defaults to non-mutating dry-run, supports an explicit full dry-run, requires four exact RTX 2080 Ti devices, uses global/output locks, unique logs/PIDs/status/monitor files, five-second fail-closed telemetry, deterministic CUDA environment variables, protocol acknowledgement, and a recoverable controlled-stop/resume sequence.

Focused verification after hardening passed `22/22` tests before the real run. It covers physical test isolation, symlink/path traversal rejection, archive hashes/schema drift, cache corruption/order/incompleteness, atomic shard resume, immutable statistics, fast identity-bound reuse, shard-local sampling, canonical DataParallel state, forbidden test metrics, deterministic interrupted-versus-uninterrupted synthetic model hash, confirmation gates, strict RUN_ID, and dry-run non-mutation.

After the PID correction and full-mode dry-run were added, the final focused suite passed `23/23`; Python compilation, JSON parsing, Bash syntax, full dry-run, complete preflight cache/checkpoint revalidation, workspace checks, and `git diff --check` also passed.

## Real-Data Preflight

Run ID: `20260718T104155Z`

Output: `r3ddiff_analysis/traffic_standard_benchmark/preflight/20260718T104155Z/`

The run used 32 train queries, 16 validation queries, three 16-row compact shards, batch 8, two train batches and one validation batch per epoch. Epoch 1 atomically committed and returned controlled code `75`; a fresh Python process reused the complete identity-bound cache and resumed through epoch 2.

| Measurement | Result |
| --- | ---: |
| Runner wall time | `800.3 s` |
| Cache build time | about `736.7 s` |
| Cache identity | `a041a3b12c324d1817d431e5517e535f9ca94cab1cc82111e74b5284b8c2d3a8` |
| Cache coverage | train `32` / val `16`; shards `2/1` |
| Final apparent output | `243,140,159 B` (`231.88 MiB`) |
| Peak process-tree RSS | `46,385,548 KiB` (`44.24 GiB`) |
| Minimum MemAvailable | `307,497,556 KiB` (`293.25 GiB`) |
| Minimum disk free | `37,732,649,984 KiB` (about `35.14 TiB`) |
| GPU peak temperature 0/1/2/3 | `34/33/36/32 C` |
| GPU peak used memory 0/1/2/3 | `603/423/423/423 MiB` |
| GPU sampled peak utilization 0/1/2/3 | `2/1/1/1%` |
| Thermal slowdown | none |

The four-card utilization evidence is deliberately described as minimal: training lasted only seconds and the frozen monitor interval is five seconds. All four cards nevertheless showed both model memory and positive compute utilization in the same resume sample.

Training evidence:

| Epoch | Train loss | Validation loss |
| ---: | ---: | ---: |
| 1 | `0.9927882850` | `0.9799250960` |
| 2 | `0.9543528557` | `0.9358006120` |

Best epoch is 2; canonical best-model SHA256 is `43d5be9d9de0e56262052972688b181eac2ae07bccab63410311185f023f8e6e`. The last and best checkpoint file hashes are respectively `b9f1ffc7bc32ced5ebba10a0e8fc7a5f1f57228f18e566203a623cb7aea947d8` and `c305622415a7f759260bb7f6cf715ea4e285cd19dda8c702ddf1d1219750d3de`.

Every cache, manifest, checkpoint, and metrics object is labeled `test_loaded=0`, `test_access=forbidden`, `preflight_only=1`, and `paper_level_eligible=0`. No Traffic test target, pair, sample, result, or metric was opened or produced.

### PID metadata caveat

The successful artifact's log records the actual runner PID `624977`, while the PID file contains `625481` and status contains `635701`. The old code expanded `BASHPID` inside two noclobber subshells. The final runner now captures `RUNNER_PID=${BASHPID}` once in the parent and writes that immutable value from every subshell. This does not change the trainer/cache command or checkpoint evidence, but the preflight directory must not be cited as proof that the old PID metadata was correct.

## Full Validation-Only Resource Estimate

The complete cache has 11,753 train plus 1,565 validation queries in 105 shards. At `4,634,140 B` of consumed fields per query, it is expected to occupy about `57.48 GiB`; the largest atomic shard is about `566 MiB`. Peak cache-build RSS is estimated at `52--55 GiB`, safely below the 200 GiB start/runtime gate.

Exact cosine retrieval still performs about `90.67 TFLOP` on the host. Preflight and matched synthetic GEMM throughput imply `17.5--20 h` for the first full cache, with 22 hours reserved. Training is estimated at `35--65 min/epoch`: the first seed commonly needs `23--40 h` including cache creation, while the conservative 50-epoch envelope is `47--72 h`. The technical decision is conditional GO; operationally it is NO-GO unless the user accepts an exclusive 72-hour window.

## Exact Later Launch Command — Not Executed

This starts only Full R3D seed 2021 after the completed stage is committed and the user explicitly confirms the 72-hour window. It records a canonical output root and leaves the runner to create its independent log, PID, status, and monitor.

```bash
cd /root/coding/Time-Series-Library
test -z "$(git status --porcelain)" || { echo 'refuse dirty worktree' >&2; exit 2; }
variant=full_r3d
seed=2021
protocol_sha=7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b
run_id=$(date -u +%Y%m%dT%H%M%SZ)
canonical_out="r3ddiff_analysis/traffic_standard_benchmark/full_candidate_v1/${variant}/seed_${seed}/${run_id}"
bootstrap="/tmp/traffic_standard_${variant}_seed${seed}_${run_id}.bootstrap.log"
( umask 077; set -o noclobber; : > "${bootstrap}" ) || exit 2
nohup setsid env MODE=full VARIANT="${variant}" TRAIN_SEED="${seed}" CACHE_SEED=2021 RUN_ID="${run_id}" OUTPUT_ROOT="${canonical_out}" PYTHON=.venv/bin/python PHYSICAL_GPUS=0,1,2,3 LOGICAL_GPUS=0,1,2,3 CONFIRM_LONG_TRAFFIC_TRAIN=1 ACK_TEST_FREE_SELECTION=1 ACK_FROZEN_PROTOCOL_SHA256="${protocol_sha}" bash scripts/r3ddiff/train_traffic_standard_benchmark.sh </dev/null >>"${bootstrap}" 2>&1 &
launcher_pid=$!
printf 'launcher_pid=%s\ncanonical_output=%s\nbootstrap_log=%s\n' "${launcher_pid}" "${canonical_out}" "${bootstrap}"
```

The runner's canonical audit files will be:

```text
${canonical_out}/train_full_${run_id}.log
${canonical_out}/train_full_${run_id}.pid
${canonical_out}/train_full_${run_id}.status
${canonical_out}/gpu_monitor_full_${run_id}.tsv
```

Immediately verify that the live parent runner PID, log header, and PID-file value match. The command above was prepared only; it was not run in this stage.

### Exact recovery form

Use the original canonical output with a new attempt RUN_ID. Do not create a replacement training root.

```bash
cd /root/coding/Time-Series-Library
variant=full_r3d
seed=2021
canonical_out='<ORIGINAL_CANONICAL_OUTPUT>'
resume_id=$(date -u +%Y%m%dT%H%M%SZ)
bootstrap="/tmp/traffic_standard_${variant}_seed${seed}_${resume_id}.resume.log"
( umask 077; set -o noclobber; : > "${bootstrap}" ) || exit 2
nohup setsid env MODE=full VARIANT="${variant}" TRAIN_SEED="${seed}" CACHE_SEED=2021 RUN_ID="${resume_id}" OUTPUT_ROOT="${canonical_out}" PYTHON=.venv/bin/python PHYSICAL_GPUS=0,1,2,3 LOGICAL_GPUS=0,1,2,3 CONFIRM_LONG_TRAFFIC_TRAIN=1 ACK_TEST_FREE_SELECTION=1 ACK_FROZEN_PROTOCOL_SHA256=7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b bash scripts/r3ddiff/train_traffic_standard_benchmark.sh </dev/null >>"${bootstrap}" 2>&1 &
```

Recovery is valid only with the same Git head, code/protocol hashes, variant, seed, cache, and output root. A new RUN_ID provides a new independent attempt log/PID/status while `last.pt` supplies the atomic resume point.

## Artifact Disposition

The preflight directory is ignored and remains uncommitted:

```text
r3ddiff_analysis/traffic_standard_benchmark/preflight/20260718T104155Z/
```

It contains approximately `231.88 MiB`, including three compact shards and two 10.28 MB checkpoints. It is `preflight_only` and must never be promoted to a formal model. All pre-existing large artifact roots remain untouched; see `r3ddiff_analysis/large_artifact_inventory_2026-07-18.md`.
