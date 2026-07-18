# Traffic-336-192 Untouched-Holdout and Fairness Audit

Audit time: `2026-07-18`

## Decision

- **Locally available untouched data: NO-GO.** The local Traffic source is exhausted by prior train/validation/test use and evaluation. It contains no contiguous unexposed interval capable of producing even one `H=192` test query.
- **Direct full diagnostic training with the current trainer: NO-GO.** The trainer always opens/evaluates test, is single-GPU, is not durably resumable, uses weak non-atomic cache identities, and has an explainable full-query memory peak above available RAM.
- **Training hardening and bounded preflight: conditionally GO, but not in this stage.** No diagnostic or formal job should start until the missing fresh-data path is resolved and a later task implements the audited safety requirements.

No training, sampling, data download, CUDA workload, split rewrite, or large-artifact mutation was performed.

The complete inventory of pre-existing Git-ignored artifacts at least 100 MiB is recorded in `r3ddiff_analysis/large_artifact_inventory_2026-07-18.md`.

## Verified Local Data Boundary

Source: `dataset/traffic/traffic.csv`

- SHA256: `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`
- Size: `136,478,119 B`
- Shape: `17,544` consecutive hourly rows and `862` sensor variables plus `date`
- Coverage: `2016-07-01 02:00:00` through `2018-07-02 01:00:00`
- Timestamp checks: strictly increasing, no duplicate, and all `17,543` intervals are exactly one hour

The apparent backup at `/root/coding/Time-Series-Library-bak/dataset/traffic/traffic.csv` has the same size and SHA256. It is not a temporal extension.

The repository `Dataset_Custom` 70/10/20 boundary and `seq_len=336`, `pred_len=192` produce:

| Split role | Raw/target rows | Time coverage | Raw hours | Query windows |
| --- | ---: | --- | ---: | ---: |
| train | `0..12279` | `2016-07-01 02:00` -- `2017-11-24 17:00` | 12,280 | 11,753 |
| validation target | `12280..14035` | `2017-11-24 18:00` -- `2018-02-05 21:00` | 1,756 | 1,565 |
| test target | `14036..17543` | `2018-02-05 22:00` -- `2018-07-02 01:00` | 3,508 | 3,317 |

These counts exactly match the strong PatchTST residual-memory rows `11753/1565/3317`.

## Exposure Inventory

- PatchTST trained on the complete train split, selected with validation evidence, and reported complete-test aggregate MSE/MAE.
- D3U trained on all `11,753` train queries, selected using all `1,565` validation queries, and generated/stored metrics for all `3,317` test queries.
- The current R3D checkpoint used `128/64/64` train/validation/test queries and saved test metrics.
- The seed-2023 q32 and q64 R3D diagnostic selections overlap at only one query, so they expose 95 distinct test queries.
- Their overlapping `H=192` target intervals merge into raw target rows `14079..17526`, or `2018-02-07 17:00` through `2018-07-01 08:00`: `3448/3508 = 98.3%` of current test target hours.
- The only q32/q64-uncovered edges are 43 hours at the beginning and 17 hours at the end. Neither can form one `H=192` query. D3U complete-test metrics expose those edges as well.
- Traffic test outcomes also guided the power-2 recipe before the staged protocol was frozen.

Therefore no row subset or relabeling of the current CSV can produce a defensible untouched paper-level test. Aggregate evaluation exposure counts as exposure even when individual per-row values were not inspected.

## Selected Fresh Temporal Extension

The project-selected, recommended fresh-validation plus full-test protocol requires **5,264 new consecutive hourly rows** with the identical 862 sensors, column order, units, missing-value policy, and preprocessing. This preserves the current validation/test coverage:

| Prospective formal role | Global rows | Expected time | Raw hours | Query windows |
| --- | ---: | --- | ---: | ---: |
| formal train | `0..17543` | `2016-07-01 02:00` -- `2018-07-02 01:00` | 17,544 | 17,017 |
| fresh validation | `17544..19299` | `2018-07-02 02:00` -- `2018-09-13 05:00` | 1,756 | 1,565 |
| untouched test | `19300..22807` | `2018-09-13 06:00` -- `2019-02-06 09:00` | 3,508 | 3,317 |

The mathematical lower bound for one new `H=192` query is 192 hours when its history comes from the existing tail. A complete 3,317-query fresh test requires 3,508 hours if all selection continues to use existing development validation. The selected 5,264-hour requirement adds a genuinely fresh 1,756-hour validation period and is cleaner for distribution-shift/calibration evidence.

Before reading test outcomes, the future protocol must commit the source hash, column identity/order, timestamp boundaries, missing-value handling, architecture, optimizer, seeds, sample count, metrics, calibration grid, selection budget, and baseline configurations. The fresh test archive must remain sealed until a validation-selected checkpoint/config artifact exists.

## Changed-Split Fairness Requirements

This temporal extension would be a new protocol, not the standard historical Traffic split. All formal methods must share its exact data boundary:

- retrain PatchTST and re-export formal train/validation/test predictions;
- rebuild train-only residual memory, normalization statistics, and retrieval indices;
- retrain Full R3D from scratch; a diagnostic checkpoint may freeze architecture choices but may not be promoted;
- rerun Naive Retrieval and Residual Diffusion without Retrieval;
- retrain and reevaluate D3U, RATD, MMPD, and SimDiff;
- use validation-only checkpoint/calibration selection with equal budgets for Full R3D and No-Retrieval;
- run the untouched test once after selection is immutable;
- keep published paper averages and every current-split result as targets or diagnostic evidence only, not protocol-matched comparison units.

## Current Trainer Safety Audit

`tools/train_r3ddiff_v0.py` currently:

- loads and constructs train, validation, and test pairs unconditionally, then evaluates both validation and test before saving;
- treats `max_test_queries=0` as complete test, not as test disabled;
- uses one `torch.device("cuda")`; exposing four GPUs still uses logical `cuda:0` only;
- runs the configured epochs without patience early stopping and keeps the best state only in RAM;
- writes the first checkpoint only after post-training validation/test sampling;
- cannot resume model, optimizer, patience, epoch, or RNG state;
- uses one non-atomic `np.savez` pair cache whose key binds a memory path but not archive content identity;
- materializes top-5 histories, futures, residuals, FFTs, and unused diagnostic pair features for all selected queries;
- has no fail-closed NVML, temperature, utilization, or runtime free-memory monitor.

The existing weak checkpoint is `hidden=64`, two layers, four heads, batch/eval batch `32/16`, seed 2021, `128/64/64` queries, and one epoch (`best_val_loss=0.886363`). It cannot serve as the formal checkpoint.

The table below is a conservative lower bound at the train-split FFT step. Train and validation are built sequentially, so their full temporaries are not added. It still includes the retained complete-train standardized history feature, but excludes archive decompression/indexing copies, later validation construction while train pairs are retained, FFT-difference arrays, and BLAS/Python workspace.

| Train / validation budget | Train-build core arrays | Retained query/top-5 FFT abs | Top-5 FFT complex temporary | Retained train history feature | Train-FFT lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 / 64 | 2.249 GiB | 0.834 GiB | 1.389 GiB | 12.681 GiB | 17.153 GiB |
| 2,048 / 512 | 35.987 GiB | 13.337 GiB | 22.229 GiB | 12.681 GiB | 84.234 GiB |
| 11,753 / 1,565 | 206.520 GiB | 76.540 GiB | 127.565 GiB | 12.681 GiB | 423.306 GiB |

The machine has about 337 GiB available and no swap. The full all-at-once builder is therefore a hard NO-GO: even this lower bound exceeds available memory before the excluded copies and workspaces are counted.

Required hardening before any later training launch:

1. Add a test-free mode that never opens or evaluates test during checkpoint selection.
2. Build only the similarity-path conditions actually consumed by training; remove unused future/correlation/FFT pair features from this path.
3. Write compact query shards atomically with manifest-bound archive identities, settings/code hashes, query indices, seeds, and retrieval parameters.
4. Use a lazy sharded dataset rather than copying the complete pair bank into another TensorDataset.
5. Add four-GPU DataParallel with canonical prefix-free checkpoints and single-/multi-GPU load tests.
6. Add deterministic validation, minimum epochs, patience, and `min_delta`.
7. Atomically save model, optimizer, epoch, best state, patience, and Python/NumPy/Torch/CUDA RNG every epoch; resume only on an exact manifest match.
8. Save the best checkpoint before any optional sampling and permanently mark output `development_seen_diagnostic`, `paper_level_eligible=0`.
9. Add independent log/PID/monitor files and fail closed on CUDA, NVML, temperature, memory, or thermal-slowdown errors; never fall back to CPU.

## Resource and Runtime Plan

Verified idle resources at audit time:

- four RTX 2080 Ti GPUs, `11010 MiB` free each, `29--32 C`, no compute process;
- about `377.75 GiB` host RAM / `337.16 GiB` available, no swap;
- about `35.20 TiB` free disk.

Post-hardening diagnostic gates are estimates, not launch authorization:

| Gate | Train / validation | Epoch policy | Compact cache | Host gate | Runtime reserve |
| --- | ---: | --- | ---: | ---: | ---: |
| preflight | 128 / 64 | 1 | about 0.47 GiB | >=100 GiB | 1 h |
| medium | 2,048 / 512 | max 12, min 4, patience 3 | about 6.31 GiB | >=160 GiB | 10--12 h |
| full diagnostic | 11,753 / 1,565 | max 30, min 8, patience 5 | about 32.85 GiB | >=200 GiB | 48--60 h |

The full diagnostic stage should reserve at least 256 GiB disk for compact caches, checkpoints, logs, and bounded acceptance samples. It may proceed only after medium preflight demonstrates finite deterministic loss, no CUDA/NVML/thermal failure, validation improvement, and the point-metric non-regression gate.

For the proposed fresh formal split:

- rebuilt memory archives are approximately 58--60 GiB;
- a compact formal train+validation condition cache scales to roughly 46 GiB; the current uncompact representation would be about 137.5 GiB;
- complete 100-sample arrays are about 96.5 GiB for validation and 204.5 GiB for test before durable chunk/part duplication;
- the existing guarded layout estimate remains about 593 GiB for validation/test pair and sample caches, so reserve at least 768 GiB for Full R3D and at least 1.5 TiB when protocol-matched baseline artifacts coexist;
- sharded pair construction and sampling require at least 200 GiB host memory available;
- scaling the diagnostic training estimate to 17,017 formal-train queries gives roughly 33--62 h, while complete four-GPU sampling remains 34--42 h. Reserve four to five days for the R3D formal pipeline including backbone/memory work and verification;
- R3D train+sample alone is provisionally about 268--416 four-GPU-hours. A scaled D3U rerun adds roughly 144--168 GPU-hours. PatchTST and the other five main baselines are additional and require their own preflights.

Runtime safety gates:

- start only when all cards are `<=45 C`, have `>=10000 MiB` free, utilization is idle, thermal slowdown is inactive, and NVML is stable;
- poll every five seconds; stop the process group on malformed/missing NVML, CUDA error, thermal slowdown, `>=83 C`, or `<4096 MiB` free;
- use a stricter `80 C` ceiling for the first bounded preflight;
- permit parallel/multi-GPU work only if preflight peaks at `<=75 C` with at least `6144 MiB` free;
- use independent output/log/PID/monitor files and atomic resumable artifacts;
- never retry on CPU after a CUDA failure.

## Commands Used

Read-only checks included:

```bash
git status --short --branch
git log -5 --oneline
.venv/bin/python tools/check_r3ddiff_workspace.py --require-artifacts
nvidia-smi --query-gpu=...
free -h
df -h /root/coding/Time-Series-Library
ps -eo pid,ppid,etimes,%cpu,%mem,cmd
sha256sum dataset/traffic/traffic.csv /root/coding/Time-Series-Library-bak/dataset/traffic/traffic.csv
```

The exact independent data probe was:

```bash
.venv/bin/python - <<'PY'
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from tools.train_reliability_gate import choose_indices

p = Path('dataset/traffic/traffic.csv')
h = hashlib.sha256()
with p.open('rb') as f:
    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
        h.update(chunk)
assert h.hexdigest() == 'cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16'
dates = pd.to_datetime(pd.read_csv(p, usecols=['date'])['date'])
assert len(dates) == 17544
assert dates.iloc[0] == pd.Timestamp('2016-07-01 02:00')
assert dates.iloc[-1] == pd.Timestamp('2018-07-02 01:00')
assert dates.is_monotonic_increasing and not dates.duplicated().any()
assert (dates.diff().dropna() == pd.Timedelta(hours=1)).all()
n = len(dates); train = int(n * .7); test = int(n * .2); val = n - train - test
assert (train - 336 - 192 + 1, val - 192 + 1, test - 192 + 1) == (11753, 1565, 3317)
q32 = choose_indices(3317, 32, 2023); q64 = choose_indices(3317, 64, 2023)
queries = np.union1d(q32, q64)
assert len(np.intersect1d(q32, q64)) == 1 and len(queries) == 95
covered = np.zeros(test, dtype=bool)
for i in queries:
    covered[i:i + 192] = True
assert covered.sum() == 3448 and not covered[:43].any() and not covered[3491:].any()
print({'rows': n, 'queries': (11753, 1565, 3317), 'q_union': len(queries),
       'covered_test_hours': int(covered.sum()), 'uncovered_edges': (43, 17),
       'fresh_hours': val + test})
PY
```

NPZ headers, checkpoint arguments, and resource arithmetic were separately inspected with read-only Python probes. No output archive or cache was written.

## Handoff

The requested two-stage order remains valid, but it cannot safely start as a long job today:

1. Current-split model development remains diagnostic-only and requires trainer hardening plus bounded preflight.
2. Paper-level work remains blocked until the exact fresh temporal extension is supplied and sealed.

Because the local formal route is presently impossible, the next single task is resolution of the fresh-data blocker rather than an irreversible diagnostic full launch.
