# Traffic Standard-Benchmark Protocol Disposition

Decision time: `2026-07-18`

## Decision

The user selected the literature-aligned Traffic benchmark route. The project will keep the existing official-style 70/10/20 chronological split and does **not** require a later temporal extension for the paper's protocol-matched standard-benchmark table.

This decision distinguishes two evidence classes:

- a future corrected run may enter a clearly footnoted paper standard-benchmark table after all validation-only and execution gates pass;
- it must carry `evidence_class=standard_benchmark_frozen_retrain`, `historically_test_exposed=1`, and `prospective_untouched=0`, and must not be described as a newly collected, prospectively sealed, or never-before-observed test.

A later same-sensor extension remains useful as optional external confirmation, but it is no longer a prerequisite for the standard Traffic comparison.

No training, sampling, calibration, baseline run, download, extraction, or large-artifact mutation occurred in this decision stage.

## Frozen Data Boundary

The source remains `dataset/traffic/traffic.csv`, SHA256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`, with 17,544 continuous hourly rows and 862 value series.

| Role | Raw/target rows | Raw hours | Query windows |
| --- | ---: | ---: | ---: |
| train | `0..12279` | 12,280 | 11,753 |
| validation target | `12280..14035` | 1,756 | 1,565 |
| standard test target | `14036..17543` | 3,508 | 3,317 |

Frozen task settings remain `seq_len=336`, `pred_len=192`, `features=M`, 100 probabilistic samples, and MSE/MAE/sample CRPS/D3U-style CRPS_SUM. All protocol-matched baselines must use the same boundary and metric implementations.

## Existing Test Exposure

The standard split is not missing or corrupt. Its test role was compromised only for strict prospective interpretation:

- Traffic q32 test metrics influenced promotion of the power-2 recipe before its staged protocol was committed;
- q32/q64 diagnostics exposed 95 distinct test queries and 98.3% of test target hours through overlapping prediction windows;
- D3U already completed all 3,317 standard-test queries;
- `r3ddiff_analysis/formal_config_selection_traffic_192.md` ranks historical runs using observed result metrics.

Those facts cannot be erased by retraining or resplitting. Every existing Traffic R3D checkpoint, power-2 selection, q32/q64 cache, and complete-test development output remains `evidence_class=legacy_development_seen`, with `paper_level_eligible=0`.

## Corrected Standard-Benchmark Rules

The future standard-benchmark candidate must satisfy all of the following:

1. The training entry point must not open, construct, sample, score, or print the test split. Test absence must be covered by an automated fail-closed test.
2. Checkpoint selection, early stopping, retrieval settings, architecture choices, noise settings, sampling settings, and calibration grids must be frozen without any new Traffic test outcome access. Standardization, retrieval memory, and statistics remain train-only.
3. To reduce carry-over from the historical test-guided power-2 choice, the candidate set and deterministic selection rule must be justified by theory and/or non-Traffic development evidence before Traffic validation selection. The historical `formal_config_selection_traffic_192.md` is not valid selection evidence.
4. Traffic validation alone may select among the frozen candidates. The manifest must predeclare the complete candidate set, search budget, metric, tie-break, maximum epochs, minimum epochs, patience, and `min_delta`. Full R3D and No-Retrieval must receive equal validation/calibration budgets, and raw plus calibrated results must both be retained.
5. A new R3D checkpoint must be trained from scratch on the frozen train split. Existing diagnostic checkpoints cannot be promoted. Reuse of the PatchTST backbone or a baseline artifact requires a separate hash-and-protocol compatibility check.
6. Before test generation, an immutable manifest must bind the data identity, exact split, code commit, candidate grid, selection rule, training seed, checkpoint hash, validation-selection hash, 100-sample protocol, metric code, and output root.
7. Before training, outputs must carry `evidence_class=standard_benchmark_candidate_validation_only` and `test_loaded=0`. If multiple training seeds are declared, all must be reported or aggregated by the predeclared rule; test metrics may not select a seed.
8. The corrected pipeline may execute the complete standard test only after that manifest is frozen. Infrastructure interruption may resume identical immutable parts; test outcomes may not trigger configuration changes or a new candidate run.
9. A completed result must be labeled `evidence_class=standard_benchmark_frozen_retrain`, `historically_test_exposed=1`, and `prospective_untouched=0`. It may support like-for-like comparison with the literature, but not a claim of prospective confirmation.
10. This Traffic result will not retroactively change the already frozen `4/6 = 66.7%` confirmatory gate. It is reported as standard-benchmark evidence with disclosure, separate from that gate.
11. Published paper averages remain targets unless protocol matching is proven. Local baselines count only when split, inputs/outputs, samples, metrics, and selection budget match.

## Trainer Gate

`tools/train_r3ddiff_v0.py` is not currently eligible for the corrected run. It unconditionally loads and builds test pairs at lines 663--707, evaluates test at line 855 before saving, uses a single logical CUDA device, builds large all-at-once pair arrays, has weak non-atomic caches, and lacks durable epoch/RNG resume, patience early stopping, and fail-closed telemetry.

The next stage must harden this trainer and prove a bounded train/validation-only preflight. A full or medium training launch remains prohibited until that stage commits a resumable implementation, a frozen selection manifest, resource measurements, and an exact confirmation-gated command.

## Resource Snapshot

At decision time:

- four RTX 2080 Ti GPUs were idle at `29--32 C`, each with `11010 MiB` free and no compute process;
- host memory had about 337 GiB available and no swap;
- disk had about 36 TiB free;
- no R3D, D3U, sampling, scoring, `torchrun`, or `accelerate` process was active.

The pre-existing ignored large-artifact inventory remains in `r3ddiff_analysis/large_artifact_inventory_2026-07-18.md`. This stage created no large artifact.

## Superseded Requirement

The earlier 5,264-hour fresh-validation-plus-test extension remains the cleanest prospective confirmation design, but the user correctly noted that it is not the standard Traffic benchmark used by the comparison literature. It is therefore optional external validation, not a gate for the standard-benchmark main table.
