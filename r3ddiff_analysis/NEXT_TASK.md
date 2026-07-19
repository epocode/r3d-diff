# Next Task: Traffic Seed-2021 Single-Seed Diagnostic Validation Selection

## Objective

Complete exactly one test-free validation-selection stage for the trained Traffic Full R3D seed-2021 checkpoint: generate 100 samples for every validation query at frozen uncertainty powers `{0.5,1.0,2.0}`, apply the point non-regression gate, select one shared power, and freeze raw plus metric-specific CRPS/CRPS_SUM calibration rows.

This user-directed diagnostic route does not supersede the formal three-seed protocol. It exists to obtain an earlier single-seed indication of model quality. No Traffic standard-test access is authorized in this stage.

## Authorization And Frozen Scope

- The user accepted up to 48 hours of exclusive use of four RTX 2080 Ti GPUs and about 350 GiB of new validation artifacts.
- Protocol: `r3ddiff_analysis/traffic_single_seed_diagnostic_validation_protocol_v1.json`, SHA256 `f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067`.
- Checkpoint: seed-2021 best epoch 7, file SHA256 `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520`, canonical model SHA256 `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`.
- Compact cache identity `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43`; validation coverage `1565` queries in 13 immutable shards; cache manifest SHA256 at freeze `cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73`.
- Samples `100`, steps `20`, query chunk `4`, seed `2021`, start `30`, base noise `1`, uncertainty noise `1`, common noise `0`, center `prior`; common indexed random numbers across all three powers.
- Power is selected on raw validation sample CRPS among candidates passing both sample-mean MSE and MAE degradation `<=1%` versus the matching validation backbone. Tie rules are frozen in the protocol.
- The selected power receives the complete `8 x 7 = 56` sum/residual calibration grid. Raw `(1,1)` remains present; CRPS and CRPS_SUM may select different rows and must be labeled metric-specific.

## Execution And Recovery

- Use only `tools/sample_r3ddiff_compact_validation.py`, `tools/select_r3ddiff_single_seed_validation.py`, and `scripts/r3ddiff/sample_traffic_single_seed_validation.sh` from the clean committed preparation head.
- First run a bounded real validation preflight with four queries and four samples for every power. It must validate checkpoint/cache identities, four-card execution, atomic parts, selection, PID/log/status/monitor behavior, and physical test isolation.
- After preflight passes, launch exactly one canonical full output root with independent log, PID, status, and five-second GPU/resource monitor.
- Parts are immutable and resumable. Recovery must reuse the canonical root, unchanged identities/configuration, and a new UTC `RUN_ID`; never create an alternative full root and choose between results.
- Fail closed at `>=83 C`, thermal slowdown, CUDA/NVML error, fewer/different GPUs, insufficient memory/disk, non-finite arrays/metrics, identity drift, missing/reordered query coverage, or output beyond the frozen cap. Never fall back to CPU.

## Prohibited

- No Traffic test archive/path, test sampling, test scoring, test metric, or test manifest.
- No checkpoint, cache, dataset, split, architecture, noise grid, power grid, calibration grid, or selection-rule change.
- No seed 2022/2023, No-Retrieval, baseline, download, or artifact relocation/deletion/compression/overwrite.
- Do not label this result paper-level or imply that one configuration jointly optimizes both probability metrics.

## Definition Of Done

- All `3 x 1565` validation rows have exactly 100 samples with complete immutable part coverage and common-random-number identities.
- One admissible power is frozen using raw validation metrics, and all 56 calibration rows for that power are complete.
- Raw validation MSE, MAE, CRPS, and CRPS_SUM plus both metric-specific selected validation results are recorded.
- Status is `exit_code=0`, reason `validation_selection_complete`; no process remains active and all evidence says `test_loaded=0`, `test_access=forbidden`, `paper_level_eligible=0`.
- State, next single goal, experiment log, report, and lightweight metrics are committed; ignored validation sample parts/logs are listed but not committed.
