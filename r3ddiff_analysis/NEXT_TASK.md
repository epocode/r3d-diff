# Next Task: Confirmation-Gated Traffic Seed-2021 Diagnostic Standard Test

## Status

`awaiting_confirmation`. Do not start until the user explicitly accepts all of the following: exclusive use of four RTX 2080 Ti GPUs for up to `24 h`, up to `240 GiB` of new output, and evidence labeled `single_seed_diagnostic_standard_test`, `historically_test_exposed=1`, `prospective_untouched=0`, `paper_level_eligible=0`.

## Single Objective

After that fresh confirmation, execute exactly one recoverable complete Traffic standard-test evaluation of the validation-frozen seed-2021 diagnostic model. Use all `3,317` ordered test queries, `100` samples/query, `20` steps, query chunk `4`, and the already selected power `2.0`; score the raw row `(sum=1.0,residual=1.0)` plus the two independently labeled validation-frozen metric rows, both `(sum=1.5,residual=0.25)`.

This is a diagnostic measurement of the current model, not the paper-level three-seed result.

## Frozen Launch Package

- Feasibility report: `r3ddiff_analysis/traffic_single_seed_diagnostic_test_feasibility_2026-07-20.md`.
- Test protocol: `r3ddiff_analysis/traffic_single_seed_diagnostic_test_protocol_v1.json`, SHA256 `3e9dc88350d67d6a1385392234edf2c4ca91d9752039d6e46749bc2393a60164`.
- Launch manifest: `r3ddiff_analysis/traffic_single_seed_diagnostic_test_launch_manifest_v1.json`.
- Runner: `scripts/r3ddiff/eval_traffic_single_seed_diagnostic_test.sh`.
- Validation selection SHA256: `96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb`.
- Checkpoint/model SHA256: `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520` / `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`.

## Execution Requirements

1. Recheck Git cleanliness, workspace artifacts, processes, four idle/cool GPUs, `>=200 GiB` MemAvailable, and `>=320 GiB` disk free.
2. Use the exact launch command in the feasibility report with all five confirmation variables and a fresh UTC `RUN_ID`.
3. Preserve one canonical output root. Interrupted work may resume only in that same root with a fresh attempt `RUN_ID`, independent PID/log/status/monitor, and matching immutable manifest.
4. Monitor every five seconds and fail closed on CUDA/NVML/thermal/RAM/disk/output-cap failure. Never fall back to CPU.
5. Verify the compact test-cache identity, exactly `830` immutable sample parts covering `3,317` queries, completion identities, raw metrics, and both frozen metric-specific results.
6. Report the diagnostic metrics and point-gate observation without changing any checkpoint, power, scale, seed, sample count, or protocol based on test results.

## Prohibitions

- Before confirmation: no test archive loading, test sampling, or test scoring.
- During/after execution: no test-driven reselection, tuning, rerun with changed configuration, training, seed `2022/2023`, No-Retrieval run, baseline download, dataset/split change, or CPU fallback.
- Do not promote this single-seed historically exposed result to paper-level evidence.
- Do not move, delete, compress, overwrite, or symlink large artifacts.

## Definition Of Done

- One canonical output has complete cache/sample/scoring coverage or its running/failed state is recorded accurately.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated with identities, coverage, runtime/resources, metrics or failure evidence.
- Lightweight reports/metrics/code only are committed; all ignored large artifacts remain uncommitted and are listed.
