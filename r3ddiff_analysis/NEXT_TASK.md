# Next Task: Traffic Seed-2021 Diagnostic Frozen-Test Feasibility And Launch Package

## Objective

Complete exactly one lightweight preparation stage for a one-time complete Traffic standard-test evaluation of the frozen seed-2021 diagnostic model. Bind the completed validation selection, audit test isolation and resources, freeze the diagnostic-test protocol, and prepare a recoverable confirmation-gated launch command. Do **not** run test sampling or scoring in this stage.

## Frozen Inputs

- Validation report/metrics: `r3ddiff_analysis/traffic_single_seed_diagnostic_validation_2026-07-20.md` and `r3ddiff_analysis/traffic_single_seed_diagnostic_validation_metrics_2026-07-20.json`.
- Validation selection SHA256: `96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb`.
- Training seed/checkpoint/model: `2021`, `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520`, `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`.
- Sampling configuration: power `2.0`, `100` samples, `20` steps, query chunk `4`, indexed seed `2021`, start `30`, center `prior`, base/uncertainty/common noise `1/1/0`.
- Raw scales `(1.0,1.0)` must be retained. Metric-specific CRPS and CRPS_SUM scales are both `(sum_scale=1.5,residual_scale=0.25)` but must remain independently labeled.
- Dataset/split stays Traffic `336 -> 192`, features `M`, standard test coverage `3317` queries, and retrieval memory must remain train-only.

## Required Audit And Preparation

1. Verify the selection/protocol/checkpoint/model/cache identities and prove that no later choice can depend on test outcomes.
2. Audit a test-only sampler/scorer path for exact query order, train-only retrieval, immutable atomic parts, complete resume, finite checks, raw plus both frozen metric-specific rows, and no validation reselection.
3. Estimate part count, apparent bytes, disk/RAM/GPU needs, sampling/scoring time, temperature envelope, and a conservative reserve from the completed validation run.
4. Prepare or harden a four-RTX-2080-Ti runner with independent UTC output root, lock, PID, log, status, five-second monitor, fail-closed CUDA/NVML/thermal/resource gates, and no CPU fallback.
5. Run only syntax, unit, dry-run, identity, and synthetic or explicitly bounded non-test checks. Do not open Traffic test targets merely to validate the code.
6. Produce a lightweight feasibility report with explicit GO/NO-GO and one exact recoverable command that requires fresh confirmation variables.

## Evidence Label And Prohibitions

- Any later result must be labeled `single_seed_diagnostic_standard_test`, `historically_test_exposed=1`, `prospective_untouched=0`, and `paper_level_eligible=0`.
- It cannot replace the unfinished formal three-seed Full R3D/No-Retrieval protocol or count as a paper-level comparison unit.
- No test archive/target loading, test sampling, test scoring, training, seed 2022/2023, No-Retrieval run, baseline download, dataset/split change, new selection grid, or large-artifact move/delete/compress/overwrite/symlink is allowed.
- Do not launch the prepared command. Full-test sampling requires a separate explicit user confirmation after reporting the estimated exclusive GPU time and new disk usage.

## Definition Of Done

- A frozen lightweight diagnostic-test protocol and launch manifest bind all validation-selected identities and labels.
- The isolated recoverable sampler/scorer/runner passes the permitted lightweight checks without loading test data.
- The report gives a conservative resource estimate, explicit disposition, exact launch/monitor/recovery commands, and the confirmation text required to proceed.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are accurate; only lightweight files are committed and every ignored large artifact is listed.
