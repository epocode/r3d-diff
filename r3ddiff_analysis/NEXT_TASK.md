# Next Task: Traffic Formal Three-Seed Protocol Resumption Audit

## Objective

Complete exactly one lightweight audit that resumes the frozen formal Traffic validation-only protocol after the seed-2021 diagnostic branch. Prove that the diagnostic test outcomes cannot alter the already frozen architecture, training recipe, power grid, calibration grid, tie rules, or evidence labels; inventory the remaining Full R3D seeds `2022/2023` and all No-Retrieval work; refresh resource estimates; and prepare at most one confirmation-gated command for Full R3D seed `2022`. Do not launch it in this stage.

## Authoritative Inputs

- Formal validation protocol: `r3ddiff_analysis/traffic_standard_validation_protocol_v1.json`, SHA256 `7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b`.
- Complete shared train/validation compact cache: identity `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43`, manifest SHA256 `cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73`.
- Completed Full R3D seed-2021 training report: `r3ddiff_analysis/traffic_standard_full_r3d_seed2021_2026-07-19.md`.
- Diagnostic validation/test reports: `r3ddiff_analysis/traffic_single_seed_diagnostic_validation_2026-07-20.md` and `r3ddiff_analysis/traffic_single_seed_diagnostic_test_2026-07-22.md`.

## Required Audit

1. Verify Git, artifacts, processes, GPUs, RAM, disk, frozen protocol/cache identities, and the absence of an active Traffic job.
2. Explicitly separate diagnostic evidence from the formal three-seed Full R3D/No-Retrieval protocol. The completed test metrics may be reported but must not justify any configuration change.
3. Verify whether the existing test-free trainer and guarded runner can execute Full R3D seed `2022` against the immutable cache without accessing test data.
4. Estimate seed-2022 runtime, checkpoint/output growth, host/GPU needs, thermal envelope, and recovery behavior from the measured seed-2021 run.
5. Produce an explicit GO/NO-GO and an exact confirmation-gated seed-2022 validation-only command if feasible. Do not execute it.
6. Record that seed `2023`, all No-Retrieval seeds, formal multi-seed validation generation/aggregation, and any formal test manifest remain separate future stages.

## Prohibitions

- No training, test sampling/scoring, validation sampling, calibration, baseline download, dataset/split change, or large-artifact mutation.
- No test-driven architecture, power, scale, checkpoint, seed, early-stopping, or tie-rule change.
- Do not promote the single-seed diagnostic result to formal/paper-level evidence.
- Do not combine seed `2022` with seed `2023`, No-Retrieval, or later selection work.

## Definition Of Done

- A lightweight resumption report gives the remaining formal-work matrix, immutable boundaries, resource estimate, and conditional launch disposition.
- Any prepared seed-2022 command is recoverable, test-free, independently logged/monitored, and requires fresh user confirmation.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` remain accurate; only lightweight files are committed and all ignored large artifacts are listed.
