# Next Task: Audit ECL Paper-Level Full-Test Feasibility

## Objective

Determine whether the existing ECL q2048 R3D artifacts and current hardware/storage state can support a validation-frozen 5069-query paper-level full-test expansion, and produce a launch/no-launch recommendation without starting the long job.

## Starting Point

- Matched D3U local full-test baselines are complete on all four frozen datasets.
- ECL R3D q2048 fixed-query Full R3D beats matched No-Retrieval and is directionally better than D3U, but cannot form paper-level units.
- ECL full test requires 5069 queries, 100 samples, validation-only frozen calibration, resumable parts, and no reuse of test information.
- No ECL paper-level R3D launch is authorized by this task.

## Required Audit

1. Verify available ECL checkpoints, validation calibration state, sample caches, output layout, and disk capacity.
2. Confirm an untouched 5069-query test expansion can preserve validation-only selection and exact query ordering.
3. Estimate additional storage, GPU runtime, CPU scoring runtime, and resume behavior.
4. Recheck GPU visibility because NVML ended the Traffic run with `Unknown Error`; do not run a CUDA smoke without separate authorization if the fault persists.
5. Produce a concrete launch command and stop conditions, but request separate confirmation before execution.

## Stop Conditions

- Any train/test leakage or need to change validation-selected calibration.
- Missing query-order provenance or incompatible cache identity.
- Any need to move, overwrite, or delete large artifacts.
- Persistent GPU/NVML fault that prevents a trustworthy feasibility result.
- Any attempt to start full-test generation without separate user confirmation.

## Definition of Done

- Feasibility, runtime, storage, cache identity, and launch command are documented.
- The next action is an explicit launch/defer decision; no long job has started.
