# Next Task: Traffic-336-192 R3D Full-Test Feasibility Audit

## Objective

Determine whether the existing Traffic R3D checkpoint, memory, and four RTX 2080 Ti GPUs can support a paper-level `336/192` full-test run under the frozen protocol. Produce a concrete command, resumable cache layout, runtime/disk/thermal estimate, and go/no-go recommendation without launching long sampling.

## Why This Is Next

- ECL Stage B is complete and independently verified.
- The formal matched probability rate is `4/6 = 66.7%`, so the predeclared 60% gate already passes.
- Traffic R3D remains only q64/s4 diagnostic evidence, while a complete matched D3U full-test baseline already exists.
- Weather has stronger q2048 evidence; Traffic is the weakest remaining primary-dataset evidence class.

## Required Audit

1. Identify the exact reusable Traffic checkpoint and verify its SHA256, architecture, memory split, and query count.
2. Verify that val/test retrieval uses train-only memory and that complete test order can be preserved.
3. Freeze 100 samples, 20 steps, seeds, calibration budget, part shape, and validation-only selection before any test generation.
4. Estimate pair-cache, sample-cache, host-memory, disk, and runtime requirements from actual headers and bounded measurements.
5. Audit a four-2080-Ti execution design for memory balance and the existing `83°C`/NVML/free-memory safety stops.
6. Produce a lightweight feasibility report and confirmation-gated launch command.

## Prohibited In This Stage

- Do not launch full-test sampling or training.
- Do not modify checkpoints, model structure, calibration grids, or test-selected settings.
- Do not move, delete, compress, overwrite, or symlink large artifacts.
- Do not fall back to CPU after a CUDA failure.

## Definition Of Done

- Checkpoint, memory, protocol, cache layout, resource estimates, and safety controls are verified from current artifacts.
- A go/no-go report and exact confirmation-gated command are committed.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated; no large artifact is committed.
