# Next Task: Weather NVML Failure Audit and Same-Root Recovery Decision

## Objective

Audit the fail-closed NVML interruption of Weather-336-192 Full R3D seed-2021 run `20260722T030325Z`, verify the four GPUs and preserved cache, and prepare a confirmation-gated recovery in the same canonical output root. Do not resume automatically. No second output root, CPU fallback, validation sampling, calibration, test access, or other seed is allowed.

The ICASSP AI-generated architecture-figure integration stage is complete and does not authorize experiment recovery.

## Verified interruption state

- Canonical output: `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/`.
- Final status: `exit_code=1`, `reason=runtime_safety_stop`, `ended_at=2026-07-22T06:02:45Z`.
- Trigger: runtime monitor failed to initialize NVML; post-stop `nvidia-smi` also returned `Failed to initialize NVML: Unknown Error`.
- Former runner/child PIDs `303331/303421` exited; no CPU fallback occurred.
- Preserved cache identity: `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`.
- Durable coverage: train `61/72` shards, `31,232/36,360` rows; validation `0/10`; `state=building`; `test_loaded=0`.
- No epoch or checkpoint exists, because the interruption occurred during cache construction before the controlled epoch-1 stop.

## Frozen authority

- Protocol: `r3ddiff_analysis/weather_standard_validation_protocol_v1.json`, SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`.
- Launch Git: `85f6ef33bb1b95880a227419fae6d83c98792cbe`.
- Seed `2021` only; train/validation only; four RTX 2080 Ti; no Weather test and no CPU fallback.
- Resume must reuse the existing output root and cache identity without overwriting durable shards.
- Paper commits after the launch must be preserved. Do not move or delete paper or large experiment artifacts to restore launch identity.

## Recovery gate

Before asking to resume:

1. Confirm that `nvidia-smi`, NVML thermal queries, and bounded CUDA allocation/compute checks pass on all four cards repeatedly.
2. Confirm no Weather/D3U/Traffic process or held cross-flow/output lock remains.
3. Independently validate all 61 durable train shards, manifest order, hashes, row coverage, self-exclusion metadata, and `test_loaded=0` without opening Weather test.
4. Prepare a non-destructive way for the canonical primary workspace to execute the exact launch trainer/cache/runner/profile/protocol identities while preserving later paper commits.
5. Recalculate remaining wall-time and disk budgets. The user must explicitly decide whether recovery uses only the remainder of the original 14-hour allowance or a new bounded allowance.
6. Obtain a new explicit same-root recovery confirmation before launching any long process.

## Prohibitions

- No automatic restart while NVML is unhealthy.
- No CPU fallback or reduced-GPU protocol change.
- No new run ID/output root, cache rebuild, or overwrite of durable shards.
- No Weather `test.npz` open, test sampling/scoring, validation sampling, calibration, or No-Retrieval training.
- No seed 2022/2023.
- No destructive Git reset/checkout, artifact movement, deletion, compression, or symlink workaround.

## Definition of done

- The NVML/GPU incident and preserved cache are independently audited.
- An exact, non-destructive same-root recovery procedure and updated resource budget are documented.
- After new user confirmation, the original run resumes from the durable cache and completes controlled-stop/resume plus validation-only early stopping, or a new fail-closed event is accurately recorded.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated; lightweight records are committed and large artifacts remain ignored.
