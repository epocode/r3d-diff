# Next Task: Audit and Gate Weather Validation Same-Root Recovery

## Objective

Perform a read-only NVML/Kubernetes environment and preserved-cache integrity audit for the stopped Weather-336-192 Full R3D seed-2021 validation-only selection, then prepare a confirmation-gated same-root recovery. Do not recover, create a replacement root, or broaden the authorized scope without a new explicit user decision.

Run `20260722T154003Z` stopped fail-closed at `2026-07-22T15:54:19Z` with `exit_code=70` after power `0.5` and `1.0` completed. Former runner PID `106612` has exited. Output remains `r3ddiff_analysis/weather_standard_benchmark/single_seed_validation/seed_2021/20260722T154003Z/`, launch Git is `4e1164149088fffed2ad789f09f3735afe43acb2`, and current `nvidia-smi` fails with `Failed to initialize NVML: Unknown Error`.

## Frozen launch authority

- Canonical output: `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/`.
- Cache identity `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf` is complete at train `72/72` and validation `10/10`; `test_loaded=0`.
- Best checkpoint is epoch `1`, validation loss `0.3520563137146356`; serialized `best.pt` SHA256 is `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`.
- Model-state SHA256 is `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`; compact manifest SHA256 is `a97e0d2739531a2686ad29c281d481319351a2f188c4245126c56d782cdd8350`.
- Validation protocol is `5,079` queries, `100` samples, `20` steps, query chunk `4`, powers `{0.5,1.0,2.0}`, common random numbers, `1,270` parts/power, and the frozen `8×7` calibration grid.
- Use `PART_IO_MODE=optimized`; fail-closed caps are four GPUs for `21,600 s`, output `32 GiB`, at least `64 GiB` host memory and disk free at launch, and maximum `80 C`.
- The launch Git must equal the clean audit commit reported in the previous stage handoff. The profile also freezes shared-runner/sampler/selector SHA256 identities.

## Frozen authority

- Protocol: `r3ddiff_analysis/weather_standard_validation_protocol_v1.json`, SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`.
- Training launch Git remains `85f6ef33bb1b95880a227419fae6d83c98792cbe`; validation launch Git must be the clean audit commit reported in the stage handoff.
- Seed `2021` only; train/validation only; four RTX 2080 Ti; no Weather test and no CPU fallback.
- Validation selection must use this exact completed best checkpoint and cache identity without overwriting training artifacts.
- Paper commits after the launch must be preserved. Do not move or delete paper or large experiment artifacts to restore launch identity.

## Required audit and recovery preparation

1. Require healthy `nvidia-smi`/NVML and bounded CUDA compute on all four RTX 2080 Ti cards; inspect the Kubernetes/container device state and available host logs without changing cluster state.
2. Independently verify every part, manifest, completion identity, query range, row count, NPZ integrity, and test-free metadata for power `0.5` and `1.0`; preserve both complete caches in place.
3. Confirm power `2.0`, selection, and calibration are absent, and recompute the exact remaining cumulative wall/output allowance from the original `6 h / 32 GiB` authorization.
4. Prepare an exact same-root recovery command with a distinct recovery UTC ID/log/PID/status/five-second monitor, healthy-NVML fail-closed behavior, locks, resumable cache validation, launch-code identity preservation, and no CPU fallback.
5. Stop at a new confirmation gate. If confirmed later, resume only missing power `2.0`, then perform the frozen power selection and all `56` calibration rows; do not recompute the two complete power caches.

## Prohibitions

- No CPU fallback, reduced-GPU protocol change, checkpoint retraining, cache rebuild, or configuration drift.
- No overwrite of the completed canonical training root or durable cache.
- No Weather `test.npz` open, test sampling/scoring, or use of historical test/D3U results for selection.
- No No-Retrieval training or false claim that the Full R3D checkpoint is a No-Retrieval model. Equal-budget No-Retrieval evaluation remains a later separately authorized ablation.
- No seed 2022/2023.
- No destructive Git reset/checkout, artifact movement, deletion, compression, or symlink workaround.

## Definition of done

- The NVML/device failure boundary and preserved power-cache integrity are documented with exact evidence.
- Remaining cumulative wall/output allowances and an exact same-root recovery package are frozen without launching it.
- A clear technical GO/NO-GO and the exact required user confirmation text are produced.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated; lightweight records are committed and all large artifacts remain ignored.
