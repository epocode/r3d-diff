# Next Task: Audit Weather Full R3D Standard-Test Launch

## Objective

Perform a read-only feasibility, leakage, resource, and launch audit for the validation-frozen Weather-336-192 Full R3D seed-2021 standard test. Prepare an exact confirmation-gated command, but do not open Weather test targets, sample, score, or launch the test.

Full R3D training and validation selection are complete. The frozen validation result selected power `0.5`; metric-specific scales are `(sum=3.0,residual=0.5)` for CRPS and `(sum=1.5,residual=0.75)` for CRPS_SUM. Selection SHA256 is `51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3`.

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

## Required audit

1. Verify the standard Weather test boundary and query count from metadata/code without loading target arrays.
2. Freeze power `0.5`, both separately labeled metric-specific calibration configurations, `100` samples/query, seed `2021`, exact checkpoint/cache/protocol/selection identities, and no validation reselection.
3. Prove test queries retrieve train memory only and all standardization remains train-statistics-only.
4. Audit the full-test sampler/scorer for Weather shapes, optimized durable resume, atomic manifests, five-second monitoring, locks, and strict no-CPU-fallback behavior.
5. Estimate four-card time, RAM/VRAM, temperature, and added disk from the completed validation measurements.
6. Produce a technical GO/NO-GO, exact output/log/PID/status/monitor layout, and one plain-language confirmation text that covers the complete remaining test workflow so normal internal phases can continue without another prompt.

## Prohibitions

- No CPU fallback, reduced-GPU protocol change, checkpoint retraining, cache rebuild, or configuration drift.
- No overwrite of the completed training or validation roots/caches.
- No Weather `test.npz` target open, test sampling/scoring, or use of historical test/D3U results for configuration changes.
- No No-Retrieval training or false claim that the Full R3D checkpoint is a No-Retrieval model. Equal-budget No-Retrieval evaluation remains a later separately authorized ablation.
- No seed 2022/2023.
- No destructive Git reset/checkout, artifact movement, deletion, compression, or symlink workaround.

## Definition of done

- A report and lightweight metrics freeze the validation-selected test protocol and resource estimate without opening test targets.
- The launch package fails closed on identity, coverage, GPU/NVML, memory, disk, thermal, wall-time, and output-cap violations.
- A clear technical GO/NO-GO and exact new confirmation text are produced; no test process is started.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated; lightweight records are committed and all large artifacts remain ignored.
