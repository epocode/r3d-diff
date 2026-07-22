# Next Task: Confirmation-Gated Weather Seed-2021 Validation Selection Feasibility

## Objective

Perform a read-only feasibility and resource audit for Weather-336-192 Full R3D seed-2021 validation-only power selection and calibration using the completed checkpoint. Freeze a same-checkpoint, validation-only, test-free launch package and obtain a new explicit user confirmation before any validation sampling, scoring, or calibration. Do not start execution in this audit stage.

The completed training authorization did not authorize validation sampling/scoring or calibration. It also does not authorize Weather test access, No-Retrieval training, or another seed.

## Completed training authority

- Canonical output: `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/`.
- Recovery `20260722T075743Z` completed with `exit_code=0`, `reason=full_training_complete`, at `2026-07-22T09:03:19Z`; no process or held lock remains.
- Cache identity `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf` is complete at train `72/72` and validation `10/10`; `test_loaded=0`.
- Best checkpoint is epoch `1`, validation loss `0.3520563137146356`; serialized `best.pt` SHA256 is `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`.
- Training stopped by validation early stopping after epoch `9`. It did not perform probabilistic validation sampling, power selection, calibration, or any test operation.

## Frozen authority

- Protocol: `r3ddiff_analysis/weather_standard_validation_protocol_v1.json`, SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`.
- Launch Git: `85f6ef33bb1b95880a227419fae6d83c98792cbe`.
- Seed `2021` only; train/validation only; four RTX 2080 Ti; no Weather test and no CPU fallback.
- Validation selection must use this exact completed best checkpoint and cache identity without overwriting training artifacts.
- Paper commits after the launch must be preserved. Do not move or delete paper or large experiment artifacts to restore launch identity.

## Audit requirements

1. Verify that the frozen protocol's power grid `{0.5,1.0,2.0}` and equal Full R3D/No-Retrieval calibration budgets can be executed with validation targets only and train-only retrieval/statistics.
2. Bind the launch package to the exact best checkpoint, model-state identity, cache identity, launch Git, protocol SHA256, seed `2021`, `100` samples per validation window, and optimized durable sample-I/O mode where identity-safe.
3. Estimate four-GPU time, RAM, VRAM, disk, thermal budget, sample-part count, and resumability from Weather/Traffic measured artifacts. Set explicit fail-closed caps.
4. Ensure no code path opens Weather test targets or uses existing Weather/D3U test results for power, calibration, checkpoint, or grid selection.
5. Prepare independent UTC output/log/PID/status/monitor/lock commands, but do not launch them. State the exact confirmation text required from the user.

## Prohibitions

- No validation sampling, validation scoring, power selection, or calibration during this feasibility audit.
- No CPU fallback, reduced-GPU protocol change, checkpoint retraining, or cache rebuild.
- No overwrite of the completed canonical training root or durable cache.
- No Weather `test.npz` open, test sampling/scoring, or use of historical test/D3U results for selection.
- No No-Retrieval training; a later validation ablation may use the same frozen checkpoint only if the protocol and confirmation explicitly authorize it.
- No seed 2022/2023.
- No destructive Git reset/checkout, artifact movement, deletion, compression, or symlink workaround.

## Definition of done

- A validation-only, test-free feasibility report gives a clear GO/NO-GO, exact identities, resource caps, resumable launch commands, and required user confirmation text.
- No sampling/scoring/calibration or test access occurs during the audit.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated; lightweight records are committed and large artifacts remain ignored.
