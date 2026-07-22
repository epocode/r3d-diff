# Next Task: Confirmation-Gated Weather Seed-2021 Validation Selection Launch

## Objective

After receiving the exact confirmation frozen below, launch and monitor Weather-336-192 Full R3D seed-2021 validation-only power selection and calibration. Until that confirmation arrives, do not sample, score, calibrate, create an output root, or start a GPU process.

Feasibility is technical `GO`; operational state is `NO-GO pending confirmation`. The completed training authorization did not authorize this execution.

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

## Confirmation requirement

Require the user to confirm: Weather Full R3D seed `2021`; validation-only sampling/scoring/calibration; four RTX 2080 Ti up to `6 h`; up to `32 GiB`; `100` samples; frozen powers and `8×7` grid; optimized durable I/O; exact checkpoint/cache/protocol/audit-Git identities; no Weather test, checkpoint retraining, No-Retrieval training, CPU fallback, or other seed.

The exact Chinese confirmation template is in `r3ddiff_analysis/weather_single_seed_validation_feasibility_2026-07-22.md`. Substitute the audit commit hash reported with that stage; do not weaken or infer missing clauses.

## Prohibitions

- No validation sampling, scoring, power selection, calibration, or output root before exact confirmation.
- No CPU fallback, reduced-GPU protocol change, checkpoint retraining, cache rebuild, or configuration drift.
- No overwrite of the completed canonical training root or durable cache.
- No Weather `test.npz` open, test sampling/scoring, or use of historical test/D3U results for selection.
- No No-Retrieval training or false claim that the Full R3D checkpoint is a No-Retrieval model. Equal-budget No-Retrieval evaluation remains a later separately authorized ablation.
- No seed 2022/2023.
- No destructive Git reset/checkout, artifact movement, deletion, compression, or symlink workaround.

## Definition of done

- After exact confirmation, the three power caches complete all `5,079` validation queries with `100` samples and durable coverage, one admissible power is selected by the frozen rule, and all `56` calibration rows plus metric-specific selections are committed atomically.
- Final artifacts retain `test_access=forbidden`, `test_loaded=0`, exact checkpoint/cache/protocol identities, raw metrics, point-gate results, and separate CRPS/CRPS_SUM calibration selections.
- Execution completes inside `6 h / 32 GiB` or stops fail-closed without CPU fallback or a replacement root.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated; lightweight records are committed and large artifacts remain ignored.
