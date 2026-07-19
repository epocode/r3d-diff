# Next Task: Traffic Full R3D Seed-2022 Validation-Only Training

## Objective

After explicit user confirmation, reuse the frozen complete Traffic compact train/validation cache and finish exactly one canonical Full R3D training run for seed `2022`.

This is the second of three predeclared Full R3D seeds. It does not authorize seed `2023`, No-Retrieval training, validation sampling/selection, calibration, standard-test generation, or any baseline run.

## Mandatory Confirmation And Freeze

- Do not launch until the seed-2021 closure is committed, the user explicitly accepts an exclusive four-GPU window of up to four hours, and the user sends a clear seed-2022 confirmation.
- Start from that clean committed Git head. Record Git, runner, trainer, cache-builder, protocol, data, and complete-cache identities before launch; do not change them during recovery.
- Protocol: `r3ddiff_analysis/traffic_standard_validation_protocol_v1.json`, SHA256 `7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b`.
- Variant/train seed/cache seed are frozen to `full_r3d/2022/2021`; only the training seed changes from the completed seed-2021 run.
- Register the first output root as the sole canonical seed-2022 root. Any interruption must resume that root with a new strict UTC attempt `RUN_ID`; do not create alternative retrains and select among them.

## Frozen Cache And Training

- Reuse only `r3ddiff_analysis/traffic_standard_benchmark/compact_cache_full_v1`, identity `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43`, manifest SHA256 `cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73` at seed-2021 closure.
- Require complete train/validation coverage `11753/1565` in `92/13` shards and `test_loaded=0`. Fail closed on any cache identity, manifest, shard, order, size, hash, or schema drift; do not rebuild or repair the cache in this stage.
- Only `train.npz` and `val.npz` are permitted. Traffic `test.npz` and all test metric/result/sample paths remain forbidden.
- Frozen data SHA256 train/validation/setting: `c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650` / `3a613538c1867ebb2b6a74323a8d80fb2a6b8ea8a84625601092f2609e9452e2` / `f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269`.
- Recipe remains hidden `64`, layers `2`, heads `4`, dropout `0.1`, DDPM steps `50`, batch `16`, AdamW `1e-3`, weight decay `1e-4`, grad clip `1.0`, maximum epochs `50`, minimum epochs `5`, patience `5`, and `min_delta=1e-4`.
- Checkpoint selection uses deterministic complete-validation diffusion loss only. Evidence remains `standard_benchmark_candidate_validation_only`, `test_loaded=0`, `test_access=forbidden`, and `paper_level_eligible=0`.

## Resource And Runtime Envelope

- Seed 2021 showed complete-cache reuse plus validation-only training can finish well inside four hours; retain a conservative four-hour exclusive window for cache verification, controlled stop/resume, up to 50 epochs, and audit overhead.
- Require all four RTX 2080 Ti devices idle/cool, stable CUDA/NVML, at least `200 GiB` MemAvailable, and at least `256 GiB` disk free.
- Use the five-second fail-closed monitor. Stop at `>=83 C`, thermal slowdown, malformed/missing NVML, insufficient GPU/host memory, insufficient disk, non-finite loss, manifest drift, or CUDA error. Never retry on CPU.
- Seed-2021 observed peak process-tree RSS was `65.83 GiB`; use this observed value rather than the earlier `52--55 GiB` estimate for planning.

## Recovery And Audit

- The fresh canonical seed-2022 root must exercise the atomic epoch-1 controlled stop and automatic fresh-process resume.
- Immediately verify that log PID, PID-file value, and live runner PID are identical.
- Preserve runner manifest, run manifest, last/best checkpoints, training metrics, independent log/PID/status/monitor files, and the original canonical root.
- Report epoch history, best validation loss/epoch/model hash, stop reason, cache identity/reuse evidence, peak RSS, disk written, and per-GPU temperature/utilization/memory.

## Prohibited

- No cache rebuild/mutation, Traffic test access, sampling, scoring, metrics, or checkpoint promotion.
- No seed `2023`, No-Retrieval launch, power-grid generation, calibration, seed selection, or test-manifest creation.
- No new baseline/download, dataset/split change, CPU fallback, alternate retrain root, or mutation of existing large artifacts.

## Definition Of Done

- Seed-2022 Full R3D reaches validation early stop or epoch 50 through its sole canonical recoverable root with exit code `0` and reason `full_training_complete`.
- Complete cache and checkpoint identities validate; all evidence remains test-free and validation-only.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated, lightweight metrics/report files are committed, and all new ignored artifacts are listed.
- If still running at handoff, keep this stage active and report exact live PID/log/epoch rather than claiming completion.
