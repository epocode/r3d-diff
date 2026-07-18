# Next Task: Traffic Full R3D Seed-2021 Validation-Only Long Training

## Objective

After explicit user confirmation, build/reuse the frozen complete Traffic compact train/validation cache and finish exactly one canonical Full R3D training run for seed `2021`.

This is the first of the three predeclared Full R3D seeds. It is not a complete model-selection stage and does not authorize No-Retrieval training, validation sampling, power selection, calibration, standard-test generation, or any baseline run.

## Mandatory Confirmation And Freeze

- Do not launch until the user explicitly accepts an exclusive four-GPU window of up to 72 hours and sends a clear long-run confirmation.
- Start from the clean commit produced by the completed hardening/preflight stage. Record that one Git head and the runner/trainer/cache/protocol hashes before launch; do not change them during recovery.
- Protocol file: `r3ddiff_analysis/traffic_standard_validation_protocol_v1.json`, SHA256 `7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b`.
- Variant/seed/cache seed are frozen to `full_r3d/2021/2021`.
- Register the first output root as the sole canonical seed-2021 root. An interrupted run must resume that root with a new attempt `RUN_ID`; do not start an alternative root and select between retrains.

## Frozen Data And Training

- Only `train.npz` and `val.npz`; `test.npz` and every Traffic test metric/result/sample path remain forbidden.
- Train SHA256 `c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650`; validation SHA256 `3a613538c1867ebb2b6a74323a8d80fb2a6b8ea8a84625601092f2609e9452e2`; setting SHA256 `f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269`.
- Full query coverage: train `11753`, validation `1565`; `336/192/M`, 862 channels, `top_k=5`, train self-exclusion, validation retrieval from train memory only.
- One frozen recipe: hidden `64`, layers `2`, heads `4`, dropout `0.1`, DDPM steps `50`, batch `16`, AdamW `1e-3`, weight decay `1e-4`, grad clip `1.0`.
- Maximum epochs `50`, minimum epochs `5`, patience `5`, `min_delta=1e-4`; checkpoint selection uses deterministic complete-validation diffusion loss only.
- Evidence remains `standard_benchmark_candidate_validation_only`, `test_loaded=0`, `test_access=forbidden`, `paper_level_eligible=0`.

## Resource And Runtime Envelope

- First complete compact cache estimate: about `57.48 GiB`, `105` shards, `52--55 GiB` peak RSS, and `17.5--20 h` expected build time (`22 h` conservative).
- Training estimate: `35--65 min/epoch`; common first-run total `23--40 h`, conservative worst case `47--72 h`.
- Require all four RTX 2080 Ti devices idle/cool, stable CUDA/NVML, at least `200 GiB` MemAvailable, and at least `256 GiB` disk free.
- Keep the five-second monitor and fail closed at `>=83 C`, thermal slowdown, malformed/missing NVML, insufficient GPU/host memory, insufficient disk, non-finite loss, manifest drift, or CUDA error. Never retry on CPU.
- The cache phase is CPU/storage dominated and may leave GPUs mostly idle for 18--22 hours; this is expected, not permission to launch another GPU job concurrently because the global runner lock remains authoritative.

## Recovery And Audit

- The fresh canonical root must first exercise the atomic epoch-1 controlled stop and automatic resume.
- Verify immediately after launch that log PID, PID-file value, and live runner PID are identical. If not, stop before accepting the run.
- Every recovery uses the original `OUTPUT_ROOT`, unchanged variant/seed/commit/config, and a new strict UTC `RUN_ID`, producing a separate log/PID/status/monitor.
- Preserve `runner_manifest.txt`, `run_manifest.json`, last/best checkpoint, training metrics, logs, monitor, PID, and status together.
- Report complete cache coverage/identity, epoch history, best validation loss/epoch/model hash, stop reason, peak RSS, disk written, and per-GPU temperature/utilization/memory.

## Prohibited

- No Traffic test access, sampling, scoring, metrics, or formal checkpoint promotion.
- No power-grid generation, 56-row calibration, seed selection, or test-manifest creation.
- No seed `2022/2023` or No-Retrieval launch in this stage.
- No new baseline/download, dataset/split change, CPU fallback, alternate retrain root, or mutation of existing large artifacts.

## Definition Of Done

- Seed-2021 Full R3D reaches validation early stop or epoch 50 through the canonical recoverable root with exit code `0` and reason `full_training_complete`.
- Complete train/validation cache and checkpoint identities validate; all evidence remains test-free and validation-only.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated, lightweight metrics/report files are committed, and all new ignored cache/checkpoint/log artifacts are listed.
- If the job is still running at handoff, keep the stage active and record exact live PID/log/coverage rather than claiming completion.
