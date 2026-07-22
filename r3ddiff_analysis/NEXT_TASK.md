# Next Task: Running Weather Seed-2021 Validation-Only Training

## Objective

Monitor and complete the already-running Weather-336-192 Full R3D seed-2021 train/validation-only run in canonical root `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/`. Complete cache construction, atomic controlled-stop/resume, validation-only early stopping, checkpoint verification, and a lightweight result report. Do not create a second output root or perform validation sampling, calibration, or any test operation in this task.

The ICASSP manuscript source at `paper/icassp2027_r3ddiff/` has completed its current paper-only expansion and does not authorize or replace this training stage. Further paper-only revisions may proceed independently, but no additional Weather execution may start from a paper-editing request.

## Frozen authority

- Protocol: `r3ddiff_analysis/weather_standard_validation_protocol_v1.json`.
- Protocol SHA256: `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`.
- Training seed: `2021` only; cache seed `2021`.
- Dataset: Weather, `seq_len=336`, `pred_len=192`, `features=M`, `21` channels.
- Full train/validation coverage: `36,360/5,079` queries.
- Maximum 50 epochs; minimum 5; patience 5; `min_delta=1e-4`; deterministic complete-validation diffusion loss selects the earlier epoch on ties.
- Expected exclusive four-card time `6--8 h`; hard planning reserve `14 h`. Expected new output `4.4--4.6 GiB`; approved reserve must be `8 GiB`.
- Required disclosure remains: one training seed; later tests use 100 probabilistic samples/window; training-seed variance is not estimated.
- The merged sample-I/O optimization is opt-in and affects only later sample-part persistence. It does not alter or accelerate this Weather cache/training stage and must not change the frozen training protocol.

## Launch gate

The exact confirmation has been received and the one authorized run launched at `2026-07-22T03:03:25Z` with runner PID `303331` and launch Git `85f6ef33bb1b95880a227419fae6d83c98792cbe`. This gate authorizes no additional run.

Do not launch unless the user sends exactly:

> 我确认启动 Weather-336-192 Full R3D seed 2021 的 validation-only、test-free 完整训练；允许独占四张 RTX 2080 Ti 最多 14 小时并新增最多 8 GiB 产物；禁止访问 Weather test、禁止 full-test sampling/scoring、禁止 CPU fallback、禁止启动其他训练 seed，并使用协议 SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`。

If confirmation is absent or differs materially in duration, disk budget, seed, test prohibition, or protocol identity, remain operationally NO-GO and ask for a new explicit confirmation.

## Execution requirements after confirmation

1. Re-run workspace, Git, process, GPU, RAM, disk, temperature, relevant-file hash, and archive identity gates immediately before launch.
2. Preserve unrelated user worktree changes; require cleanliness only for the frozen trainer/cache/runner/profile/protocol files.
3. Use the exact UTC-root `nohup setsid` command in the feasibility report. Verify bootstrap PID, live runner PID, canonical PID file, and log header agree.
4. Maintain the shared four-GPU lock, output lock, independent log/PID/status, five-second fail-closed GPU/host/disk monitor, atomic cache shards, and best/last checkpoints.
5. If interrupted, resume only in the same canonical output root with identical Git/code/protocol/archive identities. Never overwrite or replace the run root.
6. Stop on CUDA/NVML/thermal/memory/disk/identity failure; do not fall back to CPU.
7. Record live/running state accurately if the long run has not completed by handoff.

## Prohibitions

- No Weather `test.npz` open, test-target load, test sampling, test scoring, or D3U-test-driven selection.
- No validation sampling, power selection, calibration sweep, or No-Retrieval training in this stage.
- No seed 2022/2023 launch.
- No Traffic checkpoint reuse.
- No movement, deletion, compression, overwrite, or symlink creation for large artifacts.
- Do not promote q512/q2048 fixed-query results or the bounded preflight checkpoint.

## Definition of done

- Full train/validation compact cache is complete and independently revalidated with `test_loaded=0`.
- Seed-2021 training completes or validation-early-stops after a verified controlled-stop/resume sequence.
- Best/last checkpoint, model, cache, protocol, runner, trainer, archive, PID/status, coverage, runtime, RAM/disk/GPU, and failure identities are recorded.
- A lightweight validation-only training report and metrics JSON are committed; large cache/checkpoint/log/monitor artifacts remain ignored and are listed.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated to the next one bounded goal.
