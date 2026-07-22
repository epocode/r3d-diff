# Next Task: Monitor Confirmed Weather Seed-2021 Same-Root Training Recovery

## Objective

Monitor and complete the confirmed same-root recovery of Weather-336-192 Full R3D seed-2021 run `20260722T030325Z`. Recovery ID `20260722T075743Z` is active in the original canonical output root under the remaining cumulative active-time allowance `11 h 00 m 40 s` and cumulative `8 GiB` artifact cap. No second output root, CPU fallback, validation sampling/scoring, calibration, test access, No-Retrieval training, or other seed is allowed.

The ICASSP AI-generated architecture-figure integration stage is complete and does not authorize experiment recovery.

## Active recovery state

- Canonical output: `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/`.
- The original execution ended `exit_code=1`, `reason=runtime_safety_stop` at `2026-07-22T06:02:45Z` after NVML became unavailable. Former runner/child PIDs `303331/303421` exited; no CPU fallback occurred.
- After the Pod restart, three repeated NVML and bounded CUDA-compute checks passed on all four RTX 2080 Ti cards. All 61 durable cache shards independently passed integrity, ordering, coverage, and self-exclusion checks.
- Recovery ID `20260722T075743Z` started at `2026-07-22T07:57:43Z` in the same canonical root. Runner PID is `28783`; controlled-stop child PID was `28870` at launch verification; five-second GPU monitor is live.
- Independent budget watchdog PID `30846` counts from the actual recovery start, stops the runner at `39,640` active seconds or cache-plus-canonical-output size above `8,388,608 KiB`, and records five-second rows in `recovery_budget_20260722T075743Z.tsv`.
- Preserved cache identity: `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`.
- Durable coverage: train `61/72` shards, `31,232/36,360` rows; validation `0/10`; `state=building`; `test_loaded=0`.
- At recovery handoff no epoch or checkpoint existed; cache construction was continuing from the preserved boundary before controlled epoch 1.

## Frozen authority

- Protocol: `r3ddiff_analysis/weather_standard_validation_protocol_v1.json`, SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`.
- Launch Git: `85f6ef33bb1b95880a227419fae6d83c98792cbe`.
- Seed `2021` only; train/validation only; four RTX 2080 Ti; no Weather test and no CPU fallback.
- Resume must reuse the existing output root and cache identity without overwriting durable shards.
- Paper commits after the launch must be preserved. Do not move or delete paper or large experiment artifacts to restore launch identity.

## Monitoring requirements

1. Treat runner PID `28783`, its current child, the five-second GPU monitor, budget watchdog PID `30846`, output lock, and cross-flow lock as one fail-closed execution unit.
2. Track durable cache completion, controlled epoch-1 checkpoint creation, fresh-process resume, validation-loss early stopping, final status, GPU/NVML health, RAM/disk, cumulative active seconds, and cumulative cache-plus-output size.
3. If the runner, GPU monitor, or budget watchdog stops or reports an error, record the exact last atomic boundary and do not restart without a new user decision.
4. Preserve exact launch Git, code/archive/protocol/cache identities and the same canonical output root. Preserve later paper commits in the primary branch.
5. On successful training completion, verify checkpoint/metrics identities and `test_loaded=0`, then update the state documents and commit only lightweight records. Validation sampling/scoring still requires a separate next-stage authorization.

## Prohibitions

- No automatic restart after any new fail-closed event.
- No CPU fallback or reduced-GPU protocol change.
- No new canonical output root, cache rebuild, or overwrite of durable shards. Recovery-specific log/PID/status/monitor IDs may coexist only inside the original canonical root.
- No Weather `test.npz` open, test sampling/scoring, validation sampling, calibration, or No-Retrieval training.
- No seed 2022/2023.
- No destructive Git reset/checkout, artifact movement, deletion, compression, or symlink workaround.

## Definition of done

- The original run completes controlled-stop/resume plus validation-loss early stopping within the confirmed cumulative limits, or a new fail-closed event is accurately recorded without automatic restart.
- Final lightweight checkpoint/metrics/status identities and `test_loaded=0` are verified without validation sampling/scoring or test access.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` are updated; lightweight records are committed and large artifacts remain ignored.
