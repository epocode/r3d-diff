# Next Task: Monitor Weather Seed-2021 Standard Test to Completion

## Objective

Monitor the confirmed continuous Weather-336-192 Full R3D seed-2021 standard test in:

`r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z/`

The runner must continue automatically through train-only test-cache construction, `10,348 × 100` sample generation, and frozen scoring. Do not stop at internal phase boundaries or request another confirmation.

## Frozen execution

- Runner PID at launch: `239337`.
- Launch Git: `89a8f2c163e977d489ec58f25ab17c73ad194876`.
- Test protocol SHA256: `92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835`.
- Seed `2021`; power `0.5`; raw scales `1.0/1.0`; CRPS scales `3.0/0.5`; CRPS_SUM scales `1.5/0.75`.
- Maximum cumulative wall time `8 h`; maximum output `32 GiB`; four RTX 2080 Ti; maximum `80 C`; five-second monitor.
- Retrieval memory and all normalization/residual statistics remain train-only.

## Monitoring behavior

1. Use PID/status/log/monitor/manifests and actual process state as authority.
2. Report cache shards, sample parts/rows, current phase, elapsed time, output size, GPU temperatures/utilization/memory, host memory, and disk in plain language.
3. Let the runner cross from cache to sampling to scoring without another prompt.
4. On normal completion, verify `10,348/10,348` queries, `2,587/2,587` sample parts, `100` samples/query, immutable identities, final metrics, status, and completion marker.
5. If interrupted, audit the exact cause and preserved boundary. Resume only in this same root with a new `ATTEMPT_ID`, verified immutable manifest, and remaining cumulative `8 h / 32 GiB` limits.
6. Stop rather than recover automatically on identity mismatch, leakage/fairness risk, NVML/CUDA failure requiring environment changes, or any requested configuration change. Never fall back to CPU.
7. Keep the independent read-only health daemon attached to the exact runner identity. Its local state is under `/root/.local/state/r3ddiff-training-monitor/weather-seed2021-standard-test-20260723T061914Z/`; configure and test QQ/webhook delivery only after the user supplies the external endpoint/token/target. Do not confuse local event logging with a delivered remote alert.

## Prohibitions

- No validation reselection, test-driven retuning, checkpoint retraining, or No-Retrieval training.
- No other training seed.
- No CPU fallback or reduced-GPU protocol change.
- No replacement output root or overwrite of completed training/validation artifacts.
- No promotion to prospective untouched or paper-level evidence.
