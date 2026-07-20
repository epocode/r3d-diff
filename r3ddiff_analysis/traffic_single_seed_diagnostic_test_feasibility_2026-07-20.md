# Traffic Seed-2021 Diagnostic Frozen-Test Feasibility

Date: `2026-07-20`

## Disposition

**Conditional GO** for one complete, seed-2021-only Traffic diagnostic standard-test run after a fresh user confirmation of an exclusive four-GPU window of up to `24 h`, up to `240 GiB` of new output, and the historically exposed/non-paper evidence label. This preparation stage did not open the Traffic test archive or targets and did not launch sampling or scoring.

The future result must be labeled `single_seed_diagnostic_standard_test`, `historically_test_exposed=1`, `prospective_untouched=0`, and `paper_level_eligible=0`. It measures the current trained model on all `3,317` standard test queries, but it cannot replace the unfinished three-seed Full R3D/No-Retrieval protocol or count as a paper-level comparison unit.

## Frozen Protocol And Isolation Audit

- Protocol SHA256: `3e9dc88350d67d6a1385392234edf2c4ca91d9752039d6e46749bc2393a60164`.
- Validation selection/protocol SHA256: `96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb` / `f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067`.
- Checkpoint/model SHA256: `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520` / `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`.
- Frozen inference is power `2.0`, `100` samples, `20` steps, query chunk `4`, seed `2021`, producing exactly `830` immutable sample parts for `3,317` ordered queries.
- Scoring retains raw `(sum=1.0,residual=1.0)` and evaluates only the two independently labeled validation-frozen rows. Both happen to be `(sum=1.5,residual=0.25)`. There is no grid, minimum search, validation reselection, or test-driven change path.
- Test histories are standardized using train statistics. Neighbors and retrieved residuals come only from train memory; test residuals are targets only. The first authorized launch computes the test archive's full SHA256 and binds it into the immutable test-cache manifest. This deliberate first-access policy allowed preparation without opening test data.
- Compact-cache shards, sample parts, completion records, and scoring rows are atomic, identity-bound, finite-checked, and resumable in the same output root. Conflicting existing artifacts fail closed.

## Resource Estimate

The completed validation run sampled `1,565` queries. Its three power passes took `11,510`, `11,934`, and `11,812 s`; linear scaling puts the single frozen test pass at about `6.8--7.1 h`. Validation sample parts consumed about `98.0 GB` decimal per power, giving about `207.7 GB` decimal (`193.4 GiB`) for test sample parts. The compact test cache is estimated at `15.4 GB` decimal (`14.3 GiB`). Sampling, compact-cache construction, two fixed scoring passes, verification, and variance justify an expected `16--18 h` and a conservative `24 h` reserve. Expected total new output is about `208 GiB`; the runner stops above `240 GiB`.

Peak host memory is expected around `66--80 GiB`; launch requires at least `200 GiB` available. Prior validation sampling peaked at `4,217 MiB` GPU memory and `54 C`; launch requires four idle RTX 2080 Ti cards and fails closed at `83 C`. At audit time the four cards were idle at `28/28/30/28 C` with `1 MiB` used each, host `MemAvailable` was about `337.6 GiB`, and disk free was about `36 TiB`. No R3D process was active.

## Exact Launch Command — Prepared, Not Executed

Run only after the user explicitly accepts `24 h`, `240 GiB`, and the diagnostic/historically-exposed label:

```bash
run_id=$(date -u +%Y%m%dT%H%M%SZ)
output_root="r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_test_v1/${run_id}"
bootstrap="/tmp/traffic_single_seed_test_${run_id}.bootstrap.log"
nohup env MODE=full RUN_ID="${run_id}" OUTPUT_ROOT="${output_root}" \
  CONFIRM_LONG_TRAFFIC_TEST=1 \
  ACK_SINGLE_SEED_DIAGNOSTIC_TEST=1 \
  ACK_HISTORICALLY_TEST_EXPOSED=1 \
  ACK_RESOURCE_BUDGET=24H_240G \
  ACK_PROTOCOL_SHA256=3e9dc88350d67d6a1385392234edf2c4ca91d9752039d6e46749bc2393a60164 \
  bash scripts/r3ddiff/eval_traffic_single_seed_diagnostic_test.sh \
  >"${bootstrap}" 2>&1 &
printf 'bootstrap_pid=%s\nrun_id=%s\noutput_root=%s\nbootstrap=%s\n' \
  "$!" "${run_id}" "${output_root}" "${bootstrap}"
```

Monitor with:

```bash
tail -f "${output_root}/test_${run_id}.log"
cat "${output_root}/test_${run_id}.pid"
tail -f "${output_root}/gpu_monitor_${run_id}.tsv"
find "${output_root}/sample_part_cache/test_sample_parts" -name 'part_*.npz' | wc -l
```

After an interruption, preserve the same `output_root` and use a fresh attempt ID so its PID/log/status remain independent:

```bash
recovery_id=$(date -u +%Y%m%dT%H%M%SZ)
recovery_bootstrap="/tmp/traffic_single_seed_test_${recovery_id}.bootstrap.log"
nohup env MODE=full RUN_ID="${recovery_id}" OUTPUT_ROOT="${output_root}" \
  CONFIRM_LONG_TRAFFIC_TEST=1 \
  ACK_SINGLE_SEED_DIAGNOSTIC_TEST=1 \
  ACK_HISTORICALLY_TEST_EXPOSED=1 \
  ACK_RESOURCE_BUDGET=24H_240G \
  ACK_PROTOCOL_SHA256=3e9dc88350d67d6a1385392234edf2c4ca91d9752039d6e46749bc2393a60164 \
  bash scripts/r3ddiff/eval_traffic_single_seed_diagnostic_test.sh \
  >"${recovery_bootstrap}" 2>&1 &
printf 'bootstrap_pid=%s\nrecovery_id=%s\noutput_root=%s\nbootstrap=%s\n' \
  "$!" "${recovery_id}" "${output_root}" "${recovery_bootstrap}"
```

The runner rejects a dirty worktree, changed identities, non-idle/wrong GPUs, active compute processes, insufficient RAM/disk, thermal slowdown, conflicting output, or missing acknowledgements. CUDA failure terminates the run; there is no CPU fallback.
