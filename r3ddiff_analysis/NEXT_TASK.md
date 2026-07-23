# Next Task: Traffic latest-flow No-Retrieval

## Objective

After explicit user confirmation, implement, validate, and run one continuous
Traffic-336-192 No-Retrieval seed-2021 workflow covering training,
validation-only selection/calibration, and one frozen complete standard test.

Do not start any part of the long workflow before the user confirms the exact
scope below.

## Frozen authority

- Protocol:
  `r3ddiff_analysis/traffic_no_retrieval_end_to_end_protocol_v1.json`
- Protocol SHA256:
  `532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d`
- Feasibility and confirmation text:
  `r3ddiff_analysis/traffic_no_retrieval_end_to_end_feasibility_2026-07-23.md`
- Standard-test reporting:
  `r3ddiff_analysis/standard_test_reporting_policy_v1.json`
- Single-seed policy:
  `r3ddiff_analysis/single_seed_submission_policy_v1.json`

## Confirmed scope required

- seed 2021 only;
- four exclusive RTX 2080 Ti GPUs;
- hard wall limit 48 hours;
- hard new-output limit 400 GiB;
- training, full 1,565-query validation sampling, 56-row calibration, then
  frozen full 3,317-query test;
- 100 probabilistic samples/query and 20 sampling steps;
- no numeric GPU temperature ceiling, with temperature logging and
  fail-closed hardware thermal-slowdown detection;
- no CPU fallback, test-driven retuning, other seed, baseline download, or
  large-artifact movement/deletion/compression/overwrite.

## Execution order after confirmation

1. Implement `scripts/r3ddiff/run_traffic_no_retrieval_end_to_end.sh` by
   combining the verified Weather end-to-end orchestration with the verified
   Traffic standard trainer/test identities.
2. Run shell syntax, focused unit tests, synthetic/dry-run phase transition,
   identity, test-boundary, recovery, and resource-gate checks.
3. Recheck canonical workspace, clean task scope, processes, GPU/NVML, memory,
   disk, reusable compact-cache identity, and protocol SHA256.
4. Launch one canonical root and continuously execute training → validation
   sampling/selection/calibration → frozen complete test.
5. Stop only on the protocol's fail-closed conditions; normal phase
   transitions require no second confirmation.
6. Verify completion, update reports/state/log, and commit lightweight files.

## Current state

`confirmation_gated_not_started`. No Traffic No-Retrieval training,
validation sampling, test access, or scoring has started.
