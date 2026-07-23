# Next Task: Traffic latest-flow No-Retrieval

## Objective

Monitor the already authorized and running Traffic-336-192 No-Retrieval
seed-2021 workflow through training, validation-only selection/calibration,
immutable freeze, and one complete standard test. On normal phase transitions,
continue without another confirmation.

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

## Execution order

1. Monitor canonical run `20260723T231750Z` and its bound status/monitor files.
2. Continue training → validation sampling/selection/calibration → frozen
   complete test in the same root.
3. Stop only on the protocol's fail-closed conditions; normal phase
   transitions require no second confirmation.
4. Verify completion, update reports/state/log, and commit lightweight files.

## Current state

`running_training`. Implementation commit `891961b`; canonical root
`r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T231750Z/`;
outer PID `1617953`; completion-monitor job
`traffic-no-retrieval-20260723T231750Z`. Test access remains forbidden until
the validation selection is atomically frozen.
