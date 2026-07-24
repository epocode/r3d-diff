# Next Task: Freeze raw-to-raw evaluation protocol

## Objective

Translate the user's new raw-to-raw evaluation direction into one immutable,
fair protocol before any further Traffic test access. Determine whether the
completed No-Retrieval checkpoint remains admissible and whether Full R3D must
be rescored under the same raw-to-raw rule.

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

1. Reconcile the new raw-to-raw rule with `AGENTS.md`, the single-seed policy,
   and the superseded Traffic end-to-end protocol.
2. Freeze the exact meaning of raw-to-raw, including scales (expected
   `(sum=1.0,residual=1.0)` unless explicitly changed), checkpoint selection,
   Full R3D/No-Retrieval fairness, metrics, samples, seed, and test boundary.
3. Audit which preserved artifacts from run `20260723T231750Z` are reusable
   without validation selection or test-driven retuning.
4. Prepare resource/time estimates and an exact confirmation-gated command.
5. Do not access Traffic test until the new protocol is committed and
   explicitly authorized.

## Current state

`stopped_before_test`. Canonical root
`r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T231750Z/`;
outer status `exit_code=143`, `phase=validation`, ended
`2026-07-24T02:59:39Z`. Training and complete validation samples are
preserved; no validation selection/freeze exists and Traffic test was not
accessed. No related process remains.
