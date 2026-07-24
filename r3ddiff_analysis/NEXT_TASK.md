# Next Task: Complete cached raw-to-raw migration

## Objective

Without retraining or new test sampling, identity-audit the existing complete
ETTm1 and ECL Full R3D sample-part caches, score the unchanged raw ensembles at
`sum_scale=1.0,residual_scale=1.0`, and refresh the four-dataset formal
comparison audit.

## Frozen authority

- Primary reporting:
  `r3ddiff_analysis/raw_to_raw_reporting_policy_v1.json`
- Operational flow:
  `r3ddiff_analysis/raw_to_raw_training_and_evaluation_flow_v1.md`
- Metrics: MSE, MAE, sample CRPS, D3U-style CRPS_SUM, PICP90
- Shapes: samples `(B,100,192,C)`, true `(B,192,C)`
- Raw scales: `(sum=1.0,residual=1.0)`
- Seed policy: one training seed, with training-seed variance not estimated

## Execution order

1. Verify the ETTm1 and ECL sample-part manifests, checkpoint/config identity,
   complete query coverage, sample count, shape, target order, and absence of
   test-driven selection.
2. Confirm that the scorer can consume the existing immutable parts without
   rewriting, merging, moving, or deleting large artifacts.
3. Run only lightweight cached raw scoring at `(1.0,1.0)`; do not train,
   resample, calibrate, or access a new test target.
4. Register raw provenance and regenerate
   `comparison_units_192_{inputs,audit}.{json,md}` plus
   `main_table_336_192.md`.
5. Update the manuscript main table only after all registered numbers are
   backed by tracked raw reports.

## Stop conditions

Stop and ask the user if identity/coverage cannot be closed, raw sample parts
are missing or corrupt, scoring would overwrite a large artifact, metric
definitions differ, or the task would require training, resampling, new test
access, CPU fallback after CUDA failure, or a changed protocol.

## Deferred long task

Traffic latest-flow No-Retrieval raw full-test sampling remains unstarted.
The preserved best checkpoint from run `20260723T231750Z` is potentially
reusable, but a new immutable raw-test protocol, resource estimate, and
explicit user confirmation are required before its 3,317-query test begins.
