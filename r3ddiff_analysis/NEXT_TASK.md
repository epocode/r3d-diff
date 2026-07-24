# Next Task: Complete cached raw No-Retrieval migration

## Objective

Without retraining or new test sampling, identity-audit the existing complete
ETTm1 and Weather No-Retrieval sample caches, score the unchanged raw
ensembles at `sum_scale=1.0,residual_scale=1.0`, and register the eligible
internal-ablation comparison units.

## Frozen authority

- Primary reporting:
  `r3ddiff_analysis/raw_to_raw_reporting_policy_v1.json`
- Metrics: MSE, MAE, sample CRPS, D3U-style CRPS_SUM, PICP90
- Shapes: samples `(B,100,192,C)`, true `(B,192,C)`
- Raw scales: `(sum=1.0,residual=1.0)`
- Existing Full R3D raw registry and audit from the completed
  `2026-07-24` cached migration

## Execution order

1. Locate the complete ETTm1 and Weather No-Retrieval test sample caches and
   bind checkpoint/config/sample identities.
2. Verify complete query coverage, sample count, shapes, target order, and
   absence of test-driven selection.
3. Run only lightweight cached raw scoring; do not train, resample,
   calibrate, or access a new test target.
4. Add tracked raw metric provenance and refresh the comparison-unit audit
   and manuscript ablation claims.

## Stop conditions

Stop and ask the user if either cache is incomplete or corrupt, identities or
target order cannot be closed, scoring would overwrite a large artifact,
metric definitions differ, or the task would require training, sampling, new
test access, CPU fallback after CUDA failure, or a changed protocol.

## Deferred long tasks

- Traffic latest-flow No-Retrieval raw full-test sampling requires a new
  immutable protocol, resource estimate, and explicit confirmation.
- ECL No-Retrieval has no known complete full-test raw cache; any new
  generation remains confirmation-gated.
