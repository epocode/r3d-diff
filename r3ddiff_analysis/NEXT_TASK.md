# Next Task: Freeze Traffic No-Retrieval raw-test launch package

## Objective

Prepare, but do not launch, a new immutable Traffic-336-192 latest-flow
No-Retrieval raw full-test protocol that reuses the preserved validation-loss
checkpoint from run `20260723T231750Z`.

## Required bindings

- checkpoint SHA256
  `3d19a48ebf6e15ae1600050cae824dd2250dcab4e824933d3b9d054092637003`;
- model SHA256
  `b674ea53e0145a81fc4a748194c78ca978b7876c391fcb849e9dad28fe0d754d`;
- raw scales `(sum_scale,residual_scale)=(1.0,1.0)`;
- 100 samples, 20 sampling steps, seed 2021;
- all 3,317 ordered Traffic test queries;
- MSE, MAE, sample CRPS, D3U-style CRPS_SUM, and PICP90 from one ensemble;
- no validation calibration/sweep and no test-driven configuration change.

## Deliverables

1. Audit checkpoint compatibility and the existing train-only compact-cache
   identity.
2. Freeze test archive, scorer, generator, query-order, RNG, recovery,
   fail-closed, and completion identities in a new protocol.
3. Estimate four-RTX-2080-Ti wall time and new disk usage under the raw-only
   flow.
4. Prepare a resumable launch command and an explicit user confirmation
   statement.
5. Stop before opening Traffic test or starting any long process.

## Stop conditions

Stop if the checkpoint/config identity cannot be closed, the old calibrated
protocol would need mutation, resource estimates exceed available capacity,
or fairness/leakage checks fail.

## Explicit boundary

Protocol preparation and read-only preflight are authorized. Full-test cache
construction, sampling, scoring, training, artifact relocation, and any GPU
long run require fresh user confirmation after the launch package is
presented.
