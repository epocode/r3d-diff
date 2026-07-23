# Next Task: Refresh the Four-Dataset Evidence Matrix

## Objective

Perform one lightweight, read-only evidence refresh after completion of the
Weather-336-192 latest-flow No-Retrieval experiment and adoption of the current
standard-test reporting policy.

Do not start training, sampling, full-test scoring, baseline downloads, or
additional seeds in this task.

## Authoritative reporting rule

Use:

- `r3ddiff_analysis/standard_test_reporting_policy_v1.json`
- `r3ddiff_analysis/standard_test_reporting_policy_2026-07-23.md`

A complete result is valid standard time-series forecasting evidence when
training, checkpoint/hyperparameter choice, retrieval choice, and probability
calibration use train/validation data only; the configuration is frozen before
the complete test; and test outcomes do not drive retuning. Prior project
awareness of benchmark metrics alone is not a disqualifier.

Keep separate limitations separate:

- fixed-query is not a complete full test;
- diagnostic execution requires an explicit protocol audit;
- incomplete coverage is not complete evidence;
- published paper averages are targets, not local protocol-matched units;
- one training seed does not estimate training-seed variance.

## Newly completed Weather control

Canonical root:

`r3ddiff_analysis/weather_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T090404Z/`

Final attempt `20260723T162945Z` ended at `2026-07-23T18:00:48Z` with
`exit_code=0` and `reason=end_to_end_complete`.

Verified facts:

- checkpoint SHA256:
  `c7658d6390fc3c9c8ee2290996075d675f1573a472d9856ac18a9ecbce2177d4`;
- validation selection SHA256:
  `2ad255718389a294a93ff3a2ce64cef00ac2f7701fdb7d4994a450a074583fbc`;
- validation coverage: `5,079/5,079` queries, `1,270/1,270` parts,
  `100` samples/query, test access forbidden;
- test coverage: `10,348/10,348` queries, `2,587/2,587` parts,
  `100` samples/query;
- selected power: `1.0` (not applicable without retrieval);
- CRPS and CRPS_SUM validation scales: `sum=3.0`, `residual=2.0`;
- MSE `0.1953742227`, MAE `0.2418370366`;
- sample CRPS `0.1882700491`;
- D3U-style CRPS_SUM `0.2600227709`;
- no retraining after test access, validation reselection, CPU fallback,
  additional seed, or resource overrun.

## Required work

1. Verify the completed Weather Full R3D and No-Retrieval identities,
   validation-only choices, full coverage, metrics, and equal selection/
   calibration budgets.
2. Refresh the ETTm1, Weather, ECL, and Traffic evidence matrix under the
   current standard-test rule.
3. Recompute all legal protocol-matched CRPS and CRPS_SUM comparison units and
   win rates; do not reuse the superseded eligibility denominator.
4. Refresh the PatchTST, Naive Retrieval, No-Retrieval, D3U, RATD, MMPD,
   SimDiff baseline coverage matrix.
5. Decide whether Traffic's completed diagnostic standard test satisfies the
   intended main-table protocol on its own merits.
6. Identify the next single highest-value missing experiment. Traffic
   latest-flow No-Retrieval is a candidate, not a preselected conclusion.
7. Update lightweight reports, `CURRENT_STATE.md`, `NEXT_TASK.md`, and
   `experiment_log.md`; run lightweight validation and commit only relevant
   small files with a Chinese commit message.

## Boundaries

- No seed `2022/2023`.
- No new long training, sampling, full-test scoring, or baseline download.
- No test-driven retuning.
- No movement, deletion, compression, copying, or bulk linking of large
  artifacts.
- Do not commit samples, caches, memory banks, or checkpoints.
