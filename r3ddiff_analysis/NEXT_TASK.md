# Next Task: Integrate Weather Standard-Test Evidence

## Objective

Audit the completed Weather-336-192 Full R3D seed-2021 standard-test result
against the protocol-matched comparison matrix, then update the lightweight
evidence summary and manuscript tables/text without changing any frozen
configuration or launching another experiment.

Authoritative result:

`r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z/test_metrics.json`

Stage report:

`r3ddiff_analysis/weather_single_seed_standard_test_result_2026-07-23.md`

## Required work

1. Verify which Weather comparison units have protocol-matched baseline results
   and distinguish them from literature-only targets.
2. Recompute the current probability-comparison win count using only eligible
   matched units; do not infer missing baselines.
3. Update the evidence matrix and manuscript table/text with the completed
   Weather result and its exact labels.
4. Keep the two metric-specific calibration configurations separate:
   CRPS uses `(sum=3.0,residual=0.5)`, while CRPS_SUM uses
   `(sum=1.5,residual=0.75)`.
5. Disclose single-seed training, `historically_test_exposed=1`,
   `prospective_untouched=0`, `paper_level_eligible=0`, and material PICP90
   undercoverage.
6. Run static manuscript/evidence checks only. Do not render a PDF unless the
   user newly requests it.

## Prohibitions

- No test-driven retuning, validation reselection, checkpoint retraining, or
  new calibration sweep.
- No No-Retrieval training, additional training seed, new baseline download,
  test sampling, or full-test execution.
- Do not combine the CRPS and CRPS_SUM optima into one reported configuration.
- Do not promote the result to prospective untouched or paper-level evidence.
- Do not count paper-average targets as protocol-matched comparison units.
