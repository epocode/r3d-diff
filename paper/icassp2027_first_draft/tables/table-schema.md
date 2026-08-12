# Table Data Contract

## Current manuscript tables

- `probability_results.tex`: full raw-100 external probability comparisons at
  336/192. RATD contains only its complete ETTm1 and Weather tests; TEDM is
  marked because paper-eligibility metadata remain unresolved.
- `ratd_diagnostics.tex`: fixed-query RATD adapter diagnostics for ECL q128 and
  Traffic q32. These values document coverage and cannot support full-test
  ranking claims.
- `point_results.tex`: deterministic point comparison.
- `mechanism_results.tex`: retrieval and no-retrieval mechanism evidence.

## Pending revision tables

The contracts below contain no experimental values.

| Table | Purpose | Rows | Metrics | Data source | Status |
| --- | --- | --- | --- | --- | --- |
| Core ablation | Isolate disagreement, concentration, shrinkage, and reliability granularity | Weather Full and seven locked controls | MSE, MAE, CRPS, CRPS_SUM, Energy Score | Protocol-matched retraining and raw-100 scoring | PENDING |
| Joint and calibration | Test whether the aggregate gain extends beyond one projection | R3D-Diff and compatible complete raw-sample baselines | Energy Score, Variogram Score, covariance/correlation error, WIS, coverage error, width | Manifest-verified raw ensembles | PENDING |
| Robustness | Separate training-seed variation from test-window uncertainty | Weather Full and one predeclared control over three seeds | Mean, standard deviation, all seed values, paired block-bootstrap 95% interval | Repeated training plus frozen scoring | PENDING |
| Efficiency | Quantify high-dimensional overhead | Traffic Full and No-Retrieval | Index time/size, retrieval latency, 100-sample latency, GPU memory, host RSS | Fixed-hardware profiler logs | PENDING |

No table may be inserted into the manuscript until all rows use real data,
the aggregation rule is fixed, and the corresponding evidence status is
updated in `plan/method-experiment-traceability.md`.
