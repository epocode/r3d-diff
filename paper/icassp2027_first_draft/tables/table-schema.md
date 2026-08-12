# Table Data Contract

## Current manuscript tables

- `probability_results.tex`: raw-100 external probability comparisons at
  336/192. RATD contains ETTm1, Weather, and a temporary ECL value guarded by
  a source-only submission blocker; its Traffic cells are explicit `TBD`
  placeholders. TEDM is dagger-marked because its ECL/Traffic configurations
  extend the original report. Bold/underline mark the best and second-best
  completed values per metric column.
- `point_results.tex`: complete PatchTST/RAFT/SimDiff/SARAF/R3D-Diff point
  comparison, with ranks determined from unrounded MSE/MAE values.
- `mechanism_results.tex`: retrieval and no-retrieval mechanism evidence.

## Pending revision tables

The contracts below contain no experimental values.

| Table | Purpose | Rows | Metrics | Data source | Status |
| --- | --- | --- | --- | --- | --- |
| Core ablation | Isolate disagreement, concentration, shrinkage, and reliability granularity | Weather Full and seven locked controls | MSE, MAE, CRPS, CRPS_SUM, Energy Score | Protocol-matched retraining and raw-100 scoring | PENDING |
| Joint and calibration | Test whether the aggregate gain extends beyond one projection | R3D-Diff and compatible complete raw-sample baselines | Energy Score, Variogram Score, covariance/correlation error, WIS, coverage error, width | Manifest-verified raw ensembles | PENDING |
| Optional uncertainty | Quantify ordered test-window variation without retraining | R3D-Diff and a frozen baseline comparison | Paired moving-block bootstrap 95% interval | Existing ordered test scores | OPTIONAL |
| Efficiency | Quantify high-dimensional overhead | Traffic Full and No-Retrieval | Index time/size, retrieval latency, 100-sample latency, GPU memory, host RSS | Fixed-hardware profiler logs | PENDING |

No table may be inserted into the manuscript until all rows use real data,
the aggregation rule is fixed, and the corresponding evidence status is
updated in `plan/method-experiment-traceability.md`.
