# Table Schema

## Main probability table

Rows: D3U, NsDiff, RATD adapter, TEDM, R3D-Diff. Columns: four datasets, with each cell reporting marginal CRPS and CRPS_SUM. RATD has dashes where only diagnostics exist; TEDM carries an unresolved-eligibility marker. Lower is better. PICP90 is discussed separately to avoid conflating score and coverage.

## RATD diagnostic table

Rows: ECL q128 and Traffic q32. Columns: covered/full queries, marginal CRPS, and CRPS_SUM. Caption and prose must state that these are excluded from ranking claims.

## Point table

Rows: PatchTST backbone, RAFT, SARAF, R3D-Diff ensemble mean. Columns: MSE/MAE for four datasets. SimDiff is discussed as reproduced but omitted from the first-draft table because its authoritative values reside only in restored campaign artifacts, not a tracked frozen summary.

## Mechanism table

ETTm1 naive-retrieval diagnostic, plus R3D versus no-retrieval full-test comparisons with explicit ECL diagnostic marker.

## Pending revision tables (no values yet)

- Core ablation: Weather Full, only disagreement, only concentration, no adaptive reliability, unshrunk retrieval, query-adaptive, element-adaptive, and no retrieval. Metrics: MSE, MAE, CRPS, CRPS_SUM, and Energy Score. Source: protocol-matched retraining and frozen raw-100 scoring.
- Joint/calibration evidence: Full and compatible external baselines over Energy Score, Variogram Score, covariance/correlation recovery error, WIS, coverage error, and interval width. Source: manifest-verified raw sample caches.
- Robustness: three Weather seeds for Full and one locked control, reporting every seed and mean $\pm$ standard deviation; paired moving-block bootstrap intervals are reported separately from seed variance.
- Efficiency: Traffic offline index time/size, warm retrieval latency, 100-sample end-to-end latency, peak GPU memory, and peak host RSS for Full versus No-Retrieval.

Every pending table remains a planning artifact until its raw logs, aggregation rule, and eligibility record are complete.
