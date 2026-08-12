# Table Schema

## Main probability table

Rows: D3U, NsDiff, RATD adapter, TEDM, R3D-Diff. Columns: four datasets, with each cell reporting marginal CRPS and CRPS_SUM. RATD reports ETTm1, Weather, and a temporary ECL value guarded by a source-only replacement blocker; the Traffic cells use explicit `TBD` placeholders until real results exist. TEDM carries a dagger disclosing that ECL/Traffic extend the original report. Lower is better; bold and underline denote the first- and second-lowest completed values in each metric column. PICP90 is discussed separately to avoid conflating score and coverage.

## Point table

Rows: PatchTST backbone, RAFT, SimDiff, SARAF, and the R3D-Diff ensemble mean. Columns: MSE/MAE for four datasets. Bold and underline follow the unrounded first- and second-lowest values.

## Mechanism table

ETTm1 naive-retrieval diagnostic, plus R3D versus no-retrieval full-test comparisons with explicit ECL diagnostic marker.

## Pending revision tables (no values yet)

- Core ablation: Weather Full, only disagreement, only concentration, no adaptive reliability, unshrunk retrieval, query-adaptive, element-adaptive, and no retrieval. Metrics: MSE, MAE, CRPS, CRPS_SUM, and Energy Score. Source: protocol-matched retraining and frozen raw-100 scoring.
- Joint/calibration evidence: Full and compatible external baselines over Energy Score, Variogram Score, covariance/correlation recovery error, WIS, coverage error, and interval width. Source: manifest-verified raw sample caches.
- Optional uncertainty: paired moving-block bootstrap intervals over ordered test windows, labeled as test-window uncertainty rather than training-run variance.
- Efficiency: Traffic offline index time/size, warm retrieval latency, 100-sample end-to-end latency, peak GPU memory, and peak host RSS for Full versus No-Retrieval.

Every pending table remains a planning artifact until its raw logs, aggregation rule, and eligibility record are complete.
