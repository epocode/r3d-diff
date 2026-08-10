# Table Schema

## Main probability table

Rows: D3U, NsDiff, R3D-Diff. Columns: for each of four datasets, marginal CRPS and CRPS_SUM. Lower is better. Include raw PICP90 in a separate compact row/table to avoid conflating sharpness and coverage.

## Point table

Rows: PatchTST backbone, RAFT, SARAF, R3D-Diff ensemble mean. Columns: MSE/MAE for four datasets. SimDiff is discussed as reproduced but omitted from the first-draft table because its authoritative values reside only in restored campaign artifacts, not a tracked frozen summary.

## Mechanism table

ETTm1 naive-retrieval diagnostic, plus R3D versus no-retrieval full-test comparisons with explicit ECL diagnostic marker.
