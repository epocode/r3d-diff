# Experiment Protocol

- Datasets: ETTm1 (7 variables), Weather (21), Electricity/ECL (321), Traffic (862).
- Task: multivariate forecasting, `seq_len=336`, `pred_len=192`, `features=M`.
- Seed and ensemble: seed 2021, 100 raw samples per test query.
- Data discipline: train-only normalization and retrieval memory; train/validation only for selection; train queries exclude self neighbors; test is used only after freeze.
- Point prediction: ensemble mean. Metrics: MSE and MAE.
- Marginal probabilistic metric: empirical sample CRPS.
- Aggregate metric: sum variables per horizon, evaluate quantiles 0.05 to 0.95 with pinball loss, normalized by absolute aggregate targets (`CRPS_SUM`).
- Coverage metric: empirical central 90% interval coverage (`PICP90`).
- Reporting: raw-to-raw only; `sum_scale=1.0`, `residual_scale=1.0`; no post-hoc test-time calibration.
- Gate: R3D point MSE and MAE must be no more than 1% worse than the frozen PatchTST backbone.
- External baseline evidence: D3U/NsDiff four full rows; RATD adapter full ETTm1/Weather plus diagnostic ECL q128/Traffic q32; TEDM four full rows with unresolved paper-eligibility metadata.
