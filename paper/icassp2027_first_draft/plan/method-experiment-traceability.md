# Method–Experiment Traceability

| Method component | Test | Evidence status |
| --- | --- | --- |
| Residual diffusion | No-retrieval residual diffusion | Full on ETTm1, Weather, Traffic; ECL q2048 diagnostic |
| Retrieval prior | Naive retrieval diagnostic | ETTm1 only; shows harm without reliability modulation |
| Reliability shrinkage and uncertainty conditioning | Full R3D-Diff | Four complete raw tests |
| Point preservation | PatchTST backbone vs ensemble mean | Four datasets |
| External probability performance | D3U and NsDiff | Four complete raw tests each |
| Risk motivation for reliability | Squared-risk derivation under explicit second-moment and orthogonality assumptions | Theoretical prototype only; no optimality claim for the exponential proxy |
| Finite-ensemble location control | Prior-centering identity: ensemble mean equals backbone plus reliability prior | Exact sampler property; the all-eight point improvement remains empirical |
| Retrieval-diffusion comparison | RATD adapter | Current ETTm1/Weather/ECL values; Traffic pending |
| Additional diffusion comparison | TEDM | Protocol-aligned reproduction; ECL/Traffic are disclosed extensions beyond the original report |
| Disagreement factor $u$ | Weather only-$u$ versus Full and only-$c$ | Pending retraining |
| Concentration factor $c$ | Weather only-$c$ versus Full and only-$u$ | Pending retraining |
| Adaptive shrinkage granularity | Weather query-adaptive versus element-adaptive; ETTm1 global-to-element bridge | Pending retraining |
| Retrieval without reliability | No-adaptive and unshrunk-retrieval controls | Pending retraining; distinct from existing No-Retrieval |
| Full joint/dependence behavior | Energy Score, Variogram Score, and covariance/correlation recovery from raw ensembles | Pending cached-sample rescoring; current CRPS_SUM claim is projection-specific |
| Calibration and sharpness | Coverage curve, interval width, WIS, and validation-only equal-budget recalibration | Pending cached-sample rescoring |
| Test-window uncertainty | Paired moving-block bootstrap over ordered test windows if requested | Optional cached-score analysis; not a training-run variance claim |
| Efficiency | Traffic retrieval/indexing, inference latency, GPU memory, and host RSS versus No-Retrieval | Pending profiling |
| Hyperparameter robustness | Weather validation-only one-factor-at-a-time $K,T,\tau,\lambda$ study | Pending retraining/validation; not a test-selection tool |
