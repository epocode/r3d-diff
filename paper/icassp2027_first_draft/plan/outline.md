# Paper Outline

1. Abstract
   - Problem, reliability-constrained retrieval, protocol, four-dataset result, limitation.
2. Introduction
   - Probabilistic multivariate forecasting and residual diffusion.
   - Retrieval opportunity and transferability failure.
   - R3D-Diff idea and three contributions.
3. Method
   - Model overview figure and training/inference data flow.
   - Backbone residual formulation.
   - Leakage-safe retrieval bank and soft nearest-neighbor prior.
   - Disagreement/concentration reliability and shrinkage.
   - Conditional residual DDPM objective and sampling.
4. Experiments
   - Datasets, 336/192 protocol, raw 100-sample metrics.
   - Probability results: D3U, NsDiff, complete RATD adapter rows, eligibility-marked TEDM rows, and R3D-Diff; fixed-query RATD diagnostics remain separate.
   - Point preservation and selected point-only baselines.
   - Mechanism evidence and honest limitations.
5. Conclusion
   - Reliability-constrained evidence use; channel-aggregate gains; calibration and coverage follow-up.
