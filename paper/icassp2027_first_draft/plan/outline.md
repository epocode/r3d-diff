# Paper Outline

1. Abstract
   - Problem, reliability-aware retrieval, common protocol, and verified four-dataset ranks.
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
   - Probability results: D3U, NsDiff, available RATD adapter values, protocol-extension-marked TEDM rows, and R3D-Diff; RATD Traffic remains `TBD`; bold/underline denote first/second place.
   - Point preservation and complete RAFT/SimDiff/SARAF point-only baselines.
   - Mechanism evidence and one projection-specific interpretation boundary.
5. Conclusion
   - Reliability-aware evidence use; four aggregate-score wins, three marginal second places, and eight backbone point improvements.
