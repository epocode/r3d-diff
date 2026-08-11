# Method–Experiment Traceability

| Method component | Test | Evidence status |
| --- | --- | --- |
| Residual diffusion | No-retrieval residual diffusion | Full on ETTm1, Weather, Traffic; ECL q2048 diagnostic |
| Retrieval prior | Naive retrieval diagnostic | ETTm1 only; shows harm without reliability constraint |
| Reliability shrinkage and uncertainty conditioning | Full R3D-Diff | Four complete raw tests |
| Point preservation | PatchTST backbone vs ensemble mean | Four datasets |
| External probability performance | D3U and NsDiff | Four complete raw tests each |
| Risk motivation for reliability | Squared-risk derivation under explicit second-moment and orthogonality assumptions | Theoretical prototype only; no optimality claim for the exponential proxy |
| Finite-ensemble location control | Prior-centering identity: ensemble mean equals backbone plus reliability prior | Exact sampler property; 1% point non-regression remains empirical |
| Retrieval-diffusion comparison | RATD adapter | Full ETTm1/Weather; ECL q128 and Traffic q32 diagnostics |
| Additional diffusion comparison | TEDM | Four full raw tests; paper-eligibility metadata unresolved |
