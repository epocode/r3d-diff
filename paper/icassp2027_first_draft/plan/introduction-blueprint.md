# Introduction Blueprint

1. Context: multivariate forecasts need both accurate means and coherent joint uncertainty.
2. Gap: diffusion handles residual uncertainty, but nearest-neighbor residual transfer assumes that history similarity implies future-residual compatibility.
3. Diagnostic tension: leakage-safe OOF evidence shows this implication can reverse on the test distribution.
4. Method thesis: retrieval should be treated as uncertain evidence and shrunk according to disagreement and neighbor concentration before conditioning diffusion.
5. Contributions: diagnosis, method, unified four-dataset evaluation with explicit negative result on marginal CRPS.
