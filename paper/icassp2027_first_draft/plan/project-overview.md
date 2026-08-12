# Project Overview

- Target: IEEE ICASSP 2027 regular paper, first complete English draft.
- Title: *R3D-Diff: Reliability-Aware Residual Retrieval Diffusion for Multivariate Probabilistic Forecasting*.
- Central claim: Retrieved residuals are uncertain evidence. Reliability-aware shrinkage and uncertainty conditioning improve channel-aggregated probabilistic forecasts while preserving point accuracy.
- Scope: ETTm1, Weather, Electricity (ECL), and Traffic; multivariate 336-input/192-horizon forecasting; seed 2021; 100 raw samples per query.
- Evidence boundary: completed entries support ranking claims. TEDM is displayed as a protocol-aligned reproduction with a dagger disclosing the ECL/Traffic extensions. RATD's available ETTm1/Weather/ECL adapter values are displayed; the temporary ECL value retains a source-only replacement blocker, and Traffic remains `TBD` until a completed run replaces the placeholders.
- Author metadata: placeholders only; authors must fill names, affiliations, funding, and conflict disclosures.
- Template status: the ICASSP 2027 site currently states a four-page technical limit plus an optional references-only fifth page, but its template link does not expose a distinct 2027 author kit. This draft therefore uses the installed IEEEtran conference class provisionally and must be revalidated when the official kit is available.

## Locked story

1. Naive nearest-history residual transfer is unsafe: the ETTm1 leakage-safe OOF diagnostic raises test MSE from 0.326715 to 0.622349, and the similarity/consistency relationship changes from positive validation correlation to negative test correlation.
2. R3D-Diff treats the retrieved residual as fallible evidence. It computes retrieval disagreement and neighbor concentration, shrinks the retrieved prior, and conditions residual diffusion on both the shrunk prior and uncertainty.
3. Under a common raw-sample scoring protocol, the method ranks first in all four CRPS_SUM columns, second in marginal CRPS on three datasets, and improves all eight MSE/MAE entries over its frozen PatchTST backbone.
