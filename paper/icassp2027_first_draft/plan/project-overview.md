# Project Overview

- Target: IEEE ICASSP 2027 regular paper, first complete English draft.
- Title: *R3D-Diff: Reliability-Constrained Residual Retrieval Diffusion for Multivariate Probabilistic Forecasting*.
- Central claim: Retrieved residuals are uncertain evidence. Reliability-aware shrinkage and uncertainty conditioning improve channel-aggregated probabilistic forecasts while preserving point accuracy.
- Scope: ETTm1, Weather, Electricity (ECL), and Traffic; multivariate 336-input/192-horizon forecasting; seed 2021; 100 raw samples per query.
- Evidence boundary: only repository rows with complete raw test coverage and frozen comparison eligibility enter formal comparison claims. TEDM's four complete rows are displayed with an unresolved-eligibility marker; RATD's full ETTm1/Weather adapter rows are displayed, while its ECL/Traffic fixed-query diagnostics are separated and excluded from ranking claims.
- Author metadata: placeholders only; authors must fill names, affiliations, funding, and conflict disclosures.
- Template status: the ICASSP 2027 site currently states a four-page technical limit plus an optional references-only fifth page, but its template link does not expose a distinct 2027 author kit. This draft therefore uses the installed IEEEtran conference class provisionally and must be revalidated when the official kit is available.

## Locked story

1. Naive nearest-history residual transfer is unsafe: the ETTm1 leakage-safe OOF diagnostic raises test MSE from 0.326715 to 0.622349, and the similarity/consistency relationship changes from positive validation correlation to negative test correlation.
2. R3D-Diff treats the retrieved residual as fallible evidence. It computes retrieval disagreement and neighbor concentration, shrinks the retrieved prior, and conditions residual diffusion on both the shrunk prior and uncertainty.
3. Under a unified raw-to-raw protocol, the method passes the 1% point non-regression gate on all four datasets and improves D3U CRPS_SUM on all four datasets, while not claiming superiority on marginal CRPS.
