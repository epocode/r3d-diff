# Evidence Map

| Claim | Evidence | Allowed wording |
| --- | --- | --- |
| Naive retrieval can fail under distribution shift | ETTm1 OOF diagnostic: MSE 0.326715 to 0.622349; Spearman 0.433 validation to -0.125 test | Diagnostic, not universal proof |
| Point accuracy is preserved | Four R3D rows vs frozen PatchTST backbone, all within 1% MSE/MAE | “passes the 1% non-regression gate on all four datasets” |
| Aggregate probabilistic accuracy improves over D3U | CRPS_SUM R3D/D3U: 0.544465/0.572685, 0.272356/0.283381, 0.138549/0.142378, 0.155666/0.171845 | “improves CRPS_SUM on all four datasets” |
| R3D is not best on marginal CRPS | R3D marginal CRPS exceeds D3U on all four rows | State explicitly; no average-SOTA claim |
| Retrieval helps over no-retrieval | Full eligible rows: ETTm1 and Weather win CRPS/CRPS_SUM; Traffic wins CRPS_SUM but loses CRPS; ECL only q2048 diagnostic | Separate full and diagnostic evidence |
| Calibration is imperfect | Raw PICP90 varies substantially (R3D: 0.876, 0.768, 0.980, 0.963) | “coverage remains uneven”; no nominal calibration claim |
| RATD adapter coverage | Full ETTm1: 0.663130/1.092705; full Weather: 0.363488/0.613178; ECL q128 and Traffic q32 are diagnostics | Compare only the two full rows; label adapter and diagnostics |
| TEDM contextual coverage | Full CRPS/CRPS_SUM: ETTm1 0.762802/0.818432, Weather 0.655855/0.376276, ECL 0.704762/0.770817, Traffic 0.671996/0.819268 | Display with unresolved-eligibility marker; no formal denominator claim |

## Literature evidence

- DDPM: Ho et al., NeurIPS 2020.
- Probabilistic time-series diffusion: TimeGrad (Rasul et al., ICML 2021), D3U (Li et al., ICLR 2025), NsDiff (Ye et al., arXiv 2025), TEDM (Carrillo et al., ICLR 2026).
- Deterministic backbone: PatchTST (Nie et al., ICLR 2023).
- Retrieval point baseline: RAFT (Han et al., ICML 2025).
- Proper scoring: Gneiting and Raftery, JASA 2007.
