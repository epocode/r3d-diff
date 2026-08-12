# Evidence Map

| Claim | Evidence | Allowed wording |
| --- | --- | --- |
| Naive retrieval can fail under distribution shift | ETTm1 OOF diagnostic: MSE 0.326715 to 0.622349; Spearman 0.433 validation to -0.125 test | Diagnostic, not universal proof |
| Point accuracy improves over the deterministic anchor | Four R3D rows vs frozen PatchTST backbone; R3D is lower in all eight MSE/MAE entries | “improves all eight MSE/MAE entries over the frozen PatchTST backbone” |
| Aggregate probabilistic accuracy improves over D3U | CRPS_SUM R3D/D3U: 0.544465/0.572685, 0.272356/0.283381, 0.138549/0.142378, 0.155666/0.171845 | “improves CRPS_SUM on all four datasets” |
| Marginal CRPS ranking is competitive but not uniformly best | D3U is lower on all four rows; R3D is second on ETTm1, Weather, and Traffic | State the three second-place ranks; no average-SOTA claim |
| Retrieval helps over no-retrieval | Full eligible rows: ETTm1 and Weather win CRPS/CRPS_SUM; Traffic wins CRPS_SUM but loses CRPS; ECL only q2048 diagnostic | Separate full and diagnostic evidence |
| Raw coverage varies | R3D PICP90: 0.876, 0.768, 0.980, 0.963 | Report the four values once and state that no post-hoc calibration is used |
| RATD adapter coverage | ETTm1: 0.663130/1.092705; Weather: 0.363488/0.613178; temporary ECL value: 0.342693/0.287401; Traffic pending | Display the three available values, keep the source-only ECL replacement blocker, and use no estimated Traffic value |
| TEDM contextual coverage | CRPS/CRPS_SUM: ETTm1 0.762802/0.818432, Weather 0.655855/0.376276, ECL 0.704762/0.770817, Traffic 0.671996/0.819268 | Display as a protocol-aligned reproduction; dagger-disclose that ECL/Traffic extend the original report |

## Literature evidence

- DDPM: Ho et al., NeurIPS 2020.
- Probabilistic time-series diffusion: TimeGrad (Rasul et al., ICML 2021), D3U (Li et al., ICLR 2025), NsDiff (Ye et al., arXiv 2025), TEDM (Carrillo et al., ICLR 2026).
- Deterministic backbone: PatchTST (Nie et al., ICLR 2023).
- Point baselines: RAFT (Han et al., ICML 2025), SimDiff (Ding et al., arXiv 2025), and SARAF (Zhou et al., arXiv 2026).
- Proper scoring: Gneiting and Raftery, JASA 2007.
