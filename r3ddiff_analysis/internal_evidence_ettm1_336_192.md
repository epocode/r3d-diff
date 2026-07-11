# ETTm1-336-192 Internal Evidence Chain

Date: 2026-07-11

This report tracks the first dataset-level internal evidence chain for the current R3D-Diff paper line. It is not a full-test paper-level main table.

## Protocol Status

- Dataset: ETTm1
- `seq_len`: 336
- `pred_len`: 192
- Backbone: PatchTST
- Primary fixed-query pilot budget used here: 512 validation/test queries
- Probabilistic samples for current Full R3D pilot: 100
- Sample steps: 20
- Metrics: MSE, MAE, sample CRPS, D3U-style CRPS_SUM

## Backbone And Residual Bank

| Item | MSE | MAE / abs residual mean | residual std | Status |
| --- | ---: | ---: | ---: | --- |
| In-sample train residual bank | 0.267287 | 0.357003 | 0.516972 | optimistic train residuals |
| OOF train residual bank | 0.301391 | 0.374546 | 0.548987 | preferred residual-bank audit baseline |
| Val query backbone | 0.486566 | 0.468531 | 0.697499 | full-train query memory |
| Test query backbone | 0.330884 | 0.368625 | 0.575214 | full-train query memory |

Interpretation: the original train residual bank is optimistic. OOF residuals are wider and more realistic.

## Harmful Retrieval Audit

| Bank | Query | Base MSE | Naive retrieval MSE | Similarity prior MSE | Oracle best MSE | Spearman |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| in-sample | val | 0.466412 | 0.690909 | 0.691318 | 0.697361 | 0.403445 |
| in-sample | test | 0.326715 | 0.572336 | 0.572719 | 0.593031 | -0.115545 |
| OOF | val | 0.466412 | 0.721383 | 0.721840 | 0.727000 | 0.433117 |
| OOF | test | 0.326715 | 0.622349 | 0.622737 | 0.643169 | -0.125386 |

Interpretation:
- Naive residual retrieval is harmful on both validation and test.
- Harm is stronger with the OOF bank than with the in-sample bank.
- Oracle best among retrieved top-k still does not beat the zero-residual/base predictor in this audit.
- History similarity versus residual consistency is split-unstable: positive on validation, negative on test.

## Conservative Shrink Prior

Existing prior sweep on in-sample train bank:

| Setting | Val base MSE | Val prior MSE | Test base MSE | Test prior MSE | Comment |
| --- | ---: | ---: | ---: | ---: | --- |
| top_k=5, temp=0.15, shrink=0.02 | 0.416818 | 0.416595 | 0.299711 | 0.299044 | tiny but stable improvement |

Interpretation: shrinked residual prior can avoid most naive-retrieval harm, but the gain is small. This supports a conservative prior rather than a high-trust retrieval prior.

## Current Full R3D Fixed-Query Pilot

Current checkpoint:
`r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_ddpm_calibrated/r3ddiff_v0.pt`

Cached fixed-query run:
`r3ddiff_analysis/ettm1_internal_eval_q512/current_full_r3d/`

Scored output:
`r3ddiff_analysis/ettm1_internal_eval_q512/current_full_r3d_narrow_score/sum_decomp_crps/`

| Budget | Samples | Calibration | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| q512 | 100 | sum_scale=1.5, residual_scale=0.5 | 0.314740 | 0.359577 | 0.279280 | 0.525020 | 0.846032 |

Point non-regression against this q512 backbone subset:
- Base MSE: 0.315848
- Full R3D sample-mean MSE: 0.314740
- Base MAE: 0.360626
- Full R3D sample-mean MAE: 0.359577

Interpretation:
- Current Full R3D does not degrade point prediction on this q512 pilot subset.
- CRPS_SUM is far better than older 20-sample ETTm1 runs, but this is still fixed-query evidence, not a full-test result.
- CRPS is promising at 0.279280, but needs fair comparison against D3U/RATD/MMPD/SimDiff under matched protocol.

## Evidence Chain Decision

Current status for the ETTm1 internal chain:

| Component | Status | Evidence |
| --- | --- | --- |
| PatchTST backbone | Done | residual memory and q512 base metrics |
| Naive retrieval | Done | harmful on in-sample and OOF banks |
| Oracle retrieval | Done for top-k audit | does not beat base in OOF audit |
| Conservative shrink prior | Partial | tiny stable improvement in existing prior sweep |
| Residual diffusion without retrieval | Missing | needs no-retrieval diffusion checkpoint or evaluation |
| Full R3D | Partial | q512, 100-sample fixed-query pilot done |
| Learned reliability | Not core | OOF audit does not support promoting gate as central contribution |

Recommendation:
- Continue the main line.
- Keep learned reliability as ablation/negative result unless stronger non-oracle reliability evidence appears.
- Next highest-value internal experiment is `Residual Diffusion without Retrieval` on ETTm1-336-192, preferably q512/100-sample first, so Full R3D can be compared against a no-retrieval diffusion baseline.
