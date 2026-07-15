# ETTm1-336-192 Internal Evidence Chain

Date: 2026-07-11

This report tracks the first dataset-level internal evidence chain for the current R3D-Diff paper line. The internal chain now includes matched full-test Full R3D and no-retrieval evaluations; external MMPD comparison is recorded separately in `r3ddiff_analysis/ettm1_full_r3d_vs_mmpd_result.md`.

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

## Residual Diffusion Without Retrieval

Checkpoint:
`r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_no_retrieval/r3ddiff_v0.pt`

Cached fixed-query run:
`r3ddiff_analysis/ettm1_internal_eval_q512/no_retrieval_diffusion/`

Protocol:
- `prior_mode=zero`, `shrink_alpha=0`, zero retrieval weights, zero retrieval uncertainty
- `max_train_queries=8192`, `epochs=10`
- q512 validation/test queries, 100 samples, 20 sample steps
- Calibration: `sum_decomp`, `sum_scale=1.5`, `residual_scale=0.5`

Training summary:
- Best epoch: 9
- Best val diffusion loss: 0.265635
- 20-sample training-script test CRPS: 0.302664
- 20-sample training-script test CRPS_SUM: 0.602008

| Budget | Samples | Calibration | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| q512 | 100 | sum_scale=1.5, residual_scale=0.5 | 0.315855 | 0.360394 | 0.297285 | 0.550100 | 0.537853 |

Point non-regression against the same q512 backbone subset:
- Base MSE: 0.315848
- No-retrieval sample-mean MSE: 0.315855
- Base MAE: 0.360626
- No-retrieval sample-mean MAE: 0.360394

Comparison against current Full R3D q512 pilot:

| Model | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual Diffusion without Retrieval | 0.315855 | 0.360394 | 0.297285 | 0.550100 | 0.537853 |
| Full R3D | 0.314740 | 0.359577 | 0.279280 | 0.525020 | 0.846032 |

Interpretation:
- No-retrieval residual diffusion is a valid and now measured internal baseline.
- It preserves point prediction on the q512 subset, but its probability calibration is weaker than Full R3D.
- Full R3D improves over no-retrieval by about 6.1% on CRPS and 4.6% on CRPS_SUM in this fixed-query pilot.
- The remaining caveat is that both rows are fixed-query pilots, not full-test paper-level results.

## q2048 Fixed-Query Confirmation

Full R3D cached/scored run:
`r3ddiff_analysis/ettm1_internal_eval_q2048/current_full_r3d/`

No-retrieval cached/scored run:
`r3ddiff_analysis/ettm1_internal_eval_q2048/no_retrieval_diffusion/`

Protocol:
- No new training; reused existing Full R3D and no-retrieval checkpoints.
- q2048 validation/test queries, 100 samples, 20 sample steps.
- Calibration: `sum_decomp`, fixed/selected `sum_scale=1.5`, `residual_scale=0.5`.

| Model | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual Diffusion without Retrieval | 0.327849 | 0.366589 | 0.303180 | 0.564357 | 0.533890 |
| Full R3D | 0.327556 | 0.366042 | 0.284419 | 0.536068 | 0.838318 |

Interpretation:
- The q2048 result confirms the q512 ETTm1 evidence.
- Full R3D improves CRPS by about 6.19% and CRPS_SUM by about 5.01% relative to no-retrieval residual diffusion.
- Full R3D also preserves the sample mean and substantially improves PICP90.
- This is stronger fixed-query evidence, but still not full-test paper-level evidence.

## Evidence Chain Decision

Current status for the ETTm1 internal chain:

| Component | Status | Evidence |
| --- | --- | --- |
| PatchTST backbone | Done | residual memory and q512 base metrics |
| Naive retrieval | Done | harmful on in-sample and OOF banks |
| Oracle retrieval | Done for top-k audit | does not beat base in OOF audit |
| Conservative shrink prior | Partial | tiny stable improvement in existing prior sweep |
| Residual diffusion without retrieval | Done | q512, q2048, and full-test 100-sample evaluations done |
| Full R3D | Done | q512, q2048, and full-test 100-sample evaluations done |
| q2048 fixed-query confirmation | Done | Full R3D beats no-retrieval on CRPS and CRPS_SUM |
| Full-test confirmation | Done | 11329 rows, 100 samples, 20 steps; Full R3D beats no-retrieval on CRPS and CRPS_SUM |
| Matched local D3U | Done | 11329 rows, 100 samples, 20 DPM-Solver steps; R3D wins CRPS_SUM and loses CRPS |
| Learned reliability | Not core | OOF audit does not support promoting gate as central contribution |

Recommendation:
- Continue the main line.
- Keep learned reliability as ablation/negative result unless stronger non-oracle reliability evidence appears.
- Treat the ETTm1 internal ablation as complete: PatchTST, naive retrieval, oracle top-k retrieval, no-retrieval diffusion, and Full R3D are all measured.
- Full-test Full R3D improves over no-retrieval by 6.20% on sample CRPS and 5.11% on D3U-style CRPS_SUM, while preserving point metrics.
- Against MMPD, R3D wins only narrowly on CRPS_SUM (`0.542630` vs `0.546865`) and loses on CRPS and point metrics. ETTm1 therefore supports the mechanism but is not a clean external-baseline win.
- Against matched local D3U, R3D wins CRPS_SUM (`0.542630` vs `0.572685`) and point metrics, but loses sample CRPS (`0.286004` vs `0.278857`). This adds one formal win and one formal loss.
