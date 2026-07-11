# ECL-336-192 Internal Evidence Chain

Date: 2026-07-11

This report records a focused fixed-query check for whether the Weather common-scale repair transfers to Electricity/ECL. It is not a full-test paper-level main table.

## Protocol Status

- Dataset: Electricity/ECL
- `seq_len`: 336
- `pred_len`: 192
- Backbone: PatchTST
- Fixed-query pilot budget: 512 test queries
- Probabilistic samples: 100
- Sample steps: 20
- Metrics: MSE, MAE, sample CRPS, D3U-style CRPS_SUM

## Existing q512 Full R3D Result

Cached/scored run:
`r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/`

Protocol:
- q512 validation/test queries, 100 samples, 20 sample steps
- Existing validation-selected calibration: `sum_scale=2.0`, `residual_scale=0.25`

| Setting | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing q512 Full R3D | 0.147600 | 0.241142 | 0.187019 | 0.127031 | 0.713171 | 0.190437 |

Interpretation:
- ECL q512 is already strong under the existing validation-selected common-scale setting.
- Unlike Weather, the selected common component is large (`sum_scale=2.0`), suggesting the joint/sum distribution needs stronger shared variation.

## Weather-Style Common-Scale Transfer Check

Scored output:
`r3ddiff_analysis/ECL_internal_eval_q512/full_r3d_common_scale_repair_sum0.5_test_only/`

Protocol:
- No new training and no new sampling; this re-scores the existing q512 ECL 100-sample cache.
- Fixed transfer point from Weather repair: `sum_scale=0.5`, `residual_scale=0.25`.
- Test-only scoring: validation merged cache is 23GB, so this check streams the existing 512 test part files with `tools/score_cached_r3ddiff_single_scale.py --prefer_parts --test_only`.

| Setting | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing q512 Full R3D | 0.147600 | 0.241142 | 0.187019 | 0.127031 | 0.713171 | 0.190437 |
| Weather-style `sum_scale=0.5` | 0.147600 | 0.241142 | 0.188924 | 0.145090 | 0.677669 | 0.184288 |

Interpretation:
- The Weather common-scale repair does not transfer to ECL.
- Lowering `sum_scale` from 2.0 to 0.5 worsens both CRPS and CRPS_SUM on the ECL q512 test subset.
- This gives a useful boundary condition: common-scale calibration is dataset-dependent, not a universal "lower common variation" rule.
- The broader R3D line still holds: per-dataset validation should choose the channel-common scale rather than using a fixed global value.

## Residual Diffusion Without Retrieval

Checkpoint:
`r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_no_retrieval/r3ddiff_v0.pt`

Cached fixed-query run:
`r3ddiff_analysis/ECL_internal_eval_q512/no_retrieval_diffusion/`

Scored outputs:

- `r3ddiff_analysis/ECL_internal_eval_q512/no_retrieval_diffusion_sum1.0/`
- `r3ddiff_analysis/ECL_internal_eval_q512/no_retrieval_diffusion_sum1.5/`

Protocol:
- `prior_mode=zero`, `shrink_alpha=0`, zero retrieval uncertainty, zero common head.
- `max_train_queries=8192`, `epochs=10`.
- q512 validation/test queries, 100 samples, 20 sample steps.
- The original combined train+calibration command timed out after training and sample cache generation, so final q512 metrics were computed from the completed part caches with `tools/score_cached_r3ddiff_single_scale.py --prefer_parts`.

Training summary:
- Best epoch: 9
- Best val diffusion loss: 0.744419
- 20-sample training-script test CRPS: 0.203979
- 20-sample training-script test CRPS_SUM: 0.139084

| Setting | Sum Scale | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No-retrieval residual diffusion | 1.0 | 0.153297 | 0.247084 | 0.191994 | 0.137703 | 0.767055 | 0.218731 |
| No-retrieval residual diffusion | 1.5 | 0.153297 | 0.247084 | 0.191800 | 0.131613 | 0.772263 | 0.221658 |

Validation also selected `sum_scale=1.5` over `1.0` for both CRPS and CRPS_SUM:

- `sum_scale=1.0`: val CRPS `0.172069`, val CRPS_SUM `0.114155`
- `sum_scale=1.5`: val CRPS `0.171959`, val CRPS_SUM `0.109144`

Comparison against current Full R3D q512:

| Model | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| No-retrieval residual diffusion | 0.153297 | 0.247084 | 0.191800 | 0.131613 | 0.772263 |
| Full R3D original | 0.147600 | 0.241142 | 0.187019 | 0.127031 | 0.713171 |

Interpretation:
- ECL now matches ETTm1 and Weather in having a no-retrieval internal baseline.
- Full R3D beats no-retrieval on MSE, MAE, CRPS, and CRPS_SUM in the q512 pilot.
- Unlike Weather, ECL benefits from a stronger channel-common component, and no-retrieval does not close the gap.
- This strengthens the cross-dataset claim that residual retrieval plus dataset-specific common-scale calibration matters beyond residual diffusion alone.

## Decision

Current ECL internal-chain status:

| Component | Status | Evidence |
| --- | --- | --- |
| Full R3D q512 | Done | existing q512, 100-sample fixed-query pilot |
| Residual diffusion without retrieval | Done | q512, 100-sample fixed-query pilot |
| Weather common-scale transfer | Negative | `sum_scale=0.5` hurts CRPS and CRPS_SUM |
| Full-test evidence | Missing | q512 remains fixed-query evidence |

Recommendation:
- Continue, not Restart.
- Do not port Weather's lowered common-scale setting blindly.
- Treat common-scale as a validation-selected dataset-specific calibration parameter.
- Keep Full R3D ahead of no-retrieval on ECL in the internal comparison matrix.
- Cross-dataset interpretation is summarized in `r3ddiff_analysis/cross_dataset_common_scale_evidence.md`.
- The next single highest-value task is protocol-level consolidation before any Traffic full sampling or external baseline sweep.
