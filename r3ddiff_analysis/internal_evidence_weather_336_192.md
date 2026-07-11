# Weather-336-192 Internal Evidence Chain

Date: 2026-07-11

This report tracks the first non-ETT fixed-query internal ablation for the current R3D-Diff paper line. It is not a full-test paper-level main table.

## Protocol Status

- Dataset: Weather
- `seq_len`: 336
- `pred_len`: 192
- Backbone: PatchTST
- Fixed-query pilot budget: 512 validation/test queries
- Probabilistic samples: 100
- Sample steps: 20
- Metrics: MSE, MAE, sample CRPS, D3U-style CRPS_SUM

## Existing Full R3D Fixed-Query Pilot

Checkpoint:
`r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5/r3ddiff_v0.pt`

Cached/scored run:
`r3ddiff_analysis/frozen_eval_192_q512/weather_336_192_best_full/`

Protocol:
- `prior_mode=similarity`, `shrink_alpha=0.08`, `prior_shrink_mode=global`
- `common_noise_sample=0.25`, `joint_uncert_weight=1.0`, `common_head_scale=0.5`
- q512 validation/test queries, 100 samples, 20 sample steps
- Calibration: `sum_decomp`, selected `sum_scale=1.0`, `residual_scale=0.5`

| Budget | Samples | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q512 | 100 | 0.203347 | 0.247111 | 0.218038 | 0.320654 | 0.901550 | 0.447733 |

Point non-regression against this q512 backbone subset:
- Base MSE: 0.204244
- Full R3D sample-mean MSE: 0.203347
- Base MAE: 0.247206
- Full R3D sample-mean MAE: 0.247111

## Residual Diffusion Without Retrieval

Checkpoint:
`r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_no_retrieval/r3ddiff_v0.pt`

Cached fixed-query run:
`r3ddiff_analysis/weather_internal_eval_q512/no_retrieval_diffusion/`

Scored output:
`r3ddiff_analysis/weather_internal_eval_q512/no_retrieval_diffusion_narrow_score/sum_decomp_crps/`

Protocol:
- `prior_mode=zero`, `shrink_alpha=0`, zero retrieval weights, zero retrieval uncertainty
- `max_train_queries=8192`, `epochs=10`
- q512 validation/test queries, 100 samples, 20 sample steps
- Calibration: `sum_decomp`, selected `sum_scale=1.5`, `residual_scale=0.5`
- The initial `calibrate_r3ddiff_all.py` scoring was stopped after caches were complete because CPU scoring was slow; final metrics were computed from cached samples with `tools/score_cached_r3ddiff_samples.py`.

Training summary:
- Best epoch: 10
- Best val diffusion loss: 0.090763
- 20-sample training-script test CRPS: 0.213870
- 20-sample training-script test CRPS_SUM: 0.309292

| Budget | Samples | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q512 | 100 | 0.204051 | 0.252799 | 0.223632 | 0.305520 | 0.401139 | 0.070370 |

Point behavior against the same q512 backbone subset:
- Base MSE: 0.204244
- No-retrieval sample-mean MSE: 0.204051
- Base MAE: 0.247206
- No-retrieval sample-mean MAE: 0.252799

## Comparison

| Model | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual Diffusion without Retrieval | 0.204051 | 0.252799 | 0.223632 | 0.305520 | 0.401139 | 0.070370 |
| Full R3D | 0.203347 | 0.247111 | 0.218038 | 0.320654 | 0.901550 | 0.447733 |

Interpretation:
- On Weather q512, Full R3D improves single-variable CRPS by about 2.5% relative to no-retrieval residual diffusion.
- Full R3D strongly improves PICP90 and sample diversity, while no-retrieval diffusion is under-dispersed.
- Unlike ETTm1, no-retrieval has slightly better D3U-style CRPS_SUM in this q512 pilot. This suggests the current retrieval/noise setting may over-inject cross-channel common variation on Weather.
- The result supports continuing the main line, but Weather needs a local CRPS_SUM repair: keep retrieval for marginal calibration, while tuning common noise/channel coupling for joint calibration.
- This is still fixed-query evidence, not a full-test paper-level result.

## Full R3D Common-Scale Repair

Cached source:
`r3ddiff_analysis/frozen_eval_192_q512/weather_336_192_best_full/`

Scored output:
`r3ddiff_analysis/weather_internal_eval_q512/full_r3d_common_scale_repair/`

Protocol:
- No new training and no new sampling; this re-scores the existing q512 Full R3D 100-sample cache.
- `residual_scale=0.5`
- `sum_scale in {0.0, 0.25, 0.5, 0.75, 1.0}`
- Metrics computed with `tools/score_cached_r3ddiff_samples.py`.

| Selection | Sum Scale | Test MSE | Test MAE | Test CRPS | Test CRPS_SUM | PICP90 | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Full R3D q512 | 1.0 | 0.203347 | 0.247111 | 0.218038 | 0.320654 | 0.901550 | 0.447733 |
| CRPS-selected repair | 0.0 | 0.203347 | 0.247111 | 0.211653 | 0.356545 | 0.863406 | 0.372616 |
| CRPS_SUM-selected repair | 0.5 | 0.203347 | 0.247111 | 0.214441 | 0.281812 | 0.871640 | 0.390114 |

Interpretation:
- Reducing the channel-common component repairs Weather without changing the sample mean.
- The CRPS_SUM-selected repair improves both CRPS and CRPS_SUM relative to the original Full R3D q512 calibration.
- This directly supports the diagnosis that Weather's problem was over-strong common/channel coupling, not retrieval itself.
- The q512 repaired Full R3D now beats no-retrieval on both CRPS and CRPS_SUM while keeping much better PICP90.

## Decision

Current Weather internal-chain status:

| Component | Status | Evidence |
| --- | --- | --- |
| PatchTST backbone | Done | residual memory and q512 base metrics |
| Full R3D | Done for q512 pilot | q512, 100-sample fixed-query pilot done |
| Residual diffusion without retrieval | Done for q512 pilot | q512, 100-sample fixed-query pilot done |
| Retrieval contribution | Supported after repair | helps CRPS and coverage; common-scale repair also beats no-retrieval CRPS_SUM |
| Full-test evidence | Missing | prior full-test attempt timed out before complete test metrics |

Recommendation:
- Continue, not Restart.
- Treat Weather as a solved q512 repair case for post-hoc common-scale calibration, but not yet as full-test evidence.
- The next single highest-value task is to apply the same common-scale repair to the existing Weather q2048 cache for stronger fixed-query evidence.
