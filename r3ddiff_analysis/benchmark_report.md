# R3D-Diff Benchmark Report

This report aligns current R3D-Diff results with RATD and MMPD paper targets.

Diagnostic, smoke, channel-subset, fixed-query audit, and budget-limited runs are excluded from the main target tables by default.
Fixed-query and budget-limited audit runs are listed separately because they are useful evidence but not full protocol results.

## MMPD Horizon Targets
| Dataset | Horizon | Best run | MSE | Target MSE | MSE gap | MSE win | CRPS | Target CRPS | CRPS gap | CRPS win |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | 96 | ETTm1_96_96_R3DDiff_v0_similarity_priorinit_t20 | 0.3431 | 0.3450 | -0.0019 | yes | 0.3165 | 0.2550 | 0.0615 | no |
| ETTm1 | 192 | ETTm1_336_192_PatchTST_R3DDiff_ddpm_calibrated | 0.3276 | 0.3550 | -0.0274 | yes | 0.2960 | 0.2590 | 0.0370 | no |
| ETTm1 | 336 |  |  | 0.4090 |  |  |  | 0.2850 |  |  |
| ETTm1 | 720 |  |  | 0.4450 |  |  |  | 0.3100 |  |  |

## MMPD Average Targets
| Dataset | Best run | MSE | Target MSE | MSE gap | MSE win | CRPS | Target CRPS | CRPS gap | CRPS win |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | ETTm1_336_192_PatchTST_R3DDiff_ddpm_calibrated | 0.3276 | 0.3370 | -0.0094 | yes | 0.2960 | 0.2700 | 0.0260 | no |
| Weather | weather_336_192_sampling_sweep_best_calibrated/sum_decomp_crps | 0.2033 | 0.2290 | -0.0257 | yes | 0.2108 | 0.1990 | 0.0118 | no |
| Traffic | traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10_calibrated/sum_decomp_crps | 0.3596 | 0.4090 | -0.0494 | yes | 0.2868 | 0.2020 | 0.0848 | no |
| Electricity | ECL_336_192_prior_center_a0.45_tau1.5_uncert_tight_calibrated/sum_decomp_crps | 0.1466 | 0.1640 | -0.0174 | yes | 0.2002 | 0.1910 | 0.0092 | no |

## RATD Average Targets
| Dataset | Best run | MSE | Target MSE | MSE gap | MSE win | MAE | Target MAE | MAE gap | MAE win | CRPS | Target CRPS | CRPS gap | CRPS win |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exchange |  |  | 0.0130 |  |  |  | 0.0730 |  |  |  | 0.3390 |  |  |
| Weather | weather_336_192_sampling_sweep_best_calibrated/sum_decomp_crps | 0.2033 | 0.2810 | -0.0777 | yes | 0.2471 | 0.2930 | -0.0459 | yes | 0.2108 | 0.3010 | -0.0902 | yes |
| Electricity | ECL_336_192_prior_center_a0.45_tau1.5_uncert_tight_calibrated/sum_decomp_crps | 0.1466 | 0.1510 | -0.0044 | yes | 0.2420 | 0.2460 | -0.0040 | yes | 0.2002 | 0.3730 | -0.1728 | yes |
| Wind |  |  | 0.7840 |  |  |  | 0.5790 |  |  |  | 0.6730 |  |  |

## Fixed-Query Audit Results
| Dataset | Horizon | Run | MSE | MAE | CRPS | CRPS_SUM | PICP90 | Metric |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Electricity | 192 | frozen_eval_192_q512/ECL_336_192_best_full/sum_decomp_crps | 0.1476 | 0.2411 | 0.1870 | 0.1270 | 0.7132 | crps |
| Electricity | 192 | frozen_eval_192_q512/ECL_336_192_best_full/sum_decomp_crps_sum | 0.1476 | 0.2411 | 0.1870 | 0.1270 | 0.7132 | crps_sum |
| Electricity | 192 | frozen_eval_192_q128/ECL_336_192_best_full/sum_decomp_crps | 0.1468 | 0.2415 | 0.1872 | 0.1304 | 0.7133 | crps |
| Weather | 192 | frozen_eval_192_q2048/weather_336_192_best_full/sum_decomp_crps | 0.1971 | 0.2431 | 0.2148 | 0.3072 | 0.9065 | crps |
| Weather | 192 | frozen_eval_192_q2048/weather_336_192_best_full/sum_decomp_crps_sum | 0.1971 | 0.2431 | 0.2148 | 0.3072 | 0.9065 | crps_sum |
| Weather | 192 | frozen_eval_192_q512/weather_336_192_best_full/sum_decomp_crps | 0.2033 | 0.2471 | 0.2180 | 0.3207 | 0.9016 | crps |
| Weather | 192 | frozen_eval_192_q512/weather_336_192_best_full/sum_decomp_crps_sum | 0.2033 | 0.2471 | 0.2180 | 0.3207 | 0.9016 | crps_sum |
| Weather | 192 | frozen_eval_192_q512/weather_336_192_best_full_chunked_check/sum_decomp_crps | 0.2033 | 0.2471 | 0.2180 | 0.3207 | 0.9016 | crps |
| Weather | 192 | frozen_eval_192_q512/weather_336_192_best_full_chunked_check/sum_decomp_crps_sum | 0.2033 | 0.2471 | 0.2180 | 0.3207 | 0.9016 | crps_sum |
| Weather | 192 | full_budget_eval_192_smoke/weather_336_192_best_full/sum_decomp_crps | 0.2669 | 0.3009 | 0.2945 | 0.5439 | 0.4806 | crps |
| Weather | 192 | full_budget_eval_192_smoke/weather_336_192_best_full/retrieval_blend_crps | 0.2669 | 0.3009 | 0.3009 | 0.6184 | 0.0000 | crps |
| Weather | 192 | full_budget_eval_192_smoke/weather_336_192_best_full/retrieval_blend_crps_sum | 0.2669 | 0.3009 | 0.3518 | 0.5210 | 0.6256 | crps_sum |

## Budget-Limited Calibration Results
| Dataset | Horizon | Run | MSE | MAE | CRPS | CRPS_SUM | PICP90 | Metric |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Electricity | 192 | ECL_336_192_element_adaptive_power2_q128_s8_calibrated/sum_decomp_crps | 0.1468 | 0.2415 | 0.1935 | 0.1340 | 0.6332 | crps |
| Electricity | 192 | ECL_336_192_element_adaptive_power2_q64_s4_calibrated/sum_decomp_crps | 0.1374 | 0.2363 | 0.1960 | 0.1274 | 0.5270 | crps |
| Electricity | 192 | ECL_336_192_PatchTST_R3DDiff_pc64_e3_q512_metric_split/crps_low_noise/sum_decomp_crps | 0.1503 | 0.2447 | 0.2135 | 0.1500 | 0.7402 | crps |
| Electricity | 192 | ecl_sampler_smoke_q1_s1_step1_nofallback/ECL_336_192_best_full/retrieval_blend_crps | 0.1419 | 0.2368 | 0.2368 | 0.0600 | 0.0000 | crps |
| Electricity | 192 | ecl_sampler_smoke_q1_s1_step1_nofallback/ECL_336_192_best_full/retrieval_blend_crps_sum | 0.1419 | 0.2368 | 0.2368 | 0.0600 | 0.0000 | crps_sum |
| Electricity | 192 | ecl_sampler_smoke_q1_s1_step1_nofallback/ECL_336_192_best_full/sum_decomp_crps | 0.1419 | 0.2368 | 0.2368 | 0.0600 | 0.0000 | crps |
| Electricity | 192 | ecl_sampler_smoke_q1_s1_step1_nofallback/ECL_336_192_best_full/sum_decomp_crps_sum | 0.1419 | 0.2368 | 0.2368 | 0.0600 | 0.0000 | crps_sum |
| Electricity | 192 | ECL_336_192_element_adaptive_power2_q64_s4_calibrated/sum_decomp_crps_sum | 0.1374 | 0.2363 | 0.2394 | 0.1274 | 0.8547 | crps_sum |
| Electricity | 192 | ECL_336_192_element_adaptive_power2_q128_s8_calibrated/sum_decomp_crps_sum | 0.1468 | 0.2415 | 0.2836 | 0.1340 | 0.9629 | crps_sum |
| Electricity | 192 | ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_e3_q512 | 0.1503 | 0.2447 | 0.3481 | 0.1505 | 0.9091 |  |

## Coverage
| Dataset | Horizon | Checkpoint | Memory | R3D result | Needs memory | Needs backbone |
| --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | 96 | yes | no | no | yes | no |
| ETTm1 | 192 | yes | yes | yes | no | no |
| ETTm1 | 336 | yes | no | no | yes | no |
| ETTm1 | 720 | yes | no | no | yes | no |
| Weather | 96 | yes | no | no | yes | no |
| Weather | 192 | yes | yes | yes | no | no |
| Weather | 336 | yes | no | no | yes | no |
| Weather | 720 | yes | no | no | yes | no |
| Traffic | 96 | yes | no | no | yes | no |
| Traffic | 192 | yes | yes | yes | no | no |
| Traffic | 336 | no | no | no | no | yes |
| Traffic | 720 | no | no | no | no | yes |
| Exchange | 96 | no | no | no | no | yes |
| Exchange | 192 | no | no | no | no | yes |
| Exchange | 336 | no | no | no | no | yes |
| Exchange | 720 | no | no | no | no | yes |
| Electricity | 96 | no | no | no | no | yes |
| Electricity | 192 | yes | yes | yes | no | no |
| Electricity | 336 | no | no | no | no | yes |
| Electricity | 720 | no | no | no | no | yes |

## Notes
- MMPD average targets are Table 1 averages over horizons 96/192/336/720.
- RATD targets are Table 1 averages over horizons 96/192/336 with history length 168.
- Current R3D rows are selected by lowest available CRPS per dataset/horizon.
- Diagnostic runs such as smoke/small/tiny/eval-only/fixed-query audit/budget-limited directories are excluded by default.
- Empty cells mean no comparable R3D result exists yet.
