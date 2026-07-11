# R3D-Diff Baseline Targets

This file records paper targets used for R3D-Diff optimization.

## RATD

Source: RATD paper, "Retrieval-Augmented Diffusion Models for Time Series Forecasting", arXiv:2410.18712 / NeurIPS 2024.

Table 1 reports averages over prediction horizons 96, 192, 336 with history length 168.

| Dataset | MSE | MAE | CRPS |
| --- | ---: | ---: | ---: |
| Exchange | 0.013 | 0.073 | 0.339 |
| Wind | 0.784 | 0.579 | 0.673 |
| Electricity | 0.151 | 0.246 | 0.373 |
| Weather | 0.281 | 0.293 | 0.301 |

RATD Table 3 uses TCN retrieval and reports:

| Dataset | MSE | MAE | CRPS |
| --- | ---: | ---: | ---: |
| Exchange | 0.013 | 0.073 | 0.339 |
| Wind | 0.784 | 0.579 | 0.673 |
| Electricity | 0.161 | 0.256 | 0.391 |
| Weather | 0.281 | 0.293 | 0.313 |

## MMPD

Source: MMPD paper, "Diverse Time Series Forecasting via Multi-Mode Patch Diffusion Loss", ICLR 2026.

Table 1 reports averages over horizons 96, 192, 336, 720 for the first seven datasets.

| Dataset | Top-3 MSE | Top-3 MAE | MSE | CRPS |
| --- | ---: | ---: | ---: | ---: |
| ETTh1 | 0.396 | 0.412 | 0.412 | 0.318 |
| ETTm1 | 0.269 | 0.331 | 0.337 | 0.270 |
| ETTh2 | 0.299 | 0.357 | 0.354 | 0.301 |
| ETTm2 | 0.214 | 0.285 | 0.264 | 0.243 |
| Weather | 0.193 | 0.221 | 0.229 | 0.199 |
| ECL | 0.147 | 0.238 | 0.164 | 0.191 |
| Traffic | 0.389 | 0.254 | 0.409 | 0.202 |

Appendix full-result excerpt for ETTm1:

| Horizon | MMPD MSE | MMPD CRPS |
| --- | ---: | ---: |
| 96 | 0.345 | 0.255 |
| 192 | 0.355 | 0.259 |
| 336 | 0.409 | 0.285 |
| 720 | 0.445 | 0.310 |
| Avg | 0.388 | 0.277 |

Note: Table 1 and appendix values can differ by backbone/table grouping. Treat Table 1 average as the primary paper target and appendix horizon values as local optimization references.

## Current R3D-Diff v0

Current ETTm1 seq_len=96 results use DLinear residual memory and 20 samples.

Initial prior-start sampling:

| Horizon | Base MSE | R3D-Diff MSE | R3D-Diff CRPS | PICP90 |
| --- | ---: | ---: | ---: | ---: |
| 96 | 0.3501 | 0.3431 | 0.3165 | 0.4451 |
| 192 | 0.3818 | 0.3788 | 0.3297 | 0.4572 |

Uncertainty-scaled sampling with ensemble mean anchored to retrieved residual prior:

| Horizon | Eval subset | Base MSE | R3D-Diff MSE | R3D-Diff CRPS | CRPS_SUM | PICP90 | Config |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 96 | 1024 test queries | 0.3574 | 0.3482 | 0.3027 | 1.2906 | 0.8347 | start_t=30, uncert_noise_scale=3, center=prior |
| 192 | 1024 test queries | 0.3828 | 0.3781 | 0.3196 | 1.3369 | 0.8364 | start_t=30, uncert_noise_scale=3, center=prior |

Diagnosis: point MSE and calibration now improve together on ETTm1 subsets, but CRPS is still above MMPD targets. Next optimization should replace DDPM with residual bridge training and use learned reliability weights rather than raw similarity weights.

## Strong Backbone Update: PatchTST seq_len=336 pred_len=192

Memory: `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone`

PatchTST deterministic residual memory export:

| Split | MSE | MAE |
| --- | ---: | ---: |
| train | 0.2673 | 0.3570 |
| val | 0.4866 | 0.4685 |
| test | 0.3309 | 0.3686 |

R3D-Diff calibrated DDPM on this backbone, 2048 test queries:

| Metric | Value |
| --- | ---: |
| base MSE | 0.3279 |
| R3D sample-mean MSE | 0.3276 |
| R3D sample-mean MAE | 0.3660 |
| CRPS | 0.2960 |
| CRPS_SUM | 1.2945 |
| PICP90 | 0.8376 |

Status against MMPD ETTm1-192 reference: MSE is better than MMPD (~0.355), but CRPS is still worse than MMPD (~0.259). Next required change is reliability-gated retrieval and/or mode extraction, not more scalar spread tuning.

## Negative/Neutral Optimization Results

### PatchTST reliability gate

Memory: `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone`
Output: `r3ddiff_analysis/ETTm1_336_192_PatchTST_day3_gate_fast`

Fast gate training (4096/1024/1024 queries) did not provide a stable residual reliability signal:

| Split | Gate residual Spearman | Raw similarity residual Spearman |
| --- | ---: | ---: |
| val | -0.1974 | 0.3221 |
| test | 0.0022 | -0.1669 |

Conclusion: for strong PatchTST residuals, learned gate v2 is not ready to replace raw similarity. The residuals are closer to white noise and show strong split instability.

### Low-learning-rate R3D denoiser

Output: `r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_ddpm_lr1e4`

| Metric | lr=1e-3 calibrated | lr=1e-4 |
| --- | ---: | ---: |
| test MSE | 0.3276 | 0.3276 |
| test CRPS | 0.2960 | 0.3035 |
| test CRPS_SUM | 1.2944 | 1.2826 |
| test PICP90 | 0.8380 | 0.8890 |

Conclusion: lower LR improves coverage/CRPS_SUM slightly but over-disperses samples and hurts CRPS. Current best remains lr=1e-3 calibrated DDPM.
