# R3D-Diff Formal Config Selection

Dataset: `Weather`
Horizon: `192`
Objective: `balanced`

## Top Runs

| Rank | Run | Score | MSE | CRPS | CRPS_SUM | k | shrink | psm | pst | temp | cw | cn | ju | ch | mode | metric |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_calibrated/sum_decomp_crps` | 0.2368 | 0.203347 | 0.222276 | 0.290204 | 5 | 0.08 | global | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 | sum_decomp | crps |
| 2 | `weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psuncertainty_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_calibrated/sum_decomp_crps` | 0.2368 | 0.203356 | 0.222305 | 0.290365 | 5 | 0.08 | uncertainty | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 | sum_decomp | crps |
| 3 | `weather_336_192_PatchTST_R3DDiff_tk5_sa0.12_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_calibrated/sum_decomp_crps` | 0.2371 | 0.203836 | 0.222622 | 0.289811 | 5 | 0.12 | global | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 | sum_decomp | crps |
| 4 | `weather_336_192_PatchTST_R3DDiff_tk5_sa0.12_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_calibrated/sum_decomp_crps_sum` | 0.2371 | 0.203836 | 0.222622 | 0.289811 | 5 | 0.12 | global | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 | sum_decomp | crps_sum |
| 5 | `weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0_calibrated/sum_decomp_crps` | 0.2382 | 0.203347 | 0.223669 | 0.290473 | 5 | 0.08 | global | 0.5 | 0.15 | 0 | 0.25 | 1 | 0 | sum_decomp | crps |
| 6 | `weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psuncertainty_pt0.5_st0.15_cw0_cn0.25_ju1_ch0_calibrated/sum_decomp_crps` | 0.2382 | 0.203356 | 0.223684 | 0.290647 | 5 | 0.08 | uncertainty | 0.5 | 0.15 | 0 | 0.25 | 1 | 0 | sum_decomp | crps |
| 7 | `weather_336_192_PatchTST_R3DDiff_tk5_sa0.02_psuncertainty_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_calibrated/sum_decomp_crps` | 0.2758 | 0.204665 | 0.260451 | 0.306237 | 5 | 0.02 | uncertainty | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 | sum_decomp | crps |
| 8 | `weather_336_192_PatchTST_R3DDiff_tk5_sa0.12_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5` | 0.3075 | 0.203836 | 0.291409 | 0.32209 | 5 | 0.12 | global | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 |  |  |

## Formal Command

```bash
GPU=2 DATASETS="Weather" HORIZONS="192" \
TOP_KS="5" \
SHRINK_ALPHAS="0.08 0.12 0.02" \
PRIOR_SHRINK_MODES="global uncertainty" \
PRIOR_SHRINK_TAUS="0.5" \
SOFTMAX_TEMPERATURES="0.15" \
RETRIEVAL_BANK_SCALE="1" \
CONSISTENCY_WEIGHTS="0" \
COMMON_NOISE_TRAINS="0.25" \
JOINT_UNCERT_WEIGHTS="1" \
COMMON_HEAD_SCALES="0.5 0" \
CALIBRATION_MODES="sum_decomp" \
CALIBRATION_METRICS="crps crps_sum" \
bash scripts/r3ddiff/run_existing_patchtst_r3d.sh
```
