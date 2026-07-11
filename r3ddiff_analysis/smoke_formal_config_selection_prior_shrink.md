# R3D-Diff Formal Config Selection

Dataset: `ETTm1`
Horizon: `192`
Objective: `balanced`

## Top Runs

| Rank | Run | Score | MSE | CRPS | CRPS_SUM | k | shrink | psm | pst | temp | cw | cn | ju | ch | mode | metric |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `ETTm1_336_192_PatchTST_R3DDiff_modes_eval_cpu_smoke` | 0.3490 | 0.283322 | 0.285501 | 1.27014 |  | 0.08 |  |  | 0.15 |  |  |  |  |  |  |
| 2 | `ETTm1_336_192_PatchTST_R3DDiff_ddpm_calibrated` | 0.3607 | 0.327556 | 0.296007 | 1.29437 | 5 | 0.08 |  |  |  |  |  |  |  |  |  |

## Formal Command

```bash
GPU=2 DATASETS="ETTm1" HORIZONS="192" \
TOP_KS="5" \
SHRINK_ALPHAS="0.08" \
PRIOR_SHRINK_MODES="global" \
PRIOR_SHRINK_TAUS="0.5" \
SOFTMAX_TEMPERATURES="0.15" \
RETRIEVAL_BANK_SCALE="1.0" \
CONSISTENCY_WEIGHTS="0" \
COMMON_NOISE_TRAINS="0" \
JOINT_UNCERT_WEIGHTS="0" \
COMMON_HEAD_SCALES="0" \
CALIBRATION_MODES="sum_decomp" \
CALIBRATION_METRICS="crps crps_sum" \
bash scripts/r3ddiff/run_existing_patchtst_r3d.sh
```
