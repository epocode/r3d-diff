# R3D-Diff Formal Config Selection

Dataset: `ETTm1`
Horizon: `192`
Objective: `balanced`

## Top Runs

| Rank | Run | Score | MSE | CRPS | CRPS_SUM | cw | cn | ju | mode | metric |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `ETTm1_336_192_PatchTST_R3DDiff_ddpm_calibrated` | 0.3607 | 0.327556 | 0.296007 | 1.29437 |  |  |  |  |  |
| 2 | `ETTm1_336_192_PatchTST_R3DDiff_ddpm_lr1e4` | 0.3676 | 0.327556 | 0.303496 | 1.28259 |  |  |  |  |  |
| 3 | `ETTm1_96_192_R3DDiff_v0_similarity_priorinit_t20` | 0.4053 | 0.378783 | 0.329669 | 1.51269 |  |  |  |  |  |

## Formal Command

```bash
GPU=2 DATASETS="ETTm1" HORIZONS="192" \
CONSISTENCY_WEIGHTS="0" \
COMMON_NOISE_TRAINS="0" \
JOINT_UNCERT_WEIGHTS="0" \
CALIBRATION_MODES="sum_decomp" \
CALIBRATION_METRICS="crps crps_sum" \
bash scripts/r3ddiff/run_existing_patchtst_r3d.sh
```
