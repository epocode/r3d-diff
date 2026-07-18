# R3D-Diff Formal Config Selection

> **Superseded protocol artifact.** The rankings and command below were produced after Traffic test-result exposure and are retained only as historical development evidence. Do not execute this command for the corrected standard-benchmark retrain. Evidence labels: `legacy_development_seen`, `paper_level_eligible=0`. The authoritative replacement is `traffic_standard_benchmark_disposition_2026-07-18.md`.

Dataset: `Traffic`
Horizon: `192`
Objective: `balanced`

## Top Runs

| Rank | Run | Score | MSE | CRPS | CRPS_SUM | k | shrink | psm | pst | temp | cw | cn | ju | ch | mode | metric |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10_calibrated/sum_decomp_crps` | 0.2930 | 0.359602 | 0.286792 | 0.123952 | 5 | 0.08 | global | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 | sum_decomp | crps |
| 2 | `traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_calibrated/sum_decomp_crps` | 0.3022 | 0.370124 | 0.295509 | 0.132906 | 5 | 0.08 | global | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 | sum_decomp | crps |
| 3 | `traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10` | 0.4302 | 0.404786 | 0.421965 | 0.164899 | 5 | 0.08 | global | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 |  |  |
| 4 | `traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64` | 0.4412 | 0.414506 | 0.432523 | 0.174173 | 5 | 0.08 | global | 0.5 | 0.15 | 0 | 0.25 | 1 | 0.5 |  |  |

## Formal Command

```bash
GPU=2 DATASETS="Traffic" HORIZONS="192" \
TOP_KS="5" \
SHRINK_ALPHAS="0.08" \
PRIOR_SHRINK_MODES="global" \
PRIOR_SHRINK_TAUS="0.5" \
SOFTMAX_TEMPERATURES="0.15" \
RETRIEVAL_BANK_SCALE="1" \
CONSISTENCY_WEIGHTS="0" \
COMMON_NOISE_TRAINS="0.25" \
JOINT_UNCERT_WEIGHTS="1" \
COMMON_HEAD_SCALES="0.5" \
MAX_CHANNELS="0" \
PAIR_CORR_CHANNELS="64" \
CALIBRATION_MODES="sum_decomp" \
CALIBRATION_METRICS="crps" \
bash scripts/r3ddiff/run_existing_patchtst_r3d.sh
```
