# ETTm1 Full-Test R3D vs MMPD Result

日期：2026-07-12

本记录补齐 R3D-Diff/FreqBridge 在 ETTm1-336-192 上与 MMPD 的 full-test 对齐结果，并加入 matched no-retrieval R3D 消融。该结果使用完整 test split、100 samples、20 sampling steps，是目前最接近正式 baseline 表格口径的一组外部比较。

## R3D Full-Test Run

- Dataset: ETTm1
- Input/output: 336/192
- Checkpoint: `r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_ddpm_calibrated/r3ddiff_v0.pt`
- Full val rows: 11329
- Full test rows: 11329
- Samples: 100
- Sampling steps: 20
- Sampling config: `start_t=30`, `eta=0.0`, `center_samples=prior`
- Calibration: `sum_decomp`, `sum_scale=1.5`, `residual_scale=0.5`
- Sample cache: `r3ddiff_analysis/ettm1_full_eval/current_full_r3d/sample_part_cache/`
- Stream score: `r3ddiff_analysis/ettm1_full_eval/current_full_r3d/stream_score/sum_decomp_crps/calibration_metrics.json`

The sample cache contains 178 part files across val/test and is about 22 GB. It is a local artifact and should not be committed.

## No-Retrieval Full-Test Run

- Checkpoint: `r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_no_retrieval/r3ddiff_v0.pt`
- Full val rows: 11329
- Full test rows: 11329
- Samples: 100
- Sampling steps: 20
- Sampling config: `start_t=30`, `eta=0.0`, `center_samples=zero`
- Calibration: `sum_decomp`, `sum_scale=1.5`, `residual_scale=0.5`
- Sample cache: `r3ddiff_analysis/ettm1_full_eval/no_retrieval_diffusion/sample_part_cache/`
- Stream score: `r3ddiff_analysis/ettm1_full_eval/no_retrieval_diffusion/stream_score/sum_decomp_crps/calibration_metrics.json`

The no-retrieval sample cache also contains 178 part files and is about 22 GB. It is a local artifact and should not be committed.

## Unified Metrics

| Model | Rows | Samples | MSE | MAE | CRPS sample | CRPS D3U | CRPS_SUM D3U |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R3D current full | 11329 | 100 | 0.330447 | 0.367873 | 0.286003 | 0.376308 | 0.542630 |
| R3D no retrieval | 11329 | 100 | 0.330878 | 0.368405 | 0.304906 | 0.397392 | 0.571872 |
| MMPD full | 11329 | 100 | 0.312078 | 0.354997 | 0.257839 | 0.340721 | 0.546865 |

MSE/MAE are computed on the sample mean.

## Internal Retrieval Effect

Full R3D versus no-retrieval R3D on the same full-test protocol:

| Metric | No retrieval | Full R3D | Relative change |
| --- | ---: | ---: | ---: |
| MSE | 0.330878 | 0.330447 | +0.13% |
| MAE | 0.368405 | 0.367873 | +0.14% |
| CRPS sample | 0.304906 | 0.286003 | +6.20% |
| CRPS D3U | 0.397392 | 0.376308 | +5.31% |
| CRPS_SUM D3U | 0.571872 | 0.542630 | +5.11% |
| PICP90 | 0.532285 | 0.837396 | +57.32% |
| sample_std_mean | 0.166159 | 0.423258 | +154.73% |

The no-retrieval sampler is strongly under-dispersed. Retrieval mainly improves distribution spread and joint calibration while barely changing point metrics.

## Interpretation

This result changes the evidence level:

1. R3D no longer has a clean full-test win on ETTm1.
2. R3D is slightly better than MMPD on D3U-style CRPS_SUM (`0.542630` vs `0.546865`), but the margin is very small.
3. MMPD is clearly better on point metrics and marginal CRPS:
   - sample mean MSE improves by about 5.9% over R3D;
   - sample mean MAE improves by about 3.5%;
   - sample CRPS improves by about 9.8%;
   - D3U-style CRPS improves by about 9.5%.
4. Against its matched no-retrieval ablation, full R3D has a clear probability-forecasting gain.
5. The previous q512/q2048 internal R3D evidence remains useful as an ablation signal, but it is not sufficient for claiming external baseline superiority.

## Research Consequence

Current evidence supports a narrower claim:

> Conservative residual retrieval plus diffusion can improve joint calibration / CRPS_SUM, but the current ETTm1 implementation does not yet beat MMPD on marginal probabilistic accuracy or sample-mean point prediction.

This points to Repair rather than Restart. The method has a real signal in CRPS_SUM, but the current full-test result exposes a point/CRPS weakness that must be addressed before a strong submission claim.

## Next Best Task

The next best task is to run the same full-test comparison on Weather, where q2048 evidence showed a stronger R3D advantage over no-retrieval and a repaired CRPS_SUM setting (`sum_scale=0.5`) was already identified.
