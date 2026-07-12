# MMPD Full ETTm1-336-192 Baseline Result

日期：2026-07-11

本次运行是 MMPD 的第一条完整外部 baseline 结果，用于建立与 R3D-Diff/FreqBridge 主线的统一评估口径。

## Run

- Repo: `/root/coding/MMPD`
- Dataset: ETTm1
- Input/output: 336/192
- Model: Decoder + MMPD
- Model size: `d_model=256`, `d_ff=512`, `d_diffusion=256`
- Train epochs requested: 20
- Early stop: epoch 17
- Test rows: 11329
- Samples: 100
- Sampling steps: 20
- GMM iterations: 10
- GPU: CUDA device 0
- Output root: `/root/coding/MMPD/out/full_runs/`

## Artifacts

- MMPD metrics: `/root/coding/MMPD/out/full_runs/results/Decoder-MMPD/dataETTm1_il336_ol192_backboneDecoder_lossMMPD_weightedTrue_patch12_pointW0.01_diffH256_diffLayer1_radius3_diffStep1000_betalinear/metrics.txt`
- Checkpoint: `/root/coding/MMPD/out/full_runs/checkpoints/Decoder-MMPD/dataETTm1_il336_ol192_backboneDecoder_lossMMPD_weightedTrue_patch12_pointW0.01_diffH256_diffLayer1_radius3_diffStep1000_betalinear/model_checkpoint.pth`
- Sample parts: `/root/coding/MMPD/out/full_runs/sample_parts/ETTm1_336_192_e20_s100_step20/`
- Unified score JSON: `r3ddiff_analysis/mmpd_full_ettm1_336_192_e20_s100_step20_d3u_score.json`

The sample export produced 355 part files, about 5.3 GB total. These files are local artifacts and are not committed.

## MMPD Native Metrics

| metric | value |
| --- | ---: |
| CRPS | 0.257839 |
| MSE | 0.313800 |
| MAE | 0.357232 |

Top-k deterministic outputs:

| output | MSE | MAE |
| --- | ---: | ---: |
| top1 | 0.343210 | 0.363056 |
| top2 | 0.255645 | 0.320917 |
| top3 | 0.238582 | 0.313350 |
| top4 | 0.230437 | 0.309581 |
| top5 | 0.224265 | 0.306577 |

## Unified D3U-Style Score

Computed with `tools/score_mmpd_sample_parts.py`.

| metric | value |
| --- | ---: |
| rows | 11329 |
| num_samples | 100 |
| deterministic_mse | 0.313800 |
| deterministic_mae | 0.357232 |
| sample_mean_mse | 0.312078 |
| sample_mean_mae | 0.354997 |
| crps_sample | 0.257839 |
| crps_sum_sample | 1.294393 |
| crps_quantile_d3u | 0.340721 |
| crps_sum_quantile_d3u | 0.546865 |
| sample_std_mean | 0.334674 |

## Interpretation

MMPD is now executable as a serious external baseline on ETTm1-336-192 with full test coverage and 100 samples.

Important caveat: MMPD native CRPS (`0.257839`) is not numerically equivalent to the D3U-style quantile CRPS (`0.340721`). For paper comparisons against R3D-Diff, D3U, and other probabilistic baselines, the unified D3U-style scorer should be the primary comparison path.

This result is the first external baseline anchor. The matched R3D full-test and no-retrieval evaluations were subsequently completed and are compared in `r3ddiff_analysis/ettm1_full_r3d_vs_mmpd_result.md`.

Final matched conclusion:
- R3D CRPS_SUM D3U `0.542630` narrowly beats MMPD `0.546865`.
- MMPD beats R3D on sample CRPS (`0.257839` vs `0.286004`) and sample-mean MSE/MAE.
- ETTm1 is therefore a one-metric win, not a clean dataset-level win.
