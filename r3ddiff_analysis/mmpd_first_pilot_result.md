# MMPD First Non-Smoke Pilot Result

日期：2026-07-11

本次 pilot 验证 MMPD 的外部 baseline 链路：

`train -> probabilistic sample export -> D3U-style scoring`

该结果不作为论文 baseline，只用于确认管线、输出形状、运行成本和指标计算方式可用。

## Run

- Repo: `/root/coding/MMPD`
- Dataset: ETTm1
- Input/output: 336/192
- Model: Decoder + MMPD
- Train epochs: 3
- Test rows: 512 (`16 x 32`)
- Samples: 20
- Sampling steps: 10
- GPU: CUDA device 0

## Artifacts

- MMPD metrics: `/root/coding/MMPD/out/results/Decoder-MMPD/dataETTm1_il336_ol192_backboneDecoder_lossMMPD_weightedTrue_patch12_pointW0.01_diffH256_diffLayer1_radius3_diffStep1000_betalinear/metrics.txt`
- Sample parts: `/root/coding/MMPD/out/sample_parts_pilot/ETTm1_336_192_e3_s20_step10/`
- Unified score JSON: `r3ddiff_analysis/mmpd_pilot_ettm1_336_192_e3_s20_step10_d3u_score.json`

The sample export produced 16 part files, about 52 MB total.

## MMPD Native Metrics

MMPD native test output on the pilot subset:

| metric | value |
| --- | ---: |
| CRPS | 0.234929 |
| MSE | 0.218473 |
| MAE | 0.325173 |

Top-k deterministic outputs:

| output | MSE | MAE |
| --- | ---: | ---: |
| top1 | 0.225940 | 0.327780 |
| top2 | 0.209649 | 0.318503 |
| top3 | 0.203604 | 0.315169 |
| top4 | 0.199915 | 0.312754 |
| top5 | 0.197696 | 0.311183 |

## Unified D3U-Style Score

Computed with `tools/score_mmpd_sample_parts.py`.

| metric | value |
| --- | ---: |
| rows | 512 |
| num_samples | 20 |
| deterministic_mse | 0.218473 |
| deterministic_mae | 0.325173 |
| sample_mean_mse | 0.209383 |
| sample_mean_mae | 0.314802 |
| crps_sample | 0.234929 |
| crps_sum_sample | 0.832896 |
| crps_quantile_d3u | 0.325052 |
| crps_sum_quantile_d3u | 0.419999 |
| sample_std_mean | 0.413591 |

## Interpretation

The pilot confirms that MMPD can now be run locally with:

1. the current Python environment;
2. `num_workers=0`;
3. optional probabilistic sample export;
4. unified D3U-style CRPS and CRPS_SUM scoring.

The numbers should not be compared as final baseline values because this run used only 3 epochs, 20 samples, 10 sampling steps, and a 512-row test subset. The useful outcome is that MMPD is now a practical external baseline candidate for the next full ETTm1-336-192 run.

