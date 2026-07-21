# R3D-Diff 当前结果与指标排名表

更新日期：`2026-07-21`

证据基线：`main@484f068`

## 1. 表格口径

- 当前模型为 **R3D-Diff（OURS）**。
- 冻结任务协议为 `seq_len=336`、`pred_len=192`、features `M`、100 samples。
- 所有指标均为越低越好。
- 括号内数字表示该数据集当前已登记本地结果的数值排名。
- `PL`：paper-level full-test 结果。
- `FQ` 或 `†`：fixed-query q2048，仅能作为方向性证据。
- `D` 或 `‡`：diagnostic/legacy 结果，仅能作为方向性证据。
- `PT`：published target，不是本地同协议结果，不参与排名。
- `—`：当前没有可验证数值。
- Average Rank 只对该模型具有本地数值的单元格求平均；括号中给出覆盖数据集数量。覆盖数量不同的 Average Rank 不能直接用于论文总体优越性结论。
- PatchTST 是确定性 backbone，因此没有 CRPS 和 CRPS_SUM。
- Traffic 新 seed-2021 diagnostic standard test 在本证据基线处仍在运行，本文不使用 validation 数值冒充 test 结果；Traffic 表中 R3D 数值仍为旧 q64/s4 diagnostic。

## 2. 当前达成目标

| 目标 | 当前状态 |
| --- | --- |
| 冻结 336/192、100 samples 主协议 | 已完成 |
| ETTm1 paper-level R3D | 已完成 |
| ECL paper-level R3D | 已完成并独立验证 |
| 四个数据集 matched D3U | 已全部完成 |
| 正式 external probability comparison gate | `4/6 = 66.7%`，已通过预定义 60% 门槛 |
| R3D 相对 No-Retrieval 的 paper-level 机制证据 | ETTm1 已完成；ECL 仍缺 full-test No-Retrieval |
| Weather paper-level R3D | 未完成，仅有 fixed-query |
| Traffic 新标准协议 R3D | seed-2021 训练与 validation selection 已完成；single-seed diagnostic test 正在运行，非 paper-level |
| RATD matched local baseline | 缺失；当前只有 published targets |
| SimDiff matched local baseline | 缺失 |

## 3. 四指标综合排名表

每个数据集单元格中的指标顺序固定为 `MSE / MAE / CRPS / CRPS_SUM`。本地结果的括号中为数值排名；`PT` 数值不参与排名。

| Method | ETTm1 | Weather | ECL | Traffic | Average Rank（MSE / MAE / CRPS / CRPS_SUM） |
| --- | --- | --- | --- | --- | --- |
| **R3D-Diff (OURS)** | **MSE 0.330447 (2)**<br>**MAE 0.367873 (2)**<br>**CRPS 0.286003 (3)**<br>**CRPS_SUM 0.542630 (1)**<br>`PL` | **MSE 0.197057 (1)†**<br>**MAE 0.243054 (1)†**<br>**CRPS 0.210962 (2)†**<br>**CRPS_SUM 0.268209 (1)†**<br>`FQ` | **MSE 0.147321 (1)**<br>**MAE 0.241160 (1)**<br>**CRPS 0.185989 (1)**<br>**CRPS_SUM 0.122070 (1)**<br>`PL` | **MSE 0.354895 (1)‡**<br>**MAE 0.244972 (1)‡**<br>**CRPS 0.229090 (2)‡**<br>**CRPS_SUM 0.130240 (1)‡**<br>`D：旧 q64/s4` | **1.25 / 1.25 / 2.00 / 1.00**<br>**Overall 1.38；覆盖 4 datasets** |
| D3U | MSE 0.334384 (5)<br>MAE 0.371021 (5)<br>CRPS 0.278857 (2)<br>CRPS_SUM 0.572685 (4)<br>`PL` | MSE 0.199376 (4)<br>MAE 0.248823 (3)<br>CRPS **0.194928 (1)**<br>CRPS_SUM 0.283381 (2)<br>`PL` | MSE 0.150567 (2)<br>MAE 0.246314 (2)<br>CRPS 0.188479 (2)<br>CRPS_SUM 0.142378 (3)<br>`PL` | MSE 0.404903 (2)<br>MAE 0.277472 (2)<br>CRPS **0.212359 (1)**<br>CRPS_SUM 0.171845 (2)<br>`PL` | 3.25 / 3.00 / 1.50 / 2.75<br>Overall 2.63；覆盖 4 datasets |
| No-Retrieval Diffusion | MSE 0.330878 (3)<br>MAE 0.368405 (3)<br>CRPS 0.304906 (4)<br>CRPS_SUM 0.571872 (3)<br>`PL` | MSE 0.198460 (3)†<br>MAE 0.249421 (4)†<br>CRPS 0.220241 (3)†<br>CRPS_SUM 0.291723 (3)†<br>`FQ` | MSE 0.154658 (4)†<br>MAE 0.248241 (4)†<br>CRPS 0.192022 (3)†<br>CRPS_SUM 0.127680 (2)†<br>`FQ；CRPS-selected row` | — | 3.33 / 3.67 / 3.33 / 2.67<br>Overall 3.25；覆盖 3 datasets |
| PatchTST | MSE 0.330884 (4)<br>MAE 0.368625 (4)<br>CRPS —<br>CRPS_SUM —<br>`deterministic` | MSE 0.198442 (2)†<br>MAE 0.243409 (2)†<br>CRPS —<br>CRPS_SUM —<br>`FQ deterministic` | MSE 0.153500 (3)<br>MAE 0.247189 (3)<br>CRPS —<br>CRPS_SUM —<br>`PL deterministic` | — | 3.00 / 3.00 / — / —<br>Overall 3.00；point coverage 3 datasets |
| MMPD | MSE **0.312078 (1)**<br>MAE **0.354997 (1)**<br>CRPS **0.257839 (1)**<br>CRPS_SUM 0.546865 (2)<br>`PL matched local` | MSE 0.229 `PT`<br>MAE —<br>CRPS 0.199 `PT`<br>CRPS_SUM — | MSE 0.164 `PT`<br>MAE —<br>CRPS 0.191 `PT`<br>CRPS_SUM — | MSE 0.409 `PT`<br>MAE —<br>CRPS 0.202 `PT`<br>CRPS_SUM — | 1.00 / 1.00 / 1.00 / 2.00<br>Overall 1.25；**local coverage 1 dataset** |
| Naive Retrieval | MSE 0.622349 (6)‡<br>MAE —<br>CRPS —<br>CRPS_SUM —<br>`D` | — | — | — | 6.00 / — / — / —<br>仅 1 个 diagnostic MSE |
| RATD | — | MSE 0.281 `PT`<br>MAE 0.293 `PT`<br>CRPS 0.301 `PT`<br>CRPS_SUM — | MSE 0.151 `PT`<br>MAE 0.246 `PT`<br>CRPS 0.373 `PT`<br>CRPS_SUM — | — | —；无 matched local result |
| SimDiff | — | — | — | — | —；无 matched local result |

## 4. 论文使用边界

1. 正式 paper-level R3D 排名目前只能使用 ETTm1 与 ECL。
2. Weather 的 R3D/No-Retrieval 是 q2048 fixed-query；与 D3U full-test 的跨模型名次只能作为方向性参考。
3. Traffic 表中的 R3D 是旧 q64/s4 diagnostic，不是当前正在运行的新 seed-2021 test，也不是 paper-level。
4. ECL No-Retrieval 是 q2048 fixed-query，不能与 ECL paper-level Full R3D/D3U 一起形成正式 full-test 消融排名。
5. Published targets、不同 horizon averages 和协议不匹配结果不能参与正式排名。
6. 当前权威 external probability comparison rate 是 `4/6 = 66.7%`；不得用本文件的混合证据 Average Rank 替代该预定义比较单元统计。

## 5. 主要来源

- `r3ddiff_analysis/CURRENT_STATE.md`
- `r3ddiff_analysis/main_table_336_192.md`
- `r3ddiff_analysis/comparison_units_192_audit.md`
- `r3ddiff_analysis/ettm1_full_r3d_vs_mmpd_result.md`
- `r3ddiff_analysis/d3u_ettm1_336_192_result.md`
- `r3ddiff_analysis/d3u_weather_336_192_result.md`
- `r3ddiff_analysis/d3u_ecl_336_192_result.md`
- `r3ddiff_analysis/d3u_traffic_336_192_result.md`
- `r3ddiff_analysis/ecl_192_full_r3d_result.md`
- `r3ddiff_analysis/ecl_192_q2048_no_retrieval_result.md`
- `r3ddiff_analysis/internal_evidence_weather_336_192.md`
- `r3ddiff_analysis/residual_bank_risk_ettm1_336_192_oof_compare.md`
- `r3ddiff_analysis/baseline_targets.md`
