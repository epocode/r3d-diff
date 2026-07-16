# R3D-Diff Internal Comparison Matrix

日期：2026-07-15

本表把当前所有内部证据放到同一协议视角下。它不是论文主表，而是决定下一轮预算和实验顺序的执行矩阵。

## 1. 统一协议轴

| 字段 | 当前统一设置 |
| --- | --- |
| 任务 | long-term multivariate forecasting |
| `seq_len` | 336 |
| `pred_len` | 192 |
| 主指标 | MSE、MAE、CRPS、D3U-style CRPS_SUM、PICP90 |
| 主样本数 | 100 samples，Traffic q64_s4 例外为 4 samples |
| 主采样步数 | 20 steps |
| 当前证据类型 | fixed-query internal evidence |
| 校准原则 | 每个数据集在 validation 上选择 `sum_scale` / `residual_scale` |

## 2. Internal Comparison Matrix

| 数据集 | 模型/设置 | 查询/样本 | MSE | MAE | CRPS | CRPS_SUM | PICP90 | 证据等级 | 可否作为主文结论 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| ETTm1 | PatchTST base subset | q512 / point | 0.315848 | 0.360626 | - | - | - | 中等 | 可作同子集点预测参照 |
| ETTm1 | No-retrieval residual diffusion | q512 / 100 | 0.315855 | 0.360394 | 0.297285 | 0.550100 | 0.537853 | 中等 | 可作内部消融，不作最终主表 |
| ETTm1 | Full R3D | q512 / 100 | 0.314740 | 0.359577 | 0.279280 | 0.525020 | 0.846032 | 中等 | 可作核心 pilot 证据 |
| Weather | PatchTST base subset | q512 / point | 0.204244 | 0.247206 | - | - | - | 中等 | 可作同子集点预测参照 |
| Weather | No-retrieval residual diffusion | q512 / 100 | 0.204051 | 0.252799 | 0.223632 | 0.305520 | 0.401139 | 中等 | 可作内部消融 |
| Weather | Full R3D original | q512 / 100 | 0.203347 | 0.247111 | 0.218038 | 0.320654 | 0.901550 | 中等 | 只能说明 CRPS/coverage 好，CRPS_SUM 未修复 |
| Weather | Full R3D repaired | q512 / 100 | 0.203347 | 0.247111 | 0.214441 | 0.281812 | 0.871640 | 中等 | 可作 repaired pilot 证据 |
| Weather | Full R3D repaired | q2048 / 100 | 0.197057 | 0.243054 | 0.210962 | 0.268209 | 0.877036 | 中等偏强 | 可作当前最强 Weather 内部证据 |
| Weather | D3U-local | full 10348 / 100 | 0.199376 | 0.248823 | 0.194928 | 0.283381 | 0.780535 | 强（baseline） | 完整本地 baseline；与 q2048 R3D 仅作方向性对照 |
| ECL | No-retrieval residual diffusion | q512 / 100 | 0.153297 | 0.247084 | 0.191800 | 0.131613 | 0.772263 | 中等 | 可作内部消融 |
| ECL | Full R3D original | q512 / 100 | 0.147600 | 0.241142 | 0.187019 | 0.127031 | 0.713171 | 中等 | 可作 ECL 内部主对照 |
| ECL | Weather-style low common | q512 / 100 | 0.147600 | 0.241142 | 0.188924 | 0.145090 | 0.677669 | 中等偏弱 | 只能作负迁移/边界证据 |
| ECL | No-retrieval residual diffusion | q2048 / 100 | 0.154658 | 0.248241 | 0.192022 | 0.127680 | 0.795442 | 中等偏强 | 与 q2048 Full R3D 等预算配对 |
| ECL | Full R3D | q2048 / 100 | 0.148496 | 0.241843 | 0.186631 | 0.123979 | 0.738683 | 中等偏强 | 同预算优于 no-retrieval，仍属 fixed-query |
| ECL | D3U-local | full 5069 / 100 | 0.150567 | 0.246314 | 0.188479 | 0.142378 | 0.950282 | 强（baseline） | 完整本地 baseline；与 q2048 R3D 仅作方向性对照 |
| Traffic | Low-common q64_s4 check | q64 / 4 | 0.399991 | 0.267781 | 0.237527 | 0.170559 | 0.615834 | 弱 | 不可作为主文结论 |
| Traffic | Higher-common q64_s4 check | q64 / 4 | 0.399991 | 0.267781 | 0.237127 | 0.164499 | 0.619757 | 弱 | 不可作为主文结论 |

## 3. 已支持的判断

1. **ETTm1 支持核心风险设定**：OOF residual audit 显示朴素 residual retrieval 明显有害；Full R3D 又优于 no-retrieval residual diffusion，说明“检索不能直接信，但保守使用仍可能有用”。
2. **Weather 支持局部 Repair**：Full R3D 的原始 CRPS_SUM 问题不是必须 Restart 的失败，而是 common component 过强；降低 `sum_scale` 后 q512 与 q2048 都改善。
3. **ECL 支持 Full R3D 超过 no-retrieval**：ECL q512 上 Full R3D 在 MSE、MAE、CRPS、CRPS_SUM 上均优于 no-retrieval residual diffusion。
4. **ECL / Traffic 支持数据集依赖校准**：Weather-style 低 common 不应全局套用；ECL 明确受损，Traffic q64_s4 也方向上更偏高 common。
5. **点预测没有明显退化**：已有 q512/q2048 表格中，Full R3D sample mean 与 PatchTST base 基本一致或略好。

## 4. 仍缺的决定性证据

| 缺口 | 当前状态 | 是否必须补 |
| --- | --- | --- |
| ECL no-retrieval residual diffusion | 已完成 q512/100-sample | 已补齐 |
| ECL q512 validation-selected repaired table | 只有原始与 test-only low-common transfer | 建议补，但先用已有 validation cache 是否可低成本评分 |
| Traffic 100-sample full-channel evidence | 缺失，仅 q64_s4/4-sample | 暂缓，成本高 |
| Full-test main table | 缺失 | 投稿前必须补 |
| 外部 baseline 同协议复现 | 尚未执行 | 投稿前至少补 D3U/PatchTST；MMPD/SimDiff/TimeBridge 可按资源裁剪 |
| 多 horizon 证据 | 当前集中 336/192 | 需要，但在单 horizon 站稳后再扩 |

## 5. “60% 比较单元胜出”的预定义

现阶段不得用 Traffic q64_s4 计入胜率。最小内部胜率应定义为：

- 比较单元：`dataset × metric_family`
- 数据集：ETTm1、Weather、ECL
- metric_family：
  - 点预测：MSE、MAE 作为一组，要求不退化；
  - marginal probability：CRPS；
  - joint probability：CRPS_SUM；
- 胜出标准：
  - 对内部消融：Full R3D 必须优于 no-retrieval residual diffusion；
  - 对外部 baseline：同一数据集、同一 horizon、同一采样数或论文协议下比较；
  - 点预测若差距小于 `0.5%` 可记为 tie，不作为失败。

若使用 3 个数据集和 2 个概率 metric family，则共有 6 个核心概率单元；达到 4/6 才能说“超过 60% 单元”。Traffic 只有达到至少 q512/100-sample 后才可加入。

## 6. 下一步唯一任务

**协议级 consolidation：生成一份可直接放入论文实验计划的 internal ablation table，并决定下一步是 full-test 预算还是外部 baseline 对齐。**

已完成 ECL no-retrieval：

- checkpoint: `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_no_retrieval/r3ddiff_v0.pt`
- q512 cache: `r3ddiff_analysis/ECL_internal_eval_q512/no_retrieval_diffusion/`
- best scored setting: `sum_scale=1.5`, `residual_scale=0.5`
- test CRPS `0.191800`, CRPS_SUM `0.131613`

不建议立刻启动 Traffic full sampling。下一步应先把 ETTm1、Weather、ECL 三数据集的 internal ablation table 整理成最终 protocol 版本。
