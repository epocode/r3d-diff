# 主 baseline 覆盖矩阵（336→192）

审计时间：`2026-07-23`。

| Baseline | ETTm1 | Weather | ECL | Traffic | 可计入当前 CRPS/CRPS_SUM 胜率 |
| --- | --- | --- | --- | --- | --- |
| PatchTST | 同测试顺序的 backbone 点指标 | 同测试顺序的 backbone 点指标 | 同测试顺序的 backbone 点指标 | 同测试顺序的 backbone 点指标 | 不直接计概率单元；用于 1% 点预测不退化门槛 |
| Naive Retrieval | 仅 fixed-query/OOF 风险审计，且明显有害 | 缺失 | 缺失 | 缺失 | 否 |
| Residual Diffusion without Retrieval | 旧流程完整测试，100 samples | 只有旧 q2048；最新流程缺失 | q2048 等校准预算，未完整测试 | 最新流程缺失 | 仅 ETTm1 两个单元合法，R3D 两胜 |
| D3U | 本地完整测试，100 samples | 本地完整测试，100 samples | 本地完整测试，100 samples | 本地完整测试，100 samples | ETTm1/ECL 四个论文级单元；Weather/Traffic 四个仅完整观察值 |
| RATD | 缺失 | 只有 history=168、跨 horizon 论文平均 | 只有 history=168、跨 horizon 论文平均 | 缺失 | 否；全部是协议不匹配 target |
| MMPD | 本地完整测试，100 samples | 只有论文平均 | 只有论文平均 | 只有论文平均 | 仅 ETTm1 两个本地 matched 单元合法；论文平均只能作 target |
| SimDiff | 缺失 | 缺失 | 缺失 | 缺失 | 否 |

## 合法概率单元

- 内部消融：ETTm1 Full R3D 对 No-Retrieval，`2/2` 胜。
- 外部 matched：ETTm1 对 MMPD `1/2`，ETTm1 对 D3U `1/2`，ECL 对 D3U `2/2`，合计 `4/6`。
- 严格论文级全部合法单元：`6/8=75.0%`。
- Weather 对 D3U 为 `1/2`，Traffic 对 D3U 为 `1/2`，但两条 R3D 结果都固定为
  `paper_level_eligible=0`；加入它们只能得到完整观察值 `8/12=66.7%`，不能改写论文级分母。
- MMPD、RATD 的 published paper-average 不进入 matched 分母；SimDiff 缺失不算胜也不算负。

## 覆盖判断

七类主 baseline 中，只有 PatchTST 和 D3U 覆盖四数据集；No-Retrieval、MMPD
仅部分覆盖，Naive Retrieval 只有单数据集诊断，RATD 只有不匹配论文 target，
SimDiff 完全缺失。因此，即使当前合法胜率超过 60%，主 baseline 覆盖仍为
**NO-GO**。
