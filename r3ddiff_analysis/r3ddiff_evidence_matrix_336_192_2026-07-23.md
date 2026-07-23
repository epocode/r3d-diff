# R3D-Diff 四数据集证据矩阵（336→192）

审计时间：`2026-07-23`。本表以当前文件、Git、完成标记、指标和实际产物为准。

## Full R3D 结果

| 数据集 | 当前代表流程 | checkpoint | 只用验证集做选择 | 完整测试 | 100 samples/query | MSE / MAE | sample CRPS / CRPS_SUM | 主表资格 | 关键风险 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | 旧版 full-test 流程 | 已验证，SHA256 `27180c…0a49` | 有 validation 指标，但缺少最新 compact/test-free 强身份链 | `11,329/11,329` | 是 | `0.330447 / 0.367874` | `0.286004 / 0.542630` | 是，沿用既有 `paper_level` 标签 | 旧流程、单一固定校准行、缺少当前式 status/completion/协议绑定，复现与公平性风险中高 |
| Weather | 最新 compact/test-free 单种子流程 | 已验证，SHA256 `017574…f3f` | 是；完整 `5,079` 验证查询、3 个 power、56 个校准组合 | `10,348/10,348`，`2,587/2,587` parts | 是 | `0.193734 / 0.241535` | `0.198557 / 0.263110` | 否，`paper_level_eligible=0` | 历史 test 暴露、单训练 seed、明显 undercoverage、缺同流程 No-Retrieval |
| ECL | 旧版 Stage-A/Stage-B 流程 | 已验证，SHA256 `21af4b…00c0` | q2048 validation-only 56 组合；之后扩为完整测试 | `5,069/5,069`，`317/317` parts | 是 | `0.147321 / 0.241160` | `0.185989 / 0.122070` | 是，沿用既有 `paper_level` 标签 | 训练/选择不是最新 compact 流程；q2048 test 曾作预声明稳定性检查；Full 的完整 No-Retrieval 未完成 |
| Traffic | 最新 compact/test-free 单种子诊断流程 | 已验证，SHA256 `752cf0…520` | 是；完整 `1,565` 验证查询、3 个 power、56 个校准组合 | `3,317/3,317`，`830/830` parts | 是 | `0.405703 / 0.272876` | `0.230029 / 0.151042` | 否，`paper_level_eligible=0` | 历史 test 暴露、诊断标签、单训练 seed、undercoverage、缺同流程 No-Retrieval |

两套 Weather 最优扩散范围必须分开：sample CRPS 用
`sum_scale=3.0,residual_scale=0.5`；CRPS_SUM 用
`sum_scale=1.5,residual_scale=0.75`。它们不是一个联合最优配置。

## No-Retrieval 公平性

| 数据集 | 当前状态 | 与 Full 的验证/校准预算是否相等 | 能否形成完整测试概率比较单元 |
| --- | --- | --- | --- |
| ETTm1 | 旧流程完整测试，`11,329` 查询、100 samples | 是；两者使用相同的单一固定验证校准行，但不是最新 56 组合流程 | 是；Full 在 CRPS 和 CRPS_SUM 均胜 |
| Weather | 只有旧 checkpoint 与 q2048 fixed-query 结果；最新流程没有 checkpoint/result | 否；旧结果不能代替最新流程的同预算对照 | 否 |
| ECL | q2048 fixed-query No-Retrieval 已完成 56 组合，与 Full q2048 等预算 | q2048 层面是；完整测试层面不是 | 否；No-Retrieval 未扩到全部 `5,069` 查询 |
| Traffic | 最新流程没有 No-Retrieval checkpoint、验证选择或测试结果 | 否 | 否 |

## 证据类别结论

- 四个数据集都已有完整测试数值，但并非四个都完成了可进论文主表的公平证据链。
- 最新 compact/test-free 流程：Weather、Traffic；二者身份链最强，但标签均明确为非 paper-level。
- 旧流程：ETTm1、ECL；二者保留 paper-level 行，但与最新流程在训练预算、manifest 和恢复证据上不一致。
- fixed-query：Weather/ECL/ETTm1 的 q512/q2048 结果只能支持机制和稳定性，不能替代完整测试。
- diagnostic：Traffic 完整测试仍是 diagnostic；完整覆盖不等于 paper-level。
- training-seed variance 四个数据集均未估计；不得把每查询 100 个概率样本解释成多个训练 seed。

## GO / NO-GO

- 预定义概率胜率门槛：严格论文级全部合法单元为 `6/8=75.0%`；只看外部 baseline 为 `4/6=66.7%`。门槛本身为 **GO**。
- 完整同协议观察值（额外纳入不可进主表的 Weather/Traffic）为 `8/12=66.7%`，只作透明补充。
- 论文实验整体完整度为 **NO-GO**：只有 2/4 个数据集有 paper-level R3D 行，七类主 baseline 覆盖严重不全，且最新流程没有最关键的 No-Retrieval 对照。

## 下一项唯一实验

选择 **Weather 最新流程的 No-Retrieval 连续对照**。理由：

1. 它直接检验“检索是否真的比只做残差扩散有价值”，比新增外部 baseline 更贴近核心贡献；
2. Weather 最新 Full R3D 已完整冻结，能给 No-Retrieval 同样的训练 seed、完整验证集和 56 组合校准预算；
3. Weather 只有 21 个通道，预计远低于 Traffic 的约 208 GiB 测试产物和 15 小时诊断流程；
4. Traffic 的相同缺口保留为后续任务，本阶段不启动。

冻结方案见 `weather_no_retrieval_end_to_end_feasibility_2026-07-23.md`。本审计没有启动训练、采样、测试或额外 seed。
