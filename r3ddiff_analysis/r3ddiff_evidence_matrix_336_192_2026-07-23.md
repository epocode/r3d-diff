# R3D-Diff 四数据集证据矩阵（336→192）

审计时间：`2026-07-23`。判定依据是当前可验证的 checkpoint、协议、validation
选择、完成标记、manifest、metrics 和实际 part，而不是旧产物中的限制性字段。

## Full R3D 主结果

| 数据集 | checkpoint 可验证 | train/val/test 隔离 | 仅 validation 选择/校准 | full-test | fixed-query | diagnostic | 流程 | 100 samples/query | 四项指标 | 当前主表资格 | training-seed variance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | 是，`27180c…0a49` | 是；val/test 只检索 train memory | 是；best epoch 看 val loss，最终尺度由 val 固定；旧流程绑定较弱 | 是，`11,329/11,329` | 否（另有 q512/q2048 诊断） | 否 | 旧版 full-test | 是 | 是 | **GO**，保留旧流程复现风险说明 | 未估计 |
| Weather | 是，`017574…f3f` | 是；训练与 validation 均 `test_loaded=0`，test cache 只用 train memory | 是；3 个 power，56/56 校准行，test 前冻结 | 是，`10,348/10,348`、`2,587/2,587` parts | 否 | 否 | 最新 compact/test-free | 是 | 是 | **GO** | 未估计 |
| ECL | 是，`21af4b…00c0` | 是；完整 test 查询只使用 train retrieval memory | 是；冻结 checkpoint，q2048 validation 56/56 行选择尺度；先前 test gate 未改变配置 | 是，`5,069/5,069`、`317/317` parts | 否（q2048 是先行稳定性检查） | 否 | 旧版 Stage A/B | 是 | 是 | **GO**，披露旧流程与 undercoverage | 未估计 |
| Traffic | 是，`752cf0…520` | 是；重新训练和完整 validation 均禁止 test，test 检索 train-only | 是；3 个 power、56/56 行，test 前冻结，`validation_reselection=0` | 是，`3,317/3,317`、`830/830` parts | 否 | **名称是旧命名，实际协议无缺陷** | 最新 compact/test-free | 是 | 是 | **GO** | 未估计 |

四个主结果的 MSE、MAE、sample CRPS、D3U-style CRPS_SUM 分别为：

| 数据集 | MSE | MAE | sample CRPS | CRPS_SUM |
| --- | ---: | ---: | ---: | ---: |
| ETTm1 | 0.330447 | 0.367874 | 0.286004 | 0.542630 |
| Weather | 0.193734 | 0.241535 | 0.198557 | 0.263110 |
| ECL | 0.147321 | 0.241160 | 0.185989 | 0.122070 |
| Traffic | 0.405703 | 0.272876 | 0.230029 | 0.151042 |

四行都满足相对 PatchTST backbone 的 1% 点预测不退化门槛。每行必须披露：
一个 training seed、每个 test window 100 个概率样本、training-seed variance
未估计。

## Weather Full R3D 与 No-Retrieval 复核

| 项目 | Full R3D | No-Retrieval |
| --- | --- | --- |
| checkpoint SHA256 | `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f` | `c7658d6390fc3c9c8ee2290996075d675f1573a472d9856ac18a9ecbce2177d4` |
| validation selection SHA256 | `51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3` | `2ad255718389a294a93ff3a2ce64cef00ac2f7701fdb7d4994a450a074583fbc` |
| validation 覆盖 | 每个 power `5,079` queries、`1,270` parts | `5,079` queries、`1,270` parts |
| 选择预算 | power `{0.5,1,2}`；No-Retrieval 不适用的选择 | power 不适用 |
| 校准预算 | 同一 `8×7=56` 网格 | 同一 `8×7=56` 网格 |
| test 覆盖 | `10,348` queries、`2,587` parts | `10,348` queries、`2,587` parts |
| samples | 100/query | 100/query |
| MSE / MAE | `0.193734 / 0.241535` | `0.195374 / 0.241837` |
| CRPS / CRPS_SUM | `0.198557 / 0.263110` | `0.188270 / 0.260023` |

两者获得相同的适用 calibration 预算。Full R3D 额外比较三个 retrieval power，
而 No-Retrieval 下 power 数学上不参与模型，省略该无意义维度不构成预算劣化。
Full R3D 赢 MSE、MAE；No-Retrieval 赢 sample CRPS、CRPS_SUM。Weather 因而不支持
“检索在所有概率指标上优于纯残差扩散”的结论。

## 核心消融缺口

| 数据集 | Full vs No-Retrieval 状态 | 结论 |
| --- | --- | --- |
| ETTm1 | 两边完整 full-test、100 samples | Full 赢四项指标；两个概率单元合法 |
| Weather | 两边最新流程完整 full-test、100 samples、同校准预算 | Full 赢点指标，No-Retrieval 赢两个概率指标；两个概率单元合法 |
| ECL | No-Retrieval 仅 q2048 fixed-query | Full 在 q2048 赢四项，但不能形成 full-test 正式单元 |
| Traffic | latest-flow No-Retrieval 缺失 | 当前最关键缺口 |

## 结论

- R3D-Diff 主结果行覆盖是 **4/4 GO**；Traffic 不需要与 Full R3D 成对重跑。
- 完整实验覆盖仍是 **NO-GO**：正式概率胜率为 `8/14=57.1%`，低于 60% 门槛，
  且七类主 baseline 尚未完整覆盖。
- 下一项唯一实验是 Traffic-336-192 latest-flow No-Retrieval。
