# Traffic Full R3D 标准测试协议专项审计

审计时间：`2026-07-23`

## 判定

**主表 GO。** `single_seed_diagnostic_standard_test` 是旧政策留下的不可变名称，
不是实际协议缺陷。按当前标准测试政策，该结果属于
`single_seed_protocol_matched_standard_test_evidence`。

## 逐项事实

| 检查项 | 核验结果 |
| --- | --- |
| 完整覆盖 | `3,317/3,317` test queries，`26/26` compact-cache shards，`830/830` sample parts |
| samples/query | 100；首 part shape `(4,100,192,862)`，末 part `(1,100,192,862)` |
| checkpoint 冻结 | checkpoint SHA256 `752cf0…520`，由 test-free training 的 validation loss 选择 |
| 配置冻结 | validation selection SHA256 `96b6e5…5fb`；power `2.0` 和两套尺度在 test 前固定 |
| validation reselection | `0` |
| test-driven retuning | 无；test 后未改变 checkpoint、power、尺度、样本数或结构 |
| retrieval memory | train-only；标准化来自 `train.x`，邻居 tie-break 固定 |
| CPU fallback | 无 |
| CUDA/NVML/thermal failure | 完成流程中无；最高记录 `58°C`，无 hardware thermal slowdown |
| 身份匹配 | checkpoint、selection、protocol、sample manifest、completion、raw/calibrated score 和 final metrics 哈希闭合 |
| 协议漂移 | 无 |

原 runner 在 raw/calibrated 两次冻结评分都完成后，因最终聚合器把指标字段名映射
错误而以非零状态退出。`678d425` 修复只读取并验证已有 immutable score 文件，
没有重新采样、重新评分、validation 重选或模型改动；最终
`finalize_678d425.status` 为 `exit_code=0`，
`reason=diagnostic_test_complete_after_aggregation_repair`。

## 指标

- MSE `0.405703105`
- MAE `0.272876174`
- sample CRPS `0.230028895`
- D3U-style CRPS_SUM `0.151042031`
- PICP90 `0.811061`，undercoverage 必须披露

## 限制

结果只有 training seed 2021。每查询 100 个概率样本不能替代独立训练 seed，
training-seed variance 未估计。旧 artifact 中的 `paper_level_eligible=0` 和
`historically_test_exposed=1` 保留作审计信息，但不控制当前主表资格。
