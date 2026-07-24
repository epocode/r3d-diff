# R3D-Diff raw-to-raw 训练与评估流程 v1

权威策略：
`r3ddiff_analysis/raw_to_raw_reporting_policy_v1.json`。

## 正式连续流程

### Full R3D

1. 使用 train memory 和 train statistics 训练；train self-retrieval 排除自身。
2. 仅用 validation loss 选择 checkpoint。若确有多个预声明的模型或
   retrieval 配置，只能在 validation 上按一个预声明的选择准则选出单一配置。
3. 冻结 checkpoint、retrieval 配置、采样步数、seed 和样本数。正式评分固定
   `sum_scale=1.0`、`residual_scale=1.0`，不运行 56 行 spread sweep。
4. 对完整 test split 每个 query 生成 100 个 raw 样本。
5. 用同一个 raw ensemble 计算 sample-mean MSE/MAE、sample CRPS、
   D3U-style CRPS_SUM 和 PICP90。
6. 写入配置、checkpoint、sample manifest、coverage、score 和 completion
   的身份哈希；test 结果不得反向改变任何配置。

### Residual Diffusion without Retrieval

1. 训练和 checkpoint 选择规则与 Full R3D 相同。
2. retrieval 相关参数不适用。若没有其他待选概率超参数，完成 validation-loss
   checkpoint 选择后直接冻结 raw 配置，不再生成完整 validation 概率样本，
   也不运行 calibration sweep。
3. 完整 test sampling、raw scoring、身份闭合与 Full R3D 使用相同的
   100-sample、20-step、指标和覆盖规则。

### 外部 baseline

只有确认其数值来自 raw 模型输出，并且数据集、`336 -> 192`、`M`、完整 test、
100 samples 和指标公式一致时，才进入正式 comparison units。论文平均值、
校准后数值、fixed-query 或协议未知值只作 target/补充证据。

## 历史产物处理

- 不修改 `standard_test_reporting_policy_v1.json`、既有冻结协议、checkpoint、
  sample parts 或 calibrated reports。
- 已有 checkpoint 不因策略变化而失效；已有 raw sample parts 可直接轻量重评分，
  无需重新训练或重新采样。
- 既有端到端 runner 仍代表旧协议，不作为新任务入口。后续 runner 必须创建新的
  raw 协议绑定，不能在旧协议 SHA 下改变阶段语义。
- 历史 calibration 可保留为补充消融，但不能进入正式主表或 raw-to-raw
  comparison-unit 汇总。

## 当前迁移顺序

1. 从现有 Weather、Traffic raw score 中登记可验证结果。
2. 从 ETTm1、ECL 已有完整 sample-part caches 以 `(1.0, 1.0)` 轻量重评分；
   先做身份与覆盖检查，不重新训练。
3. 审核 Traffic No-Retrieval 已完成 checkpoint 和 validation samples；
   新 raw test 仍属于 full-test 长任务，必须在新协议、资源预算和 test boundary
   单独冻结并确认后启动。
4. 重新生成 comparison-unit audit 和论文主表。未完成 raw 迁移前，旧的
   calibrated-vs-raw 胜率一律标记为已废止，不作为投稿结论。
