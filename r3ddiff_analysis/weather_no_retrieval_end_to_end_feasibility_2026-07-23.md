# Weather 最新流程 No-Retrieval 连续实验可行性

日期：`2026-07-23`

## 决定

技术上 **GO**，执行上 **NO-GO，等待用户一次性确认**。本阶段没有启动训练、
验证采样、测试采样或评分。

冻结协议：

```text
r3ddiff_analysis/weather_no_retrieval_end_to_end_protocol_v1.json
SHA256=2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5
```

这项实验把“训练一个完全不使用检索信息的残差扩散模型”“只看验证集决定样本
扩散范围”“配置冻结后读取完整测试集”连成一次授权。用户确认后，正常阶段切换
不再重复询问；只有安全或公平性异常才停止。

## 为什么选它

Weather 最新 Full R3D 已有完整、强身份绑定的训练、验证和测试证据，但没有同流程
No-Retrieval。旧 Weather No-Retrieval 只覆盖 q2048 fixed-query，训练配方和校准
预算也不是当前流程，不能回答检索本身是否有效。

Traffic 也缺同类对照，但其已完成流程产生约 `208 GiB`，耗时约 `15 h`；Weather
只有 21 通道，预计能以明显更低成本先补最关键的核心消融。

## 冻结实验内容

- 数据：Weather，`336→192`，全 21 通道；
- 模型：`prior_mode=zero`、`shrink_alpha=0`、
  `joint_uncert_weight=0`，其余网络、优化器、epoch 上限、验证早停规则与最新
  Full R3D 一致；
- training seed：只用 `2021`；不运行 `2022/2023`；
- 训练和验证阶段不允许读取 test；
- 验证：全部 `5,079` 个查询，每个 `100` samples，`20` 步；
- No-Retrieval 没有检索不确定性，因此不做无意义的 power 选择，只生成一套原始
  validation samples；
- 扩散范围校准：Full R3D 相同的 `8×7=56` 组合，并分别为 sample CRPS 和
  D3U-style CRPS_SUM 选择；原始 `1.0/1.0` 也保留；
- 测试：验证结果落盘并通过哈希绑定后，读取全部 `10,348` 个 test 查询，每个
  `100` samples；测试不得重新选择模型或扩散范围；
- 证据标签：
  `historically_test_exposed=1`、`prospective_untouched=0`、
  `paper_level_eligible=0`，并披露 training-seed variance 未估计。

## 总资源预算

| 项目 | 预计 | 硬上限 |
| --- | --- | --- |
| GPU | 4 张 RTX 2080 Ti 独占 | 同左，不允许 CPU fallback |
| 总时间 | 3–5 小时 | 12 小时 |
| 新增磁盘 | 27–33 GiB | 40 GiB |
| 概率样本 | validation/test 均 100/query | 固定，不得减少 |
| training seed | 2021 | 不得启动其他 seed |
| test access | validation 冻结后一次完整标准测试 | 不得提前读取 |

当前审计时四张 GPU 空闲，温度 `27–30°C`，每卡约 `11,010 MiB` 可用；主机
MemAvailable 约 `336 GiB`，磁盘约 `35 TiB` 可用，满足准备条件。

## 精确启动方案

正式入口将固定为：

```bash
RUN_ID=<严格 UTC 的 YYYYMMDDTHHMMSSZ> \
MODE=full \
CONFIRM_LONG_WEATHER_NO_RETRIEVAL=1 \
ACK_END_TO_END_TRAIN_VALIDATION_TEST=1 \
ACK_HISTORICALLY_TEST_EXPOSED=1 \
ACK_RESOURCE_BUDGET=12H_40G \
ACK_PROTOCOL_SHA256=2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5 \
PHYSICAL_GPUS=0,1,2,3 \
PYTHON=.venv/bin/python \
bash scripts/r3ddiff/run_weather_no_retrieval_end_to_end.sh
```

该入口尚未运行。收到确认后，下一 task 先做轻量实现和 dry-run/synthetic 检查，
确保它：

1. 调用已有 `VARIANT=no_retrieval` 训练路径并复用只含 train/val 的完整 compact
   cache；
2. 将训练 checkpoint/model SHA256 原子传给 validation 阶段；
3. 只生成一套 No-Retrieval validation samples，再执行与 Full 相同的 56 组合
   校准；
4. 把两套 validation 选择分别冻结并传给 test；
5. 在同一 canonical root 内原子保存 status、completion、parts 和 metrics；
6. 支持同根恢复，不新建替代结果根。

在上述入口和测试通过前，不会因为收到确认就跳过安全实现检查。

## 恢复与停止条件

- checkpoint、cache shard、sample part、status 和 completion 都采用原子落盘；
- 中断后只能在同一 root 读取校验并继续，不移动、覆盖或复制大型缓存；
- CUDA/NVML 异常立即停止，不回退 CPU；
- GPU 达到 `80°C`、主机可用内存低于 `64 GiB`、磁盘可用低于 `64 GiB`、
  新输出超过 `40 GiB` 或总时长超过 `12 h` 时停止；
- 发现 train/test leakage、身份不匹配、公平性冲突、test 提前访问，或需要修改
  冻结配置时停止并报告；
- 正常的训练→验证选择→测试阶段转换不再询问。

## 通俗确认文本

> 我确认按协议 SHA256
> `2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5`
> 启动 Weather-336-192 最新流程的 No-Retrieval 单种子连续实验：允许独占四张
> RTX 2080 Ti 最多 12 小时、新增最多 40 GiB；只用 training seed 2021；
> 连续完成训练、全部 5,079 个验证窗口的 100-sample 选择与 56 组合校准，
> 配置冻结后再读取全部 10,348 个测试窗口并以每窗口 100 samples 完成最终评分；
> 正常阶段切换无需再次确认；禁止 CPU fallback、其他训练 seed、test 驱动调参、
> 新 baseline 下载和大型产物移动/删除；接受
> `historically_test_exposed=1`、`prospective_untouched=0`、
> `paper_level_eligible=0`，并披露 training-seed variance 未估计。
