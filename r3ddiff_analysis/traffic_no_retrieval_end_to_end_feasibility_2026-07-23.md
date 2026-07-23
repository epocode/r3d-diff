# Traffic latest-flow No-Retrieval 连续实验方案

日期：`2026-07-23`

## 决定

技术上 **GO**，执行上 **NO-GO，等待用户一次性确认**。本阶段没有启动训练、
validation sampling、full-test sampling 或 scoring。

冻结协议：

```text
r3ddiff_analysis/traffic_no_retrieval_end_to_end_protocol_v1.json
SHA256=532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d
```

Traffic Full R3D 专项审计已通过，因此无需成对重跑 Full R3D。唯一实验是用相同
单种子政策和相同适用 validation/calibration 预算补齐 No-Retrieval。

## 完整范围

- 数据：Traffic，`336→192`，862 通道；
- training seed：2021；禁止 2022/2023；
- 模型：`prior_mode=zero`、`shrink_alpha=0`、
  `joint_uncert_weight=0`，网络、优化器、epoch 上限与 validation early stopping
  预算对齐 Full R3D；
- 训练：复核并只读复用 identity 为 `6c1085…f43` 的 train/val compact cache；
  checkpoint 只由 validation loss 选择，训练阶段 test access 禁止；
- validation：全部 1,565 queries、100 samples/query、20 steps、392 parts；
  No-Retrieval 不做无意义的 power sweep；
- calibration：与 Full R3D 相同的 `8×7=56` 行，对 sample CRPS 与 CRPS_SUM
  分别选择，同时保留 raw `(1,1)`；
- test：validation selection 原子冻结并哈希绑定后，才允许读取全部 3,317
  queries；100 samples/query、20 steps、830 parts；只评分 raw 和两套冻结尺度；
- 不得根据 test 结果重新训练、换 checkpoint、改尺度或改结构。

## 资源估算

| 项目 | 预计 | 硬边界 |
| --- | --- | --- |
| GPU | 4 张 RTX 2080 Ti 独占 | 不允许 CPU fallback |
| 总时间 | 32–40 小时 | 48 小时 |
| 新增磁盘 | 300–325 GiB | 400 GiB |
| host memory | 66–80 GiB | 启动需 200 GiB 可用；运行低于 64 GiB fail-closed |
| 磁盘余量 | 当前约 35 TiB | 启动需 512 GiB；运行低于 64 GiB fail-closed |
| temperature | 持续记录 | 不设数值上限；hardware thermal slowdown 时 fail-closed |
| test access | validation 冻结后一次完整标准测试 | 不得提前读取 |

估算来自已完成 Traffic Full R3D training、三 power validation 和完整 test 的实测：
单 validation power 约 91 GiB，完整 test 流程约 208 GiB；训练 compact cache
已存在且只读复用。保留 400 GiB 是为了 status、metrics、checkpoint、test cache
与文件系统 apparent-size 波动。

## 恢复与停止条件

- 单一 canonical root，checkpoint、status、cache shard、sample part、completion
  与 metrics 原子落盘；
- 中断只允许同根恢复，恢复前逐项验证成功阶段和 SHA256，不创建替代结果根；
- CUDA/NVML 异常、CPU fallback 尝试、hardware thermal slowdown、leakage、
  身份/协议不匹配、资源越界、test 提前访问或需要改变冻结配置时立即停止；
- 正常训练→validation 选择/校准→冻结 test 的阶段切换不重复询问。

## 精确启动命令

下一 task 先实现并通过该入口的 dry-run/synthetic/identity 测试；实现通过后仍使用
同一确认范围直接启动，不再二次询问：

```bash
run_id=$(date -u +%Y%m%dT%H%M%SZ)
RUN_ID="${run_id}" \
MODE=full \
CONFIRM_LONG_TRAFFIC_NO_RETRIEVAL=1 \
ACK_END_TO_END_TRAIN_VALIDATION_TEST=1 \
ACK_STANDARD_TEST_REPORTING_POLICY=1 \
ACK_RESOURCE_BUDGET=48H_400G \
ACK_PROTOCOL_SHA256=532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d \
PHYSICAL_GPUS=0,1,2,3 \
PYTHON=.venv/bin/python \
bash scripts/r3ddiff/run_traffic_no_retrieval_end_to_end.sh
```

入口在本审计阶段尚未创建或执行；下一 task 的第一步是从已验证 Weather
end-to-end runner 和 Traffic standard runner 组合出该入口，并在任何 test access
前完成轻量测试与身份门禁。

## 通俗确认文本

> 我确认按协议 SHA256
> `532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d`
> 执行 Traffic-336-192 latest-flow No-Retrieval 单种子连续实验：允许独占四张
> RTX 2080 Ti 最多 48 小时、新增最多 400 GiB；只用 training seed 2021；
> 先完成训练，再对全部 1,565 个 validation 窗口做每窗口 100 samples 和
> 56 行误差尺度校准，冻结 checkpoint 与两套 metric-specific 配置后，读取全部
> 3,317 个 test 窗口并以每窗口 100 samples 完成 raw/校准评分。确认范围包含
> 入口实现、轻量 dry-run/synthetic/identity 测试和通过门禁后的正式连续运行，
> 正常阶段切换无需再次确认。禁止 CPU fallback、其他训练 seed、test-driven
> retuning、baseline 下载和大型产物移动/删除/压缩/覆盖；不设置数值 GPU 温度
> 上限，但持续记录温度并在 hardware thermal slowdown 时 fail-closed；结果披露
> 一个 training seed、100 probabilistic samples/query、training-seed variance
> 未估计。
