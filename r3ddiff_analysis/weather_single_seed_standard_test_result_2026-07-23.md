# Weather 单种子标准测试结果

日期：`2026-07-23`

轻量、可提交的核验指标：
`r3ddiff_analysis/weather_single_seed_standard_test_metrics_2026-07-23.json`。

## 结论

Weather-336-192 Full R3D seed `2021` 的连续标准测试正常完成。运行
`20260723T061914Z` 在同一输出根内依次完成 train-only test cache、全部
`10,348 × 100` 样本和三套冻结评分，没有中途重新确认或配置变化。

最终状态：

```text
exit_code=0
reason=standard_test_complete
ended_at=2026-07-23T07:52:35Z
```

证据标签固定为：

```text
single_seed_standard_benchmark_test
historically_test_exposed=1
prospective_untouched=0
paper_level_eligible=0
training_seed_variance=not_estimated
```

## 覆盖与身份

- test cache：`81/81` immutable shards，`10,348/10,348` rows；
- samples：`2,587/2,587` immutable parts，`10,348/10,348` queries；
- 每个 query：`100` probabilistic samples；
- selected power：`0.5`；
- checkpoint SHA256：
  `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`；
- model SHA256：
  `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`；
- validation selection SHA256：
  `51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3`；
- test protocol SHA256：
  `92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835`；
- `COMPLETE` 中的 metrics SHA256 与 `test_metrics.json` 实际 SHA256 均为
  `1713d942a99e2bfa07ecb94178e6bf58527d2b6e7be3599ffa357e4f0851160c`。

Runner PID `239337` 及其所有 children 已退出；runner/cache locks 均空闲。

## 冻结测试指标

| configuration | sample CRPS | D3U-style CRPS_SUM | PICP90 |
| --- | ---: | ---: | ---: |
| raw `(sum=1.0,residual=1.0)` | 0.2030117570 | 0.2723558310 | 0.7678835 |
| CRPS-specific `(sum=3.0,residual=0.5)` | **0.1985570374** | 0.2786705748 | 0.7738612 |
| CRPS_SUM-specific `(sum=1.5,residual=0.75)` | 0.2020085304 | **0.2631095840** | 0.7176214 |

两套 metric-specific calibration 必须分别报告，不能暗示一个 joint
configuration 同时得到两个最优值。PICP90 undercoverage 仍然明显。

点预测比较：

| metric | backbone | R3D sample mean | relative change |
| --- | ---: | ---: | ---: |
| MSE | 0.1953742229 | 0.1937339907 | -0.8395% |
| MAE | 0.2418370368 | 0.2415351763 | -0.1248% |

因此 1% point non-regression gate 通过；test 结果没有改变任何冻结选择。

## 资源与安全

- 保守 launch-to-end wall time：约 `1 h 33 m 21 s`，低于 `8 h`；
- final root size：`18,368,427,278 B`，约 `17.11 GiB`，低于 `32 GiB`；
- GPU 0--3 max temperature：`70/56/58/56 C`；
- max used memory：`591/485/485/485 MiB`；
- max sampled utilization：`40/38/37/35%`；
- monitor 未记录 thermal slowdown；
- 没有 validation reselection、checkpoint retraining、No-Retrieval training、
  CPU fallback 或其他 seed。

## QQ 完成通知

完成状态、覆盖率和主要指标已经通过绑定的官方 QQ 机器人主动发送。另有独立
tmux daemon `training-completion-monitor` 每 `30 s` 检查已注册任务，区分正常
完成、失败、PID 身份不匹配和无状态退出；QQ 投递失败每 `300 s` 重试且成功后
去重。其状态位于：

```text
/root/.local/state/qqbot-training-monitor/
```

新任务必须在启动时用准确 PID、启动身份、status file 和 completion marker
注册。该容器没有可用 systemd/cron，因此机器重启后需要重新启动 tmux 服务。

## 大型未提交产物

```text
r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z/
```

该根约 `17.11 GiB`，包含 compact cache、`2,587` 个 sample parts、日志和评分
结果；不提交 Git。
