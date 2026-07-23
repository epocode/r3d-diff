# Weather 单 seed 最终测试启动审计

日期：`2026-07-23`

## 结论

技术结论是 **GO**：Weather-336-192 Full R3D seed `2021` 已完成训练和 validation 选参，现有 checkpoint、train-only retrieval cache、冻结选择和四卡环境足以执行标准测试。运行结论暂为 **NO-GO，等待一次新的明确确认**。本审计没有打开 `test.npz` 中的数组，没有创建测试输出、采样或打分。

这次测试不是继续调参。它只把 validation 已经选定的配置用于全部 `10,348` 个标准测试窗口，每个窗口生成 `100` 个概率样本，然后连续完成原始结果与两套分指标校准结果的打分。测试结果不会反过来改变 checkpoint、power 或 calibration。

## 冻结配置

- 数据：Weather，`seq_len=336`，`pred_len=192`，`features=M`，`21` channels。
- 单一训练 seed：`2021`；training-seed variance 未估计。
- checkpoint SHA256：`017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`。
- model-state SHA256：`f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`。
- compact training-cache identity：`582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`。
- validation selection SHA256：`51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3`。
- validation protocol SHA256：`415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`。
- standard-test protocol SHA256：`92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835`。
- validation 选择的 power：`0.5`。
- raw scales：`(sum=1.0, residual=1.0)`。
- sample CRPS 专用 scales：`(sum=3.0, residual=0.5)`。
- D3U-style CRPS_SUM 专用 scales：`(sum=1.5, residual=0.75)`。
- `100` samples/query，`20` sampling steps，query chunk `4`，预计 `2,587` 个原子 part。

两套 calibration 是分别由 validation 为两个指标选择的，必须分别标注，不能描述成同一配置同时达到两个最优值。

## 数据隔离核查

- 标准 test 查询数 `10,348` 来自既有 Weather split 元数据和 archive 中央目录身份；审计没有加载 test arrays 或 targets。
- 测试缓存入口只把 `train` 作为检索库；test history 仅作为 query，test future 不参与检索。
- history mean/std 会从 `train.x` 重算并与已冻结 training-cache identity 比对。
- residual mean/std 只从 train residual 重算并比对。
- test target 仅随最终测试缓存保存，用于确认后的最终评分；它不参与最近邻、power、checkpoint 或 calibration 选择。
- 完整流程禁止 validation reselection、checkpoint retraining、No-Retrieval 训练、CPU fallback 和其他 seed。

现有 Weather memory 的 provenance 已经是 historically test-exposed，因此结果必须永久保留：

- `historically_test_exposed=1`
- `prospective_untouched=0`
- `paper_level_eligible=0`

这不否定标准测试的工程完整性，但禁止把它包装成从未接触过测试集的 prospective paper-level 证据。

## 程序与恢复能力

原测试采样和评分程序只接受 Traffic 的固定参数，不能直接用于 Weather。本阶段将它们参数化，同时保留 Traffic 默认行为，并增加 Weather 专用的 confirmation-gated runner。

runner 在打开 test 前检查所有 checkpoint/cache/protocol/code identities、干净 Git、四张 RTX 2080 Ti、无竞争 GPU 进程、内存、磁盘和温度。确认后按同一命令连续执行：

1. 建立或验证只从 train 检索的 compact test cache；
2. 生成全部 `100`-sample parts；
3. 对 raw、CRPS 校准配置和 CRPS_SUM 校准配置分别评分；
4. 写入最终 metrics 与原子完成标记。

缓存 shard 和 sample part 均使用原子写入；重启后会校验并跳过完整部分。独立日志、PID、status、五秒 GPU monitor、全局四卡锁和 output 锁都位于同一 UTC output root。NVML、温度、内存、磁盘、输出大小或累计时间越界时 fail closed，不允许转到 CPU。

## 资源预算

当前只读检查：四张 RTX 2080 Ti 均空闲，`27--30 C`、`1 MiB`、`0%`，无 thermal slowdown；`MemAvailable=352,832,168 KiB`；磁盘可用 `37,126,296,576 KiB`；没有 R3D 训练、采样或评分进程。

- samples 的精确 float32 payload 约 `15.54 GiB`。
- target/mu/prior 约 `0.47 GiB`。
- compact test cache 按当前字段估算约 `1.09 GiB`，加 manifests、metrics、日志和文件格式开销后预计新增总量约 `18--22 GiB`。
- 硬上限：新增 output root 不超过 `32 GiB`；启动与运行期间至少保留 `64 GiB` host available memory 和 `64 GiB` disk free。
- validation 实测按 `10,348/5,079` 放大，采样约 `15` 分钟；test cache 重算 train features/retrieval 预计 `2--4` 小时；三套固定评分预计 `0.5--1` 小时。总计预计 `3--5` 小时，硬上限 `8` 小时。
- 预期 GPU 显存低于 `1 GiB/card`；温度硬上限 `80 C`，每五秒监控一次。上述时间是保守工程估计，不是性能承诺。

## 精确启动方式（不要在未确认时执行）

确认后使用一个新的 UTC root；采样和评分由同一个 runner 连续完成：

```bash
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
OUTPUT_ROOT="r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/${RUN_ID}"
BOOTSTRAP="/tmp/weather_seed2021_standard_test_${RUN_ID}.bootstrap.log"
nohup setsid env \
  MODE=full \
  RUN_ID="${RUN_ID}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  CONFIRM_LONG_WEATHER_TEST=1 \
  ACK_SINGLE_SEED_STANDARD_TEST=1 \
  ACK_HISTORICALLY_TEST_EXPOSED=1 \
  ACK_RESOURCE_BUDGET=8H_32G \
  ACK_PROTOCOL_SHA256=92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835 \
  bash scripts/r3ddiff/eval_weather_single_seed_standard_test.sh \
  >"${BOOTSTRAP}" 2>&1 </dev/null &
```

启动必须在本审计提交后的干净 `main` 上执行。runner 会把实际 launch Git 写进不可变 manifest；任何代码或 identity 变化都会停止。

## 所需的一次确认文本

> 我确认启动 Weather-336-192 Full R3D seed 2021 的最终标准测试；允许独占四张 RTX 2080 Ti 最多 8 小时并新增最多 32 GiB；使用全部 10,348 个测试窗口、每窗口 100 samples、冻结 power 0.5，CRPS 使用 scales 3.0/0.5，CRPS_SUM 使用 scales 1.5/0.75；允许一次性读取 Weather test，并连续完成 train-only test cache、sampling 和 scoring，中间无需再次确认；禁止 validation 重新选参、checkpoint retraining、No-Retrieval 训练、CPU fallback 和其他 seed；承认结果 historically_test_exposed=1、prospective_untouched=0、paper_level_eligible=0，且 training-seed variance 未估计；使用协议 SHA256 92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835。

只有收到这段完整确认后才能打开 Weather test 并启动。确认后正常阶段切换不再暂停；只有安全失败、身份变化、数据泄漏风险或资源上限风险才停。
