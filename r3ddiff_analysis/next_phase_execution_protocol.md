# R3D-Diff 下一阶段执行协议

日期：2026-07-11

本文档用于后续 Codex 持续执行任务时接上当前状态，避免重复审计、重复训练或把 pilot 结果误写成正式结论。

## 1. 投稿目标

当前目标维持为 ICASSP、IJCNN 或相近 CCF C/B 会议级别的概率时间序列预测论文。现阶段不应宣称已经具备 CCF-A 主表强度；更合理的定位是先完成一条严谨、可复现、证据边界清晰的中等规模实验链。

## 2. 当前研究问题

核心问题不是“检索一定有用”，而是：

> 历史窗口相似不保证未来预测残差一致；朴素 residual retrieval 可能注入有害残差。R3D-Diff 是否能通过保守 residual prior、retrieval uncertainty 和 sum-decomposed calibration，在不损害点预测的前提下改善 CRPS 与 CRPS_SUM？

当前最稳妥的方法表述：

> Conservative residual retrieval 提供候选残差结构，diffusion 负责样本生成，validation-selected common/idiosyncratic calibration 决定跨通道共同不确定性应被信任多少。

## 3. 当前证据等级

| 数据集 | 当前最好证据 | 等级 | 结论边界 |
| --- | --- | --- | --- |
| ETTm1-336-192 | q512、100 samples、Full R3D vs no-retrieval、OOF residual audit | 中等 | 支持“朴素检索有害，但保守检索扩散优于无检索扩散” |
| Weather-336-192 | q512 + q2048、100 samples、common-scale repair | 中等偏强 | 支持“检索有助于 CRPS/coverage，但 common component 需要降低” |
| ECL-336-192 | q512 Full R3D + no-retrieval + low-common transfer | 中等 | 支持“Full R3D 超过 no-retrieval；Weather 低 common 不可直接迁移；ECL 更需要 common component” |
| Traffic-336-192 | q64、4 samples、full-channel sanity check | 弱 | 仅支持“Traffic 不明显符合 Weather 低 common 模式”，不能用于主表 |

所有这些仍是 fixed-query/internal evidence，不是完整 full-test main table。

## 4. 已完成且可复用成果

- ETTm1 OOF residual audit 已证明 in-sample residual bank 偏乐观，OOF residual 更宽。
- ETTm1 naive retrieval / similarity prior 在 val/test 上都明显损害 MSE，oracle top-k 也没有超过 base。
- ETTm1 Full R3D q512 优于 no-retrieval residual diffusion：
  - Full R3D：CRPS `0.279280`，CRPS_SUM `0.525020`
  - No retrieval：CRPS `0.297285`，CRPS_SUM `0.550100`
- Weather repaired Full R3D q2048：
  - `sum_scale=0.5`，CRPS `0.210962`，CRPS_SUM `0.268209`
  - 相比原始 `sum_scale=1.0` 同时改善 CRPS 与 CRPS_SUM。
- ECL low-common transfer check 失败：
  - 原始 `sum_scale=2.0`：CRPS `0.187019`，CRPS_SUM `0.127031`
  - Weather-style `sum_scale=0.5`：CRPS `0.188924`，CRPS_SUM `0.145090`
- ECL Full R3D 优于 no-retrieval residual diffusion：
  - Full R3D：CRPS `0.187019`，CRPS_SUM `0.127031`
  - No retrieval：CRPS `0.191800`，CRPS_SUM `0.131613`
- Traffic q64_s4 sanity check：
  - `sum_scale=0.5`：CRPS `0.237527`，CRPS_SUM `0.170559`
  - `sum_scale=1.5`：CRPS `0.237127`，CRPS_SUM `0.164499`

## 5. 当前采用 Continue / Repair / Restart

选择：**Continue + 局部 Repair**。

理由：
- ETTm1 与 Weather 已经显示 Full R3D 相对 no-retrieval 有有效增益。
- Weather 的问题可通过 common-scale repair 解释并修复。
- ECL 与 Traffic 说明 common-scale 不是全局固定规则，而是数据集/预测长度相关的校准轴。
- 目前没有发现需要 Restart 的根本性问题。

## 6. 不能再泛化的结论

当前不能声称：

- R3D-Diff 已在绝大多数数据集超过所有 baseline。
- Traffic 已有正式 full-channel 100-sample 结论。
- 一个固定 `sum_scale` 可以跨数据集通用。
- learned reliability gate 已被证明是核心贡献。
- residual retrieval 本身一定可靠。

当前可以声称：

- 朴素 residual retrieval 的风险已被 ETTm1 OOF audit 支持。
- residual diffusion without retrieval 是必要内部 baseline，且在 ETTm1/Weather 上不足以解释 Full R3D 的最佳表现。
- channel-common calibration 是独立且关键的概率预测校准轴。

## 7. 下一阶段最小实验协议

正式进入主实验前，先固化以下最小协议：

| 项 | 设置 |
| --- | --- |
| 数据集优先级 | ETTm1、Weather、ECL；Traffic 暂缓到有足够预算时 |
| seq_len / pred_len | 336 / 192 |
| 样本数 | 最终报告 100 samples |
| 采样步数 | 20 steps |
| 指标 | MSE、MAE、CRPS、D3U-style CRPS_SUM、PICP90 |
| 主比较 | Full R3D、No-retrieval residual diffusion、PatchTST base、外部 baseline |
| 校准 | 每个数据集用 validation 选择 `sum_scale` 与 `residual_scale` |
| 证据门槛 | 至少 ETTm1、Weather、ECL 三个数据集上形成同协议表格后，再判断是否扩展 Traffic/full-test |

## 8. Baseline 状态

当前 baseline shortlist 仍是：

- D3U：最高优先级 residual diffusion baseline。
- MMPD：patch diffusion / 2026 强相关 baseline。
- SimDiff：端到端 probabilistic diffusion baseline。
- TimeBridge：桥过程相关风险 baseline。
- PatchTST：确定性点预测骨干/非概率下界。

下一步不应立即跑完整 baseline。应先把内部 Full R3D / no-retrieval / repaired calibration 表格做成同协议可读版本，再决定外部 baseline 的最小复现实验。

## 9. 必须暂停并询问用户的情况

以下情况必须暂停：

- 需要训练新的 fold PatchTST 或 OOF backbone。
- 需要启动 full Traffic 采样、full-test 采样或其它长时间 GPU 任务。
- 没有有效 NVIDIA GPU；此时立即停止，不回退 CPU。
- 需要删除、覆盖 checkpoint、memory、sample cache 或大日志。
- 发现当前主张必须改成 Restart 或改论文问题定义。
- 需要下载大量新论文代码或数据，而仓库/相邻目录没有现成资源。

## 10. 当前下一步唯一任务

**定义最小 full-test / external-baseline comparison table：决定哪些数据集、哪些 baseline、哪些 horizon 先进入投稿级验证。**

这个任务不需要训练，不需要采样，也不需要 GPU。完成后再决定是否申请 full-test 预算或启动外部 baseline 对齐。
