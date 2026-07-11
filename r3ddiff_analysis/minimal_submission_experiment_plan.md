# R3D-Diff Minimal Submission Experiment Plan

日期：2026-07-11

本文档定义下一阶段最小但有说服力的投稿级实验协议。目标是把当前 fixed-query internal evidence 推进到 ICASSP、IJCNN 或相近 CCF C/B 会议可接受的实验形态，同时避免过早启动 Traffic full sampling 或全量外部 baseline sweep。

## 1. 当前实验立足点

内部消融已经形成三数据集 anchor：

- ETTm1-336-192：Full R3D 在 q512 与 q2048 都优于 no-retrieval residual diffusion。
- Weather-336-192：Full R3D repaired 在 q512 与 q2048 都优于 no-retrieval residual diffusion。
- ECL-336-192：Full R3D 优于 no-retrieval residual diffusion。

概率指标比较单元：

- CRPS：3/3 胜出。
- CRPS_SUM：3/3 胜出。
- 合计：6/6 胜出。

这只证明内部消融有效，还不能证明超过外部 baseline。

## 2. 最小投稿级主表

主表先聚焦 `seq_len=336, pred_len=192`，因为当前证据、memory、checkpoint 和 cached samples 最完整。

| Dataset | Full R3D | No-retrieval | PatchTST | D3U | MMPD/SimDiff/TimeBridge |
| --- | --- | --- | --- | --- | --- |
| ETTm1 | 必做 | 必做 | 必做 | 必做 | 选做 1 个 |
| Weather | 必做 | 必做 | 必做 | 必做 | 选做 1 个 |
| ECL | 必做 | 必做 | 必做 | 必做 | 选做 1 个 |
| Traffic | 暂缓 | 暂缓 | 可只列已有弱证据，不进主表 | 暂缓 | 暂缓 |

主表指标：

- MSE
- MAE
- CRPS
- CRPS_SUM

附表或补充指标：

- PICP90
- sample std
- calibration scale selected by validation

## 3. Baseline 优先级

### Tier 1：必须对齐

| Baseline | 理由 | 当前策略 |
| --- | --- | --- |
| PatchTST | 点预测骨干，证明概率模块不损害 mean forecast | 直接用 residual memory 里的 `mu` 计算 full-test MSE/MAE |
| No-retrieval residual diffusion | 内部必要消融 | 已有 q512；下一步补 full-test 或更大 fixed-query |
| D3U | residual diffusion 最关键外部对手 | 优先查已有 D3U 结果/代码，先做协议对齐表 |

### Tier 2：资源允许时加入

| Baseline | 理由 | 当前策略 |
| --- | --- | --- |
| MMPD | patch diffusion 强相关 | 先引用/复现共同数据集 336/192 |
| SimDiff | end-to-end diffusion 代表 | 若官方代码可快速跑，再加入 |
| TimeBridge | bridge 相关审稿风险 | 若任务设置可转为条件预测，再加入；否则作为相关工作重点讨论 |

## 4. Full-Test 推进顺序

不要直接跑全部数据集 full-test。按以下 gate 推进：

1. **Full-test / larger-query scoring feasibility check**
   - 先确认 ETTm1、Weather、ECL 的 full-test sample cache 是否已有。
   - 若已有，优先 cached scoring。
   - 若没有，先做 q2048 或 q4096 扩大验证，不直接上 Traffic。
   - ETTm1 q2048 和 Weather q2048 已完成，下一步优先外部 baseline / full-test planning。

2. **三数据集 full-test / large-query R3D**
   - ETTm1、Weather、ECL。
   - Full R3D 和 no-retrieval 都要同预算。
   - 100 samples，20 sample steps。

3. **D3U 对齐**
   - 先读 `/root/coding/D3U` 的配置和指标实现。
   - 复用 D3U metrics 公式，保持 CRPS_SUM 一致。
   - 若 D3U 官方 horizon/seq_len 不完全一致，明确写成 D3U-compatible track 和 336-strong-backbone track。

4. **Traffic 再决定**
   - 只有前三个数据集仍稳定胜出时，再考虑 Traffic full sampling。
   - Traffic 至少需要 q512/100-sample 才能进入任何比较单元。

## 5. 最小胜出规则

投稿级 claim 应使用两层规则：

### 内部消融规则

- 数据集：ETTm1、Weather、ECL
- 模型：Full R3D vs no-retrieval residual diffusion
- 概率单元：`dataset × {CRPS, CRPS_SUM}`
- 门槛：至少 4/6 胜出
- 当前 fixed-query 状态：6/6 胜出

### 外部 baseline 规则

- 数据集：至少 ETTm1、Weather、ECL
- Baseline：PatchTST、D3U，资源允许再加 MMPD 或 SimDiff
- 概率单元：`dataset × {CRPS, CRPS_SUM}`
- 门槛：至少 60% 胜出，且不能在 Weather/ECL 这种多变量联合指标上系统性失败
- 点预测：MSE/MAE 不得相对 PatchTST 恶化超过 0.5%，超过则必须解释为概率校准 trade-off

## 6. 推荐下一步唯一任务

**准备 external-baseline/full-test planning。**

检查目标：

- 明确 D3U/PatchTST/MMPD/SimDiff 哪些可以在 336/192 或 D3U-compatible track 上公平对齐。
- 先使用已有官方结果和相邻仓库结果，缺失时再考虑运行。
- full-test 预算优先 ETTm1、Weather、ECL；Traffic 暂缓。

如果需要新采样：

- 先运行 `nvidia-smi`。
- GPU 正常后才启动。
- 优先 ETTm1 或 Weather；暂不启动 Traffic full sampling。

## 7. 暂缓事项

- 暂缓 Traffic full-channel 100-sample。
- 暂缓全 horizon sweep。
- 暂缓同时复现 MMPD、SimDiff、TimeBridge。
- 暂缓 learned reliability gate 作为主贡献；它目前更适合做 negative/ablation discussion。
