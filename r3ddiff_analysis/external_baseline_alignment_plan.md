# External Baseline Alignment Plan

日期：2026-07-11

本文档基于本地相邻仓库的只读检查，定义 R3D-Diff 下一阶段外部 baseline 对齐策略。当前不启动外部 baseline 训练。

## 1. 本地 baseline 仓库状态

| Baseline | Local Path | 可用内容 | 当前判断 |
| --- | --- | --- | --- |
| D3U | `/root/coding/D3U` | README、`utils/metrics.py`、SVQ 96/192 脚本、Weather checkpoint | 必须对齐，但本地协议是 96/192 |
| MMPD | `/root/coding/MMPD` | README、ETTm1/Weather/ECL/Traffic 脚本 | 最适合第一轮外部复现 |
| SimDiff | `/root/coding/SimDiff` | README、ETTm1/Weather/ECL/Traffic 脚本 | 重要 baseline，但默认协议不匹配 |
| TimeBridge | `/root/coding/TimeBridge` | README、generation/infill 配置说明 | 相关工作风险高，但不适合作为第一轮 forecasting 主表复现 |
| NsDiff / MG-TSD / MATSD / CNDiff | `/root/coding/*` | 本地存在 | 暂作为相关工作和附录候选 |

## 2. D3U 对齐

D3U 是最重要外部 baseline，因为它也是 deterministic/uncertain decoupling + residual diffusion 方向。

已确认：

- 官方仓库存在：`/root/coding/D3U`
- 指标实现存在：`/root/coding/D3U/utils/metrics.py`
- CRPS_SUM 定义为对通道求和后的序列做 19 个分位点 quantile CRPS，并用 `sum(abs(target.sum(-1)))` 归一化。
- 本项目当前 CRPS_SUM 已按 D3U 风格计算。

进一步审计结论：

- 本地存在 `scripts/SVQ/exp_study/{ettm1,weather,ECL,traffic}.sh`。
- 这些脚本使用 `seq_len=96`, `pred_len=192`，不是当前 R3D 的 `336/192`。
- 只发现 Weather checkpoint；ETTm1/ECL/Traffic checkpoint 没有找到。
- `pretrain_checkpoints/` 基本为空。

策略：

1. 先不训练 D3U。
2. 用 D3U metric 作为指标规范已经完成。
3. 主表先使用 D3U paper reported numbers 作为 D3U-compatible track，并把 R3D 的 336-strong-backbone track 与之分开。
4. 如果需要本地 D3U 复现，优先 Weather 96/192，因为只有 Weather checkpoint 可直接利用。

## 3. MMPD 对齐

MMPD 是第一轮最适合复现的外部 baseline。

已确认脚本：

- `/root/coding/MMPD/scripts/ettm1.sh`
- `/root/coding/MMPD/scripts/weather.sh`
- `/root/coding/MMPD/scripts/ECL.sh`
- `/root/coding/MMPD/scripts/Traffic.sh`

协议高度匹配：

| 项 | MMPD 脚本 | R3D 当前 |
| --- | --- | --- |
| `in_len` / `seq_len` | 336 | 336 |
| `out_len` / `pred_len` | 96, 192, 336, 720 | 当前 192 |
| samples | 100 | 100 |
| sampling steps | 20 | 20 |
| datasets | ETTm1, Weather, ECL, Traffic | ETTm1, Weather, ECL, Traffic |

差异：

- MMPD 主指标可能偏 MSE/MAE 和多模态点预测，需要确认其输出是否直接含 CRPS/CRPS_SUM。
- Output-format audit confirms MMPD saves CRPS, TopK MSE/MAE, MSE, and MAE to `metrics.txt`, but does not save raw samples or CRPS_SUM.
- ECL batch size 为 1，推理成本可能高。
- MMPD 使用自己的 `Decoder` backbone，而 R3D 当前基于 PatchTST residual memory；这要在论文中说明为“strong-backbone probabilistic wrapper”而不是相同 backbone 对比。

推荐：

- 第一轮外部 baseline 只跑 MMPD 336/192 的 ETTm1、Weather、ECL。
- ETTm1 tiny smoke has run successfully after NumPy compatibility repair and `num_workers=0`.
- MMPD now has optional sample export in local commit `ec6ea98`, producing `(batch, sample, pred_len, channels)` part files.
- R3D repo now has `tools/score_mmpd_sample_parts.py`, which computes sample CRPS plus D3U-style CRPS/CRPS_SUM from MMPD part files.

## 4. SimDiff 对齐

SimDiff 是重要对手，但默认脚本和当前协议不一致。

已确认：

- ETTm1 脚本默认 `seq_len=1440`, `pred_len=192`, `sample_times=50`
- Weather 脚本默认 `seq_len=1440`, `pred_len=672`
- ECL 脚本默认 `seq_len=720`, `pred_len=168`, `sample_times=50`

问题：

- 默认不是 336/192。
- 样本数是 50，不是 100。
- SimDiff 论文主张点预测更强，CRPS/CRPS_SUM 是否同协议输出需要检查。

策略：

- 暂不作为第一轮必须跑 baseline。
- 作为第二轮：将脚本改到 `seq_len=336, pred_len=192, sample_times=100` 后再评估。
- 如果修改过多导致不公平，主文用 reported protocol，附录做 aligned protocol。

## 5. TimeBridge 对齐

TimeBridge 是桥过程相关风险，但本地 README 表明其主要任务是 generation / infill，不是当前 supervised probabilistic forecasting。

策略：

- 不放第一轮主表。
- 在相关工作中明确区分：
  - TimeBridge：time-domain bridge prior for time series generation / infill。
  - R3D/FreqBridge line：conditional forecasting with deterministic backbone residuals and D3U-style CRPS/CRPS_SUM evaluation。
- 只有当审稿风险要求时，再探索能否改成 conditional forecasting baseline。

## 6. 最小外部 baseline 实验顺序

不要并行启动多个 baseline。按以下顺序：

1. **MMPD ETTm1-336-192 smoke**
   - 先确认能否输出 probabilistic samples 或 CRPS。
   - 不先跑 ECL。

2. **MMPD Weather-336-192**
   - 如果 ETTm1 smoke 成功，再跑 Weather。

3. **MMPD ECL-336-192**
   - 最后跑，因为 ECL 推理最慢。

4. **SimDiff aligned feasibility**
   - 只读/小 smoke，确认改成 336/192 是否合理。

## 7. 当前下一步唯一任务

**Plan the first non-smoke MMPD ETTm1-336-192 pilot budget。**

先不要跑完整 MMPD sweep。下一步应选择一个小但不荒谬的 MMPD ETTm1 pilot，例如 reduced epochs and limited test batches，用于验证趋势后再扩大。
