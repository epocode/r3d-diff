# FreqBridge-TS 研究记忆文件

本文件为 kiro-cli 默认 agent 自动加载的项目上下文，汇总当前研究目标、对比基线、评估协议与已知问题。

## 1. 研究主题

**FreqBridge: Frequency-Guided Diffusion Bridge for Probabilistic Time Series Forecasting**

一句话命题：*将扩散过程从各向同性高斯噪声替换为频域引导的桥过程（Bridge Process），使前向过程保留低频趋势信息、逐步破坏高频细节，从而让反向去噪自然地实现从粗到细的预测生成，同时通过跨通道频谱对齐显著提升 CRPS_SUM。*

### 1.1 核心创新点（与现有方法的本质区别）

| 对比对象 | 它做了什么 | FreqBridge 的区别 |
|----------|-----------|-------------------|
| D3U (ICLR'25) | 确定性/不确定性解耦，残差扩散 | FreqBridge 不做简单残差，而是用**频域桥**直接连接历史频谱到未来频谱，前向过程有结构 |
| MMPD (ICLR'26) | Patch-level 扩散 loss + GMM 多模态推理 | FreqBridge 在**频域**做 patch 扩散，天然对齐时间粒度；且用 bridge 而非 DDPM |
| SimDiff (AAAI'26) | 端到端 Transformer + RevIN + Median-of-Means | FreqBridge 同样端到端，但扩散空间是频域而非时域，且有结构化先验 |
| NsDiff (ICML'25) | 非平稳噪声调度 | FreqBridge 的频域桥天然处理非平稳（低频=趋势保留，高频=噪声注入） |
| MATSD (ICML'25) | Moving Average 作为扩散转移核 | FreqBridge 用 FFT 频带分离代替 MA 滤波，更精确且可学习 |
| MG-TSD (ICLR'24) | 多粒度引导扩散步 | FreqBridge 的频带自然对应多粒度，但通过桥过程统一建模而非手动分配步数 |
| StaTS (under review) | 可学习 beta schedule + 频谱平坦度约束 | FreqBridge 不学 beta，而是直接在频域定义桥端点，schedule 由频带能量自动决定 |
| CNDiff (ICML'25) | 非线性数据变换 T_phi | FreqBridge 的 FFT 是确定性可逆变换，不需要额外学习 T_phi |
| TimeBridge (KDD'26) | Bridge model 用于时序生成 | TimeBridge 做无条件生成，FreqBridge 做条件预测；且 FreqBridge 在频域而非时域建桥 |

### 1.2 方法概述

**核心思想**：传统扩散模型的前向过程将数据 $x_0$ 逐步加噪到纯高斯 $x_T \sim \mathcal{N}(0, I)$，这对时序预测是浪费的——我们已经有历史信息可以构造一个比纯噪声好得多的先验。FreqBridge 的做法是：

1. **频域分解**：将未来序列 $Y \in \mathbb{R}^{H \times C}$ 做 rFFT 得到频谱 $\hat{Y} \in \mathbb{C}^{F \times C}$，其中 $F = H//2 + 1$
2. **频域桥先验**：用历史序列的频谱外推作为桥的终点 $\hat{Y}_T$（而非纯噪声），前向过程是从 $\hat{Y}_0$（真实未来频谱）到 $\hat{Y}_T$（历史外推频谱 + 高频噪声）的插值桥
3. **频带自适应调度**：低频带（趋势）在前向过程中几乎不被破坏，高频带（细节/噪声）被快速破坏——这意味着反向过程先恢复高频细节，最后微调低频趋势
4. **跨通道频谱注意力**：在去噪器中加入 channel-frequency attention，使不同通道的相同频带可以交互信息，直接建模通道间联合分布（解决 CRPS_SUM 问题）
5. **端到端训练**：不需要预训练骨干，整个模型一起训练

### 1.3 数学形式

#### 前向桥过程

给定未来真实频谱 $\hat{Y}_0$ 和桥终点 $\hat{Y}_T$（由条件网络从历史生成），定义：

$$\hat{Y}_t = (1 - \alpha_t) \hat{Y}_0 + \alpha_t \hat{Y}_T + \sigma_t \epsilon, \quad \epsilon \sim \mathcal{N}_\mathbb{C}(0, I)$$

其中 $\alpha_t \in [0, 1]$ 是插值系数，$\sigma_t$ 是噪声强度。关键设计：

- **频带自适应**：$\alpha_t^{(f)}$ 和 $\sigma_t^{(f)}$ 对不同频率 $f$ 不同
  - 低频（$f < f_{\text{low}}$）：$\alpha_t$ 增长慢，$\sigma_t$ 小 → 趋势信息保留
  - 高频（$f > f_{\text{high}}$）：$\alpha_t$ 增长快，$\sigma_t$ 大 → 细节被快速破坏
- 具体参数化：$\alpha_t^{(f)} = \alpha_t^{\text{base}} \cdot w(f)$，其中 $w(f) = \text{sigmoid}(\gamma \cdot (f - f_0))$ 是可学习的频率权重

#### 桥终点构造（条件网络）

$$\hat{Y}_T = \text{CondNet}(X) = \text{FFT}(\text{LinearExtrapolation}(X)) + \text{LearnableCorrection}(X)$$

- `LinearExtrapolation`：简单的线性外推（DLinear 风格），提供粗略的频谱先验
- `LearnableCorrection`：轻量 MLP 修正，使桥终点更接近真实分布

#### 反向去噪过程

$$\hat{Y}_{t-1} = \frac{1-\alpha_{t-1}}{1-\alpha_t}(\hat{Y}_t - \alpha_t D_\theta(\hat{Y}_t, t, \text{cond})) + \alpha_{t-1} D_\theta(\hat{Y}_t, t, \text{cond}) + \tilde{\sigma}_t \epsilon$$

其中 $D_\theta$ 是去噪器，预测 $\hat{Y}_0$（x_start 参数化）。

#### 去噪器架构：Frequency-Channel Transformer

```
Input: noisy_freq_spectrum (B, F, C) complex → split to (B, F, 2C) real
       + timestep t
       + condition (from history encoder)

Layers:
  1. Frequency Patch Embedding: group adjacent freq bins into patches
  2. Channel-Frequency Attention Blocks (×N):
     - FreqAttn: attention across frequency patches (per channel)
     - ChanAttn: attention across channels (per frequency patch)  ← 关键！建模通道联合分布
     - adaLN-Zero conditioning on timestep + condition
  3. Output: predicted clean spectrum (B, F, 2C) → complex → iFFT → (B, H, C)
```

**Channel Attention 是解决 CRPS_SUM 的关键**：现有方法（D3U、IARD-Lite）都是 channel-independent 采样，导致通道间联合分布质量差。FreqBridge 在频域中让通道交互，使得同一频率的不同通道可以协调生成。

### 1.4 为什么这个方案有创新性

1. **频域桥过程是全新的**：没有任何现有时序扩散论文在频域定义桥过程。TimeBridge 在时域做桥但只做生成；MATSD 用 MA 滤波但不是桥；NsDiff 改 schedule 但仍是标准 DDPM
2. **频带自适应是自然的归纳偏置**：时序数据的不确定性天然集中在高频，低频趋势相对确定。这个先验被硬编码进扩散过程本身，而非作为后处理
3. **跨通道频谱注意力直接解决 CRPS_SUM**：这是所有 channel-independent 方法的痛点，FreqBridge 在架构层面解决
4. **端到端简洁**：不需要两阶段训练（先骨干后扩散），不需要复杂的 gate/schedule MLP

## 2. 模型架构详细设计

### 2.1 整体流程

```
Training:
  X (B, L, C) → HistoryEncoder → cond (B, d_cond)
                                → bridge_endpoint (B, F, C) complex
  Y (B, H, C) → rFFT → Y_hat_0 (B, F, C) complex
  
  t ~ Uniform(0, T)
  Y_hat_t = bridge_forward(Y_hat_0, bridge_endpoint, t)  # 频域桥前向
  
  Y_hat_0_pred = Denoiser(Y_hat_t, t, cond)  # 预测干净频谱
  
  Loss = ||Y_hat_0_pred - Y_hat_0||^2  (频域 MSE)
       + λ_time * ||iFFT(Y_hat_0_pred) - Y||^2  (时域 MSE，确保时域质量)

Inference:
  X → HistoryEncoder → cond, bridge_endpoint
  Y_hat_T = bridge_endpoint + σ_T * noise  # 从桥终点开始
  for t = T, T-1, ..., 1:
      Y_hat_0_pred = Denoiser(Y_hat_t, t, cond)
      Y_hat_{t-1} = bridge_reverse_step(Y_hat_t, Y_hat_0_pred, bridge_endpoint, t)
  Y_pred = iFFT(Y_hat_0)
```

### 2.2 History Encoder

采用轻量 PatchTST 风格编码器（但不冻结，端到端训练）：
- Patch embedding: (B, L, C) → (B, N_patches, d_model)
- Transformer layers: 2-3 层
- 输出两个东西：
  - `cond`: (B, d_model) 全局条件向量（CLS token 或 mean pooling）
  - `bridge_endpoint`: (B, F, C) 频域桥终点（通过 linear projection 从 patch tokens 生成）

### 2.3 Frequency-Channel Denoiser

```python
class FreqChanDenoiser:
    # Input processing
    freq_patch_embed: (B, F, 2C) → (B, N_freq_patches, d_model)
    timestep_embed: t → (B, d_model)
    cond_proj: cond → (B, d_model)
    
    # N blocks of:
    class FreqChanBlock:
        freq_attn: attention over freq_patch dimension (shared across channels)
        chan_attn: attention over channel dimension (shared across freq patches)
        adaLN_zero: modulated by (timestep_embed + cond_proj)
    
    # Output
    final_layer: (B, N_freq_patches, d_model) → (B, F, 2C) → complex (B, F, C)
```

### 2.4 采样策略

- 默认使用 DPM-Solver 加速采样（20步）
- 支持多样本采样用于概率预测（100 samples for CRPS）
- **Median-of-Means**（借鉴 SimDiff）：对多样本做 MoM 聚合得到稳健点预测

## 3. 实验配置

### 3.1 主实验设置

| 项 | 值 |
|----|----|
| 主数据集 | ETTm1, ETTh1, ETTh2, Weather, Electricity |
| seq_len | 96 |
| pred_len | 96, 192, 336, 720 |
| features | M（多变量） |
| d_model | 128 |
| denoiser layers | 4 |
| n_heads | 8 |
| freq_patch_size | 4 (将 F 个频率 bin 分成 patches) |
| diffusion steps T | 100 |
| sample steps | 20 (DPM-Solver) |
| num_samples (CRPS) | 100 |
| batch_size | 128 |
| learning_rate | 1e-4 |
| train_epochs | 100 |
| patience | 15 |
| bridge schedule | cosine (频带自适应) |

### 3.2 消融实验

| 变体 | 说明 |
|------|------|
| `freqbridge_full` | 完整模型：频域桥 + 频带自适应 + 跨通道注意力 |
| `freqbridge_no_chan` | 去掉跨通道注意力（channel-independent），验证 CRPS_SUM 提升来源 |
| `freqbridge_iso` | 各向同性噪声（所有频带相同 schedule），验证频带自适应的贡献 |
| `freqbridge_no_bridge` | 桥终点替换为纯噪声（退化为标准 DDPM in freq domain），验证桥的贡献 |
| `time_domain_baseline` | 相同架构但在时域做扩散（验证频域的优势） |

### 3.3 对比基线

| 模型 | 来源 | 类型 |
|------|------|------|
| D3U | ICLR 2025 | 残差扩散 |
| MMPD | ICLR 2026 | Patch 扩散 loss |
| SimDiff | AAAI 2026 | 端到端扩散 |
| NsDiff | ICML 2025 | 非平稳扩散 |
| MATSD | ICML 2025 | Moving Average 扩散 |
| CNDiff | ICML 2025 | 非线性变换扩散 |
| MG-TSD | ICLR 2024 | 多粒度引导扩散 |
| PatchTST | ICLR 2023 | 确定性骨干 baseline |
| iTransformer | ICLR 2024 | 确定性骨干 baseline |

## 4. 评估指标与 CRPS 计算协议

**严格参照 D3U 仓库 `/root/coding/D3U/utils/metrics.py` 的计算方式。**

### 4.1 点预测指标

MSE, MAE

### 4.2 CRPS（per-variable，逐通道 CRPS 平均）

使用 `CRPS` PyPI 包，逐样本逐通道计算，与 D3U 实现完全一致。

形状约定：
- `pred`: `(batch, num_samples, pred_len, c_out)`
- `true`: `(batch, pred_len, c_out)`

### 4.3 CRPS_sum（多变量联合）

D3U 的 `calc_quantile_CRPS_sum` 实现：
- 分位点：`np.arange(0.05, 1.0, 0.05)`，共 19 个
- 归一化：除以 `np.sum(np.abs(target))`
- 在通道求和后的一维序列上计算

### 4.4 采样数

最终报告统一使用 **100 个样本**，与 D3U 论文协议一致。

## 5. 项目关键路径

```
/root/coding/Time-Series-Library/
├── models/FreqBridge.py                      # FreqBridge 主模型
├── exp/exp_long_term_forecasting.py          # 实验流程
├── scripts/freqbridge/
│   ├── ETTm1.sh                              # 主实验脚本
│   ├── ETTh1.sh
│   ├── Weather.sh
│   └── ablation.sh                           # 消融实验
├── results/                                  # 实验结果
├── papers/deep-research-report.md            # 研究路线（历史参考）
└── AGENTS.md                                 # 本文件

# 对比仓库（上一级目录）
/root/coding/D3U/                             # D3U 对比
/root/coding/MMPD/                            # MMPD 对比
/root/coding/SimDiff/                         # SimDiff 对比
/root/coding/NsDiff/                          # NsDiff 对比
/root/coding/Moving-Average-Diffusion/        # MATSD 对比
/root/coding/CNDiff/                          # CNDiff 对比
/root/coding/MG-TSD/                          # MG-TSD 对比
/root/coding/StaTS/                           # StaTS 参考
/root/coding/TimeBridge/                      # TimeBridge 参考
/root/coding/ANT/                             # ANT 参考
```

## 6. 为什么 FreqBridge 能超过现有方法

### 6.1 解决 CRPS_SUM 差距大的根本问题

现有方法（D3U、IARD-Lite、NsDiff）的 CRPS_SUM 表现差，根本原因是 **channel-independent 采样**：每个通道独立生成样本，通道间联合分布完全丢失。

FreqBridge 的解决方案：
- 在频域中，同一频率 bin 的不同通道通过 **Channel Attention** 交互
- 这意味着生成的样本天然保持通道间相关性
- 频域中的通道相关性 = 时域中的通道协方差结构

### 6.2 频域桥比时域残差扩散更高效

- 时域残差扩散（D3U）：需要先训练骨干，再训练扩散头，两阶段
- 频域桥（FreqBridge）：端到端一阶段，桥终点由条件网络直接生成
- 频域天然压缩：$F = H//2 + 1$ 个复数 bin，比时域 $H$ 个实数点信息更紧凑

### 6.3 频带自适应是免费的归纳偏置

- 不需要学习 schedule（ANT、StaTS 需要额外参数）
- 不需要实例编码器（IARD-Lite 需要 schedule MLP）
- 频率本身就是天然的"不确定性分层"：低频确定、高频不确定

### 6.4 点预测不会退化

- 桥终点本身就是一个合理的点预测（历史频谱外推）
- 扩散过程只是在此基础上添加概率性
- 100 样本的 mean/median 自然收敛到好的点预测

## 7. 实现优先级

1. **Phase 1**：实现基础 FreqBridge（频域 DDPM，无桥，无通道注意力）→ 验证频域扩散可行性
2. **Phase 2**：加入桥过程（用历史频谱外推作为终点）→ 验证桥比纯噪声好
3. **Phase 3**：加入频带自适应 schedule → 验证低频保留的效果
4. **Phase 4**：加入跨通道频谱注意力 → 验证 CRPS_SUM 提升
5. **Phase 5**：DPM-Solver 加速 + Median-of-Means → 最终性能

## 8. 编码与协作约定

- **FreqBridge 相关代码只动 `models/FreqBridge.py` 与 `exp/exp_long_term_forecasting.py`**
- **对比 D3U 时直接引用其 `utils/metrics.py` 公式**
- **所有新实验必须同时报告** MSE、MAE、CRPS、CRPS_SUM 四个指标
- **优先使用项目内现有组件**：`layers/` 下的模块、`utils/metrics.py` 中的指标
- **实验产物路径**：`results/long_term_forecast_*_FreqBridge_*`

## 9. D3U 论文报告结果（对标目标）

ETTm1, seq_len=96, pred_len=192:
- MSE = 0.363, MAE = 0.386, CRPS = 0.285, CRPS_SUM = 0.574

**FreqBridge 目标**：
- MSE ≤ 0.360, MAE ≤ 0.383
- CRPS ≤ 0.275 (比 D3U 好 ~3.5%)
- CRPS_SUM ≤ 0.500 (比 D3U 好 ~13%，这是跨通道注意力的主要贡献)

## 10. 实验迭代历史记录

### Run 1 — FreqBridge v1（纯频域端到端扩散）

**日期**：初始实现  
**架构**：端到端频域扩散（无骨干分离），桥过程从历史频谱外推到未来频谱  
**采样**：反向桥过程（多步）  
**结果**：

| MSE | MAE | CRPS | CRPS_SUM | PICP |
|-----|-----|------|----------|------|
| 3.171 | 0.974 | 0.749 | 1.151 | 0.568 |

**问题**：点预测完全不可用（MSE=3.17 vs PatchTST 0.365）。模型在频域做扩散但反向采样不稳定，预测值范围 ±37 远超真实 ±4.7。  
**教训**：纯扩散模型不适合做点预测，必须有确定性骨干保底。

---

### Run 2 — FreqBridge v2（解耦架构：冻结 PatchTST + 频域残差扩散）

**日期**：架构重写  
**架构**：
- 冻结预训练 PatchTST 骨干（点预测）
- 频域残差扩散头（概率预测）
- x_start 参数化
- 跨通道频谱注意力（Channel Attention）
- T=100, sample_steps=20, DDIM eta=0.3

**结果**：

| MSE | MAE | CRPS | CRPS_SUM | PICP | QICE |
|-----|-----|------|----------|------|------|
| 0.365 | 0.382 | 0.395 | 0.851 | 0.870 | 0.029 |

**分析**：
- 点预测完美（=PatchTST baseline）✅
- CRPS_SUM=0.851 比 IARD-Lite 的 1.300 好很多（channel attention 有效）✅
- 但 CRPS=0.395 比 IARD-Lite 的 0.292 差（样本质量不行）❌
- PICP=0.870 看似好，但实际是因为样本太散（std=2.0 vs 真实 std=1.05）

**问题**：DDIM 采样从 t=T 开始时，x_start 预测在高 t 不准确，导致 eps 计算爆炸，采样发散（residual std=3.18）。  
**教训**：x_start 参数化在高 t 时不稳定，因为预测目标的方差随 t 变化很大。

---

### Run 3 — 采样修复（低 t 起始 + clamp）

**日期**：采样策略调整  
**改动**：
- 从 t_start=T//3（约 t=33）开始反向采样，避免高 t 不稳定区域
- 加入 x0_pred clamp

**结果**：

| MSE | MAE | CRPS | CRPS_SUM | PICP | QICE |
|-----|-----|------|----------|------|------|
| 0.365 | 0.382 | 0.378 | 0.949 | 0.188 | 0.122 |

**问题**：PICP=0.188 灾难性下降（样本太集中，90%区间只覆盖 18.8% 的真值）。t_start 太低导致多样性严重不足。  
**教训**：不能简单地截断采样起点来解决发散问题。

---

### Run 4 — 训练改进（T=50, min-SNR weighting, lr=3e-4）

**日期**：训练超参优化  
**改动**：
- Diffusion steps T=100→50（让去噪器在每个 t 学得更好）
- Learning rate 1e-4→3e-4
- min-SNR-γ (γ=5) loss weighting（强调低 t 训练）
- 单步去噪采样（t_gen=49）

**结果**：

| MSE | MAE | CRPS | CRPS_SUM | PICP | QICE |
|-----|-----|------|----------|------|------|
| 0.365 | 0.382 | 0.318 | 0.902 | 0.575 | 0.089 |

**分析**：
- CRPS 持续改善（0.395→0.323→0.318）
- PICP 恢复到 0.575（比 run3 好很多，但目标 ~0.9）
- 仍然偏集中（单步去噪的多样性有限）

**问题**：单步去噪本质上是"条件均值预测"，不同噪声输入给出的输出差异太小。  
**教训**：需要多步采样才能产生足够的多样性，但 x_start 参数化的多步采样不稳定。

---

### Run 5 — Noise Prediction（当前版本，待跑）

**日期**：参数化切换  
**改动**：
- **x_start → noise (eps) prediction**：训练目标改为预测噪声
  - 好处：预测目标始终是标准高斯（有界），高 t 时也稳定
  - D3U 用的就是 noise prediction，效果更好
- **确定性 DDIM 采样（eta=0）**：多样性来自不同起始噪声
- **x0_pred clamp [-4, 4]**：防止 x0 恢复时的数值不稳定
- 保留 min-SNR-γ weighting 和 T=50

**预期**：
- 多步 DDIM 采样稳定（noise prediction 天然有界）
- 不同起始噪声 → 不同 DDIM 轨迹 → 样本多样性
- CRPS 应该接近或超过 IARD-Lite 的 0.292
- PICP 应该恢复到 ~0.8-0.9

**脚本**：`bash scripts/freqbridge/FreqBridge/ETTm1.sh`  
**配置**：T=50, sample_steps=20, lr=3e-4, patience=20, eta=0, eps-prediction

---

## 11. 关键技术决策记录

| 决策 | 选择 | 原因 |
|------|------|------|
| 骨干 | 冻结预训练 PatchTST | 保证点预测质量，消融更干净 |
| 扩散空间 | 频域（rFFT 归一化） | 创新点；频域更紧凑（97 bins vs 192 时间步） |
| 参数化 | noise prediction (eps) | x_start 在高 t 不稳定；eps 有界 |
| 采样 | 确定性 DDIM (eta=0) + clamp | 稳定；多样性来自起始噪声 |
| Loss weighting | min-SNR-γ (γ=5) | 平衡不同 t 的训练，强调采样区域 |
| 通道建模 | 频域 Channel Attention | 解决 CRPS_SUM（通道联合分布） |
| Diffusion steps | T=50 | T=100 时高 t 学不好；T=50 更紧凑 |
| 频谱归一化 | /sqrt(pred_len) | 保持频域值在合理范围 |

## 12. 已知问题与待解决

1. **采样多样性 vs 稳定性的平衡**：eta=0 稳定但可能多样性不够；eta>0 可能发散。需要在充分训练后测试不同 eta。
2. **CRPS_SUM 与 D3U 的差距**：当前 0.902 vs D3U 0.574。Channel attention 有帮助（vs IARD-Lite 1.300），但还不够。可能需要更强的通道相关性建模。
3. **频域 vs 时域的公平对比**：需要做消融实验（相同架构，时域 vs 频域）来证明频域的优势。
4. **训练充分性**：当前 diff_loss 收敛到 ~0.25（100步 overfit），完整训练应该更低。如果 CRPS 仍不够好，考虑增大模型或训练更久。
