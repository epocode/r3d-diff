# IARD-TS 研究记忆文件

本文件为 kiro-cli 默认 agent 自动加载的项目上下文，汇总当前研究目标、对比基线、评估协议与已知问题。详细研究路线见 `papers/deep-research-report.md`。

## 1. 研究主题

**IARD (Instance-Adaptive Residual Diffusion) for Time Series Forecasting**

一句话命题：*将未来序列分解为确定性预测 + 实例自适应残差扩散，同时提升点预测、概率校准与推理效率。*

### 核心设计

给定历史观测 $X\in\mathbb{R}^{L\times C}$、未来目标 $Y\in\mathbb{R}^{H\times C}$：

1. 确定性骨干 $f_\phi$ 输出主趋势 $\mu = f_\phi(X)$。
2. 残差 $R_0 = Y - \mu$ 作为扩散建模对象。
3. 实例编码器 $E_\psi$ 输出实例表示 $h_i$，驱动：
   - 自适应调度器 $g_\eta(h_i) \to \delta_i \in \mathbb{R}^T$（步级系数）
   - 时序-通道注意力图 $A_i \in [0,1]^{H\times C}$（局部重要性）
   - 残差门控 $G_i = \sigma(W_g h_i)$
4. 实例级噪声调度：$\beta_{t,i} = \text{clip}(\beta_t^{\text{base}} \cdot \exp(\lambda_s \delta_{i,t}))$
5. 去噪器输出 $\hat R_0$，最终预测 $\hat Y = \mu + G_i \odot \hat R_0$

### 三档方案（按优先级）

| 方案 | 说明 | 状态 |
|------|------|------|
| **IARD-Lite** | 强确定性骨干（PatchTST）+ 轻量残差扩散头 + 实例级 schedule + gate | **当前主线**，已实现于 `models/IARDLite.py` |
| MS-IARD | + 趋势/季节/残差分解，多尺度残差扩散 | 未来扩展 |
| IARD-RL-FM | + RL 分配步数/局部预算 + flow matching student | 远期探索 |

## 2. 当前实验配置（固定）

> **本项目所有 IARD 实验统一使用以下设置，不考虑其他长度。**

| 项 | 值 |
|----|----|
| 输入长度 `seq_len` | **96** |
| 输出长度 `pred_len` | **192** |
| 主数据集 | **ETTm1**（ETT-small/ETTm1.csv） |
| features | M（多变量） |
| enc_in / dec_in / c_out | 7 |
| d_model / d_ff / n_heads | 128 / 256 / 16 |
| e_layers / d_layers | 3 / 1 |
| batch_size | 128 |
| learning_rate | 1e-4 |
| train_epochs / patience | 100 / 15 |
| iard_steps / sample_steps | 100 / 20 |
| iard_num_samples | 100 |
| 采样器 | dpm_solver |
| 参数化 | x_start |

### 消融三变体

- `fixed`：固定 schedule，无 gate
- `schedule`：实例自适应 schedule，无 gate
- `full`：schedule + gate

启动脚本：`bash scripts/iard_long_term/IARDLite/ETTm1.sh`

## 3. 对比基线

### 主要对比对象：**D3U**

- **论文**：Diffusion-based Decoupled Deterministic and Uncertain Framework for Probabilistic MTS Forecasting, ICLR 2025
- **代码仓库**：`../D3U`（相对于本项目上一级目录，即 `/home/epoc/coding/D3U`）
- **D3U 论文 ETTm1 协议（seq_len=96, pred_len=192）报告结果**：
  - MSE = 0.363, MAE = 0.386, CRPS = 0.285, CRPS_SUM = 0.574
  - 扩散步数 T = 100，采样数 = 100

### 同框架下的 PatchTST baseline

同项目 `scripts/iard_long_term/PatchTST/ETTm1_for_iard.sh`，相同超参，作为 IARD 的骨干和点预测 baseline。

## 4. 评估指标与 CRPS 计算协议

**严格参照 D3U 仓库 `/home/epoc/coding/D3U/utils/metrics.py` 与 `models/exp/exp_main.py` 的计算方式。**

### 4.1 点预测指标

MSE, MAE（通过 `utils.metrics.metric`）

### 4.2 CRPS（per-variable，逐通道 CRPS 平均）

**D3U 实现方式**：调用 `CRPS` PyPI 包（`import CRPS.CRPS as pscore`），逐样本逐通道计算。

```python
# D3U exp_main.py 的实现
import CRPS.CRPS as pscore

def ccc(id, pred, true):
    res_box = np.zeros(len(true))
    for i in range(len(true)):
        res = pscore(pred[i], true[i]).compute()
        res_box[i] = res[0]
    return res_box

def calculate_crps_worker(args):
    pred, true = args
    p_in = pred.transpose(1, 0, 2)  # (sample, time, channel) -> (time, sample, channel)
    t_in = true
    all_res = []
    for i in range(pred.shape[-1]):  # 每个通道独立
        crps = ccc(8, p_in[:, :, i], t_in[:, i])
        all_res.append(crps)
    return np.mean(all_res, axis=0).mean()
```

形状约定：
- `pred`: `(batch, num_samples, pred_len, c_out)`
- `true`: `(batch, pred_len, c_out)`

### 4.3 CRPS_sum（多变量联合，通道求和后的分位数损失）

**D3U 的 `calc_quantile_CRPS_sum` 实现**（`utils/metrics.py`）：

```python
def quantile_loss(target, forecast, q: float) -> float:
    return 2 * np.sum(
        np.abs((forecast - target) * ((target <= forecast) * 1.0 - q))
    )

def calc_quantile_CRPS_sum(all_preds, true):
    # all_preds: (batch, num_samples, pred_len)  —— 已沿最后一维 sum
    # true:      (batch, pred_len)               —— 已沿最后一维 sum
    target = true.sum(-1) if true.ndim == 3 else true
    forecast = all_preds

    quantiles = np.arange(0.05, 1.0, 0.05)  # 19 个分位点
    denom = np.sum(np.abs(target))
    CRPS = 0
    for i in range(len(quantiles)):
        q_pred = np.quantile(forecast.sum(-1) if forecast.ndim == 4 else forecast,
                             quantiles[i], axis=1)
        q_loss = quantile_loss(target, q_pred, quantiles[i])
        CRPS += q_loss / denom
    return CRPS / len(quantiles)
```

**关键点**：
- 分位点：`np.arange(0.05, 1.0, 0.05)`，共 19 个（0.05, 0.10, ..., 0.95）
- 归一化：除以 `np.sum(np.abs(target))`
- quantile_loss 公式：`2 * |（forecast_q - target）* (1[target ≤ forecast_q] - q)|`
- CRPS_sum 是在**通道求和后**的一维序列上计算（捕捉通道间联合分布质量）

### 4.4 采样数

最终报告的概率指标统一使用 **100 个样本**（`iard_num_samples=100`），与 D3U 论文协议一致。

### 4.5 当前本项目评估实现位置

- `exp/exp_long_term_forecasting.py` 的 `ProbabilisticMetricAccumulator` 类负责 CRPS / CRPS_SUM / QICE / PICP 的计算。
- 该实现与 D3U 公式在数学上等价，但需确认：
  - 分位点数量（本项目 CRPS 用 0.05~0.95 step 0.05 = 19 个，与 D3U 一致）
  - CRPS_SUM 归一化分母是否一致
  - D3U_CRPS / D3U_CRPS_SUM 字段当前直接复用 CRPS / CRPS_SUM，需对齐 D3U 原始实现

## 5. 项目关键路径

```
/home/epoc/coding/Time-Series-Library/        # 本项目
├── models/IARDLite.py                        # IARD-Lite 主模型
├── exp/exp_long_term_forecasting.py          # 实验流程 + ProbabilisticMetricAccumulator
├── scripts/iard_long_term/
│   ├── IARDLite/ETTm1.sh                     # 主实验脚本
│   └── PatchTST/ETTm1_for_iard.sh            # baseline（骨干预训练）
├── results/                                  # metrics.npy + pred.npy + true.npy
│   ├── *_iard_fixed_*                        # fixed 变体
│   ├── *_iard_schedule_*                     # schedule 变体
│   ├── *_iard_full_*                         # full 变体
│   └── summary.md                            # 所有结果汇总表
├── papers/deep-research-report.md            # 完整研究路线（中文深度报告）
└── AGENTS.md                                 # 本文件

/home/epoc/coding/D3U/                        # D3U 对比仓库（上一级目录）
├── utils/metrics.py                          # CRPS / CRPS_sum 计算参考
├── models/exp/exp_main.py                    # ccc 函数与 calculate_crps_worker
└── README.md
```

## 6. 当前已知问题

1. **full 变体全面劣于 schedule 变体**（seq=96, pred=192）
   - schedule: MSE=0.367, MAE=0.388, CRPS=0.292, CRPS_SUM=1.300
   - full:     MSE=0.390, MAE=0.405, CRPS=0.316, CRPS_SUM=1.441
   - gate 机制可能需要重新设计

2. **CRPS_SUM 与 D3U 差距较大**（1.300 vs D3U 论文 0.574）
   - 模型对各通道独立采样，缺乏通道间相关性建模
   - 需考虑在去噪器中加入 channel-mixing 或使用相关噪声

3. **Gate 在推理路径中的作用有限**
   - 训练时作为 loss 加权（`1 + gate`）
   - 推理时仅作为 denoiser 的额外条件，最终输出仍为 `mean_forecast + residual`，未乘以 gate
   - 可考虑在采样输出加入 `mean_forecast + gate * residual`

4. **schedule 变体与 D3U 已接近但未超过**
   - MSE: 0.367 vs 0.363（差 ~1%）
   - CRPS: 0.292 vs 0.285（差 ~2.5%）

## 7. 编码与协作约定

- **优先使用项目内现有组件**：`layers/` 下的 attention/conv/embedding 模块、`utils/metrics.py` 中的指标。
- **IARD 相关修改只动 `models/IARDLite.py` 与 `exp/exp_long_term_forecasting.py`**，避免影响其他模型。
- **对比 D3U 时直接引用其 `utils/metrics.py` 公式**，不要重新发明 CRPS 实现。
- **实验产物路径**：`results/long_term_forecast_ETTm1_96_192_iard_{variant}_...`，禁止手动删除结果目录。
- **所有新实验必须同时报告** MSE、MAE、CRPS、CRPS_SUM 四个指标，保持 D3U 对齐。
- **本项目固定 seq_len=96, pred_len=192，ETTm1**；其他长度/数据集的结果仅作附录参考，不是主战场。
