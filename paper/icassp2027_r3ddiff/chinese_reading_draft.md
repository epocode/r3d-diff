# 当相似历史并不同意：面向概率预测的可靠性约束残差检索扩散

本文是 R3D-Diff 当前英文稿的中文阅读版，用于内容审阅与思路检查，不是正式投稿排版稿。

## 摘要

检索可以为概率时间序列预测提供额外信息，但“历史窗口相似”并不必然意味着它们对应的未来预测残差也相似。在 ETTm1 的 512 个固定 query 的 out-of-fold 诊断中，历史相似度与残差一致性的 Spearman 相关系数从验证集的 `0.433` 变成测试集的 `-0.125`，而朴素残差迁移会使测试 MSE 上升 `90.5%`。这说明，检索信息不能被无条件信任。

我们提出 R3D-Diff，一种可靠性约束的 residual retrieval diffusion 方法。该方法以 PatchTST backbone 的点预测为锚点，只对未解释残差建模；从训练集检索残差后，根据邻居残差之间的分歧程度对检索先验进行保守 shrink，并将该先验及其不确定性作为条件输入 residual diffusion。当前 raw-to-raw 协议下，在 ETTm1、Weather、ECL 和 Traffic 的 `336 -> 192`、100 样本预测实验中，R3D-Diff 在所有数据集上相对 matched D3U 改善了 CRPS_SUM，但边际 CRPS 均落后于 D3U；相对 No-Retrieval residual diffusion，R3D-Diff 在 ETTm1 和 Weather 上同时改善 CRPS 与 CRPS_SUM，在 Traffic 上只改善 CRPS_SUM。NsDiff、RATD 和 TEDM 仍等待 protocol-matched 评估。因此，当前证据支持“可靠性约束检索”这一方向，但尚不能声称广泛外部优势。

关键词：概率预测，时间序列，扩散模型，检索增强，校准。

## 1. 引言

点预测会把同一历史之后可能出现的多个未来压缩成一个轨迹。扩散模型通过学习条件预测分布来缓解这一问题，已经成为概率预测中的重要方法。检索增强则提供了另一类信息来源：如果某些训练历史与当前输入相似，那么这些历史之后发生的未来可能帮助当前预测。RAFT 使用类似历史之后的真实未来来增强点预测，RATD 则使用检索参考序列来引导概率去噪。

但这里有一个容易被忽略的前提：对 residual retrieval 来说，我们真正需要的不是“历史相似”，而是“相似历史对应的未来预测残差可以迁移”。设 PatchTST backbone 给出点预测

```text
mu = f_theta(x)
```

真实未来为 `y`，残差为

```text
r = y - mu
```

残差表示 backbone 没解释掉的部分。即使两个历史窗口相似，它们在 backbone 下的未来残差也可能完全不同。当前固定 512-query 的 ETTm1 诊断正好暴露了这个问题：验证集上历史相似度和残差一致性正相关，但测试集上相关性变为负数；直接加入检索残差会显著伤害 MSE。

因此，本文的核心观点是：检索应该被视为不确定的 side information，而不是可靠答案。R3D-Diff 的贡献有三点：

1. 从残差层面诊断历史相似度与残差可迁移性的 split 不稳定性。
2. 设计保守的检索条件，把邻居分歧显式暴露给模型，而不是把每个邻居都当成可靠证据。
3. 在四个数据集上进行 raw-to-raw、`336 -> 192`、100 样本评估，正式比较中不使用 post-hoc calibration，并明确报告负面结果。

## 2. 相关工作

### 2.1 扩散式概率预测

TimeGrad 以自回归方式采样多变量未来；CSDI 使用条件 score model 处理缺失值，也支持预测；TSDiff 使用 unconditional diffusion 与 self-guidance；D3U 将确定性成分和不确定性成分解耦；NsDiff 则结合条件均值、条件方差估计与 uncertainty-aware noise schedule 来建模非平稳不确定性。

R3D-Diff 接受这种“确定性锚点 + 概率残差”的解耦视角，但只围绕固定点预测建模 residual distribution，并额外把检索分歧作为条件输入。这样可以专门回答一个问题：检索到的残差信息到底应不应该被信任？

### 2.2 检索增强预测

RAFT 检索与当前历史相似的训练窗口，并使用这些窗口之后的真实未来增强点预测。RATD 检索参考序列来引导概率去噪。这些方法说明检索是有价值的 side information，但并不能保证检索邻居的 future residual 可以迁移到当前 query。

R3D-Diff 与它们的关注点互补：我们不是假设检索可靠，而是估计并利用“不可靠性”。检索残差被总结为一个加权位置和一个邻居分歧量，后者用于约束检索先验。RAFT 当前作为点预测方法，只进入 MSE/MAE 补充比较；除非额外验证其随机输出的概率语义，否则不能进入 CRPS、CRPS_SUM 或 coverage 比较。

### 2.3 评估与校准

概率预测应使用 proper scoring rule 来评价完整分布，而不是只评价某条轨迹。本文同时报告 sample CRPS、通道求和后的 CRPS_SUM、sample mean 的 MSE/MAE，以及 PICP90。这个组合很重要：R3D-Diff 当前结果显示，CRPS_SUM 可以改善，但边际 CRPS 可能变差，coverage 也并不总是理想。

## 3. 方法

### 3.1 无泄漏的残差检索

给定多变量历史窗口 `x in R^{L x C}` 和未来 `y in R^{H x C}`，backbone 输出 `mu = f_theta(x)`。R3D-Diff 不直接建模 `y`，而是建模残差：

```text
r = y - mu
```

检索库只包含训练窗口：

```text
M = {(x_i, r_i)}
```

验证集和测试集 query 只能从训练 memory 检索；训练 query 检索时还必须排除自身，避免 train self-retrieval 泄漏。检索标准化也只使用训练集统计量。

具体做法是：把历史窗口展平，对每个坐标使用训练统计量标准化，再归一化为单位向量。设当前 query 与第 `i` 个 memory item 的 cosine similarity 为 `s_i`，选取 top-K 邻居，并用温度 softmax 得到权重：

```text
w_i = exp(s_i / T) / sum_j exp(s_j / T)
r_bar = sum_i w_i r_i
```

其中 `r_bar` 是检索残差的加权均值。邻居分歧定义为：

```text
u = sum_i w_i |r_i - r_bar|
```

它刻画每个 horizon 和 channel 上邻居残差之间的一致程度。同时定义检索集中度：

```text
c = 1 - H(w) / log K
```

`c` 越高表示权重越集中，但这不等于残差一定可靠。

### 3.2 可靠性约束残差先验

直接使用 `r_bar` 等价于假设相似历史的残差可以迁移。R3D-Diff 使用三种嵌套的 reliability map：

```text
rho_g = 1
rho_q = exp(-mean(u) / tau) * (0.25 + 0.75c)
rho_e = exp(-u / tau) * (0.25 + 0.75c)
```

它们分别对应：

- `rho_g`：global shrink，不看 query 分歧；
- `rho_q`：query-adaptive shrink，用整个 query 的平均分歧控制检索强度；
- `rho_e`：element-adaptive shrink，对每个 horizon/channel 单独控制检索强度。

最终残差先验为：

```text
p = alpha * rho * r_bar
```

`alpha` 控制全局检索强度，`tau` 控制分歧抑制速度。可靠性形式和标量参数由 validation 选择。当前完成配置中，ETTm1 使用 global shrink，Weather 和 Traffic 使用 element-adaptive shrink；ECL 训练时使用 query-adaptive shrink，推理时使用 validation-frozen 的 element-adaptive prior。

### 3.3 不确定性条件 residual diffusion

模型对 residual、retrieval prior 和 disagreement 做按通道标准化。训练时使用 50-step cosine schedule DDPM，将标准化残差 `z_0` 加噪为：

```text
z_t = sqrt(a_bar_t) z_0 + sqrt(1 - a_bar_t) epsilon
```

horizon-wise Transformer denoiser 接收：

```text
[z_t, mu, p, u]
```

以及 timestep embedding，并预测噪声：

```text
L_diff = E || epsilon - epsilon_phi(z_t, t, mu, p, u) ||_2^2
```

ETTm1 和 ECL 使用 hidden size 128、3 层 Transformer；Weather 和 Traffic 使用 hidden size 64、2 层 Transformer。所有配置使用 4 个 attention heads 和 dropout 0.1。ECL、Weather、Traffic 使用 channel-common noise head；ETTm1 不使用。

推理时，采样从 noised prior 的 step 30 开始，使用 20 步 deterministic DDIM-style 更新，`eta=0`。生成 residual ensemble 后，把预测写成：

```text
y_hat^(s) = mu + r_hat^(s)
```

点预测默认使用 100 条样本的均值。

### 3.4 补充性的 spread calibration

本文当前主比较固定为 raw-to-raw，不使用 post-hoc spread calibration。为了补充分析，可以把样本偏差分解为通道公共部分和零和部分：

```text
m = sample mean
d^(s) = y_hat^(s) - m
g^(s) = channel mean of d^(s)
v^(s) = d^(s) - g^(s)
```

校准样本为：

```text
y_tilde^(s) = m + gamma_sum g^(s) + gamma_res v^(s)
```

这个校准只改变 spread，不改变 sample mean，因此不能通过移动点预测来改善 MSE/MAE。正式主表固定：

```text
gamma_sum = 1
gamma_res = 1
```

calibrated 或 metric-specific calibration 只能作为补充/消融，不能进入正式 raw-to-raw comparison-unit 汇总。

## 4. 实验

### 4.1 协议

冻结 benchmark 包含 ETTm1、Weather、Electricity/ECL 和 Traffic。统一设置：

- `seq_len = 336`
- `pred_len = 192`
- `features = M`
- `samples = 100`
- 指标：MSE、MAE、sample CRPS、D3U-style CRPS_SUM、PICP90

各数据集 train/validation/test query 数为：

| 数据集 | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| ETTm1 | 34,033 | 11,329 | 11,329 |
| Weather | 36,360 | 5,079 | 10,348 |
| ECL | 17,885 | 2,441 | 5,069 |
| Traffic | 11,753 | 1,565 | 3,317 |

R3D-Diff 四个数据集的 complete-test samples 已存在。主比较采用 raw-to-raw：所有指标来自同一个未校准的 100-sample ensemble。ETTm1 和 ECL 的已有 complete cache 已经通过 identity audit 并按 raw scales 重算；Weather 和 Traffic 保留历史 test-exposed / non-prospective provenance 标签，但在当前 reporting policy 下可作为 validation-frozen standard-test evidence 报告。

当前 matched baseline 覆盖如下：

- PatchTST：确定性 backbone。
- NR diffusion：Residual Diffusion without Retrieval，已有 ETTm1、Weather、Traffic matched raw 结果。
- D3U：已有四个数据集 matched raw 结果。
- NsDiff、RATD、TEDM：冻结概率主表 baseline，但 protocol-matched raw 运行尚未完成。
- RAFT、SimDiff、SARAF：点预测补充 baseline，不进入概率 comparison units，除非另行验证概率语义。

每个概率行使用 100 samples。learned model 当前使用 seed 2021；训练 seed 方差尚未估计，100 条预测样本不能替代独立训练 seed。

### 4.2 完成配置

| 设置 | ETTm1 | Weather | ECL | Traffic |
| --- | --- | --- | --- | --- |
| `K`; temperature `T` | 5; 0.15 | 5; 0.15 | 5; 0.15 | 5; 0.15 |
| Train/val pairs | 8192/2048 | 36360/5079 | 128/64 | 11753/1565 |
| Epochs/best epoch | 10/1 | 9/1 | 1/1 | 12/7 |
| Train shrink | G, alpha=0.08 | EA, alpha=0.5 | A, alpha=1 | EA, alpha=0.5 |
| Inference shrink | G, alpha=0.08 | EA, alpha=0.5 | EA, alpha=1.5 | EA, alpha=0.5 |
| Hidden/layers/heads | 128/3/4 | 64/2/4 | 128/3/4 | 64/2/4 |
| DDPM/sample steps | 50/20 | 50/20 | 50/20 | 50/20 |
| Noise base/uncert./power | 1/3/1 | 1/1/0.5 | 0.75/1/2 | 1/1/2 |
| Common noise/head/joint-u | 0/0/0 | 0.25/0.5/1 | 0.25/0.5/1 | 0.25/0.5/1 |
| Raw scales | (1,1) | (1,1) | (1,1) | (1,1) |

这里 G 表示 global shrink，A 表示 query-adaptive shrink，EA 表示 element-adaptive shrink。

### 4.3 指标

MSE 和 MAE 使用 sample mean 作为点预测。sample CRPS 为：

```text
CRPS = (1/S) sum_s |y_hat^(s) - y|
       - (1/(2S^2)) sum_s sum_s' |y_hat^(s) - y_hat^(s')|
```

在 windows、horizon 和 channel 上平均。CRPS_SUM 先对 channel 求和，再在 quantiles `0.05, 0.10, ..., 0.95` 上计算 normalized pinball loss，匹配 D3U 风格。所有指标越低越好，PICP90 的目标覆盖率是 0.9。

正式主表中，MSE、MAE、CRPS、CRPS_SUM 和 PICP90 都来自同一个 raw ensemble。sample mean 相对 PatchTST backbone 的 MSE/MAE 恶化不得超过 1%。

### 4.4 主结果

| Dataset | Model | MSE | MAE | CRPS | CRPS_SUM | PICP90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | PatchTST | 0.330884 | 0.368625 | -- | -- | -- |
| ETTm1 | NR diffusion | 0.330878 | 0.368405 | 0.301584 | 0.602948 | 0.542 |
| ETTm1 | D3U | 0.334384 | 0.371021 | **0.278857** | 0.572685 | 0.822 |
| ETTm1 | R3D-Diff | **0.330447** | **0.367873** | 0.292550 | **0.544465** | **0.876** |
| Weather | PatchTST | 0.195374 | 0.241837 | -- | -- | -- |
| Weather | NR diffusion | 0.195374 | 0.241837 | 0.203363 | 0.289229 | 0.478 |
| Weather | D3U | 0.199376 | 0.248823 | **0.194928** | 0.283381 | **0.781** |
| Weather | R3D-Diff | **0.193734** | **0.241535** | 0.203012 | **0.272356** | 0.768 |
| ECL | PatchTST | 0.153500 | 0.247189 | -- | -- | -- |
| ECL | D3U | 0.150567 | 0.246314 | **0.188479** | 0.142378 | **0.950** |
| ECL | R3D-Diff | **0.147321** | **0.241160** | 0.279625 | **0.138549** | 0.980 |
| Traffic | PatchTST | 0.408752 | 0.276138 | -- | -- | -- |
| Traffic | NR diffusion | 0.408752 | 0.276138 | 0.279767 | 0.160701 | 0.946 |
| Traffic | D3U | **0.404903** | 0.277472 | **0.212359** | 0.171845 | **0.925** |
| Traffic | R3D-Diff | 0.405703 | **0.272876** | 0.331733 | **0.155666** | 0.963 |

总体观察：

- 相对 D3U，R3D-Diff 在四个数据集上都赢 CRPS_SUM，但在四个数据集上都输边际 CRPS，因此外部概率 comparison units 为 `4/8`。
- 相对 NR diffusion，R3D-Diff 在 ETTm1 和 Weather 上同时赢 CRPS 与 CRPS_SUM；Traffic 上赢 CRPS_SUM 但输 CRPS。因此当前内部 No-Retrieval units 为 `5/6`。
- 当前展示证据合计为 `9/14`，但这个比例只是描述性统计，不是预设通过门槛。
- 四个 R3D-Diff 行均满足相对 PatchTST 的 1% 点预测非退化约束。
- PICP90 并不统一理想：ETTm1/Weather/ECL/Traffic 分别为 `0.876/0.768/0.980/0.963`。Weather 欠覆盖，ECL 和 Traffic 偏过覆盖。
- ECL 对 calibration 很敏感：raw CRPS 为 `0.279625`，明显差于历史 calibrated CRPS `0.185989`，但正式主表不能使用 post-hoc calibration。

### 4.5 为什么要约束检索？

ETTm1 的固定 512-query out-of-fold 诊断如下：

| Split | Base MSE | Naive MSE | Spearman rho |
| --- | ---: | ---: | ---: |
| Validation | 0.466412 | 0.721383 | 0.433117 |
| Test | 0.326715 | 0.622349 | -0.125386 |

这里 naive 方法直接加入五个检索残差的均值。该诊断排除了 train self-retrieval，并且只使用 train memory。它不是 complete-test 结果，而是机制证据：在验证集上，历史相似度看起来能解释残差一致性；到了测试集，相关方向反转，朴素残差迁移严重伤害点预测。这正是 R3D-Diff 需要 disagreement-aware shrink 的动机。

### 4.6 局限与未完成证据

当前四个数据集的 Full R3D raw audit 已完成，matched raw NR 已完成 ETTm1、Weather 和 Traffic，但 ECL NR 仍缺完整 raw 结果。Traffic 和 ECL 上，R3D-Diff 的 raw marginal CRPS 明显差于 D3U，虽然 CRPS_SUM 更好。这是核心负面结果，不能通过 test-time calibration 来掩盖。

当前覆盖范围仍有限：

- 只有 `pred_len=192` 一个 horizon；
- 只有 seed 2021，一个训练 seed；
- 四个数据集的训练预算和 shrink variant 不完全一致；
- NsDiff、RATD、TEDM 还没有 protocol-matched probability results；
- RAFT、SimDiff、SARAF 的 matched point-forecast results 仍待补齐；
- learned reliability gate 曾被测试，但 residual-consistency correlation 不能跨 split 稳定迁移。

因此，当前证据支持的结论应该是：保守检索条件是有价值的；检索不能被无条件信任；R3D-Diff 尚未证明对外部概率 baseline 的广泛、统一优势。

## 5. 结论

历史检索不等于残差检索。R3D-Diff 通过邻居分歧来 shrink 检索残差先验，并将剩余不确定性输入 residual diffusion，从而显式地区分“相似历史”与“可迁移 residual”。固定 query 的 OOF 诊断解释了为什么需要保守检索条件。

在四个数据集的 complete raw-to-raw audit 中，R3D-Diff 相对 D3U 改善 aggregate CRPS_SUM，但在每个数据集上都输 marginal CRPS。相对 No-Retrieval，ETTm1 和 Weather 支持检索带来的概率改进，Traffic 只在 CRPS_SUM 上支持检索。NsDiff、RATD、TEDM 的 matched evaluation、ECL 的 raw NR、更多 horizon 和训练 seed 方差仍未完成。

所以，当前最稳妥的论文表述是：R3D-Diff 支持可靠性约束的检索条件，而不是支持无条件检索、广泛外部优越性，或把 learned reliability gate 当作强主贡献。
