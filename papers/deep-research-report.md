# IARD-TS

## 执行摘要

这份方案围绕“实例自适应残差扩散（Instance-Adaptive Residual Diffusion, IARD）用于时序预测”展开，目标不是做一个“最大全功能”的系统，而是设计一条**最有希望在短周期内产出一篇可投稿 entity["organization","中国计算机学会","academic society"] C 类会议正式长文**的路线。结合近几年扩散时序预测的发展脉络，可以很清楚地看到三条主线：其一，是通过更强的条件网络、多尺度结构与通道建模提升去噪质量，如 TimeDiff、TMDM、MG-TSD、CCDM；其二，是把“确定性可预测部分”和“不确定性残差部分”显式拆开，如 D3U、FALDA；其三，是围绕噪声调度或生成路径本身做自适应与加速，如 ANT、NsDiff、TSFlow、CGFM，以及更一般的 diffusion/flow-matching 统一视角。它们共同说明：**时序扩散模型的瓶颈，已经从“能不能生成”转向“能不能把不确定性建模得更准、更稳、更快”。** citeturn32search6turn6search7turn26search2turn7search6turn15search0turn17search3turn39search2turn14search2turn41search7turn18search4turn22search1

因此，最值得做的不是再造一个固定噪声调度的条件扩散器，而是把“**残差建模**”“**实例级自适应调度**”“**少步推理**”三件事合起来：先用一个稳定的确定性骨干预测未来均值或主趋势，再只对未来残差建模；同时，不再为所有实例共享同一个噪声序列，而是让调度器根据每个样本的波动、频域能量、近期不稳定性和条件编码状态，动态输出一个实例级、甚至补丁级的扩散路径；最后，再把训练好的残差扩散分支转换成 flow matching 或做 reflow/distillation，把 10–20 步采样压到 4 步甚至 2 步。这个方向与 D3U、NsDiff、FALDA、CGFM 的思想高度相关，但它们尚未把“**按实例、按时间片、按通道**”的残差扩散全部打通，这正是 IARD 的创新切口。 citeturn15search0turn14search2turn17search3turn18search4turn21search7turn19search5

从可实现性角度，我建议你把论文主线收敛为一个明确命题：**“将未来序列分解为确定性预测 + 实例自适应残差扩散，可以同时提升点预测、概率校准与推理效率。”** 这比“强化学习全局优化噪声序列 + 多模态对齐 + flow matching 全改造”更适合首篇论文。原因很现实：TimeDiff、TMDM、MG-TSD、D3U、ARMD、NsDiff 已经分别证明了条件设计、多尺度引导、残差解耦、路径重构和非平稳调度都有效，但真正工程上最稳、最容易复现并形成完整 ablation story 的，是“一个强确定性骨干 + 一个轻量残差扩散头 + 一个可解释调度器 + 一个少步 student”。 citeturn32search6turn6search7turn26search2turn15search0turn34search5turn14search2

如果只做一套主模型，最推荐的是**多尺度 IARD 主线**：骨干用 PatchTST/iTransformer/TimeMixer 中你最熟悉且最稳定的一种；输出未来点预测 $\mu$；残差 $r=y-\mu$ 交给条件扩散分支；扩散前向噪声强度由实例编码器产生的全局步级系数与时序-通道注意力图共同调制；训练损失由点预测损失、加权噪声预测损失、概率校准损失和调度正则项组成；推理时默认 DDIM 10 步，附加一个 4 步 flow matching 或 reflow student 做速度实验。这样你能同时打三张牌：**效果牌、解释牌、速度牌**。 citeturn17search3turn39search2turn14search2turn21search7turn19search5

在实验设计上，建议主赛道只盯住公开长序列基准：ETTm1/ETTh1、Electricity、Traffic、Weather；如果算力够，再补 Exchange 或 Solar-Energy。评价指标必须双线并行：点预测看 MSE/MAE，概率预测看 CRPS 或 CRPS_sum、QICE/PICP，效率看每样本采样时间与步数。一篇面向 C 类会议的合格故事，不一定要求“全部榜单第一”，但至少要满足三个成功标准：第一，IARD 主模型相对固定调度扩散基线在 CRPS/CRPS_sum 上稳定提升 3%–8%；第二，在高不确定性或强非平稳数据集（如 Traffic、ETT 子集）上 QICE 明显下降；第三，4 步 student 相比 10–20 步 teacher 的性能回退控制在 1%–2% 之内，或者在相同性能下速度提升 2–4 倍。 citeturn14search14turn26search7turn15search0turn17search3turn41search20

最后，从投稿策略看，按 2026 年 CCF 目录，AI 方向 C 类会议中可明确确认的有 entity["organization","AISTATS","ml conference"]、entity["organization","ACML","ml conference"]、entity["organization","ACCV","vision conference"]；同时，CCF 明确只有 Full paper 或 Regular paper 计入目录。这意味着你的文章必须有完整方法、充分实验和较强复现实验，而不能只做短文级别“idea paper”。如果目标是**更稳地中一篇 CCF-C**，我更建议把问题讲小、实验做满、可视化做清楚，而不是把模型堆得过于庞杂。 citeturn40search0turn40search1

## 相关论文与开源代码

下面先给出**与 IARD 最直接相关**的一组核心论文。表中“论文/代码”均指向原始论文页与官方或作者公开实现；若本次检索未定位到明确官方代码，我会标注“未见明确官方仓库”。表格按时间排序。相关论文大量发布在 entity["organization","arXiv","preprint server"]，代码多托管在 entity["company","GitHub","code hosting platform"]。 citeturn10search18turn33search0turn39search1

| 时间 | 论文与链接 | 场景 / 代码 | 关键贡献 | 数据集与指标 |
|---|---|---|---|---|
| 2021 | **TimeGrad**（论文citeturn10search18；实现示例citeturn12search5turn12search2） | 概率多变量预测；框架级实现可复现 | 早期代表作，把 DDPM/EBM 引入多变量概率预测；自回归地为每个时刻采样未来分布。 | 六个真实数据集，含 Exchange/Solar/Electricity/Traffic/Taxi/Wikipedia；主要指标是 CRPS_sum。citeturn37search4turn37search1 |
| 2022 | **D3VAE**（论文citeturn10search13turn35search5；代码citeturn10search1） | 短期预测；官方实现可用 | 把 BVAE、diffusion、denoise、disentanglement 组合起来，强调在短样本、噪声较大的时序上稳健训练。 | 论文报告在 Traffic、Electricity、Weather、Wind、ETTm1、ETTh1 等集合上取得显著 MSE/CRPS 改善。citeturn35search0turn35search5 |
| 2023 | **TimeDiff**（论文citeturn32search6turn32search15） | 长序列预测；本次检索未定位到明确官方代码 | 提出非自回归条件扩散，引入 future mixup 与 autoregressive initialization 两个时序归纳偏置。 | 在 9 个真实数据集上优于早期扩散与强基线；主要看 MSE/MAE。citeturn32search6turn32search15 |
| 2023 | **TSDiff**（论文citeturn13search5turn13search19；代码citeturn23view0） | 预测 / refinement / 生成三任务；官方 PyTorch | 采用**无条件训练 + 推理时自引导**，同一模型可做 forecasting、refinement、synthetic-data generation。 | 官方仓库明确给出 Uber、M4、Solar、KDDCup，以及 Electricity、Exchange 的示例与下游脚本；指标包含 CRPS、LPS、TSTR。citeturn23view0turn13search5 |
| 2024 | **TMDM**（论文citeturn6search7turn25search2；代码citeturn24view0） | 概率多变量预测；官方代码 | 用 Transformer 先抽取历史表示，再把条件同时注入扩散前向与反向过程；强调 MSE/MAE 与分布指标同时提升。 | 使用 Exchange、ILI、ETTm2、Electricity、Traffic、Weather 六个数据集；指标包括 MSE、MAE、CRPS_sum、QICE、PICP；对多数据集 QICE 降幅明显。citeturn29view3turn29view1turn29view2 |
| 2024 | **MG-TSD**（论文citeturn26search2；代码citeturn27view0） | 概率预测；官方代码 | 用多粒度平滑序列在中间扩散步作为引导目标，强化 coarse-to-fine 去噪路径。 | Solar、Electricity、Traffic、Taxi、KDD-cup、Wikipedia；指标 CRPS_sum、NMAE_sum、NRMSE_sum；官方仓库报告在六个基准上 CRPS_sum 提升 4.7%–35.8%。citeturn28view0turn28view4turn27view0 |
| 2024 | **ANT**（论文citeturn39search2turn39search5；代码citeturn39search1） | 噪声调度方法；官方代码 | 不再手调固定 schedule，而是基于数据集非平稳统计离线求自适应噪声调度。 | 覆盖 forecasting / refinement / generation 多任务；是“自适应调度”这条线里最值得复现的低风险模块。citeturn39search2turn39search5 |
| 2025 | **D3U**（论文citeturn15search0；代码citeturn15search2） | 概率多变量长预测；官方代码 | 显式把高确定性部分交给点预测器，把高不确定性部分交给条件扩散器，是**残差/不确定性解耦**最直接的前作之一。 | ETTm1、ETTm2、Weather、Solar-Energy、Electricity、Traffic；指标 MSE、MAE、CRPS、CRPSsum；论文摘要称点预测与概率预测都可超过 20% 改善。citeturn15search0turn15search10turn25search13 |
| 2025 | **ARMD**（论文citeturn34search5；代码citeturn32search7） | 长序列预测；官方代码 | 重新定义扩散路径，使其更贴合时间序列的连续演化；不是从纯白噪声开始，而是把未来-历史之间的链式迁移当作扩散过程。 | 七个常用数据集；在 ETTm1 上相对 Diffusion-TS、MG-TSD、TimeGrad 有超过十倍的训练/推理加速。citeturn34search5turn26search7 |
| 2025 | **NsDiff**（论文citeturn14search2turn14search9；代码citeturn7search0） | 概率预测；官方代码 | 用 location-scale noise model 取代固定方差假设，并提出 uncertainty-aware noise schedule。 | 在 9 个真实/合成数据集上优于现有方法；在 ETTh1、ETTh2、ETTm1、Traffic 等集合上 QICE 降幅很大，特别适合非平稳不确定性场景。citeturn14search2turn14search14 |
| 2025 | **FALDA**（论文citeturn17search3turn17search1） | 概率预测；本次检索未定位到明确官方代码 | 提出 DMRR 视角，把概率预测视为 residual regression，并用 Fourier decomposition + 轻量 DEMA 去噪器建模不同时间成分。 | 六个真实基准；论文称在保持效率的同时，整体优于现有概率预测方法，并对点预测 SOTA 可有最高约 9% 优势。citeturn17search3turn17search6turn17search13 |

### 补充必读

**ScoreGrad** 是连续时间 score-based/SDE 路线的早期代表，用条件 SDE score matching 做多变量概率预测，官方代码可用；如果你想把 IARD 做成连续时间版本，它是最直接的出发点。citeturn36search0turn36search2

**Diffusion-TS** 不是专门为 forecasting 设计，但它有两个与你的主题很相关的点：一是直接重构样本而不是重构噪声；二是把分解结构与 instance-aware guidance 放进条件生成框架里，这对“残差扩散 + 实例自适应”很有启发。官方代码已公开。citeturn33search12turn33search4turn33search0

**CCDM** 关注通道中心的条件去噪网络与对比式 refinement，适合你在多变量场景里设计“通道—时间联合权重图”。官方代码可直接改进到你的框架中。citeturn7search6turn7search2turn7search19

**S2DBM** 用 Brownian Bridge 减少反向估计的不稳定性，重点在点到点预测和更稳定的桥过程；如果你更想做“更稳的残差桥”，它很值得读，但本次检索中我没有定位到明确官方代码。citeturn7search9turn7search5

**TSFlow** 是 flow matching 在概率时序预测中的高质量代表，用高斯过程先验与 conditional flow matching 做 forecasting，并在 8 个真实数据集上报告了很强的表现；它是 IARD 做 diffusion-to-flow 转换时最值得对照的 flow baseline。官方代码可用。citeturn41search7turn41search20turn41search3turn41search14

**CGFM** 明确把“残差不是单纯优化目标，而是有结构的信息”写成方法论，非常接近 IARD 的论文叙事。它最适合作为你引出“为什么要对残差分布本身建模”的相关工作。当前我只定位到论文，没有定位到明确官方仓库。citeturn18search4turn41search9

**DiTS** 是 2026 年的很新工作，把 time attention、variate attention 与 flow matching 结合到 covariate-aware forecasting 中；它说明“多流/多模态 Transformer + flow matching”正在迅速成为趋势。若你未来想把 IARD 扩展到多模态或 foundation model，这篇要跟。当前我未定位到明确官方代码。citeturn9search2turn18search16

### 我对文献空缺的判断

如果把“最接近 IARD”的文献找出来，其实主要是四篇：**D3U** 解决了“残差/不确定性解耦”，**ANT** 解决了“调度自适应”，**NsDiff** 解决了“非平稳不确定性噪声建模”，**CGFM/FALDA** 分别从 flow residual refinement 与 residual regression 方向证明“残差单独建模是有价值的”。但它们都还没有形成一个完整系统：**以实例为单位动态生成噪声路径，并在时间-通道层面用注意力权重显式控制残差扩散的学习与采样。** 这正是 IARD 最自然、最合理、也最容易形成论文创新点的空白。 citeturn15search0turn39search2turn14search2turn18search4turn17search3

## 概念化定义与方法公式

### 概念定义

我建议把“实例自适应残差扩散”明确定义为：

> 给定历史观测 $X\in\mathbb{R}^{L\times C}$、未来目标 $Y\in\mathbb{R}^{H\times C}$ 以及可选协变量 $U$，先由确定性骨干 $f_\phi$ 预测未来可解释的主成分 $\mu=f_\phi(X,U)$；再把未来残差 $R_0=Y-\mu$ 作为扩散/flow matching 的学习对象；同时，噪声调度、位置权重、条件注入强度与采样步数不再由全局固定策略决定，而由实例编码器 $E_\psi$ 输出的实例表示 $h_i$ 和时序-通道注意力图 $A_i$ 动态生成。这个框架的目标是：把模型容量集中用于“真正不确定”的残差，而非重复学习容易预测的趋势与季节成分。这个定义与 D3U、NsDiff、FALDA、CGFM 的思想一致，但更进一步地把“残差”“实例”“调度”“局部权重”统一到一个框架里。 citeturn15search0turn14search2turn17search3turn18search4

### 数学形式

令第 $i$ 个样本的历史、未来分别为 $(X_i,Y_i)$。确定性骨干给出点预测：

\[
\mu_i = f_\phi(X_i,U_i).
\]

定义未来残差为：

\[
R_{0,i} = Y_i - \mu_i.
\]

实例编码器输出全局表示与 token 表示：

\[
h_i,\ H_i = E_\psi(X_i,U_i,\mu_i).
\]

再由一个自适应调度器和一个注意力模块产生：

\[
\delta_i = g_\eta(h_i)\in\mathbb{R}^{T},\qquad
A_i = \sigma(\mathrm{Attn}(H_i,Q_{\text{future}}))\in[0,1]^{H\times C}.
\]

其中 $\delta_i$ 控制**步级噪声调度**，$A_i$ 控制**时间-通道局部重要性**。以一个基础 schedule $\{\beta_t^{\text{base}}\}_{t=1}^{T}$ 为起点，可定义实例级、位置级噪声为：

\[
\beta_{t,i} = \mathrm{clip}\left(\beta_t^{\text{base}}\cdot \exp(\lambda_s \delta_{i,t}),\ \beta_{\min},\beta_{\max}\right),
\]

\[
B_{t,i} = \beta_{t,i}\cdot \left(1+\lambda_a A_i\right),
\]

其中 $B_{t,i}\in\mathbb{R}^{H\times C}$ 是最终作用于第 $i$ 个样本、每个位置的扩散噪声强度张量。直观上，$A_i$ 越大，说明该位置越不确定、越值得分配更多去噪预算；$A_i$ 越小，说明该位置更多由确定性骨干负责。这个设计比 ANT 的**数据集级** schedule 更细，也比 NsDiff 的**总体不确定性自适应**更局部。 citeturn39search2turn14search2

用元素级前向扩散写法，可记为：

\[
R_{t,i}=\sqrt{\bar{\alpha}_{t,i}}\odot R_{0,i}+\sqrt{1-\bar{\alpha}_{t,i}}\odot \epsilon,\qquad
\epsilon\sim \mathcal N(0,I),
\]

其中 $\bar{\alpha}_{t,i}=\prod_{s=1}^{t}(1-B_{s,i})$ 为逐元素累积保真系数。去噪网络 $\epsilon_\theta$ 接收 noisy residual、时步嵌入和条件特征：

\[
\hat{\epsilon}_{i}=\epsilon_\theta(R_{t,i},t,h_i,A_i,U_i).
\]

由此恢复残差的标准形式为：

\[
\hat{R}_{0,i}
=
\frac{R_{t,i}-\sqrt{1-\bar{\alpha}_{t,i}}\odot \hat{\epsilon}_{i}}
{\sqrt{\bar{\alpha}_{t,i}}}.
\]

最终输出未来预测：

\[
\hat{Y}_i = \mu_i + G_i \odot \hat{R}_{0,i},
\qquad
G_i=\sigma(W_g h_i)\in[0,1]^{H\times C}.
\]

这里的 $G_i$ 是**残差门控图**：如果某些位置由骨干已经预测得很准，模型就不必强制扩散头去“修正一切”。这点在工程上非常重要，因为很多扩散时序模型其实会在容易预测的位置制造多余随机性。这个门控思路能把 D3U 的“确定性 vs 不确定性”分解做成局部的、实例级的版本。 citeturn15search0turn17search3

### 条件注入与注意力加权

条件注入建议分成三层：

\[
c_i^{(0)} = \mathrm{Proj}(h_i),\qquad
c_i^{(1)} = \mathrm{CrossAttn}(R_{t,i},H_i),\qquad
c_i^{(2)} = \mathrm{AdaLN}(t,h_i).
\]

实际的去噪器内部可以采用“FiLM/AdaLN + cross-attention + residual block”的组合，既借鉴 TMDM 的强条件注入，也保留 Diffusion-TS/DiT 风格的样本级控制能力。加权去噪损失可以写成：

\[
\mathcal L_{\text{diff}}
=
\mathbb E_{i,t,\epsilon}
\left[
\left\|
\Omega_i \odot
\left(\epsilon-\epsilon_\theta(R_{t,i},t,h_i,A_i)\right)
\right\|_2^2
\right],
\quad
\Omega_i = 1+\lambda_w A_i.
\]

这意味着**更难、更不稳、更重要**的残差位置在训练时被更强地优化，而平滑、低风险位置则不会过拟合噪声。这个“基于内容的 reweighting”是 IARD 与传统固定噪声 DDPM 的核心差异之一。 citeturn6search7turn33search12

### 总损失函数

一个可直接实现的总损失是：

\[
\mathcal L
=
\lambda_{\text{det}}\mathcal L_{\text{det}}
+
\lambda_{\text{diff}}\mathcal L_{\text{diff}}
+
\lambda_{\text{cal}}\mathcal L_{\text{cal}}
+
\lambda_{\text{sch}}\mathcal L_{\text{sch}}
+
\lambda_{\text{sp}}\mathcal L_{\text{sparse}}.
\]

其中：

\[
\mathcal L_{\text{det}} = \mathrm{Huber}(\mu_i,Y_i)\ \text{或}\ \mathrm{MAE}(\mu_i,Y_i),
\]

\[
\mathcal L_{\text{cal}} = \mathrm{CRPS}\left(\{\hat Y_i^{(m)}\}_{m=1}^{M},Y_i\right)\ \text{或}\ \mathrm{ES},
\]

\[
\mathcal L_{\text{sch}} = \|\delta_i\|_2^2 + \mathrm{TV}(A_i),
\]

\[
\mathcal L_{\text{sparse}} = \|G_i\|_1.
\]

如果做 multivariate probabilistic forecasting，我更推荐同时报告 channel-wise CRPS 与 aggregate CRPS_sum；如果做高维多变量，也可加入 Energy Score 作为补充。D3U、TMDM、MG-TSD、NsDiff 等工作都说明：只看 MSE/MAE 会掩盖很多概率模型真正的优劣。 citeturn15search10turn29view3turn28view4turn14search14

### 与现有方法的差异

| 方法 | 建模对象 | 噪声/路径 | 条件方式 | 推理特点 | 主要短板 |
|---|---|---|---|---|---|
| DDPM 式时序扩散 | 全未来序列 | 固定全局 schedule | 简单条件拼接或条件均值 | 步数多，稳定 | 对易预测部分浪费容量；调度固定 |
| score-based / SDE | 全未来序列 | 连续时间 SDE | score conditioning | 理论统一 | 训练与采样更重，局部解释弱 |
| ANT | 全未来序列 | **数据集级**自适应 schedule | 不改变主模型 | 可直接插入基线 | 不是实例级，也不是残差级 citeturn39search2turn39search5 |
| D3U | 高不确定性成分 / 残差 | 常规条件扩散 | 点预测嵌入注入 | 效果稳，叙事强 | 仍缺实例级局部调度 citeturn15search0turn15search2 |
| NsDiff | 非平稳不确定性 | 位置-尺度噪声模型 | 均值/方差估计器 + 条件扩散 | 对非平稳更强 | 解释更偏整体不确定性，局部关注仍弱 citeturn14search2turn7search0 |
| FALDA | 分解后残差 | 轻量 diffusion residual regression | Fourier 成分条件 | 更高效 | 更像全局频域分解，不是实例-补丁自适应 citeturn17search3turn17search6 |
| TSFlow / CGFM | 残差或未来生成 | flow matching 路径 | 先验/辅助模型引导 | 步数更少 | 与现有 diffusion teacher 的桥接和局部残差门控仍可加强 citeturn41search7turn18search4 |
| **IARD** | **未来残差** | **实例级 + 位置级自适应 schedule；可转 FM/reflow** | **条件骨干 + cross-attn + gate** | **先稳后快，可做 4-step student** | 需要额外控制调度退化与门控塌缩 |

### 与 flow matching、reflow、CFG 的关系

从更一般的生成建模视角看，Flow Matching 训练的是连续归一化流的速度场；Gaussian diffusion path 可以被看作某类 flow matching 路径的特例，而 stochastic interpolants 又给出了 flow 与 diffusion 的统一视角。ICLR 2025 的博客论文甚至直接把“Gaussian flow matching 与 diffusion 是同一个生成模型的两种参数化”说清楚了。citeturn19search0turn20search1turn22search1

这对 IARD 很重要，因为你可以不把“扩散”和“flow matching”当成二选一，而是当成**训练阶段与推理阶段的不同视角**。如果定义 flow path 为：

\[
X_\tau = \alpha(\tau)R_0+\sigma(\tau)Z,\qquad Z\sim \mathcal N(0,I),
\]

则目标速度场为：

\[
u^\star(X_\tau,\tau)=\dot{\alpha}(\tau)R_0+\dot{\sigma}(\tau)Z.
\]

一旦 diffusion 分支已经能给出 $\hat R_0$ 与 $\hat\epsilon$，就可以构造 flow 头的初始化：

\[
\hat u_\theta
=
\dot{\alpha}(\tau)\hat R_0+\dot{\sigma}(\tau)\hat\epsilon.
\]

这正是 Diff2Flow 一类工作想做的事情：把训练好的 diffusion prior 直接桥接到 flow matching，而不必从头训练另一个大模型。对你的研究来说，这几乎就是“低成本加速实验”的现成论文故事。 citeturn21search7turn22search1

至于 **reflow**，它来自 rectified flow 的“让轨迹更直，从而更少步生成”的思路。对 IARD 来说，最自然的做法不是对**全未来序列**做 reflow，而是对**残差分支**做 reflow：因为残差的分布范围通常更窄、模式更集中，直线化更容易，也更不容易在 2–4 步 student 中崩掉。 citeturn19search5turn19search1

**classifier-free guidance** 也可以直接嫁接到 IARD。做法是：训练时以概率 $p_{\text{drop}}$ 丢弃条件，联合训练 conditional 与 unconditional residual denoiser；推理时采用

\[
\hat\epsilon_{\text{cfg}}
=
(1+s)\hat\epsilon_{\text{cond}}-s\hat\epsilon_{\text{uncond}}.
\]

但我建议把 CFG 只作为**推理增强与 ablation**，而不要当主创新，因为时序预测里“条件不可靠”更多地来自协变量与实例不稳定性，而不是文本-图像生成中的语义对齐问题。IARD 的重点应当放在**实例自适应 schedule + residual gate**。 citeturn19search3

### 模块关系图

```mermaid
graph TD
    X[历史序列 X] --> B[确定性骨干 f_phi]
    U[协变量 U] --> B
    X --> E[实例编码器 E_psi]
    U --> E
    B --> MU[点预测 mu]
    E --> H[实例表示 h 与 token H]
    H --> S[自适应调度器]
    H --> A[时序通道注意力图 A]
    Y[训练期未来真值 Y] --> R[残差构造 R0 = Y - mu]
    MU --> R
    R --> F[前向残差扩散 q(Rt|R0,h,A)]
    S --> F
    A --> F
    F --> D[条件去噪器 epsilon_theta]
    H --> D
    MU --> D
    D --> RHAT[残差重建 Rhat]
    H --> G[残差门控 G]
    RHAT --> YHAT[最终预测 Yhat = mu + G * Rhat]
    MU --> YHAT
    G --> YHAT
    RHAT --> FM[可选 Flow Matching / Reflow Student]
```

## 可行架构设计与训练算法

### 架构总览

| 方案 | 核心结构 | 适合度 | 预计创新强度 | 风险 |
|---|---|---:|---:|---:|
| **IARD-Lite** | 强确定性骨干 + 轻量残差扩散头 + 实例级 schedule | 最高 | 中等偏上 | 低 |
| **MS-IARD** | 趋势/季节/残差分解 + 多尺度残差扩散 + 局部门控 | **最推荐主线** | 高 | 中 |
| **IARD-RL-FM** | 残差扩散 + RL 分配步数/局部预算 + flow/reflow student | 适合做扩展 | 高 | 高 |

下面分别展开。

### IARD-Lite

这是最适合“先跑通、先出结果”的版本。输入为过去 $L$ 步多变量序列 $X\in\mathbb{R}^{L\times C}$ 与已知未来协变量 $U_f$；输出为采样未来 $\hat Y^{(m)}\in\mathbb{R}^{H\times C}$。推荐骨干选一个你更熟悉的强基线，例如 PatchTST、iTransformer 或 TimeMixer；不要同时换太多骨干。然后只在骨干输出 $\mu$ 之后接一个轻量 1D U-Net / 1D DiT 残差扩散头。这个版本的关键不在 backbone，而在**实例级 schedule + 局部 gate 是否有效**。 citeturn15search0turn34search5turn17search3

**输入/输出格式**

- 输入：历史窗口 $X_{1:L}$，未来已知时间特征或日历特征 $U_{1:H}$。
- 中间输出：点预测 $\mu\in\mathbb{R}^{H\times C}$，门控图 $G\in[0,1]^{H\times C}$，注意力图 $A\in[0,1]^{H\times C}$。
- 最终输出：$M$ 个采样未来 $\{\hat Y^{(m)}\}_{m=1}^{M}$；训练和最终报告都计算 point + probabilistic 指标。 citeturn15search10turn14search14

**条件编码器实现**

- 历史 token 编码器：Patch embedding + Transformer encoder 或 inverted token mixer。
- 全局实例特征：最近波动率、一次差分绝对值均值、频域主峰能量、骨干最近验证误差 EMA、已知协变量强度。
- 调度器：两层 MLP 输出 $T$ 个系数 $\delta_t$。
- 注意力权重：future queries 对历史 tokens 做 cross-attention，再投影到 $H\times C$。  

这样的设计兼顾了 TMDM 的条件注入和 ANT/NsDiff 的 schedule 适配，但复杂度仍然可控。 citeturn6search7turn39search2turn14search2

**训练流程**

- 阶段一：只训骨干 $f_\phi$，得到稳定点预测。
- 阶段二：冻结或半冻结骨干，训练实例编码器、门控器和扩散头。
- 阶段三：解冻最后一层骨干，做 end-to-end joint finetune。  

这比“一上来 joint train 全模型”更稳，能显著降低残差分支早期学习到骨干错误的风险。这个经验与 D3U、FALDA 的“先分解再建模不确定性”思路非常一致。 citeturn15search0turn17search3

### MS-IARD

这是我最推荐你真正写论文的主线。整体思想是：把时序先分成**趋势 + 季节 + 残差**，其中趋势和季节由确定性模块负责，残差由 IARD 负责；同时在残差分支内部再引入多尺度条件，从而兼顾 D3U 的“解耦”、MG-TSD 的“多尺度引导”和 FALDA 的“残差回归”叙事。 citeturn15search0turn26search2turn17search3

可以把历史与未来表示写成：

\[
Y = Y^{(\text{trend})}+Y^{(\text{season})}+Y^{(\text{res})}.
\]

其中

\[
\mu = \hat Y^{(\text{trend})}+\hat Y^{(\text{season})},
\qquad
R_0 = Y-\mu.
\]

在残差扩散内部，再构造两个辅助条件：
1. 粗粒度未来先验（例如 4-step average / 12-step average）；
2. 频域平滑残差表示。  

于是残差去噪器不仅看 noisy residual，也看“粗未来”和“频域摘要”，从而实现 easier-to-hard denoising。这个思路很容易形成论文中的 ablation：去掉粗粒度条件、去掉频域条件、去掉实例自适应 schedule、去掉 gate，看性能怎么退化。 citeturn26search2turn28view0turn17search3

**推荐网络结构**

| 模块 | 实现建议 |
|---|---|
| 趋势分支 | DLinear / moving average / 小型 MLP mixer |
| 季节分支 | FFT 频率选择 + 轻量线性投影，或 PatchTST 小头 |
| 残差编码器 | 历史残差 token + 未来 query |
| 扩散去噪器 | 1D U-Net 或轻量 1D DiT，含 cross-attn 与 AdaLN |
| 自适应调度器 | 全局 MLP 输出步级系数，局部 attn 输出位置权重 |
| 融合层 | \(\hat Y=\hat Y^{(\text{trend})}+\hat Y^{(\text{season})}+G\odot \hat R\) |

这个主线的优点是：**不是简单“在 D3U 上加个门控”**，而是更自然地讲成“**多尺度实例自适应残差扩散**”。对 CCF-C 论文来说，这样的命题更完整，也更好写方法图和消融表。 citeturn15search0turn26search2turn17search3

### IARD-RL-FM

这是高风险高回报方案。核心做法是：把“应该给这个实例多少扩散步、哪些 patch 需要更多去噪预算、哪些位置可以直接靠骨干”看成一个策略学习问题；RL agent 根据实例特征选择步数和局部预算，再让 residual diffusion / flow student 执行预测。这个想法很贴合你最初提到的“强化学习优化噪声序列”，但第一次投稿不建议把它做成主方法，而更适合做最终一章的增强版本。 citeturn39search2turn18search4

定义策略状态与动作：

\[
s_i = [\text{volatility},\text{spectral energy},\text{backbone entropy},\text{covariate strength}],
\]

\[
a_i = \{K_i,\ M_i,\ \Delta\beta_i\},
\]

其中 $K_i\in\{2,4,8,16\}$ 为采样步数，$M_i\in\{0,1\}^{H\times C}$ 表示需要重点去噪的局部 mask，$\Delta\beta_i$ 是对基础 schedule 的修正。奖励函数可取：

\[
\mathcal R_i
=
-\mathrm{CRPS}_i
-\lambda_m\mathrm{MSE}_i
-\lambda_k K_i.
\]

如果用 PPO/REINFORCE 做 alternating update，这个方案的论文卖点很强，但工程波动大、调参成本高、很容易把首篇论文拖慢。对“只想中一篇 CCF-C”的目标，我建议它只做**额外 1 个表的增强实验**。 citeturn18search4turn19search3

### 训练与推理伪代码

#### 训练算法

```python
# Algorithm: Train IARD-TS
initialize backbone f_phi
initialize instance encoder E_psi
initialize scheduler g_eta
initialize denoiser eps_theta
initialize gate head W_g

# Stage 1: deterministic warm-up
for epoch in range(E_warm):
    x, u, y = next_batch()
    mu = f_phi(x, u)
    loss_det = huber(mu, y)
    update(f_phi, loss_det)

# Stage 2/3: residual diffusion training
for epoch in range(E_diff):
    x, u, y = next_batch()

    mu = f_phi(x, u)
    r0 = y - mu

    h, H = E_psi(x, u, mu)
    delta = g_eta(h)                # shape: [T]
    A = time_channel_attention(H)   # shape: [H, C]
    G = sigmoid(gate_head(h, A))    # shape: [H, C]

    beta = adapt_schedule(beta_base, delta, A)
    t = sample_uniform_step(T)
    eps = randn_like(r0)

    rt = q_sample(r0, beta, t, eps)  # forward residual diffusion
    eps_hat = eps_theta(rt, t, h, A, mu, u)
    r0_hat = predict_r0(rt, beta, t, eps_hat)

    y_hat = mu + G * r0_hat
    loss_det = huber(mu, y)
    loss_diff = weighted_mse(eps_hat, eps, weight=(1 + lambda_w * A))
    loss_cal = crps_or_energy_score(sample_future(mu, G, r0_hat), y)
    loss_sch = schedule_reg(delta, A)
    loss_sparse = l1(G)

    loss = (lambda_det * loss_det +
            lambda_diff * loss_diff +
            lambda_cal * loss_cal +
            lambda_sch * loss_sch +
            lambda_sparse * loss_sparse)

    update([f_phi, E_psi, g_eta, eps_theta, W_g], loss)
```

#### 推理算法

```python
# Algorithm: Inference with diffusion teacher or flow student
def forecast(x, u, mode="diffusion", steps=10, cfg_scale=0.0):
    mu = f_phi(x, u)
    h, H = E_psi(x, u, mu)
    delta = g_eta(h)
    A = time_channel_attention(H)
    G = sigmoid(gate_head(h, A))

    if mode == "diffusion":
        beta = adapt_schedule(beta_base, delta, A)
        rt = randn_future(shape=mu.shape)
        for t in reversed(schedule_steps(steps)):
            eps_cond = eps_theta(rt, t, h, A, mu, u)
            if cfg_scale > 0:
                eps_uncond = eps_theta(rt, t, None, None, mu, None)
                eps_hat = (1 + cfg_scale) * eps_cond - cfg_scale * eps_uncond
            else:
                eps_hat = eps_cond
            rt = ddim_step(rt, beta, t, eps_hat)
        r_hat = rt

    elif mode == "flow":
        z = randn_future(shape=mu.shape)
        r_hat = flow_student(z, h, A, steps=steps)

    return mu + G * r_hat
```

### 我建议你真正实现哪一个

如果你现在就开始编码，我建议按照下面的优先级推进：

1. **先做 IARD-Lite**，验证“残差扩散 + 实例调度 + gate”能否在 2–3 个数据集上稳定优于固定调度基线。  
2. 一旦有效，立刻升级成 **MS-IARD**，把多尺度条件加入进去，形成论文主方法。  
3. 最后再做 **4-step flow/reflow student**，把速度作为“第二主结果表”。  
4. RL 只在主线已经有明显优势后再做。  

这是最符合“尽快产出一篇 CCF-C”的路径。 citeturn15search0turn26search2turn21search7

## 实验设计

### 数据集、任务与评价指标

我建议实验分成**主实验**与**扩展实验**两层。主实验只做 forecasting；扩展实验再考虑 generation 或 anomaly transfer。原因是 diffusion 时序论文里，真正最有说服力且最容易被评审认可的仍然是多数据集 forecasting 主结果。citeturn13search5turn15search0turn14search2

| 数据集 | 任务类型 | 推荐设置 | 评价指标 | 备注 |
|---|---|---|---|---|
| ETTm1 / ETTh1 | 预测 | $(L,H)\in\{(96,96),(96,192),(336,336)\}$ | MSE, MAE, CRPS, QICE | 长序列标准基准，适合看不同 horizon。citeturn34search18turn14search4 |
| Electricity | 预测 | 同上 | MSE, MAE, CRPS_sum, PICP | 用户用电序列，常用于概率预测比较。citeturn29view1turn28view4 |
| Traffic | 预测 | 同上 | MSE, MAE, CRPS_sum, QICE | 高不确定性、非平稳明显，是 IARD 的关键展示集。citeturn14search14turn29view1 |
| Weather | 预测 | 同上 | MSE, MAE, CRPS | 对多变量相关性与短周期模式敏感。citeturn29view2turn25search13 |
| Solar-Energy / Exchange | 预测 | 选做 | MSE, MAE, CRPS | 用来补充 domain diversity。citeturn25search13turn34search5 |
| Taxi / Wikipedia | 生成或概率预测扩展 | 选做 | CRPS_sum, TSTR/LPS | 如果想对齐 TSDiff/MG-TSD 文献，可做附录实验。citeturn23view0turn28view0 |
| SMD / MSL | 异常检测迁移 | 可不做 | AUROC, F1 | 仅当你想展示 residual diffusion 的泛化价值；首篇论文可跳过。 |

一个必须强调的可复现性问题是：**相同名字的数据集在不同代码库中的预处理并不完全一致。** 例如，TMDM 论文附录里 Electricity/Traffic 的统计与 MG-TSD 基准表并不相同；前者报告 Electricity 321、Traffic 862，后者使用的是 370、963 的 benchmark 版本。因此，你必须在论文里明确写“采用谁的公开 split 与 preprocessing”。否则评审很容易质疑可比性。 citeturn29view1turn28view0

### 基线方法

为了兼顾**说服力**与**可复现性**，我建议基线分三档：

| 档位 | 方法 | 作用 |
|---|---|---|
| 确定性强基线 | DLinear / PatchTST / iTransformer / TimeMixer | 证明扩散不是靠弱骨干取胜 |
| 概率非扩散基线 | DeepAR / GP-Copula / TACTiS（选 1–2 个） | 证明你提升的是概率建模质量 |
| 扩散/流基线 | TimeDiff、TMDM、MG-TSD、D3U、ARMD、NsDiff、TSFlow | 直接比较同类方法 |

如果算力有限，最小可接受 baseline 组合可以是：**PatchTST + iTransformer + TimeDiff/TMDM + D3U + ARMD + NsDiff**。如果能再加 **TSFlow**，你的“扩散 vs flow”故事就会完整很多。 citeturn32search6turn6search7turn15search0turn34search5turn14search2turn41search7

### 超参数建议

| 模块 | 建议范围 |
|---|---|
| backbone hidden dim | 128 / 256 / 384 |
| Transformer 层数 | 2 / 4 / 6 |
| patch size | 8 / 16 / 24 |
| 扩散训练步数 $T$ | 100 / 200 |
| 采样步数 $K$ | 20 / 10 / 4 / 2 |
| 学习率 | 1e-4 / 5e-4 |
| batch size | 16 / 32 / 64 |
| $\lambda_{\text{diff}}$ | 0.5 / 1 / 2 |
| $\lambda_{\text{cal}}$ | 0 / 0.1 / 0.5 |
| $\lambda_{\text{sch}}$ | 1e-4 / 1e-3 / 1e-2 |
| CFG scale | 0 / 0.5 / 1 / 2 |
| 门控稀疏正则 | 1e-4 / 5e-4 / 1e-3 |

如果你只做第一版，建议直接取：hidden dim = 256，层数 = 4，$T=100$，DDIM 10 步，batch size = 32，lr = 1e-4。不要一开始就上 1000 步，因为那通常不符合你首篇论文的算力/周期收益比。TMDM 用 1000 步不代表你的最优设定也需要 1000 步。 citeturn29view1turn39search2turn34search5

### 消融实验清单

| 消融项 | 目的 | 预期现象 |
|---|---|---|
| 去掉残差建模，直接扩散全未来 | 验证 residual-only 的价值 | CRPS、QICE 变差，训练更难稳 |
| 去掉实例 schedule，仅保留固定 schedule | 验证自适应调度 | Traffic/ETT 上性能下降更明显 |
| 去掉时间-通道注意力权重 $A$ | 验证局部预算分配 | 点指标可能变化不大，但概率校准下降 |
| 去掉 gate $G$ | 验证局部残差融合 | 方差变大，点预测被随机性污染 |
| 去掉粗尺度条件 | 验证多尺度引导 | 长 horizon 性能下降 |
| teacher 10 步 vs student 4 步 vs student 2 步 | 验证推理加速 | 4 步最有希望保持效果；2 步用于展示极限 |
| diffusion teacher vs flow/FM student | 验证路径转换收益 | 速度显著提升，精度小幅回退 |

这张消融表是你的论文生命线。只要你把这张表做扎实，哪怕主结果不是全表第一，论文也会更像一篇“完整研究”而不是简单堆模型。 citeturn15search0turn14search2turn17search3turn41search7

### 预期结果与成功标准

第一层成功标准是**主结果过线**：在至少 3 个 forecasting 数据集上，IARD 相对固定调度扩散基线的 CRPS/CRPS_sum 提升达到 3%–8%，MSE/MAE 不劣化，且 QICE/PICP 更靠近目标覆盖率。对于 Traffic 这类高非平稳集合，如果能接近 NsDiff 那种明显 QICE 改善，会非常有说服力。 citeturn14search14turn15search10

第二层成功标准是**解释与速度两张图出可视化**：一张显示不同实例、不同 patch 的 $A_i$ 热图与对应 $\beta_{t,i}$ 曲线，证明模型真的学会“把去噪预算用在难点位置”；另一张画出 teacher 10 步、student 4 步、student 2 步的速度-性能 Pareto。只要这两张图好看、逻辑自洽，就很有论文味道。 citeturn19search5turn21search7

## 实现细节与工程建议

### 建议的模型规模与算力预算

为了兼顾效果和复现难度，我建议把总参数量控制在 **10M–30M**。确定性骨干大约 5M–15M，残差扩散头 5M–10M，实例编码器/调度器/门控头加起来尽量不超过 2M。这个量级在单卡 24GB 显存上通常可跑 96/192 或 336 长度的主实验；如果你有 A100 40G/80G，会更从容。扩到 50M 以上对首篇论文收益不大，反而会拖慢实验闭环。 citeturn34search5turn23view0

一个比较现实的训练预算是：

| 阶段 | 单数据集单配置 4090 24G 估计 | 备注 |
|---|---:|---|
| 骨干 warm-up | 2–4 小时 | 只训点预测头 |
| 残差扩散训练 | 4–10 小时 | 取决于 $T$、$L$、$H$ |
| 联合 finetune | 1–3 小时 | 可选 |
| FM / reflow student | 1–3 小时 | 4-step 为主 |
| 一组完整主实验 | 8–20 GPU 小时 | 每个数据集/每组超参 |

如果你做 4 个主数据集、每个 3–4 个关键配置，再加消融与复现实验，总体大约 **120–180 GPU 小时**；若用 A100，大致可以压到 **60–90 GPU 小时**。这个成本对一篇 CCF-C 论文是可接受的，也比直接复现所有重型 diffusion baseline 更现实。 citeturn26search7turn34search5

### 代码库结构

```text
iard-ts/
├── configs/
│   ├── data/
│   ├── model/
│   ├── train/
│   └── eval/
├── data/
├── src/
│   ├── backbones/
│   │   ├── patchtst.py
│   │   ├── itransformer.py
│   │   └── timemixer.py
│   ├── modules/
│   │   ├── instance_encoder.py
│   │   ├── adaptive_scheduler.py
│   │   ├── time_channel_attention.py
│   │   └── residual_gate.py
│   ├── diffusion/
│   │   ├── q_sample.py
│   │   ├── denoiser_1d_unet.py
│   │   ├── ddim_sampler.py
│   │   ├── flow_bridge.py
│   │   └── reflow_student.py
│   ├── losses/
│   │   ├── point_loss.py
│   │   ├── crps.py
│   │   ├── energy_score.py
│   │   └── regularizers.py
│   ├── train.py
│   ├── infer.py
│   └── evaluate.py
├── scripts/
├── logs/
└── README.md
```

建议你从 Day 1 起就把“骨干”“扩散头”“调度器”“评价指标”分目录拆开。这样后期写 ablation 只需换 config，不需要重写训练脚本。很多时序 diffusion 代码失败在于：一开始把数据处理、骨干、采样器、评估脚本全部塞进一个 notebook，最后没法系统做实验。 citeturn23view0turn27view0turn39search1

### 可复现性要点

最重要的不是“代码能跑”，而是“结果能重复”。请强制做到下面几件事：

- 固定随机种子，报告 3–5 次重复实验的均值和标准差。  
- 训练/验证/测试切分完全遵循公开代码，不做自定义 shuffle。  
- 所有归一化统计只用训练集。  
- 计算 CRPS / CRPS_sum 时固定采样数，例如最终表格统一 100 个样本。  
- 报告 teacher/student 的实际步数和 wall-clock time。  
- 存储每个实例对应的 $A_i$ 与 $\delta_i$，便于后期分析。  
- 明确写出 Electricity、Traffic 等数据的具体版本与 series 数。  

这些看似琐碎，但正是时序扩散论文最容易被质疑的地方。 citeturn29view1turn28view0turn37search4

### 常见陷阱与调参技巧

第一个陷阱是**骨干太弱导致残差太大**。如果 $\mu$ 本身很差，扩散头学到的就不是“细粒度不确定性”，而是被迫重做主预测任务，训练会非常不稳。解决方法是先做骨干 warm-up，再逐步引入 residual diffusion。这个坑本质上就是 D3U/FALDA 为什么都强调解耦的工程解释。 citeturn15search0turn17search3

第二个陷阱是**自适应 schedule 塌缩**。如果不做正则，调度器很可能把大部分实例都推向极端高噪声或极端低噪声。要用 clip、L2 regularization、TV regularization 和 schedule entropy 约束它，必要时先冻结 schedule 头几轮。ANT 与 NsDiff 都从不同角度证明了：schedule 不是一个无关紧要的小超参数，而是时序扩散的核心稳定性来源。 citeturn39search2turn14search2

第三个陷阱是**点预测变好但概率质量变差**。这在时序扩散里特别常见，因为模型会学会缩小方差来迎合 MSE/MAE。你的训练里一定要保留 CRPS/coverage 类指标做 validation early stopping，而不能只盯 MSE。 citeturn15search10turn14search14

第四个陷阱是**不同基线的数据预处理不一致**。尤其是 TMDM、MG-TSD、TimeGrad 这几条线，名字相同的数据集在 series 数、频率整理与 split 上可能不同。评审最容易抓这个问题。最简单的应对办法是：**所有可复现基线统一到同一套 benchmark 数据处理管线中**，必要时少复现一个 baseline，也不要混版本。 citeturn29view1turn28view0

## 可发表性评估、伦理与论文组织

### 可发表性评估

按 2026 年 CCF 目录，AI 方向仍分 A/B/C 三类，而且只有 Full paper / Regular paper 计入推荐目录。这意味着如果你的目标是 C 类会议，**论文完整性**比“单个数字大一点点”更重要。换句话说，评审更愿意接受“问题定义清楚、方法动机充分、实验扎实、复现可靠”的工作，而不一定要求是基础模型级别的大而全方法。 citeturn40search0turn40search1

从 venue 匹配上看，如果你的论文最后更偏**机器学习方法本身**，那么 AI 方向的 entity["organization","ACML","ml conference"] 或 entity["organization","AISTATS","ml conference"] 会比纯应用型会议更匹配；但必须实事求是地说：AISTATS 虽然在 CCF 目录中是 C 类，实际竞争强度并不“水”，而 ACML 往往比它更适合作为“首篇方法论文”的目标窗口。 citeturn40search1turn40search0

就“中稿概率/工作量比”而言，这个题目的最优打磨方式不是疯狂堆新点，而是形成以下清晰叙事：

1. 现有扩散预测要么扩散全未来、要么共享固定 schedule，容量使用不合理。  
2. 未来残差更接近真正需要概率建模的部分。  
3. 不同实例、不同 patch 的不确定性不一样，所以 schedule 不该共享。  
4. IARD 通过实例级 schedule + 局部门控，把容量放到更需要的地方。  
5. IARD 在效果、校准与速度上都有可见改进。  

只要你的论文能把这五步讲顺，C 类会议是有现实机会的。这个逻辑与 D3U、NsDiff、FALDA、TSFlow/CGFM 的现有趋势是高度一致的。 citeturn15search0turn14search2turn17search3turn41search7turn18search4

### 伦理与风险考量

时序预测模型最大的伦理风险不在“生成内容是否合规”，而在**不确定性被误读为确定性**。如果你的方法在金融、交通、运营等场景中输出看上去很“准”的区间预测，使用方可能把它视为可直接决策的依据；因此论文里最好明确声明：模型输出的是统计意义上的未来分布，而不是因果承诺。对于异常峰值与分布漂移样本，更应该展示失败案例，而不是只展示最漂亮的窗口。 citeturn14search2turn15search0

第二个风险是**数据泄漏与 split 不规范**。时序预测比视觉任务更容易在不经意间使用未来统计量、未来时间特征或错误对齐后的协变量。一旦被评审发现，论文可信度会大幅下降。你应在论文与代码中明确说明 normalization、window generation、known future covariates 的处理方式。 citeturn23view0turn29view1turn28view0

第三个风险是**训练代价与环境成本**。扩散模型天生比普通点预测模型更重，因此最好在实验节加入 GPU 小时与推理时间表，并用 4-step student 或 reflow 版本说明你并没有单纯依赖高算力换精度。这样也更容易获得评审好感。 citeturn26search7turn19search5

### 建议的论文结构

我建议论文结构如下：

- **Introduction**  
  讲清楚两个痛点：固定调度不合理；全未来扩散浪费容量。  
- **Related Work**  
  分三类写：扩散预测、多尺度/残差建模、自适应调度与 flow matching。  
- **Method**  
  定义 IARD；给出残差构造、实例编码器、局部权重、总损失、少步推理。  
- **Experiments**  
  主结果表、概率指标表、效率表。  
- **Ablation and Analysis**  
  schedule、gate、多尺度条件、flow student、可视化。  
- **Conclusion**  
  总结并说明局限。  

这个结构非常适合 CCF-C 口味：逻辑完整、实验驱动、方法创新点集中。 citeturn40search0turn15search0turn14search2

### 关键图表清单

我建议至少准备下面这些图表：

1. **总框架图**：就是上面的 IARD 模块图。  
2. **主结果表**：MSE/MAE/CRPS/CRPS_sum/QICE。  
3. **效率表**：teacher vs student 的步数、时延、吞吐。  
4. **消融表**：去掉 residual、schedule、attention、gate、多尺度条件。  
5. **实例热图**：$A_i$ 的时间-通道注意力图。  
6. **schedule 曲线图**：不同实例的 $\beta_{t,i}$ 曲线。  
7. **案例图**：均值、置信区间、真实轨迹叠图。  
8. **速度-性能 Pareto 图**：10-step diffusion vs 4-step student vs 2-step student。  

如果只做一篇论文，这 8 张里最关键的是 **主结果表 + 消融表 + 实例热图 + Pareto 图**。 citeturn19search5turn21search7turn14search14

### 实验时间线

```mermaid
gantt
    title IARD-TS 八周实验时间线
    dateFormat  YYYY-MM-DD
    axisFormat  %m-%d

    section 准备
    数据管线与统一评估脚本      :a1, 2026-05-08, 7d
    复现确定性骨干            :a2, after a1, 5d

    section 主模型
    实现 IARD-Lite            :b1, after a2, 7d
    主数据集初跑与修 bug       :b2, after b1, 6d
    升级为 MS-IARD            :b3, after b2, 7d

    section 加速
    Flow matching 转换        :c1, after b3, 5d
    4-step / 2-step student   :c2, after c1, 5d

    section 实验
    主结果与消融              :d1, after c2, 10d
    可视化与失败案例          :d2, after d1, 4d

    section 写作
    初稿                      :e1, after d1, 7d
    修改与投稿                :e2, after e1, 5d
```

### 开放问题与局限

有几件事要诚实写在局限里。第一，**TimeDiff、CGFM、FALDA、DiTS** 在本次检索中我没有定位到明确官方代码仓库，所以它们更适合作为论文相关工作与方法灵感来源，而不是你首轮必复现 baseline。第二，数据集预处理差异会直接影响数值比较，因此你的论文必须优先保证“统一数据管线下的公平对比”，而不是盲目追求收集最多 baseline。第三，RL 版本虽然概念上诱人，但对首篇论文而言调参成本非常高，除非主线已经很稳，否则不建议作为主方法。 citeturn32search17turn41search5turn17search1turn9search2turn29view1turn28view0

### 可直接落地的初版实现清单

如果你明天就开始动手，我建议按这个最小闭环执行：

- 选一个你最熟悉的骨干：**PatchTST 或 iTransformer**。  
- 先在 **ETTm1 + Electricity + Traffic** 三个数据集上统一出点预测脚本。  
- 新增一个轻量残差扩散头，先不要多尺度，只做 **IARD-Lite**。  
- 做四个消融：  
  1) 全未来扩散；  
  2) 残差扩散；  
  3) 残差扩散 + 实例 schedule；  
  4) 残差扩散 + 实例 schedule + gate。  
- 只要第 4 个版本在 CRPS/CRPS_sum 上明显优于第 2/3 个版本，你的主线就成立。  
- 然后再加多尺度条件，升级成 **MS-IARD**。  
- 最后再加一个 4-step student，把“速度”做出来。  

这套路线工程风险低、论文叙事强、失败可控，而且与你的目标——**尽快做出一篇可投稿的 CCF-C 会议论文**——最一致。