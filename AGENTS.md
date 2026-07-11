# R3D-Diff 研究记忆文件

本文件为项目当前默认上下文。旧 FreqBridge 频域桥路线已不再作为当前主线；后续工作应围绕 R3D-Diff：可靠性约束的 residual retrieval diffusion for probabilistic forecasting。

## 1. 当前投稿目标

目标会议：ICASSP / IJCNN / 相近 CCF C/B 级别。

当前不追求一次性铺满 CCF-A 顶会强度全量实验，而是做一个清晰、可防守的概率预测贡献：

> 历史窗口相似不保证未来预测残差一致；朴素检索残差会伤害点预测或概率校准。R3D-Diff 量化这种检索不可靠性，并用保守 shrink、uncertainty conditioning 与 residual diffusion 建模剩余不确定性。

## 2. 当前研究问题

核心问题不是“能否直接复制相似历史的未来”，而是：

1. 强点预测器 `mu = backbone(X)` 之后，残差 `r = Y - mu` 是否仍有可利用的局部相似结构；
2. 历史相似检索得到的 residual prior 什么时候可信、应该信多少；
3. 当检索残差不可靠时，如何避免点预测漂移和概率校准恶化；
4. residual diffusion 是否能在保守 residual prior 之上改善 CRPS / CRPS_SUM。

候选方法：

- 使用强 PatchTST backbone 输出点预测 `mu`；
- 从 train split 导出 residual memory；
- 对 val/test query 只检索 train memory；
- 构造 shrinked residual prior 与 uncertainty；
- 用 residual DDPM / bridge denoiser 生成 residual samples；
- 通过 validation calibration 和 sum-decomposed calibration 调整 CRPS 与 CRPS_SUM。

## 3. 当前阶段判断

当前阶段：Stage 7 pilot experiments + partial Stage 8 192-horizon evidence。

选择策略：Continue with small Repair，不 Restart。

理由：

- R3D-Diff pipeline 已真实可运行；
- ETTm1 / Weather / Traffic / ECL 的 192-horizon memory、训练结果、校准结果和 fixed-query 评估已存在；
- 没有发现系统性 train/test leakage；
- 但核心成果大多未跟踪，且 train residual 目前是 in-sample residual，需要专门审计。

## 4. 关键路径

当前核心文件和目录：

```text
/root/coding/Time-Series-Library/
├── AGENTS.md
├── r3ddiff_analysis/                         # R3D-Diff 实验记录、结果、报告、缓存
├── r3ddiff_memory/                           # backbone mu/y/residual memory
├── scripts/r3ddiff/
│   ├── eval_best_192_full_budget.sh
│   ├── run_existing_patchtst_r3d.sh
│   ├── train_missing_patchtst_backbones.sh
│   └── ...
├── tools/
│   ├── export_residual_memory.py
│   ├── analyze_residual_retrieval.py
│   ├── train_reliability_gate.py
│   ├── train_r3ddiff_v0.py
│   ├── calibrate_r3ddiff_sampling.py
│   ├── calibrate_r3ddiff_all.py
│   ├── score_cached_r3ddiff_samples.py
│   ├── summarize_r3ddiff_results.py
│   ├── audit_r3ddiff_coverage.py
│   ├── make_r3ddiff_benchmark_report.py
│   └── select_r3ddiff_formal_configs.py
└── papers/
```

相邻官方代码：

```text
/root/coding/D3U/
/root/coding/MMPD/
/root/coding/RATD/
/root/coding/SimDiff/
/root/coding/NsDiff/
/root/coding/Moving-Average-Diffusion/
/root/coding/MG-TSD/
/root/coding/CNDiff/
/root/coding/TimeBridge/
/root/coding/unconditional-time-series-diffusion/
```

优先复用已有结构，不要创建平行的新实验目录体系。

## 5. 已有可靠结论

已确认：

- `export_residual_memory.py` 使用单个已训练 backbone checkpoint 对 train/val/test 导出 `mu` 和 `residual = y - mu`；
- val/test 检索只使用 train memory；
- train split 自检索时排除了 query 自身；
- retrieval feature 标准化使用 train statistics；
- D3U-style CRPS_SUM 已在工具中实现；
- fixed-query 100-sample Weather/ECL 结果已有较强 pilot 价值。

重要结果：

- Naive retrieval 在 ETTm1 DLinear 分析中显著伤害点预测；
- PatchTST strong backbone 上 learned reliability gate 不稳定，不应作为当前主贡献；
- 当前有效信号主要来自 shrinked residual prior、uncertainty conditioning、common noise、residual diffusion 与 calibration；
- Weather q2048 fixed-query: MSE 约 `0.1971`, CRPS 约 `0.2148`, CRPS_SUM 约 `0.3072`;
- ECL q512 fixed-query: MSE 约 `0.1476`, CRPS 约 `0.1870`, CRPS_SUM 约 `0.1270`。

这些 fixed-query 结果不是 full-test paper-level 结果。

## 6. 当前最大风险

最大风险：train residual 当前是 in-sample residual，而不是 out-of-fold residual。

影响：

- train residual bank 可能比 val/test residual 更乐观或更窄；
- residual retrieval prior 可能分布偏移；
- residual diffusion 训练可能学习到偏窄 residual distribution；
- learned reliability label 可能不泛化。

必须做 OOF / cross-fitting residual audit，或至少清晰报告 in-sample residual 的风险与影响。

## 7. 已选 baseline

主 baseline shortlist：

| Baseline | 作用 |
| --- | --- |
| PatchTST backbone | 点预测底座；R3D 不应明显损害 MSE/MAE |
| Naive Retrieval | 验证朴素 residual retrieval 的伤害 |
| Oracle Retrieval / Oracle Reliability | 给出 residual retrieval 可达上限，不作为真实模型 |
| Residual Diffusion without Retrieval | 验证 diffusion 本身贡献 |
| D3U | 残差扩散与确定性-不确定性解耦强基线 |
| RATD | 检索增强扩散直接相关基线 |
| MMPD | ICLR 2026 patch diffusion 强基线 |
| SimDiff | 端到端扩散与 Median-of-Means 强点预测基线 |

可暂缓或附录：

- NsDiff；
- MATSD 或 MG-TSD 二选一；
- CNDiff、TSDiff、TimeBridge、ARMD、RDIT 暂不作为主表复现。

## 8. 实验协议

主协议：

| 项 | 设置 |
| --- | --- |
| datasets | ETTm1, Weather, ECL, Traffic |
| seq_len | 336 |
| primary pred_len | 192 |
| later pred_len | 96, 192, 336, 720 |
| features | M |
| samples | 100 |
| metrics | MSE, MAE, CRPS, CRPS_SUM |

形状约定：

- samples: `(B, S, H, C)`
- true: `(B, H, C)`
- point prediction: 默认 `samples.mean(axis=1)`

CRPS：

- 主报告使用 sample CRPS / Gneiting-Raftery 形式；
- 对 `(B,H,C)` 平均。

CRPS_SUM：

- D3U-style channel-sum quantile CRPS；
- 先对通道求和；
- quantiles: `0.05, 0.10, ..., 0.95`；
- pinball loss；
- 归一化除以 `sum(abs(target_sum))`。

胜率预定义：

- primary comparison unit = `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`；
- 至少 60% probability comparison units 胜出；
- MSE/MAE 是 secondary non-regression，要求不比 PatchTST backbone 坏超过 1%。

## 9. 第一 Pilot 实验

第一 Pilot 不启动大规模训练。

范围：OOF / cross-fitting residual risk audit。

首选 dataset：

1. ETTm1-336-192 或 Weather-336-192；
2. 如资源允许，再扩展到 ECL-336-192。

需要比较：

- 当前 in-sample train residual bank；
- out-of-fold / cross-fit train residual bank；
- train/val/test residual std 与 abs mean；
- history similarity vs residual consistency Spearman；
- Naive Retrieval MSE delta；
- Oracle Retrieval upper bound；
- shrinked prior 对 MSE/CRPS 的影响。

## 10. 三个里程碑

Milestone 1：保护与冻结

- 将 R3D-Diff 工具、脚本、研究记录、summary、benchmark、coverage、小型 metrics 纳入 Git 或明确快照；
- 排除巨型 sample/cache/checkpoint；
- 明确 fixed-query 与 full-test 的区别。

Milestone 2：可靠性证据链

- 完成 PatchTST / Naive Retrieval / Oracle Retrieval / No Retrieval Diffusion / Full R3D 的 192-horizon 消融；
- 完成 in-sample vs OOF residual audit；
- 决定 learned reliability gate 是继续、降级为负结果，还是暂缓。

Milestone 3：主表成型

- 在 `seq_len=336, pred_len=192` 上完成 ETTm1/Weather/ECL/Traffic 的 100-sample frozen evaluation；
- 对齐 D3U / MMPD / RATD / SimDiff；
- 生成主表、消融表、可靠性诊断图。

## 11. 协作与 Git 要求

当工作取得阶段性成果时，必须提交 Git，并在研究记录中写清楚本阶段“做了什么、改了什么、取得了什么效果”。

阶段性成果处理流程：

1. 更新对应研究记录或实验日志，说明本阶段做了什么；
2. 记录具体改动范围，包括新增/修改的工具、脚本、配置、协议或报告；
3. 记录改动带来的效果，包括关键指标、诊断结果、失败结果或负面结论；
4. 运行必要的轻量验证，并记录验证命令；如果没有运行，必须说明原因；
5. 检查 Git 状态，只暂存与本阶段成果直接相关的轻量文件；
6. 提交 Git commit，commit message 要能反映阶段性成果；
7. 在最终汇报中说明 commit hash、改动摘要、效果摘要和未提交的大文件路径。

如果本阶段产生了大型 cache/checkpoint/sample array，不要直接提交这些大文件。只提交代码、脚本、配置、summary、report、小型 metrics，并在记录中写明大文件位置和复现实验命令。

如果因为仍在等待用户确认、GPU 异常、实验未完成或存在不应提交的大文件而暂时不能 commit，必须明确说明原因，不要假装已经形成阶段性成果。

阶段性成果包括但不限于：

- 新增或修复工具/脚本；
- 完成一个 smoke / pilot / fixed-query evaluation；
- 完成一个消融或审计；
- 更新 baseline protocol 或 benchmark report；
- 得到重要负面结果。

## 12. 必须暂停并询问用户的情况

遇到以下情况必须暂停并询问：

- 需要删除、移动、压缩、覆盖 `r3ddiff_analysis/` 或 `r3ddiff_memory/` 大型产物；
- 需要启动长时间训练或 full-test sampling；
- 只能回退 CPU，或 `nvidia-smi` / CUDA 异常；
- OOF residual audit 显示 retrieval residual 信号基本消失，可能需要重新定义贡献；
- 发现 train/test leakage 或 val/test residual 被用于 train retrieval memory；
- 想把 fixed-query 结果当 paper-level 主结果；
- 需要下载大型新 baseline、数据集或外部 checkpoint；
- baseline 协议与当前主协议冲突，会影响公平性判断。

## 13. 当前唯一最高优先级任务

完成 OOF / cross-fitting residual audit 的准备工作，但不要未经确认启动 fold backbone 训练或大规模采样。

具体要求：

- 不要先启动大规模训练；
- 使用已有 in-sample residual bank 作为对照；
- 明确 OOF residual bank 所需格式；
- 准备可复用的审计脚本和协议文档；
- 若缺少 OOF memory，只报告缺口并等待用户确认是否训练 fold backbone；
- 每完成一个可复用脚本、协议或审计结果，都按 Section 11 提交 Git 并记录效果。
