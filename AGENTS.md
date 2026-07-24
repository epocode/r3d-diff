# R3D-Diff 项目协作规则

本仓库当前研究主线是 R3D-Diff：可靠性约束的 residual retrieval diffusion for probabilistic forecasting。本文只保存长期稳定、每个 task 都必须遵守的规则；会变化的实验状态和下一步目标不得写在这里。

## 新 task 的必读顺序

开始任何 R3D-Diff 工作前，按顺序读取：

1. `AGENTS.md`：稳定规则与安全边界；
2. `r3ddiff_analysis/CURRENT_STATE.md`：当前权威状态；
3. `r3ddiff_analysis/NEXT_TASK.md`：唯一当前阶段目标；
4. `r3ddiff_analysis/WORKSPACE_POLICY.md`：worktree 与大型产物规则；
5. `git status --short --branch` 和最近 5 个提交；
6. 运行 `.venv/bin/python tools/check_r3ddiff_workspace.py`。

默认不要通读完整 `r3ddiff_analysis/experiment_log.md`。只有 `CURRENT_STATE.md` 或 `NEXT_TASK.md` 引用某一历史阶段时，才读取相关章节。

如果状态文件与当前文件、进程或 Git 事实冲突，以当前可验证事实为准，并在本阶段结束前修正状态文件。

## 研究目标与贡献边界

目标会议：ICASSP / IJCNN / 相近 CCF C/B 级别。

核心论点：历史窗口相似不保证未来预测残差一致；朴素 residual retrieval 可能损害点预测或概率校准。R3D-Diff 应量化检索不可靠性，通过保守 shrink、uncertainty conditioning 与 residual diffusion 建模剩余不确定性。

不把 learned reliability gate 强行作为主贡献；只有稳定、跨 split 的证据才能提升其地位。Oracle Retrieval / Oracle Reliability 只用于上限分析，不得作为可部署 baseline。

## 冻结主协议

| 项 | 设置 |
| --- | --- |
| datasets | ETTm1, Weather, ECL, Traffic |
| seq_len | 336 |
| primary pred_len | 192 |
| later pred_len | 96, 336, 720（仅在 192 成立后扩展） |
| features | M |
| samples | 100 |
| metrics | MSE, MAE, sample CRPS, D3U-style CRPS_SUM |

形状与指标：

- samples: `(B, S, H, C)`；true: `(B, H, C)`；
- 点预测默认 `samples.mean(axis=1)`；
- sample CRPS 使用 Gneiting-Raftery 形式，对 `(B,H,C)` 平均；
- CRPS_SUM 先对通道求和，使用 `0.05, 0.10, ..., 0.95` quantiles、pinball loss，并除以 `sum(abs(target_sum))`；
- MSE/MAE 相比 PatchTST backbone 恶化不得超过 1%。

主比较单位为 `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`，预定义目标是至少 60% probability comparison units 胜出。

## Baseline 范围

当前冻结的论文 baseline 组合按证据角色分组：

- 概率主表：D3U、NsDiff、RATD、TEDM；
- 内部控制/消融：PatchTST backbone、Naive Retrieval、
  Residual Diffusion without Retrieval；
- 点预测补充表：RAFT、SimDiff、SARAF；
- 待比较方法：R3D-Diff。

概率主表方法只有在冻结协议下生成 raw 100-sample ensemble 后，才能进入
CRPS、CRPS_SUM 和 probability comparison-unit 分母。RAFT、SimDiff 和
SARAF 当前按点预测方法处理，只比较 MSE/MAE；除非其原始随机输出的概率
语义与同协议评估被单独验证，否则不得进入概率分母。PatchTST、Naive
Retrieval 和 No-Retrieval 是内部证据，必须与外部 baseline 分开汇总。

MMPD 的既有完整结果保留为历史审计证据，但不再进入当前论文主表或
当前 baseline 集的胜率分母。该变更发生在已观察 MMPD 结果之后，因此
更换后的 baseline 集不得被描述为预注册或用于回溯性制造 60% 通过结论。

Oracle Retrieval / Oracle Reliability 只作分析。

近三年备选 baseline 默认暂缓，只有在上述主 baseline 的同协议比较完成、预定义胜率门槛仍未通过，且 `NEXT_TASK.md` 将其中某一项提升为唯一当前阶段目标后才启动：

- 第一梯队备选：TMDM（ICLR 2024）、TSDiff（NeurIPS 2023）、mr-Diff（ICLR 2024）；
- 第二梯队备选：Diffusion-TS（ICLR 2024）、ARMD（AAAI 2025）；
- 强竞争备选：MA-TSD（ICML 2025）、CN-Diff（ICML 2025）；
- TimeBridge、RDIT、MiDDiR 继续暂缓或仅作附录候选。

启用备选 baseline 是为了扩大可信的近年方法覆盖，不得根据 test 结果事后挑选容易击败的模型来制造胜率。候选一旦启用，必须先冻结数据切分、输入/输出长度、样本数、指标实现和 validation-only 选择预算；协议不匹配的论文值只能作为 target，不能计入正式比较单元。

## 数据与评估安全

- val/test query 只能检索 train memory；
- train self-retrieval 必须排除 query 自身；
- retrieval 标准化只能使用 train statistics；
- 正式主比较固定为 raw-to-raw：直接评分模型生成的原始 100 样本，固定
  `sum_scale=1.0`、`residual_scale=1.0`，不得做任何 test-time 或 post-hoc
  spread calibration；
- checkpoint、模型超参数和 retrieval 配置只能由 train/validation 选择，
  并在 test 前冻结；No-Retrieval 若无待选的概率超参数，可跳过完整概率
  validation sampling；
- test 不得用于修改 checkpoint、scale grid、noise 或模型结构；
- fixed-query、diagnostic、pilot 与 full-test/paper-level 必须明确区分；
- published paper-average 只能作为 target，不得冒充 protocol-matched baseline；
- MSE、MAE、CRPS、CRPS_SUM 和 PICP 必须由同一个 raw ensemble 计算；
- calibration 只允许作为单独标注的补充/消融分析，不能进入正式主表或
  60% comparison-unit 胜率；若比较 calibration，所有被比较方法必须获得
  相同 validation-only 预算；
- metric-specific calibration 不是单一可部署配置，必须分行显式标注，且
  不得暗示一套配置同时取得两个最优指标；
- 历史 calibrated 结果和冻结协议不得覆写；重新评分时保留其 provenance，
  但 calibrated-vs-raw 单元一律视为协议不匹配。

## Worktree 与大型产物

大型产物通常被 Git 忽略，不会自动出现在 linked worktree：

- `r3ddiff_memory/`；
- `checkpoints/`；
- `r3ddiff_analysis/` 下的 samples、part caches、checkpoint 和日志。

依赖这些产物的训练、采样、校准和评分默认在 primary/main worktree 执行。linked worktree 默认只用于代码、测试和轻量文档。具体规则见 `r3ddiff_analysis/WORKSPACE_POLICY.md`。

不得为了让 worktree 看见缓存而自行移动、复制、删除、压缩或批量建立符号链接。任何大型产物布局变更都必须先征得用户确认。

## 必须暂停并询问用户

以下操作不得自行开始：

- 删除、移动、压缩、覆盖大型 `r3ddiff_analysis/`、`r3ddiff_memory/` 或 checkpoint 产物；
- 长时间训练、full-test sampling 或新的大型 baseline 下载；
- CUDA 异常后回退 CPU；
- 发现 train/test leakage；
- 把 fixed-query 结果提升为 paper-level；
- baseline 协议冲突并影响公平性；
- OOF / retrieval 证据显示核心信号消失，可能需要重新定义贡献。

短时只读核查、已有缓存的轻量评分、语法检查和单元测试可直接执行。长任务获得授权后必须使用可恢复缓存，并记录 PID/日志/命令。

## 连续实验执行偏好

用户要求后续默认把同一实验的模型训练、必要的 validation 选参、配置冻结和 raw 最终测试设计成一套连续流程。开始前应一次性说明并确认整套流程的总时间、磁盘、GPU、test access、样本数、seed、恢复方式和停止条件；用户明确确认这套端到端范围后，正常阶段切换不得再次停下来等待指令。Post-hoc calibration 不属于正式连续流程。

这项偏好不扩大已有授权：如果既有确认明确禁止 test、只授权某一阶段，或没有覆盖下一阶段的资源预算，仍须在越界前取得新确认。执行中只有发生 fail-closed 错误、CUDA/NVML 异常、数据泄漏或公平性风险、身份/协议不匹配、资源即将超限，或需要改变已确认配置时才暂停。

## 阶段完成与 Git

一个阶段性任务一旦达到其完成定义，必须在该阶段结束前提交，不得把已经完成的修改继续留在未提交状态并与后续任务混合。所有由助手创建的 Git commit message 必须使用中文；模型名、数据集名、文件路径、命令或其他必要技术术语可以保留英文。

每个阶段必须：

1. 更新 `r3ddiff_analysis/CURRENT_STATE.md`；
2. 将 `r3ddiff_analysis/NEXT_TASK.md` 改成下一个单一目标；
3. 向 `r3ddiff_analysis/experiment_log.md` 追加阶段记录；
4. 记录命令、配置、覆盖率、关键指标、失败或负面结论；
5. 运行必要的轻量验证；
6. 只暂存本阶段相关的代码、配置、报告和小型 metrics；
7. 提交 Git，并在汇报中给出 commit hash；
8. 明确列出未提交的大型产物路径。

禁止提交 sample arrays、memory banks、训练 checkpoint 或 part caches。实验未完成时不得伪装成阶段成果；应保持 `CURRENT_STATE.md` 的 running/blocked 状态准确。

## Worktree 合并与提交

用户要求合并某个 worktree 时，默认前置条件是该 worktree 承载的任务已经完成，合并后不再依赖该 worktree 继续开发。因此必须：

1. 合并前检查源 worktree 的分支、`git status`、提交历史和完整 diff，明确该已完成任务的文件边界；
2. 源 worktree 中属于该任务的已跟踪、未跟踪和删除修改都必须形成 commit，不得在合并后仍以未提交状态遗留；
3. 新建的 commit message 必须使用中文；若需要拆分多个逻辑提交，每个提交都必须只表达一个清晰的阶段或修改主题；
4. 只提交源 worktree 该任务产生的修改，严禁夹带主工作树原有修改、其他 worktree 修改、运行中任务的状态或任何无关文件；
5. 如果主工作树存在未提交修改或与源 worktree 重叠，必须先按任务边界隔离，使用精确路径暂存或分批提交，并在每次提交前核对 `git diff --cached --name-status`；
6. 合并完成后检查目标分支历史和工作树状态，确认源 worktree 的任务修改均已进入目标分支且保持独立可追溯，并在汇报中列出相关 commit hash。

合并 worktree 不代表可以自动移动、删除或清理大型产物；大型产物仍受本文件和 `r3ddiff_analysis/WORKSPACE_POLICY.md` 的确认规则约束。
