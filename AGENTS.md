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

主比较单位为 `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`。该单位用于持续记录与分析相对各 baseline 的胜负面，不再设置固定胜率目标或 Codex goal-style 通过门槛。后续优化以稳健、可解释地超过尽可能多的 baseline 为方向。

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

Oracle Retrieval / Oracle Reliability 只作分析。

除上述冻结组合外，不再保留或规划其他备选 baseline。未来只有用户明确
修改本节时，才能改变 baseline 范围；不得因当前结果强弱临时增删方法。

## 数据与评估安全

- val/test query 只能检索 train memory；
- train self-retrieval 必须排除 query 自身；
- retrieval 标准化只能使用 train statistics；
- 外部模型复现必须先做 official-semantics audit，再写 matched runner 或启动
  训练。审计至少逐项对齐官方仓库的训练 loss、validation/checkpoint
  selection、sampling/evaluate 路径、mask 语义、数据标准化/逆标准化、
  retrieval/reference/conditioning 构造、随机种子与输出 shape。不能只凭
  import 成功、shape smoke 或指标脚本可运行就判定复现可信；若 stock 代码
  有 test leakage、硬编码路径、解包错误或 train/inference mismatch，必须先
  把这些偏差转化为明确 adapter 设计和风险记录，必要时暂停询问用户；
- 正式主比较固定为 raw-to-raw：直接评分模型生成的原始 100 样本，固定
  `sum_scale=1.0`、`residual_scale=1.0`，不得做任何 test-time 或 post-hoc
  spread calibration；
- checkpoint、模型超参数和 retrieval 配置只能由 train/validation 选择，
  并在 test 前冻结；No-Retrieval 若无待选的概率超参数，可跳过完整概率
  validation sampling；
- 后续外部概率模型复现默认采用统一 validation 信息预算：checkpoint 可由
  validation-only proxy（如训练目标、扩散 loss 或原方法合理的 validation
  loss）选择，但必须明确记录 selector；冻结后至少对被选 checkpoint 做一次
  raw 100-sample validation ensemble 审计。不得用 test、test-time calibration
  或 post-hoc spread 调整补偿不同模型的 validation 策略差异；
- 若用户因明确的投稿截止时间和已实测资源上限，单独批准 external baseline
  的 resource-capped fixed-query diagnostic，可在 test 数据值读取前冻结
  validation/test query ID、checkpoint、sampler 和全部协议身份。此路径必须
  使用不同于正式 freeze/test 的 completion marker，显式记录完整 split 分母、
  实际覆盖、`paper_level_eligible=false` 和 `comparison_unit_eligible=false`；
  validation diagnostic 完成后只能访问预先冻结的 diagnostic test query，不能
  将其提升为 full-test/paper-level 结果，也不能进入正式概率 comparison-unit
  分母。未被该显式例外覆盖的方法和数据集仍须执行完整 raw 100-sample audit；
- test 不得用于修改 checkpoint、scale grid、noise 或模型结构；
- fixed-query、diagnostic、pilot 与 full-test/paper-level 必须明确区分；
- published paper-average 只能作为 target，不得冒充 protocol-matched baseline；
- MSE、MAE、CRPS、CRPS_SUM 和 PICP 必须由同一个 raw ensemble 计算；
- calibration 只允许作为单独标注的补充/消融分析，不能进入正式主表或
  raw-to-raw comparison-unit 汇总；若比较 calibration，所有被比较方法必须获得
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

## 训练完成通知监控

当前服务器已有 QQ 机器人完成/失败通知监控。每次启动长时间训练、长时间
validation sampling、full-test sampling 或其他需要无人值守的实验脚本时，
必须同时启动或确认该监控服务，并为本次运行注册准确任务身份。默认入口是
`/root/.local/bin/training-completion-monitor`，持久 tmux session 名称为
`training-completion-monitor`，状态目录为
`/root/.local/state/qqbot-training-monitor/`。

注册必须绑定实际运行 PID、PID start ticks、命令片段、run directory、status
file 和 completion marker；注册失败、daemon 不存在、QQ 发送入口不可用或无法
确认监控已接管时，不得把长任务视为已妥善启动。启动记录和阶段日志必须写明
监控 job 名称、注册命令或配置路径、daemon 状态，以及失败/完成通知将如何触发。
每次成功启动训练或其他长时间实验脚本后，必须在汇报中额外给出一段可直接
运行的实时追踪命令，至少同时展示训练 stdout/stderr、监控状态、进程状态和
GPU 状态；命令应绑定本次实际 run directory、PID 或 monitor job，避免使用
模糊路径。
实时追踪命令不能只显示任务是否存活；必须从日志或状态文件中提取当前阶段的
具体进度。训练阶段至少显示当前 epoch、最近/最佳 validation metric、early
stopping counter、当前 train/validation batch 进度；测试或采样阶段至少显示
已完成 part/batch/query/sample 数、总数、覆盖率和最近写出的 part 文件。若脚本
日志格式不便解析，启动时必须同时说明可用的 fallback tail 命令和缺失的结构化
进度字段。
用户默认想看的实时追踪是“当前执行到多少批/多少 part”的简洁进度，而不是 GPU
或进程健康信息。除非用户要求排障或确认资源状态，汇报中的首选实时追踪命令
应只打印训练 epoch、当前 train/validation batch、early stopping counter，
或测试/采样的 part/query/sample 覆盖；GPU、进程、监控状态命令可作为单独的
诊断命令提供，不要混进默认进度命令里。

## 论文写作边界

只有用户在当前 task 明确要求编写、修改、编译或审阅论文时，才能处理
`paper/` 下的论文正文、表格、图片、参考文献和 PDF。完成实验、更新指标或
发现论文内容过期，都不构成主动修改或重编译论文的授权；此时只在状态文件中
记录事实与待同步项，等待用户后续明确安排。不得把论文写作或 PDF 重建自行
设为下一任务。

## 阶段完成与 Git

Git 提交只在明确的阶段性任务完成后进行，例如完成一个数据集的训练、
validation 选参、冻结测试或一个独立协议/审计包。不要因为一次小修复、
一次状态检查、一次监控登记或中间进度更新就频繁提交；这些中间修改可以先
保留在工作树中，但必须在状态文件或运行日志中清楚记录，且不得与无关任务
混杂。所有由助手创建的 Git commit message 必须使用中文；模型名、数据集名、
文件路径、命令或其他必要技术术语可以保留英文。

阶段性任务一旦达到完成定义，必须在离开该阶段前提交，不得把已经完成的
阶段成果继续留在未提交状态并与后续阶段混合。

每个需要提交的阶段性收口必须：

1. 更新 `r3ddiff_analysis/CURRENT_STATE.md`；
2. 将 `r3ddiff_analysis/NEXT_TASK.md` 改成下一个单一目标；
3. 向 `r3ddiff_analysis/experiment_log.md` 追加阶段记录；
4. 记录命令、配置、覆盖率、关键指标、失败或负面结论；
5. 运行必要的轻量验证；
6. 只暂存本阶段相关的代码、配置、报告和小型 metrics；
7. 在确认达到阶段完成定义后提交 Git，并在汇报中给出 commit hash；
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
