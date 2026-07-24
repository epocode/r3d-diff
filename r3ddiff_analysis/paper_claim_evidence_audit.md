# R3D-Diff 论文主张—证据审计

日期：`2026-07-18`（再次审计）

## 1. 审计范围与规则

这是针对冻结 `seq_len=336`、`pred_len=192` 主线的轻量、纯 Git 论文审计（协议来源：`AGENTS.md`）。本次再次审计以 `main` 提交 `1fbe602` 为证据基线，仅使用已跟踪的报告和小型 metrics，不检查 ignored sample arrays、memory banks、checkpoints、part caches 或实验日志，也不运行或监控任何实验进程。

本文使用以下证据标签：

- **paper-level**：在冻结 336/192、100 samples 协议下完成的本地 full-test 结果；
- **matched local**：按相应 336/192 协议在本地运行的 baseline；仅有此标签并不足以形成正式比较，R3D 一侧也必须是 paper-level；
- **fixed-query**：开发期间已经观察过的 q512/q2048 子集证据，不得进入论文主表；
- **diagnostic**：OOF 审计、极小 query、低 sample、smoke 或其他机制/边界证据；
- **pilot**：用于确认可行性的有意缩减实验，不是最终数值；
- **published target**：论文报告的平均值或协议不匹配参考值，不是本地 matched 结果；
- **missing**：当前没有已跟踪且合格的证据。

主概率指标为 sample CRPS。CRPS_SUM 是冻结的 D3U-style 19 quantiles channel-sum 指标，数值越低越好。正式比较单元定义为 `(dataset, 192, metric in {CRPS, CRPS_SUM}, baseline)`，要求 R3D 是 paper-level，且 baseline 协议匹配。这些定义来自 `AGENTS.md`；published target、fixed-query、diagnostic 和不可用 baseline 均不进入正式分母。

## 2. 核心论文论点：当前证据允许写到什么程度

1. **历史相似性不保证残差一致。** ETTm1 OOF 审计显示明显的 split instability：历史相似性与残差一致性的 Spearman 在 validation 上为 `0.433117`，在 test 上变为 `-0.125386`（`residual_bank_risk_ettm1_336_192_oof_compare.md`）。这直接支持限定于 ETTm1 的风险表述，但不能写成跨数据集的普遍定理。
2. **朴素 residual retrieval 可能有害。** 在同一 ETTm1 OOF 审计中，test MSE 从 zero-residual/base 的 `0.326715` 上升到 naive retrieval 的 `0.622349`（`residual_bank_risk_ettm1_336_192_oof_compare.md`）。这是“可能有害”的强 diagnostic 证据，但目前只有一个数据集完成 OOF 审计。
3. **检索信息必须保守使用。** ETTm1 的小型 prior sweep 在 `shrink=0.02` 时将 test MSE 从 `0.299711` 降至 `0.299044`（`internal_evidence_ettm1_336_192.md`），而未收缩的 naive retrieval 严重有害。现有证据支持把 conservative shrink 作为安全驱动的设计选择，但不能证明当前 shrink 规则是唯一必要或最优方案。
4. **Residual diffusion 用于表达点预测 backbone 之后的剩余不确定性，而 retrieval 提供额外概率信息。** 最强因果对照是 Full R3D 与 No-Retrieval residual diffusion：在 ETTm1 full test 上，Full R3D 将 sample CRPS 从 `0.304906` 降至 `0.286003`，将 CRPS_SUM 从 `0.571872` 降至 `0.542630`，点指标基本不变（`ettm1_full_r3d_vs_mmpd_result.md`）。Weather 和 ECL 仅在 fixed-query 子集上复现该方向。由于 PatchTST 本身没有 CRPS/CRPS_SUM samples，当前证据尚不能形成 paper-level 的 deterministic-backbone-versus-diffusion 概率比较单元。
5. **Learned reliability gate 不能作为当前主贡献。** 它在 ETTm1 上的 residual Spearman 在 validation 为 `-0.1974`、test 为 `0.0022`（`baseline_targets.md`），OOF 证据也显示 split instability。在获得稳定的跨 split、跨数据集证据前，它只能放在消融、负面结果或 limitations 中。

因此，可辩护的高层贡献必须比“retrieval 总能改善预测”更窄：R3D-Diff 识别 residual retrieval 风险，并将 conservative retrieval conditioning 与 residual diffusion 结合。当前 paper-level 证据在 ETTm1 上确立了相对 No-Retrieval 的机制收益，并在 ECL 上形成了相对 matched D3U 的两个外部胜出单元；但证据仍只覆盖两个 paper-level R3D 数据集，不能写成广泛或全数据集优越性。

## 3. 主张—证据矩阵

| Claim | Dataset / H | 证据来源 | 分类 | 支持程度 | 可写入论文的位置 | 当前缺口 |
| --- | --- | --- | --- | --- | --- | --- |
| 历史相似性不保证未来残差一致 | ETTm1 / 192 | `residual_bank_risk_ettm1_336_192_oof_compare.md` | diagnostic、OOF | ETTm1 上强；无跨数据集复现 | 限定措辞的摘要动机、正文、limitations | 在 Weather、ECL、Traffic 上重复 leakage-safe OOF 审计 |
| Naive residual retrieval 可能损害预测 | ETTm1 / 192 | `residual_bank_risk_ettm1_336_192_oof_compare.md`；`internal_evidence_ettm1_336_192.md` | diagnostic、OOF | ETTm1 上强 | 限定措辞的摘要动机、正文、消融 | 缺少 paper-level 或跨数据集 naive-retrieval 结果 |
| Conservative shrink 对控制 retrieval 风险是必要的设计 | ETTm1 / 192 | `internal_evidence_ettm1_336_192.md` | diagnostic prior sweep | 中等、间接：微小稳定收益加上严重 naive harm | 方法设计理由、消融、limitations | 缺少宽范围 shrink sweep、置信区间和跨数据集 full-test 证据 |
| Residual diffusion 建模剩余不确定性 | ETTm1 / 192；Weather/ECL / 192 | `ettm1_full_r3d_vs_mmpd_result.md`；`internal_ablation_table_336_192.md` | ETTm1 paper-level；Weather/ECL fixed-query | 中等；diffusion 能产生可用概率分布，但 PatchTST 无正式概率行 | 方法贡献、正文、消融 | 若声称 diffusion 本身的增量收益，需要 calibrated diffusion-vs-nondiffusion 概率消融 |
| Conservative retrieval 相比 residual diffusion alone 有额外价值 | ETTm1 / 192 | `ettm1_full_r3d_vs_mmpd_result.md` | paper-level、matched internal | 强：两个概率指标均胜出且点指标保持 | 限定措辞的摘要、正文、消融、结果 | 只有一个 paper-level 数据集 |
| 同一 retrieval contribution 在其他数据集上方向一致 | Weather、ECL / 192 | `internal_evidence_weather_336_192.md`；`ecl_192_q2048_no_retrieval_result.md` | fixed-query q2048 | 中等、方向一致，但开发期间已观察 | 正文探索性分析、消融、limitations | Weather 缺少 paper-level Full R3D；ECL 缺少 paper-level No-Retrieval |
| Channel-common calibration 具有数据集依赖性 | Weather、ECL / 192 | `internal_evidence_weather_336_192.md`；`internal_evidence_ecl_336_192.md`；`cross_dataset_common_scale_evidence.md` | fixed-query / diagnostic | 中等 | 正文、消融、limitations | 需要预注册、full-test、validation-only 确认 |
| Full R3D 在 1% gate 内保持点预测精度 | ETTm1、ECL / 192 | `ettm1_full_r3d_vs_mmpd_result.md`；`ecl_192_full_r3d_result.md` | paper-level | 两个数据集均通过自身 backbone gate；ETTm1 点指标仍输给 MMPD | 正文、主结果脚注 | Weather/Traffic 缺少 paper-level；跨数据集数量仍少 |
| Full R3D 与外部 diffusion baselines 有竞争力 | ETTm1、ECL / 192 | `d3u_ettm1_336_192_result.md`；`ettm1_full_r3d_vs_mmpd_result.md`；`ecl_192_full_r3d_result.md` | paper-level、matched local | 中等偏强：ETTm1 对 D3U/MMPD 为 2 胜 2 负，ECL 对 D3U 为 2 胜 0 负 | 限定措辞的摘要、结果、limitations | 只有两个 paper-level 数据集；SimDiff 缺失，Weather/Traffic R3D 不合格 |
| Learned reliability gating 有效 | ETTm1 / 192 | `baseline_targets.md`；`internal_evidence_ettm1_336_192.md` | diagnostic 负面结果 | 不支持 | 仅限消融负面结果、limitations | 缺少稳定的跨 split、跨数据集非 oracle 信号 |
| Oracle Retrieval / Oracle Reliability 展示可部署性能 | ETTm1 / 192 | `internal_evidence_ettm1_336_192.md` | diagnostic oracle 分析 | 不支持可部署主张 | 仅限分析 | Oracle 信息在推理时不可用 |

## 4. 336/192 主结果覆盖矩阵

每个单元格给出当前可由已跟踪文件验证的最佳证据状态。`ML` 表示 matched local，`PL` 表示 paper-level，`FQ` 表示 fixed-query，`D` 表示 diagnostic，`PT` 表示 published target，`—` 表示 missing。Published target 与 fixed-query R3D 的组合仍不是正式比较。

| Dataset | R3D anchor | PatchTST | Naive Retrieval | No-Retrieval residual diffusion | D3U | RATD | MMPD | SimDiff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | PL full test | ML/PL 点预测 backbone | D（OOF；有害） | ML/PL full test | ML/PL full test | — | ML/PL full test；另有 PT | — |
| Weather | FQ q2048 | ML/FQ 点预测 backbone | — | ML/FQ q2048 | ML/PL baseline；比较非正式 | PT、协议不匹配 | PT paper-average | — |
| ECL | PL full test | ML/PL 点预测 backbone | — | ML/FQ q2048 | ML/PL full test | PT、协议不匹配 | PT paper-average | — |
| Traffic | D q64/s4，`legacy_development_seen` | ML/D 点预测 backbone | — | — | ML/PL full-test baseline；与 R3D 比较非正式 | — | PT paper-average | — |

按 baseline 解读：

- **PatchTST** 是确定性点预测 backbone，提供 MSE/MAE 和 1% non-regression gate，但自身不能形成 CRPS/CRPS_SUM 比较单元。
- **Naive Retrieval** 只有 ETTm1 diagnostic 证据，尚不能进入 paper-level baseline 表。
- **No-Retrieval** 仅在 ETTm1 上是 paper-level；Weather 和 ECL 是 fixed-query；Traffic 缺失。因此 ECL 的 paper-level R3D 尚不能形成正式 No-Retrieval 消融单元。
- **D3U** 在四个主数据集上均已有完整 matched local full-test baseline。ETTm1 与 ECL 能形成正式单元；Weather R3D 是 fixed-query，Traffic R3D 是历史 test 已暴露的 diagnostic，二者均不能计数。
- **RATD** 的 Weather/ECL 数值是 history length 168、跨 horizon 平均值，因此属于协议不匹配的 published target，没有合格的本地 336/192 单元。
- **MMPD** 在 ETTm1 上是 matched local 且 paper-level；Weather/ECL/Traffic 仅有 paper averages。
- **SimDiff** 在四个主数据集上均没有已注册的 matched machine-readable 336/192 数值。

## 5. 已完成结果的可验证数值摘要

### 5.1 ETTm1 论文级完整测试

所有行均使用 11,329 个 test windows 和 100 samples。主 CRPS 列为 sample CRPS。

| Model | MSE | MAE | CRPS | CRPS_SUM | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| Full R3D | 0.330447 | 0.367873 | 0.286003 | 0.542630 | `ettm1_full_r3d_vs_mmpd_result.md` |
| No-Retrieval residual diffusion | 0.330878 | 0.368405 | 0.304906 | 0.571872 | `ettm1_full_r3d_vs_mmpd_result.md` |
| D3U-local | 0.334384 | 0.371021 | 0.278857 | 0.572685 | `d3u_ettm1_336_192_result.md` |
| MMPD-local | 0.312078 | 0.354997 | 0.257839 | 0.546865 | `ettm1_full_r3d_vs_mmpd_result.md` |

Full R3D 在两个概率指标上均优于 No-Retrieval；相对 D3U 和 MMPD 都是 CRPS 失利、CRPS_SUM 胜出；点指标不优于 MMPD。这里使用 MMPD native/sample CRPS；其 D3U quantile CRPS `0.340721` 是附加指标，不得在不说明的情况下替代 sample CRPS。

### 5.2 本地匹配的 D3U 基线

| Dataset | Test rows | MSE | MAE | Sample CRPS | CRPS_SUM | 证据 | 来源 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| ETTm1 | 11,329 | 0.334384 | 0.371021 | 0.278857 | 0.572685 | ML/PL | `d3u_ettm1_336_192_result.md` |
| Weather | 10,348 | 0.199376 | 0.248823 | 0.194928 | 0.283381 | ML/PL baseline | `d3u_weather_336_192_result.md` |
| ECL | 5,069 | 0.150567 | 0.246314 | 0.188479 | 0.142378 | ML/PL baseline | `d3u_ecl_336_192_result.md` |
| Traffic | 3,317 | 0.404903 | 0.277472 | 0.212359 | 0.171845 | ML/PL baseline | `d3u_traffic_336_192_result.md` |

Weather 和 Traffic 的 D3U 行本身是 paper-level baseline，但其 R3D 对照分别是 fixed-query 与 `legacy_development_seen` diagnostic，因此跨模型比较只能作为方向性参考。ECL 的 R3D 与 D3U 均为 paper-level，可以形成两个正式单元。

### 5.3 ECL 论文级完整测试

| Model | MSE | MAE | Sample CRPS | CRPS_SUM | PICP90 | 来源 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PatchTST backbone | 0.153500 | 0.247189 | — | — | — | `ecl_192_full_r3d_result.md` |
| Full R3D | 0.147321 | 0.241160 | 0.185989 | 0.122070 | 0.739346 | `ecl_192_full_r3d_result.md` |
| D3U-local | 0.150567 | 0.246314 | 0.188479 | 0.142378 | 0.950282 | `d3u_ecl_336_192_result.md` |

Full R3D 相对 D3U 赢得两个正式概率单元：CRPS 低 `0.002490`，CRPS_SUM 低 `0.020308`；MSE 和 MAE 也更低。与此同时，PICP90 只有 `0.739346`，明显低于 nominal 90% 和 D3U 的 `0.950282`，必须作为实质性 undercoverage limitation 披露。ECL No-Retrieval 仍只有 q2048 fixed-query 结果，不能据此声称 ECL paper-level retrieval ablation 已完成。

ECL 的 5,069-query Stage B 是预先规定的完整测试扩展，因此可以作为 paper-level 主结果；但其中 q2048 test subset 已在 Stage A 被观察。Stage A 之后没有模型或 calibration 变更，仍不得写成“全部 test rows 在开发中从未观察”（`ecl_192_full_feasibility.md`）。

### 5.4 Traffic 方向性对照与协议状态

| Model | Evidence | MSE | MAE | Sample CRPS | CRPS_SUM | 来源 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 现有 Full R3D | q64/s4 diagnostic、`legacy_development_seen` | 0.354895 | 0.244972 | 0.229090 | 0.130240 | `d3u_traffic_336_192_result.md` |
| D3U-local | paper-level full-test baseline | 0.404903 | 0.277472 | 0.212359 | 0.171845 | `d3u_traffic_336_192_result.md` |

D3U 的 sample CRPS 更低，diagnostic R3D 的 MSE、MAE 与 CRPS_SUM 更低；但 query budget 与 sample budget 差异巨大，且 R3D 的 power-2 等选择已受历史 Traffic test 结果影响，因此不能形成正式单元。后续合格路径必须从头执行 `standard_benchmark_candidate_validation_only` 训练与 validation selection；即使最终完成 standard test，也必须披露 `historically_test_exposed=1`、`prospective_untouched=0`（`traffic_standard_benchmark_disposition_2026-07-18.md`）。

### 5.5 固定查询 R3D 与 No-Retrieval

| Dataset | Budget | Model | MSE | MAE | CRPS | CRPS_SUM | 来源 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| ETTm1 | q2048 | Full R3D | 0.327556 | 0.366042 | 0.284419 | 0.536068 | `internal_evidence_ettm1_336_192.md` |
| ETTm1 | q2048 | No-Retrieval | 0.327849 | 0.366589 | 0.303180 | 0.564357 | `internal_evidence_ettm1_336_192.md` |
| Weather | q2048 | Full R3D repaired | 0.197057 | 0.243054 | 0.210962 | 0.268209 | `internal_evidence_weather_336_192.md` |
| Weather | q2048 | No-Retrieval | 0.198460 | 0.249421 | 0.220241 | 0.291723 | `internal_evidence_weather_336_192.md` |
| ECL | q2048 | Full R3D，CRPS-selected | 0.148496 | 0.241843 | 0.186631 | 0.123979 | `ecl_192_q2048_full_r3d_result.md` |
| ECL | q2048 | No-Retrieval，CRPS-selected | 0.154658 | 0.248241 | 0.192022 | 0.127680 | `ecl_192_q2048_no_retrieval_result.md` |

这些结果只能支持消融趋势。q512 和 q2048 已在开发过程中被观察，绝不能提升为 untouched paper-level test 结果。

### 5.6 指标专属校准

ECL q2048 最清楚地说明了为什么必须分别展示不同 selection metric：

| Model | Validation selection | sum scale | residual scale | Test CRPS | Test CRPS_SUM | 来源 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Full R3D | CRPS | 3.0 | 0.25 | 0.186631 | 0.123979 | `ecl_192_q2048_no_retrieval_result.md` |
| Full R3D | CRPS_SUM | 3.0 | 0.25 | 0.186631 | 0.123979 | 同上 |
| No-Retrieval | CRPS | 3.0 | 0.5 | 0.192022 | 0.127680 | 同上 |
| No-Retrieval | CRPS_SUM | 2.5 | 0.25 | 0.201901 | 0.129007 | 同上 |

Full R3D 恰好在两个指标上选择了同一配置，而 No-Retrieval 没有。单个模型上的这种巧合不能推广为“一套 calibration 同时优化两个指标”。

ECL paper-level full test 复用了冻结 q2048 validation sweep；CRPS 与 CRPS_SUM 都选择 `sum_scale=3.0`、`residual_scale=0.25`，随后才评分全部 5,069 个 test queries（`ecl_192_full_r3d_result.md`）。这是一项 validation-only selection 的合格 full-test 结果，但仍需分别报告两个 selection objectives，不能把配置重合描述为一般规律。

Weather q512 同样区分了两个目标：CRPS-selected repair 使用 `sum_scale=0.0`，得到 CRPS `0.211653`、CRPS_SUM `0.356545`；CRPS_SUM-selected repair 使用 `sum_scale=0.5`，得到 CRPS `0.214441`、CRPS_SUM `0.281812`（`internal_evidence_weather_336_192.md`）。q2048 Weather 行使用预先选定的 `sum_scale=0.5` repair，仍然属于 fixed-query 证据。

### 5.7 诊断性检索风险数值

| Bank / split | Base MSE | Naive MSE | Similarity-prior MSE | Spearman | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| in-sample / validation | 0.466412 | 0.690909 | 0.691318 | 0.403445 | `residual_bank_risk_ettm1_336_192_oof_compare.md` |
| in-sample / test | 0.326715 | 0.572336 | 0.572719 | -0.115545 | 同上 |
| OOF / validation | 0.466412 | 0.721383 | 0.721840 | 0.433117 | 同上 |
| OOF / test | 0.326715 | 0.622349 | 0.622737 | -0.125386 | 同上 |

这些是 diagnostic MSE 数值，不是概率预测主表结果。

### 5.8 已发表目标：必须单独列示

| Baseline | Dataset | Published value | 实际含义 | 来源 |
| --- | --- | ---: | --- | --- |
| MMPD | Weather | CRPS 0.199 | horizons 96/192/336/720 的平均值 | `baseline_targets.md` |
| MMPD | ECL | CRPS 0.191 | horizons 96/192/336/720 的平均值 | `baseline_targets.md` |
| MMPD | Traffic | CRPS 0.202 | horizons 96/192/336/720 的平均值 | `baseline_targets.md` |
| RATD | Weather | CRPS 0.301 | horizons 96/192/336 的平均值，history 168 | `baseline_targets.md` |
| RATD | ECL | CRPS 0.373 | horizons 96/192/336 的平均值，history 168 | `baseline_targets.md` |

这些数值可以标为 target 或上下文参考，但不是 protocol-matched 336/192 baseline，绝不能进入正式胜率。

## 6. 当前正式概率比较单元

### 6.1 按冻结定义重新计算

冻结 baseline 列表包含 PatchTST、Naive Retrieval、No-Retrieval residual diffusion、D3U、RATD、MMPD 和 SimDiff。严格按该列表纳入当前所有合格的 paper-level、protocol-matched baseline，得到：

| Dataset | Baseline | CRPS 结果 | CRPS_SUM 结果 | 正式单元 | R3D 胜出 | 来源 |
| --- | --- | --- | --- | ---: | ---: | --- |
| ETTm1 | No-Retrieval | `0.286003 < 0.304906` | `0.542630 < 0.571872` | 2 | 2 | `ettm1_full_r3d_vs_mmpd_result.md` |
| ETTm1 | D3U-local | `0.286004 > 0.278857` | `0.542630 < 0.572685` | 2 | 1 | `d3u_ettm1_336_192_result.md` |
| ETTm1 | MMPD-local | `0.286003 > 0.257839` | `0.542630 < 0.546865` | 2 | 1 | `ettm1_full_r3d_vs_mmpd_result.md` |
| ECL | D3U-local | `0.185989 < 0.188479` | `0.122070 < 0.142378` | 2 | 2 | `ecl_192_full_r3d_result.md` |
| **合计** |  |  |  | **8** | **6** | 由上面四行重新计算 |

因此，若严格按 `AGENTS.md` 的完整冻结 baseline 列表、并把内部 No-Retrieval 也计入，得到 **6/8 = 75.0%**。分子是 R3D 数值更低的六个结果；分母是全部八个合格概率单元，没有根据 test 结果事后选择 baseline。

项目当前权威的 external matched 口径见 `comparison_units_192_audit.md`：排除内部 No-Retrieval 后，ETTm1 对 D3U/MMPD 为 2/4，ECL 对 D3U 为 2/2，合计 **4/6 = 66.7%**，通过预注册 60% gate。两种比率必须连同范围一起报告；包含 internal baseline 的 75.0% 绝不能写成 external-baseline win rate，而 66.7% 也不能被扩大解释为四数据集全面胜出。

### 6.2 其他已注册 baseline 为什么没有形成正式单元

| Dataset/baseline 范围 | 未形成正式单元的原因 |
| --- | --- |
| Weather，所有 baseline | R3D 是 q2048 fixed-query，不是 paper-level full test |
| ECL No-Retrieval | No-Retrieval 只有 q2048 fixed-query，不是 paper-level full test |
| Traffic，所有 baseline | R3D 是 q64/s4 diagnostic，没有 paper-level R3D 结果 |
| PatchTST，所有数据集 | 确定性 backbone 没有 CRPS/CRPS_SUM sample distribution |
| Naive Retrieval | 只有 ETTm1 OOF diagnostic MSE |
| RATD | 只有协议不匹配的 published averages |
| SimDiff | 没有 matched machine-readable 336/192 结果 |
| D3U Traffic | baseline 已完成，但在合格的 paper-level Traffic R3D 出现前不能形成正式单元 |
| MMPD Weather/ECL/Traffic | 已跟踪数值是 published averages，不是 matched local 336/192 结果 |

## 7. 可直接用于论文的写作素材

### 问题动机

检索增强预测通常假设相似的历史窗口意味着未来修正项也可以复用。我们的 leakage-safe ETTm1 审计对这一假设提出了质疑：历史相似性与残差一致性的相关性在 validation 和 test 之间发生符号反转，直接复制检索残差还会显著恶化 test MSE。因此，检索残差更适合被视为带有不确定性的证据，而不是确定性修正项。

### 方法贡献

R3D-Diff 将强确定性 backbone、保守收缩的 residual retrieval 与 residual diffusion 结合。Retrieval 提供受约束的 prior 和 uncertainty context，diffusion 则表达剩余的条件不确定性；仅由 validation 选择、且依赖数据集的 calibration 控制 marginal 与 channel-summed dispersion。当前贡献是 reliability-aware conservative formulation，而不是 learned reliability gate 已经稳健有效。

### 实验协议

我们在 ETTm1、Weather、ECL 和 Traffic 上使用 input length 336、primary horizon 192、multivariate features 和 100 forecast samples。点指标由 sample mean 计算。概率质量采用 ensemble sample CRPS 和 D3U-style CRPS_SUM；后者在 channel-summed series 上使用 0.05–0.95 quantiles。Validation/test query 只能检索 train memory，calibration 只在 validation 上选择，fixed-query diagnostics 与 full-test paper-level 结果严格分开。（协议来源：`AGENTS.md`。）

### 结果分析

在完整 ETTm1 test set 上，相比 matched No-Retrieval residual diffusion，Full R3D 将 sample CRPS 从 0.304906 降至 0.286003，将 CRPS_SUM 从 0.571872 降至 0.542630，而 sample-mean MSE 仅变化 0.13%（`ettm1_full_r3d_vs_mmpd_result.md`）；相对 matched D3U 和 MMPD，则均为 marginal CRPS 失利、CRPS_SUM 胜出。在 ECL full test 上，R3D 同时优于 D3U 的 CRPS（`0.185989 < 0.188479`）与 CRPS_SUM（`0.122070 < 0.142378`），但 PICP90 仅为 `0.739346`（`ecl_192_full_r3d_result.md`）。Weather 与 ECL 的 Full-R3D-over-No-Retrieval 方向仍只由 q2048 fixed-query 对照支持。

### 局限性

当前只有 ETTm1 和 ECL 具备 paper-level R3D 证据；Weather 仍是 fixed-query，Traffic 现有 R3D artifacts 是 `legacy_development_seen` diagnostic。ECL 虽赢得 CRPS 与 CRPS_SUM，但存在显著 undercoverage；其 No-Retrieval 仍非 paper-level。SimDiff 缺失，RATD/MMPD paper averages 不能替代 protocol-matched baselines。Learned reliability gate 存在 split instability，CRPS 和 CRPS_SUM 还可能选择不同 calibration 配置，因此必须分别报告两个目标。

## 8. 禁止或暂不能使用的表述

在没有新证据前，不得使用以下表述：

- “q512/q2048 是 paper-level/full-test 结果。”
- “ECL 5,069 个 test rows 在开发中全部 untouched。”其中 q2048 subset 已在 Stage A 观察；合格性来自预注册后无变更的 Stage B 完整扩展，而不是全量 prospective untouched。
- “R3D-Diff 优于所有 baselines”或“在所有数据集上胜出”。
- “R3D-Diff 的 external-baseline win rate 是 75.0%。”External-only 是 4/6；6/8 包含 No-Retrieval。
- “历史相似性从来不能预测残差一致性。”当前证据只显示 ETTm1 上的 split instability，不是普遍不可能性。
- “Conservative shrink 已被证明在所有数据集上最优或必要。”当前直接 shrink 证据狭窄且属于 diagnostic。
- “Residual diffusion alone 产生了全部收益。”现有比较中 No-Retrieval diffusion 弱于 Full R3D，且没有 paper-level deterministic probabilistic ablation。
- “Learned reliability gate 是核心成功贡献。”当前证据为中性或负面，并且 split-unstable。
- 将 Oracle Retrieval 或 Oracle Reliability 描述为可部署 baseline。
- “MMPD Weather/ECL/Traffic 或 RATD averages 是 matched 336/192 结果。”它们是不同聚合方式或协议下的 published targets。
- “Weather/Traffic R3D 优于 matched D3U。”Weather 使用 q2048 R3D，Traffic 使用 q64/s4 `legacy_development_seen` diagnostic，与 full-test D3U 的比较均非正式。ECL 则已有合格的 paper-level D3U 胜出证据。
- “一套 calibration 同时优化 CRPS 和 CRPS_SUM。”即使所选配置恰好相同，也必须展示 metric-specific selection。
- 将现有 Traffic R3D checkpoint、q32/q64 caches 或 test-guided power-2 选择提升为 paper-level；它们已被明确标为 `legacy_development_seen`。
- 根据 test 结果选择 checkpoint、scale grid、noise rule、模型结构或 baseline 集合。

## 9. D3U Traffic 完成后的实验缺口优先级

1. **补齐 ECL paper-level No-Retrieval——最直接影响核心机制结论。** ECL Full R3D 与 D3U 已是 paper-level，但“retrieval 相比 residual diffusion alone 的收益”仍只有 q2048 fixed-query 对照。等 full-test query coverage、100 samples、validation-only metric-specific calibration 和相同 56-row budget 的 No-Retrieval 可把两个内部消融单元转为正式证据。这是依赖大型产物的长时间 GPU sampling/scoring，必须重新获得用户明确授权。
2. **按已冻结的 Traffic standard-benchmark 流程推进，而不是复用旧 checkpoint。** 当前下一阶段只是 seed-2021 Full R3D validation-only training；完整路线还包括 seeds 2022/2023、No-Retrieval、validation sampling/selection、calibration 与 immutable test manifest。现有 preflight 是 conditional GO，但每个长阶段都必须按 `NEXT_TASK.md` 再次获得明确授权；在 full selection 完成前，test generation 仍是 NO-GO。
3. **补充 matched SimDiff anchor。** SimDiff 是当前最大的外部 baseline 覆盖缺口。新的 setup、training 或 download 属于长任务，必须明确授权；优先选择已有 paper-level R3D 的 ETTm1 或 ECL，并在运行前冻结协议，而不是大范围 sweep。
4. **Weather paper-level R3D 优先级较低。** Fixed-query R3D 相对 matched D3U 方向性输掉 sample CRPS，虽然赢得 CRPS_SUM；如果没有 validation-only 模型变化先通过更小的预注册 gate，昂贵 full test 的预期价值较弱。
5. **无 GPU 的论文与协议工作可以立即进行。** 包括把 ECL paper-level 数值、undercoverage、`4/6` external matched 口径写入主表草稿，维护 metric-specific calibration 注释，冻结后续 baseline denominator，以及在已有 tracked predictions 足够时设计跨数据集 OOF 审计。若 OOF 工作需要生成 residual banks 或访问 ignored artifacts，则不再属于本类。

在 primary 192 证据更强之前应暂缓：额外 horizons 96/336/720、大范围 RATD/MMPD/SimDiff sweeps、NsDiff/MATSD/CNDiff/TSDiff/TimeBridge/ARMD/RDIT 等附录 baselines，以及将 learned gate 提升为主贡献。所有长时间 training、sampling、ignored caches scoring、downloads 或 full-test runs 都必须根据 workspace policy 重新获得用户明确授权。

## 10. 审计结论

当前证据支持问题诊断、ETTm1 上相对 No-Retrieval 的 paper-level retrieval contribution，以及 ECL 上相对 matched D3U 的两个 paper-level 外部胜出单元。ETTm1 的外部结果仍是 marginal CRPS 失利、CRPS_SUM 胜出；ECL 虽两项胜出，却有 PICP90 `0.739346` 的明显 undercoverage。项目权威 external matched 覆盖率现为 `4/6 = 66.7%`；若严格把冻结列表中的内部 No-Retrieval 一并计入，则是 `6/8 = 75.0%`。两者都不能被用来暗示四数据集全面优越性。最关键的证据缺口依次是 paper-level ECL No-Retrieval、按新协议完成的 Traffic R3D/No-Retrieval，以及 matched SimDiff anchor。
