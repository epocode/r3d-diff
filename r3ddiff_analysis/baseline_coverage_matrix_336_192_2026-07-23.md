# 主 baseline 覆盖矩阵（336→192）

审计时间：`2026-07-23`。

| Baseline | ETTm1 | Weather | ECL | Traffic | 正式概率单元 |
| --- | --- | --- | --- | --- | --- |
| PatchTST | 同顺序完整 backbone | 同顺序完整 backbone | 同顺序完整 backbone | 同顺序完整 backbone | 不直接计 CRPS/CRPS_SUM；四个数据集均用于 1% 点预测门槛 |
| Naive Retrieval | 仅 fixed-query/OOF 风险审计，结果明显有害 | 缺失 | 缺失 | 缺失 | 0；不能把 diagnostic 当 full-test |
| Residual Diffusion without Retrieval | 旧流程完整 full-test、100 samples | 最新流程完整 full-test、100 samples、同 56 行校准预算 | 仅 q2048 fixed-query | latest-flow 缺失 | 4；ETTm1 两胜，Weather 两负 |
| D3U | 本地完整、100 samples | 本地完整、100 samples | 本地完整、100 samples | 本地完整、100 samples | 8；R3D 合计 5 胜 3 负 |
| RATD | 缺失 | 仅 history=168、跨 horizon 论文平均 | 同左 | 缺失 | 0；协议不匹配 target |
| MMPD | 本地完整 matched | 仅论文平均 | 仅论文平均 | 仅论文平均 | 2；ETTm1 一胜一负，其余只作 target |
| SimDiff | 缺失 | 缺失 | 缺失 | 缺失 | 0 |

## 覆盖与胜率

- 内部消融：ETTm1 `2/2`，Weather `0/2`，合计 `2/4=50.0%`。
- 外部 matched：MMPD `1/2`；D3U `5/8`；合计 `6/10=60.0%`。
- 所有合法 probability comparison units：`8/14=57.1%`，未达到预定义
  至少 60% 的目标。
- RATD/MMPD published paper-average 只能作 target；fixed-query、协议不匹配和
  缺失值都不进入分子或分母。

当前只有 PatchTST 与 D3U 覆盖四数据集；主 baseline 覆盖整体仍为 **NO-GO**。
