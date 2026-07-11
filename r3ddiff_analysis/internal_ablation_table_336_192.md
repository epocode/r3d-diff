# R3D-Diff Internal Ablation Table: 336-192

日期：2026-07-11

本表是当前最重要的内部消融结果：Full R3D 对比 no-retrieval residual diffusion。它用于决定是否继续扩大到 full-test 和外部 baseline，不是最终论文主表。

## Protocol

| 项 | 设置 |
| --- | --- |
| `seq_len` | 336 |
| `pred_len` | 192 |
| backbone | PatchTST residual memory |
| samples | 100 |
| sample steps | 20 |
| evaluation | fixed-query internal evaluation |
| metrics | MSE、MAE、CRPS、D3U-style CRPS_SUM、PICP90 |
| calibration | validation-selected or repaired sum-decomposed calibration |

## Main Internal Ablation

| Dataset | Model | Query Budget | MSE | MAE | CRPS | CRPS_SUM | PICP90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | No-retrieval residual diffusion | 512 | 0.315855 | 0.360394 | 0.297285 | 0.550100 | 0.537853 |
| ETTm1 | Full R3D | 512 | **0.314740** | **0.359577** | **0.279280** | **0.525020** | **0.846032** |
| Weather | No-retrieval residual diffusion | 512 | 0.204051 | 0.252799 | 0.223632 | 0.305520 | 0.401139 |
| Weather | Full R3D repaired | 512 | **0.203347** | **0.247111** | **0.214441** | **0.281812** | **0.871640** |
| ECL | No-retrieval residual diffusion | 512 | 0.153297 | 0.247084 | 0.191800 | 0.131613 | **0.772263** |
| ECL | Full R3D | 512 | **0.147600** | **0.241142** | **0.187019** | **0.127031** | 0.713171 |

## Relative Improvement Of Full R3D

| Dataset | MSE | MAE | CRPS | CRPS_SUM | PICP90 Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | 0.35% | 0.23% | 6.06% | 4.56% | +0.308179 |
| Weather | 0.35% | 2.25% | 4.11% | 7.76% | +0.470501 |
| ECL | 3.72% | 2.40% | 2.49% | 3.48% | -0.059092 |

## Stronger Weather q2048 Check

| Dataset | Model | Query Budget | MSE | MAE | CRPS | CRPS_SUM | PICP90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weather | No-retrieval residual diffusion | 2048 | 0.198460 | 0.249421 | 0.220241 | 0.291723 | 0.400138 |
| Weather | Full R3D repaired | 2048 | **0.197057** | **0.243054** | **0.210962** | **0.268209** | **0.877036** |

At q2048, repaired Full R3D improves CRPS by 4.21% and CRPS_SUM by 8.06% relative to no-retrieval residual diffusion.

## Stronger ETTm1 q2048 Check

| Dataset | Model | Query Budget | MSE | MAE | CRPS | CRPS_SUM | PICP90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | No-retrieval residual diffusion | 2048 | 0.327849 | 0.366589 | 0.303180 | 0.564357 | 0.533890 |
| ETTm1 | Full R3D | 2048 | **0.327556** | **0.366042** | **0.284419** | **0.536068** | **0.838318** |

At q2048, Full R3D improves CRPS by 6.19% and CRPS_SUM by 5.01% relative to no-retrieval residual diffusion.

## 60% Comparison-Cell Check

Using the predefined internal probability comparison units:

- datasets: ETTm1, Weather, ECL
- metric families: CRPS and CRPS_SUM
- total probability units: `3 × 2 = 6`
- Full R3D wins: `6 / 6`

Therefore the current internal evidence passes the “at least 60% comparison units” gate against no-retrieval residual diffusion. This gate only applies to the internal ablation, not to external baselines.

Point metrics also do not regress: Full R3D improves MSE and MAE on all three fixed-query comparisons.

## Interpretation

1. Residual diffusion alone is not sufficient to explain the current best Full R3D behavior.
2. Conservative retrieval-conditioned diffusion improves marginal probability quality on all three datasets.
3. Joint/sum calibration also improves on all three datasets after Weather common-scale repair.
4. The common component is dataset-dependent:
   - Weather needs lower `sum_scale`.
   - ECL benefits from stronger common variation.
   - Traffic q64_s4 weak evidence also does not support a universal low-common rule.
5. ECL PICP90 decreases under Full R3D, but CRPS and CRPS_SUM improve, so this should be reported as sharper calibrated samples rather than a coverage-only win.

## Remaining Caveats

- These are fixed-query internal results, not full-test main-table results.
- ETTm1 and Weather now have q512 and q2048 no-retrieval comparisons.
- ECL no-retrieval scoring used completed q512 part caches because the combined train+calibration command timed out after writing sample caches.
- Traffic remains weak evidence only: q64, 4 samples, full channels.

## Next Decision

Proceed to protocol-level external comparison planning:

1. Keep this table as the internal ablation anchor.
2. Do not run Traffic full sampling yet.
3. Next highest-value task is to define the smallest full-test/external-baseline table that can support an ICASSP/IJCNN-style submission.
