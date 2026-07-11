# Cross-Dataset Common-Scale Evidence

Date: 2026-07-11

This note summarizes the current fixed-query evidence about channel-common calibration in R3D-Diff. It connects the retrieval-reliability hypothesis with the empirical behavior of `sum_scale`.

## Question

The working hypothesis is not simply that retrieval helps or hurts. The sharper question is:

> When residual retrieval and diffusion produce probabilistic samples, how much channel-common variation should be trusted for joint calibration?

The answer is dataset-dependent. Current evidence rejects a fixed global common-scale rule.

## Current Evidence

| Dataset | Query Budget | Model / Setting | Sum Scale | Residual Scale | CRPS | CRPS_SUM | PICP90 | Interpretation |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| ETTm1 | 512 | Full R3D | 1.5 | 0.5 | 0.279280 | 0.525020 | 0.846032 | Retrieval+diffusion beats no-retrieval on CRPS and CRPS_SUM |
| ETTm1 | 512 | No retrieval | 1.5 | 0.5 | 0.297285 | 0.550100 | 0.537853 | Residual diffusion alone underperforms Full R3D |
| ETTm1 | 2048 | No retrieval | 1.5 | 0.5 | 0.303180 | 0.564357 | 0.533890 | q2048 no-retrieval baseline |
| ETTm1 | 2048 | Full R3D | 1.5 | 0.5 | 0.284419 | 0.536068 | 0.838318 | q2048 confirms Full R3D advantage |
| Weather | 512 | Full R3D original | 1.0 | 0.5 | 0.218038 | 0.320654 | 0.901550 | Marginal calibration good, joint/sum over-common |
| Weather | 512 | Full R3D repaired | 0.5 | 0.5 | 0.214441 | 0.281812 | 0.871640 | Lower common component improves both CRPS and CRPS_SUM |
| Weather | 512 | No retrieval | 1.5 | 0.5 | 0.223632 | 0.305520 | 0.401139 | Under-dispersed; repaired Full R3D beats it on both metrics |
| Weather | 2048 | Full R3D original | 1.0 | 0.5 | 0.214771 | 0.307191 | 0.906520 | Stronger fixed-query check before repair |
| Weather | 2048 | No retrieval | 1.5 | 0.5 | 0.220241 | 0.291723 | 0.400138 | Under-dispersed; q2048 no-retrieval baseline |
| Weather | 2048 | Full R3D repaired | 0.5 | 0.5 | 0.210962 | 0.268209 | 0.877036 | q2048 confirms q512 repair |
| ECL | 512 | No retrieval | 1.5 | 0.5 | 0.191800 | 0.131613 | 0.772263 | Residual diffusion alone underperforms Full R3D |
| ECL | 512 | Full R3D original | 2.0 | 0.25 | 0.187019 | 0.127031 | 0.713171 | ECL needs stronger common component |
| ECL | 512 | Weather-style transfer | 0.5 | 0.25 | 0.188924 | 0.145090 | 0.677669 | Lower common component hurts CRPS and CRPS_SUM |
| Traffic | 64 | Low-common q64_s4 check | 0.5 | 0.25 | 0.237527 | 0.170559 | 0.615834 | Full-channel but only 4 samples; weak evidence |
| Traffic | 64 | Higher-common q64_s4 check | 1.5 | 0.25 | 0.237127 | 0.164499 | 0.619757 | Slightly better than low-common; closer to ECL than Weather |

All rows are fixed-query evidence, not full-test paper-level evidence.

## Interpretation

1. Retrieval is not uniformly reliable at the residual-prior level, as shown by the ETTm1 OOF audit, but a conservative retrieval-conditioned diffusion model can still improve probabilistic samples.
2. No-retrieval residual diffusion is a necessary baseline, and on ETTm1/Weather/ECL it is not enough to match the best repaired or validation-selected Full R3D behavior.
3. Channel-common variation is a separate calibration axis from residual retrieval itself.
4. Weather shows over-strong common variation: lowering `sum_scale` repairs CRPS_SUM and improves CRPS.
5. ECL shows the opposite boundary condition: lowering `sum_scale` damages both CRPS and CRPS_SUM.
6. Traffic q64_s4 weak evidence also does not support the Weather-style low-common repair as a universal rule.
7. Therefore, `sum_scale` should be validation-selected per dataset and possibly per horizon. A fixed low-common or high-common rule is not supported.

## Method Implication

The current method should be framed as:

> Conservative residual retrieval provides candidate residual structure, while diffusion and validation-selected sum-decomposed calibration decide how much idiosyncratic versus channel-common uncertainty to trust.

This is more defensible than claiming that retrieval should always be suppressed or always amplified.

## Risks

- The strongest evidence is still fixed-query, not full-test.
- ETTm1 residual audits use OOF evidence, but Weather/ECL common-scale evidence is currently based on cached model samples rather than OOF retrieval banks.
- Traffic evidence is only q64 with 4 samples, so it must remain a sanity check until a larger cache or formal run exists.
- `sum_scale` is post-hoc calibration. A future model-side contribution should learn or predict this common/idiosyncratic reliability rather than only tune it globally per dataset.
- Test-only ECL transfer check is a boundary-condition diagnostic, not a validation-selected alternative. It should not be reported as a main result.

## Next Task

Move to protocol consolidation rather than launching an expensive full-channel Traffic sampling run. The current evidence supports validation-selected common-scale calibration, but final claims should be limited to datasets with adequate query/sample budgets.
