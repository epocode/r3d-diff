# R3D-Diff 192 Comparison-Unit Audit

Primary unit: `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`.

Only full-test, protocol-matched units count toward the formal 60% rule. Paper-average targets and pilot evidence are reported separately.

## Summary

| Scope | Wins | Units | Win rate | Pass 60% |
| --- | ---: | ---: | ---: | --- |
| Formal matched | 1 | 2 | 50.0% | no |
| Paper target track (paper-level R3D only) | 0 | 0 |  | no |
| All observed evidence (not a formal rate) | 4 | 7 | 57.1% | no |

## Units

| Dataset | H | Metric | Baseline | R3D | Target | Gap | Win | Evidence | Comparison | Formal | Point <= 1% |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| ETTm1 | 192 | crps | MMPD-local | 0.286004 | 0.257839 | 0.028166 | no | paper_level | formal_matched | yes | yes |
| ETTm1 | 192 | crps_sum | MMPD-local | 0.542630 | 0.546865 | -0.004235 | yes | paper_level | formal_matched | yes | yes |
| Weather | 192 | crps | MMPD-paper-average | 0.210962 | 0.199000 | 0.011962 | no | fixed_query | paper_target_track | no | yes |
| Weather | 192 | crps | RATD-paper-average | 0.210962 | 0.301000 | -0.090038 | yes | fixed_query | protocol_mismatch | no | yes |
| Electricity | 192 | crps | MMPD-paper-average | 0.187019 | 0.191000 | -0.003981 | yes | fixed_query | paper_target_track | no | yes |
| Electricity | 192 | crps | RATD-paper-average | 0.187019 | 0.373000 | -0.185981 | yes | fixed_query | protocol_mismatch | no | yes |
| Traffic | 192 | crps | MMPD-paper-average | 0.229090 | 0.202000 | 0.027090 | no | diagnostic | paper_target_track | no | yes |

## Unavailable Matched Baselines

- `D3U`: metric implementation aligned; no matched seq_len=336, pred_len=192 machine-readable baseline values registered
- `SimDiff`: local repository available; no matched machine-readable CRPS/CRPS_SUM values registered

## Interpretation

- A fixed-query or diagnostic win cannot satisfy the formal 60% rule.
- A paper-average target can guide optimization but is not a horizon-matched paper-level comparison.
- Missing D3U/SimDiff values remain missing evidence; they are not counted as wins or losses.
