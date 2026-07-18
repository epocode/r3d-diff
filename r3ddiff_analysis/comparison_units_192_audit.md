# R3D-Diff 192 Comparison-Unit Audit

Primary unit: `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`.

Only full-test, protocol-matched units count toward the formal 60% rule. Paper-average targets and pilot evidence are reported separately.

## Summary

| Scope | Wins | Units | Win rate | Pass 60% |
| --- | ---: | ---: | ---: | --- |
| Formal matched | 4 | 6 | 66.7% | yes |
| Paper target track (paper-level R3D only) | 1 | 1 | 100.0% | yes |
| All observed evidence (not a formal rate) | 9 | 15 | 60.0% | yes |

## Units

| Dataset | H | Metric | Baseline | R3D | Target | Gap | Win | Evidence | Comparison | Formal | Point <= 1% |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| ETTm1 | 192 | crps | MMPD-local | 0.286004 | 0.257839 | 0.028166 | no | paper_level | formal_matched | yes | yes |
| ETTm1 | 192 | crps_sum | MMPD-local | 0.542630 | 0.546865 | -0.004235 | yes | paper_level | formal_matched | yes | yes |
| ETTm1 | 192 | crps | D3U-local | 0.286004 | 0.278857 | 0.007147 | no | paper_level | formal_matched | yes | yes |
| ETTm1 | 192 | crps_sum | D3U-local | 0.542630 | 0.572685 | -0.030055 | yes | paper_level | formal_matched | yes | yes |
| Weather | 192 | crps | MMPD-paper-average | 0.210962 | 0.199000 | 0.011962 | no | fixed_query | paper_target_track | no | yes |
| Weather | 192 | crps | D3U-local | 0.210962 | 0.194928 | 0.016034 | no | fixed_query | formal_matched | no | yes |
| Weather | 192 | crps_sum | D3U-local | 0.268209 | 0.283381 | -0.015172 | yes | fixed_query | formal_matched | no | yes |
| Weather | 192 | crps | RATD-paper-average | 0.210962 | 0.301000 | -0.090038 | yes | fixed_query | protocol_mismatch | no | yes |
| Electricity | 192 | crps | MMPD-paper-average | 0.185989 | 0.191000 | -0.005011 | yes | paper_level | paper_target_track | no | yes |
| Electricity | 192 | crps | D3U-local | 0.185989 | 0.188479 | -0.002490 | yes | paper_level | formal_matched | yes | yes |
| Electricity | 192 | crps_sum | D3U-local | 0.122070 | 0.142378 | -0.020308 | yes | paper_level | formal_matched | yes | yes |
| Electricity | 192 | crps | RATD-paper-average | 0.185989 | 0.373000 | -0.187011 | yes | paper_level | protocol_mismatch | no | yes |
| Traffic | 192 | crps | MMPD-paper-average | 0.229090 | 0.202000 | 0.027090 | no | diagnostic | paper_target_track | no | yes |
| Traffic | 192 | crps | D3U-local | 0.229090 | 0.212359 | 0.016732 | no | diagnostic | formal_matched | no | yes |
| Traffic | 192 | crps_sum | D3U-local | 0.130240 | 0.171845 | -0.041604 | yes | diagnostic | formal_matched | no | yes |

## Unavailable Matched Baselines

- `SimDiff`: local repository available; no matched machine-readable CRPS/CRPS_SUM values registered

## Interpretation

- A fixed-query or diagnostic win cannot satisfy the formal 60% rule.
- A paper-average target can guide optimization but is not a horizon-matched paper-level comparison.
- SimDiff matched baseline values remain missing evidence; they are not counted as wins or losses.
