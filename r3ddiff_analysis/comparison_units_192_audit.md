# R3D-Diff 192 Comparison-Unit Audit

Primary unit: `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`.

Only complete, protocol-matched units that pass the current standard-test reporting policy count toward the formal rate. Legacy eligibility fields are retained in immutable artifacts but the audited registry records the current policy decision.

## Summary

| Scope | Wins | Units | Win rate | Pass 60% |
| --- | ---: | ---: | ---: | --- |
| Strict paper-level matched (all baselines) | 8 | 14 | 57.1% | no |
| Strict paper-level matched (external only) | 6 | 10 | 60.0% | yes |
| Complete protocol-matched observations | 8 | 14 | 57.1% | no |
| Paper target track (paper-level R3D only) | 2 | 3 | 66.7% | yes |
| All observed evidence (not a formal rate) | 12 | 19 | 63.2% | yes |

## Units

| Dataset | H | Metric | Baseline | R3D | Target | Gap | Win | Evidence | Scope | Comparison | Complete matched | Formal | Point <= 1% |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | 192 | crps | Residual-Diffusion-No-Retrieval-local | 0.286004 | 0.304904 | -0.018900 | yes | paper_level | internal_ablation | formal_matched | yes | yes | yes |
| ETTm1 | 192 | crps_sum | Residual-Diffusion-No-Retrieval-local | 0.542630 | 0.571872 | -0.029242 | yes | paper_level | internal_ablation | formal_matched | yes | yes | yes |
| ETTm1 | 192 | crps | MMPD-local | 0.286004 | 0.257839 | 0.028166 | no | paper_level | external | formal_matched | yes | yes | yes |
| ETTm1 | 192 | crps_sum | MMPD-local | 0.542630 | 0.546865 | -0.004235 | yes | paper_level | external | formal_matched | yes | yes | yes |
| ETTm1 | 192 | crps | D3U-local | 0.286004 | 0.278857 | 0.007147 | no | paper_level | external | formal_matched | yes | yes | yes |
| ETTm1 | 192 | crps_sum | D3U-local | 0.542630 | 0.572685 | -0.030055 | yes | paper_level | external | formal_matched | yes | yes | yes |
| Weather | 192 | crps | Residual-Diffusion-No-Retrieval-local | 0.198557 | 0.188270 | 0.010287 | no | single_seed_protocol_matched_standard_test_evidence | internal_ablation | formal_matched | yes | yes | yes |
| Weather | 192 | crps_sum | Residual-Diffusion-No-Retrieval-local | 0.263110 | 0.260023 | 0.003087 | no | single_seed_protocol_matched_standard_test_evidence | internal_ablation | formal_matched | yes | yes | yes |
| Weather | 192 | crps | MMPD-paper-average | 0.198557 | 0.199000 | -0.000443 | yes | single_seed_protocol_matched_standard_test_evidence | external | paper_target_track | no | no | yes |
| Weather | 192 | crps | D3U-local | 0.198557 | 0.194928 | 0.003630 | no | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Weather | 192 | crps_sum | D3U-local | 0.263110 | 0.283381 | -0.020272 | yes | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Weather | 192 | crps | RATD-paper-average | 0.198557 | 0.301000 | -0.102443 | yes | single_seed_protocol_matched_standard_test_evidence | external | protocol_mismatch | no | no | yes |
| Electricity | 192 | crps | MMPD-paper-average | 0.185989 | 0.191000 | -0.005011 | yes | paper_level | external | paper_target_track | no | no | yes |
| Electricity | 192 | crps | D3U-local | 0.185989 | 0.188479 | -0.002490 | yes | paper_level | external | formal_matched | yes | yes | yes |
| Electricity | 192 | crps_sum | D3U-local | 0.122070 | 0.142378 | -0.020308 | yes | paper_level | external | formal_matched | yes | yes | yes |
| Electricity | 192 | crps | RATD-paper-average | 0.185989 | 0.373000 | -0.187011 | yes | paper_level | external | protocol_mismatch | no | no | yes |
| Traffic | 192 | crps | MMPD-paper-average | 0.230029 | 0.202000 | 0.028029 | no | single_seed_protocol_matched_standard_test_evidence | external | paper_target_track | no | no | yes |
| Traffic | 192 | crps | D3U-local | 0.230029 | 0.212359 | 0.017670 | no | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Traffic | 192 | crps_sum | D3U-local | 0.151042 | 0.171845 | -0.020803 | yes | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |

## Unavailable Matched Baselines

- `SimDiff`: local repository available; no matched machine-readable CRPS/CRPS_SUM values registered

## Interpretation

- A fixed-query or diagnostic win cannot satisfy the formal 60% rule.
- A legacy `paper_level_eligible=0` field does not override a verified current-policy decision; Weather and Traffic are included only after separate protocol audits.
- A paper-average target can guide optimization but is not a horizon-matched paper-level comparison.
- SimDiff matched baseline values remain missing evidence; they are not counted as wins or losses.
