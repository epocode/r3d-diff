# R3D-Diff 192 Comparison-Unit Audit

Primary unit: `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`.

Only complete raw-to-raw, protocol-matched units count toward the formal rate. Calibrated-vs-raw observations remain visible but are excluded.

## Summary

| Scope | Wins | Units | Win rate | Pass 60% |
| --- | ---: | ---: | ---: | --- |
| Strict paper-level matched (all baselines) | 2 | 4 | 50.0% | no |
| Strict paper-level matched (external only) | 2 | 4 | 50.0% | no |
| Complete protocol-matched observations | 2 | 4 | 50.0% | no |
| Paper target track (paper-level R3D only) | 0 | 2 | 0.0% | no |
| All observed evidence (not a formal rate) | 11 | 19 | 57.9% | no |

## Units

| Dataset | H | Metric | Baseline | R3D | Target | Gap | Win | R3D mode | Baseline mode | Evidence | Scope | Comparison | Complete matched | Formal | Point <= 1% |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | 192 | crps | Residual-Diffusion-No-Retrieval-local | 0.286004 | 0.304904 | -0.018900 | yes | calibrated | calibrated | paper_level | internal_ablation | formal_matched | no | no | yes |
| ETTm1 | 192 | crps_sum | Residual-Diffusion-No-Retrieval-local | 0.542630 | 0.571872 | -0.029242 | yes | calibrated | calibrated | paper_level | internal_ablation | formal_matched | no | no | yes |
| ETTm1 | 192 | crps | MMPD-local | 0.286004 | 0.257839 | 0.028166 | no | calibrated | raw | paper_level | external | formal_matched | no | no | yes |
| ETTm1 | 192 | crps_sum | MMPD-local | 0.542630 | 0.546865 | -0.004235 | yes | calibrated | raw | paper_level | external | formal_matched | no | no | yes |
| ETTm1 | 192 | crps | D3U-local | 0.286004 | 0.278857 | 0.007147 | no | calibrated | raw | paper_level | external | formal_matched | no | no | yes |
| ETTm1 | 192 | crps_sum | D3U-local | 0.542630 | 0.572685 | -0.030055 | yes | calibrated | raw | paper_level | external | formal_matched | no | no | yes |
| Weather | 192 | crps | Residual-Diffusion-No-Retrieval-local | 0.203012 | 0.188270 | 0.014742 | no | raw | calibrated | single_seed_protocol_matched_standard_test_evidence | internal_ablation | formal_matched | no | no | yes |
| Weather | 192 | crps_sum | Residual-Diffusion-No-Retrieval-local | 0.272356 | 0.260023 | 0.012333 | no | raw | calibrated | single_seed_protocol_matched_standard_test_evidence | internal_ablation | formal_matched | no | no | yes |
| Weather | 192 | crps | MMPD-paper-average | 0.203012 | 0.199000 | 0.004012 | no | raw | paper_reported | single_seed_protocol_matched_standard_test_evidence | external | paper_target_track | no | no | yes |
| Weather | 192 | crps | D3U-local | 0.203012 | 0.194928 | 0.008084 | no | raw | raw | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Weather | 192 | crps_sum | D3U-local | 0.272356 | 0.283381 | -0.011026 | yes | raw | raw | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Weather | 192 | crps | RATD-paper-average | 0.203012 | 0.301000 | -0.097988 | yes | raw | paper_reported | single_seed_protocol_matched_standard_test_evidence | external | protocol_mismatch | no | no | yes |
| Electricity | 192 | crps | MMPD-paper-average | 0.185989 | 0.191000 | -0.005011 | yes | calibrated | paper_reported | paper_level | external | paper_target_track | no | no | yes |
| Electricity | 192 | crps | D3U-local | 0.185989 | 0.188479 | -0.002490 | yes | calibrated | raw | paper_level | external | formal_matched | no | no | yes |
| Electricity | 192 | crps_sum | D3U-local | 0.122070 | 0.142378 | -0.020308 | yes | calibrated | raw | paper_level | external | formal_matched | no | no | yes |
| Electricity | 192 | crps | RATD-paper-average | 0.185989 | 0.373000 | -0.187011 | yes | calibrated | paper_reported | paper_level | external | protocol_mismatch | no | no | yes |
| Traffic | 192 | crps | MMPD-paper-average | 0.331733 | 0.202000 | 0.129733 | no | raw | paper_reported | single_seed_protocol_matched_standard_test_evidence | external | paper_target_track | no | no | yes |
| Traffic | 192 | crps | D3U-local | 0.331733 | 0.212359 | 0.119374 | no | raw | raw | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Traffic | 192 | crps_sum | D3U-local | 0.155666 | 0.171845 | -0.016178 | yes | raw | raw | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |

## Unavailable Matched Baselines

- `SimDiff`: local repository available; no matched machine-readable CRPS/CRPS_SUM values registered

## Interpretation

- A fixed-query or diagnostic win cannot satisfy the formal 60% rule.
- A calibrated-vs-raw or unspecified-mode observation cannot satisfy the formal 60% rule.
- A legacy `paper_level_eligible=0` field does not override a verified current-policy decision; Weather and Traffic are included only after separate protocol audits.
- A paper-average target can guide optimization but is not a horizon-matched paper-level comparison.
- SimDiff matched baseline values remain missing evidence; they are not counted as wins or losses.
