# R3D-Diff 192 Comparison-Unit Audit

Primary unit: `(dataset, pred_len, metric in {CRPS, CRPS_SUM}, baseline)`.

Only complete raw-to-raw, protocol-matched units count toward the descriptive rate. Calibrated-vs-raw observations remain visible but are excluded.

## Summary

| Scope | Wins | Units | Win rate |
| --- | ---: | ---: | ---: |
| Strict paper-level matched (all baselines) | 9 | 14 | 64.3% |
| Strict paper-level matched (external only) | 4 | 8 | 50.0% |
| Complete protocol-matched observations | 9 | 14 | 64.3% |
| Paper target track (paper-level R3D only) | 0 | 0 |  |
| All observed evidence (not a formal rate) | 12 | 21 | 57.1% |

## Units

| Dataset | H | Metric | Baseline | R3D | Target | Gap | Win | R3D mode | Baseline mode | Evidence | Scope | Comparison | Complete matched | Formal | Point <= 1% |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | 192 | crps | Residual-Diffusion-No-Retrieval-local | 0.292550 | 0.301584 | -0.009034 | yes | raw | raw | paper_level | internal_ablation | formal_matched | yes | yes | yes |
| ETTm1 | 192 | crps_sum | Residual-Diffusion-No-Retrieval-local | 0.544465 | 0.602948 | -0.058484 | yes | raw | raw | paper_level | internal_ablation | formal_matched | yes | yes | yes |
| ETTm1 | 192 | crps | MMPD-local | 0.292550 | 0.257839 | 0.034711 | no | raw | raw | paper_level | historical_external | historical_excluded | no | no | yes |
| ETTm1 | 192 | crps_sum | MMPD-local | 0.544465 | 0.546865 | -0.002401 | yes | raw | raw | paper_level | historical_external | historical_excluded | no | no | yes |
| ETTm1 | 192 | crps | D3U-local | 0.292550 | 0.278857 | 0.013693 | no | raw | raw | paper_level | external | formal_matched | yes | yes | yes |
| ETTm1 | 192 | crps_sum | D3U-local | 0.544465 | 0.572685 | -0.028220 | yes | raw | raw | paper_level | external | formal_matched | yes | yes | yes |
| Weather | 192 | crps | Residual-Diffusion-No-Retrieval-local | 0.203012 | 0.203363 | -0.000351 | yes | raw | raw | single_seed_protocol_matched_standard_test_evidence | internal_ablation | formal_matched | yes | yes | yes |
| Weather | 192 | crps_sum | Residual-Diffusion-No-Retrieval-local | 0.272356 | 0.289229 | -0.016873 | yes | raw | raw | single_seed_protocol_matched_standard_test_evidence | internal_ablation | formal_matched | yes | yes | yes |
| Weather | 192 | crps | MMPD-paper-average | 0.203012 | 0.199000 | 0.004012 | no | raw | paper_reported | single_seed_protocol_matched_standard_test_evidence | historical_external | historical_excluded | no | no | yes |
| Weather | 192 | crps | D3U-local | 0.203012 | 0.194928 | 0.008084 | no | raw | raw | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Weather | 192 | crps_sum | D3U-local | 0.272356 | 0.283381 | -0.011026 | yes | raw | raw | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Weather | 192 | crps | RATD-paper-average | 0.203012 | 0.301000 | -0.097988 | yes | raw | paper_reported | single_seed_protocol_matched_standard_test_evidence | external | protocol_mismatch | no | no | yes |
| Electricity | 192 | crps | MMPD-paper-average | 0.279625 | 0.191000 | 0.088625 | no | raw | paper_reported | paper_level | historical_external | historical_excluded | no | no | yes |
| Electricity | 192 | crps | D3U-local | 0.279625 | 0.188479 | 0.091146 | no | raw | raw | paper_level | external | formal_matched | yes | yes | yes |
| Electricity | 192 | crps_sum | D3U-local | 0.138549 | 0.142378 | -0.003829 | yes | raw | raw | paper_level | external | formal_matched | yes | yes | yes |
| Electricity | 192 | crps | RATD-paper-average | 0.279625 | 0.373000 | -0.093375 | yes | raw | paper_reported | paper_level | external | protocol_mismatch | no | no | yes |
| Traffic | 192 | crps | MMPD-paper-average | 0.331733 | 0.202000 | 0.129733 | no | raw | paper_reported | single_seed_protocol_matched_standard_test_evidence | historical_external | historical_excluded | no | no | yes |
| Traffic | 192 | crps | D3U-local | 0.331733 | 0.212359 | 0.119374 | no | raw | raw | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Traffic | 192 | crps_sum | D3U-local | 0.155666 | 0.171845 | -0.016178 | yes | raw | raw | single_seed_protocol_matched_standard_test_evidence | external | formal_matched | yes | yes | yes |
| Traffic | 192 | crps | Residual-Diffusion-No-Retrieval-local | 0.331733 | 0.279767 | 0.051966 | no | raw | raw | single_seed_protocol_matched_standard_test_evidence | internal_ablation | formal_matched | yes | yes | yes |
| Traffic | 192 | crps_sum | Residual-Diffusion-No-Retrieval-local | 0.155666 | 0.160701 | -0.005035 | yes | raw | raw | single_seed_protocol_matched_standard_test_evidence | internal_ablation | formal_matched | yes | yes | yes |

## Unavailable Matched Baselines

- `NsDiff`: selected replacement external baseline; local repository available, but no frozen four-dataset 336/192 raw 100-sample protocol or matched result is registered
- `RATD`: paper-average protocol-mismatch targets exist, but no frozen four-dataset 336/192 raw 100-sample matched result is registered
- `TEDM`: selected probabilistic main-table baseline; no frozen four-dataset 336/192 raw 100-sample matched result is registered

## Interpretation

- Fixed-query and diagnostic observations are excluded from the complete matched descriptive rate.
- Calibrated-vs-raw and unspecified-mode observations are excluded from the complete matched descriptive rate.
- A legacy `paper_level_eligible=0` field does not override a verified current-policy decision; Weather and Traffic are included only after separate protocol audits.
- A paper-average target can guide optimization but is not a horizon-matched paper-level comparison.
- A `historical_excluded` row preserves an observed result after a baseline-policy change but is excluded from every current formal or target denominator.
- When `baseline_policy.changed_after_observed_results=true`, the current rate is descriptive and cannot be presented as a predeclared gate decision.
- NsDiff/RATD/TEDM matched baseline values remain missing evidence; they are not counted as wins or losses.
