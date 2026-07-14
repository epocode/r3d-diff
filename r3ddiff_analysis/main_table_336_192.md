# R3D-Diff 336/192 Main-Table Readiness

This table includes every primary dataset but preserves evidence class. Only `paper_level` rows are eligible for the final paper main table.

| Dataset | Evidence | MSE | MAE | CRPS | CRPS_SUM | Point <= 1% | Primary reference | Ref CRPS | CRPS gap | CRPS win | Main-table eligible |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| ETTm1 | paper_level | 0.330447 | 0.367874 | 0.286004 | 0.542630 | yes | MMPD-local | 0.257839 | 0.028166 | no | yes |
| Weather | fixed_query | 0.197057 | 0.243054 | 0.210962 | 0.268209 | yes | MMPD-paper-average | 0.199000 | 0.011962 | no | no |
| Electricity | fixed_query | 0.148496 | 0.241843 | 0.186631 | 0.123979 | yes | MMPD-paper-average | 0.191000 | -0.004369 | yes | no |
| Traffic | diagnostic | 0.354895 | 0.244972 | 0.229090 | 0.130240 | yes | MMPD-paper-average | 0.202000 | 0.027090 | no | no |

## Readiness Decision

- Formal matched probability units: `1/2` wins (`50.0%`).
- The predeclared 60% gate is `not passed`.
- ECL q2048 passed its fixed-query Stage A gate; the 5069-query full test remains separately confirmation-gated and required for paper-level promotion.
- Weather is not promoted because repaired q2048 CRPS remains above its MMPD paper-average target.
- Missing matched D3U and SimDiff values prevent a complete four-baseline claim.

## Provenance

- `ETTm1`: `r3ddiff_analysis/ettm1_full_eval/current_full_r3d/calibration_metrics.json`
- `Weather`: `r3ddiff_analysis/weather_internal_eval_q2048/full_r3d_common_scale_repair_sum0.5/calibration_metrics.txt`
- `Electricity`: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/sum_decomp_crps/calibration_metrics.txt`
- `Traffic`: `r3ddiff_analysis/traffic_336_192_element_adaptive_power2_tiny_calibrated/sum_decomp_crps/calibration_metrics.txt`
