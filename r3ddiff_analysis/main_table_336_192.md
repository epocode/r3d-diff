# R3D-Diff 336/192 Main-Table Readiness

This table includes every primary dataset but preserves evidence class. Only `paper_level` rows are eligible for the final paper main table.

| Dataset | Evidence | MSE | MAE | CRPS | CRPS_SUM | Point <= 1% | Primary reference | Ref CRPS | CRPS gap | CRPS win | Main-table eligible |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| ETTm1 | paper_level | 0.330447 | 0.367874 | 0.286004 | 0.542630 | yes | MMPD-local | 0.257839 | 0.028166 | no | yes |
| Weather | fixed_query | 0.197057 | 0.243054 | 0.210962 | 0.268209 | yes | D3U-local | 0.194928 | 0.016034 | no | no |
| Electricity | paper_level | 0.147321 | 0.241160 | 0.185989 | 0.122070 | yes | D3U-local | 0.188479 | -0.002490 | yes | yes |
| Traffic | diagnostic | 0.354895 | 0.244972 | 0.229090 | 0.130240 | yes | D3U-local | 0.212359 | 0.016732 | no | no |

## Readiness Decision

- Formal matched probability units: `4/6` wins (`66.7%`).
- The predeclared 60% gate is `passed`.
- Paper-level R3D rows: ETTm1, Electricity; rows still ineligible: Weather (fixed_query), Traffic (diagnostic).
- Weather is not promoted because repaired q2048 CRPS remains above its MMPD paper-average target.
- Matched D3U is registered for ETTm1, Electricity, Traffic, Weather; remaining unavailable matched baselines: SimDiff.

## Provenance

- `ETTm1`: `r3ddiff_analysis/ettm1_full_eval/current_full_r3d/calibration_metrics.json`
- `Weather`: `r3ddiff_analysis/weather_internal_eval_q2048/full_r3d_common_scale_repair_sum0.5/calibration_metrics.txt`
- `Electricity`: `r3ddiff_analysis/ecl_192_full_r3d_metrics.json`
- `Traffic`: `r3ddiff_analysis/traffic_336_192_element_adaptive_power2_tiny_calibrated/sum_decomp_crps/calibration_metrics.txt`
