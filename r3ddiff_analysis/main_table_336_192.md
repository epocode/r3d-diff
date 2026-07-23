# R3D-Diff 336/192 Main-Table Readiness

This table includes every primary dataset but preserves immutable evidence labels. Only rows with `paper_level_eligible=1` are eligible for the final paper main table.

| Dataset | Evidence | MSE | MAE | CRPS | CRPS_SUM | Point <= 1% | Primary reference | Ref CRPS | CRPS gap | CRPS win | Main-table eligible |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| ETTm1 | paper_level | 0.330447 | 0.367874 | 0.286004 | 0.542630 | yes | MMPD-local | 0.257839 | 0.028166 | no | yes |
| Weather | single_seed_standard_benchmark_test | 0.193734 | 0.241535 | 0.198557 | 0.263110 | yes | D3U-local | 0.194928 | 0.003630 | no | no |
| Electricity | paper_level | 0.147321 | 0.241160 | 0.185989 | 0.122070 | yes | D3U-local | 0.188479 | -0.002490 | yes | yes |
| Traffic | single_seed_diagnostic_standard_test | 0.405703 | 0.272876 | 0.230029 | 0.151042 | yes | D3U-local | 0.212359 | 0.017670 | no | no |

## Readiness Decision

- Formal matched probability units: `6/8` wins (`75.0%`).
- External-only strict units: `4/6` wins (`66.7%`); complete protocol-matched observations including non-paper-level Weather/Traffic: `8/12` (`66.7%`).
- The predeclared 60% gate is `passed`.
- Paper-level R3D rows: ETTm1, Electricity; rows still ineligible: Weather (single_seed_standard_benchmark_test), Traffic (single_seed_diagnostic_standard_test).
- Weather is not promoted even though its complete-test CRPS is narrowly below the MMPD paper-average target: that published average is not protocol matched, and the Weather artifact remains `paper_level_eligible=0`.
- Matched D3U is registered for ETTm1, Electricity, Traffic, Weather; remaining unavailable matched baselines: SimDiff.

## Provenance

- `ETTm1`: `r3ddiff_analysis/ettm1_full_eval/current_full_r3d/calibration_metrics.json`
- `Weather`: `r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z/test_metrics.json`
- `Electricity`: `r3ddiff_analysis/ecl_192_full_r3d_metrics.json`
- `Traffic`: `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_test_v1/20260721T022436Z/test_metrics.json`
