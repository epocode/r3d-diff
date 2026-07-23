# R3D-Diff 336/192 Main-Table Readiness

This table includes every primary dataset. Main-table eligibility follows the current standard-test reporting policy; legacy artifact labels remain audit metadata only.

| Dataset | Evidence | MSE | MAE | CRPS | CRPS_SUM | Point <= 1% | Primary reference | Ref CRPS | CRPS gap | CRPS win | Main-table eligible |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| ETTm1 | paper_level | 0.330447 | 0.367874 | 0.286004 | 0.542630 | yes | MMPD-local | 0.257839 | 0.028166 | no | yes |
| Weather | single_seed_protocol_matched_standard_test_evidence | 0.193734 | 0.241535 | 0.198557 | 0.263110 | yes | D3U-local | 0.194928 | 0.003630 | no | yes |
| Electricity | paper_level | 0.147321 | 0.241160 | 0.185989 | 0.122070 | yes | D3U-local | 0.188479 | -0.002490 | yes | yes |
| Traffic | single_seed_protocol_matched_standard_test_evidence | 0.405703 | 0.272876 | 0.230029 | 0.151042 | yes | D3U-local | 0.212359 | 0.017670 | no | yes |

## Readiness Decision

- Formal matched probability units: `8/14` wins (`57.1%`).
- External-only strict units: `6/10` wins (`60.0%`); all complete protocol-matched units: `8/14` (`57.1%`).
- The predeclared 60% gate is `not passed`.
- Paper-level R3D rows: ETTm1, Weather, Electricity, Traffic; rows still ineligible: none.
- Published paper averages remain targets only and never enter the formal matched denominator.
- Matched D3U is registered for ETTm1, Electricity, Traffic, Weather; remaining unavailable matched baselines: SimDiff.

## Provenance

- `ETTm1`: `r3ddiff_analysis/ettm1_full_eval/current_full_r3d/calibration_metrics.json`
- `Weather`: `r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z/test_metrics.json`
- `Electricity`: `r3ddiff_analysis/ecl_192_full_r3d_metrics.json`
- `Traffic`: `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_test_v1/20260721T022436Z/test_metrics.json`
