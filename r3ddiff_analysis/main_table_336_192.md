# R3D-Diff 336/192 Main-Table Readiness

This table includes every primary dataset. Main-table eligibility requires raw-to-raw evidence under the current reporting policy; legacy calibrated values remain audit metadata only.

| Dataset | Mode | Evidence | MSE | MAE | CRPS | CRPS_SUM | Point <= 1% | Primary reference | Ref CRPS | CRPS gap | CRPS win | Main-table eligible |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| ETTm1 | raw | paper_level | 0.330447 | 0.367873 | 0.292550 | 0.544465 | yes | D3U-local | 0.278857 | 0.013693 | no | yes |
| Weather | raw | single_seed_protocol_matched_standard_test_evidence | 0.193734 | 0.241535 | 0.203012 | 0.272356 | yes | D3U-local | 0.194928 | 0.008084 | no | yes |
| Electricity | raw | paper_level | 0.147321 | 0.241160 | 0.279625 | 0.138549 | yes | D3U-local | 0.188479 | 0.091146 | no | yes |
| Traffic | raw | single_seed_protocol_matched_standard_test_evidence | 0.405703 | 0.272876 | 0.331733 | 0.155666 | yes | D3U-local | 0.212359 | 0.119374 | no | yes |

## Readiness Decision

- Formal matched probability units: `9/14` wins (`64.3%`).
- External-only strict units: `4/8` wins (`50.0%`); all complete protocol-matched units: `9/14` (`64.3%`).
- The current rate is descriptive, not a predeclared gate decision, because the baseline policy changed after observed results.
- Paper-level R3D rows: ETTm1, Weather, Electricity, Traffic; rows still ineligible: none.
- Published paper averages remain targets only and never enter the formal matched denominator.
- Matched D3U is registered for ETTm1, Electricity, Traffic, Weather; remaining unavailable matched baselines: NsDiff, RATD, TEDM.

## Provenance

- `ETTm1`: `r3ddiff_analysis/ettm1_full_r3d_raw_metrics_2026-07-24.json`
- `Weather`: `r3ddiff_analysis/weather_single_seed_standard_test_result_2026-07-23.md`
- `Electricity`: `r3ddiff_analysis/ecl_full_r3d_raw_metrics_2026-07-24.json`
- `Traffic`: `r3ddiff_analysis/traffic_single_seed_diagnostic_test_metrics_2026-07-22.json`
