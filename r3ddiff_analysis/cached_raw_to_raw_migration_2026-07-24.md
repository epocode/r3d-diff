# Cached raw-to-raw migration

Date: `2026-07-24`

The existing complete ETTm1 and ECL Full R3D sample-part caches were scored
unchanged at `sum_scale=1.0,residual_scale=1.0`. No model training, sample
generation, calibration, new test-target access, GPU execution, or large
artifact rewrite occurred.

| Dataset | Coverage | Samples | MSE | MAE | CRPS | CRPS_SUM | PICP90 | Point gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ETTm1 | 11,329/11,329 | 100 | 0.330447 | 0.367873 | 0.292550 | 0.544465 | 0.876082 | pass |
| ECL | 5,069/5,069 | 100 | 0.147321 | 0.241160 | 0.279625 | 0.138549 | 0.980318 | pass |

For every part, the verifier checked contiguous coverage, exact shape,
sample-content SHA256, and exact target/backbone hashes against the matching
authoritative memory slice. It also verified the frozen checkpoint SHA256.
The source sample parts remain immutable and ignored; small resumable
per-part verification summaries were written beside them.

Tracked metric provenance:

- `r3ddiff_analysis/ettm1_full_r3d_raw_metrics_2026-07-24.json`
- `r3ddiff_analysis/ecl_full_r3d_raw_metrics_2026-07-24.json`

The new raw scores materially change the interpretation of ECL: its prior
calibrated CRPS was `0.185989`, whereas the deployable raw ensemble has CRPS
`0.279625`. Raw CRPS_SUM remains better than matched D3U
(`0.138549 < 0.142378`), but raw marginal CRPS is worse
(`0.279625 > 0.188479`). ETTm1 likewise loses raw marginal CRPS and wins raw
CRPS_SUM against both matched D3U and MMPD.
