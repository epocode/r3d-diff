# Cached No-Retrieval raw-to-raw migration

Date: `2026-07-24`

Existing complete ETTm1 and Weather No-Retrieval sample caches were scored
unchanged at `sum_scale=1.0,residual_scale=1.0`. No training, resampling,
calibration, new test access, GPU work, or large-artifact rewrite occurred.

| Dataset | Coverage | Samples | MSE | MAE | CRPS | CRPS_SUM | PICP90 | Point gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ETTm1 | 11,329/11,329 | 100 | 0.330878 | 0.368405 | 0.301584 | 0.602948 | 0.542407 | pass |
| Weather | 10,348/10,348 | 100 | 0.195374 | 0.241837 | 0.203363 | 0.289229 | 0.478214 | pass |

Every sample part received a content hash and was matched to the frozen
checkpoint and authoritative query order. ETTm1 parts exactly store the
archive `y`. Weather parts exactly store `float32(mu + residual)`, matching
the compact-cache construction; direct archive `y` differs only by float32
addition roundoff (maximum `1.1920929e-7`). The independent Weather metrics
match the historical raw score within `2.4e-8`.

Full R3D beats its raw No-Retrieval ablation on both probability metrics:

| Dataset | Metric | Full R3D | No-Retrieval | Full gap | Full wins |
| --- | --- | ---: | ---: | ---: | --- |
| ETTm1 | CRPS | 0.292550 | 0.301584 | -0.009034 | yes |
| ETTm1 | CRPS_SUM | 0.544465 | 0.602948 | -0.058484 | yes |
| Weather | CRPS | 0.203012 | 0.203363 | -0.000351 | yes |
| Weather | CRPS_SUM | 0.272356 | 0.289229 | -0.016873 | yes |

After registration, the strict all-baseline rate is `9/14=64.3%` and passes
the predeclared 60% threshold. The external-only rate remains `5/10=50.0%`;
therefore the evidence supports a retrieval contribution relative to the
available internal controls, but not broad external superiority.
