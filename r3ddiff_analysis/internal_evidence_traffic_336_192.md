# Traffic 336-192 Internal Evidence

Date: 2026-07-11

This note records the current low-cost Traffic evidence for R3D-Diff common-scale behavior. It is a boundary check, not a paper-level full-test result.

## Available Cache

- Cache: `r3ddiff_analysis/traffic_336_192_element_adaptive_power2_q64_s4_calibrated/`
- Splits: `val_samples.npz`, `test_samples.npz`
- Shape: `(64, 4, 192, 862)` for both validation and test samples.
- Meaning: 64 queries, 4 samples, full 862 Traffic channels.

This cache is stronger than tiny or channel-subset checks because it covers all channels, but the query and sample budgets are still too small for final reporting.

## Fixed-Scale Scores

Scored with `tools/score_cached_r3ddiff_single_scale.py` on the existing cache.

| Setting | Sum Scale | Residual Scale | Val CRPS | Val CRPS_SUM | Test CRPS | Test CRPS_SUM | Test PICP90 | Test Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weather-style low common | 0.5 | 0.25 | 0.204504 | 0.124164 | 0.237527 | 0.170559 | 0.615834 | 0.160453 |
| Higher common | 1.5 | 0.25 | 0.204252 | 0.118532 | 0.237127 | 0.164499 | 0.619757 | 0.161842 |

Commands:

```bash
.venv/bin/python -u tools/score_cached_r3ddiff_single_scale.py \
  --cache_dir r3ddiff_analysis/traffic_336_192_element_adaptive_power2_q64_s4_calibrated \
  --output_dir r3ddiff_analysis/traffic_internal_eval_q64_s4/full_r3d_common_scale_low_sum0.5 \
  --sum_scale 0.5 \
  --residual_scale 0.25 \
  --chunk_size 1

.venv/bin/python -u tools/score_cached_r3ddiff_single_scale.py \
  --cache_dir r3ddiff_analysis/traffic_336_192_element_adaptive_power2_q64_s4_calibrated \
  --output_dir r3ddiff_analysis/traffic_internal_eval_q64_s4/full_r3d_common_scale_high_sum1.5 \
  --sum_scale 1.5 \
  --residual_scale 0.25 \
  --chunk_size 1
```

## Interpretation

Traffic does not currently show the Weather failure mode where lowering the channel-common component repairs CRPS_SUM. On this q64_s4 cache, the higher-common setting improves both CRPS and CRPS_SUM slightly on validation and test.

This is directionally closer to ECL than Weather, but the evidence is weak because the cache has only 64 queries and 4 samples. It should be treated as a pre-flight check before any expensive full-channel Traffic run.

## Status

- Credible as: cheap boundary/sanity evidence.
- Not credible as: main-table Traffic result, 60% comparison-cell evidence, or final CRPS/CRPS_SUM claim.
- Next action: do not launch full Traffic sampling until ETTm1, Weather, and ECL protocol consolidation is complete.
