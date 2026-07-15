# Matched D3U Weather-336-192 Result

Date: `2026-07-15`

## Evidence Class

This is a local full-test, protocol-matched D3U baseline result:

- Weather, `seq_len=336`, `pred_len=192`, features `M`
- 10348 test queries
- 100 samples
- 100 diffusion timesteps and 20 DPM-Solver sampling steps
- seed `2021`
- condition and diffusion checkpoints selected using validation only
- train micro-batch 64 with gradient accumulation 2, preserving effective batch 128

It is not the official D3U `seq_len=96` paper track. The Weather R3D result currently covers only a fixed q2048 subset, so the cross-model comparison below is directional and is not a formal comparison unit.

## Metrics

| MSE | MAE | Sample CRPS | D3U quantile CRPS | D3U CRPS_SUM | PICP90 | Sample std |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.199376 | 0.248823 | 0.194928 | 0.333739 | 0.283381 | 0.780535 | 0.261218 |

The primary CRPS is sample CRPS, matching the frozen R3D protocol. The normalized marginal quantile CRPS is retained as a diagnostic. CRPS_SUM is the frozen D3U-style 19-quantile channel-sum score.

## Directional Weather Comparison

| Model | Evidence | MSE | MAE | CRPS | CRPS_SUM | PICP90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full R3D repaired | q2048 fixed-query | 0.197057 | 0.243054 | 0.210962 | 0.268209 | 0.877036 |
| D3U-local | full test | 0.199376 | 0.248823 | 0.194928 | 0.283381 | 0.780535 |

On these non-identical query sets, R3D has lower MSE, MAE, and CRPS_SUM, while D3U has lower sample CRPS. These values must not be counted in the formal 60% comparison rate until a paper-level Weather R3D full-test row exists.

The D3U sample CRPS is also below the MMPD paper-average target (`0.194928 < 0.199`), but that target averages horizons and is not a matched formal comparison.

## Integrity Checks

- Training early-stopped after epoch 67; best validation loss was `0.0270801` at epoch 52.
- `2587/2587` durable metric parts exist with contiguous indices.
- Aggregated rows are exactly `10348`; every part contains four queries.
- Every row uses 100 samples.
- An independent post-run aggregation reproduced every final metric exactly.
- Manifest checkpoint fingerprints exactly match both checkpoint files.
- The test loader was entered only after validation-selected training stopped.
- The failed first attempt remains preserved and was not used for this result.

## Artifacts

Large ignored artifacts remain under:

- `r3ddiff_analysis/d3u_matched_336_192/Weather/pretrain_build/`
- `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/checkpoints/`
- `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/full_test_metrics/metric_parts/`
- `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/run_20260715T081440Z.log`

The lightweight machine-readable result is `r3ddiff_analysis/d3u_weather_336_192_metrics.json`.
