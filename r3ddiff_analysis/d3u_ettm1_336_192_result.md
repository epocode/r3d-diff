# Matched D3U ETTm1-336-192 Result

Date: `2026-07-15`

## Evidence Class

This is a local full-test, protocol-matched D3U result:

- ETTm1, `seq_len=336`, `pred_len=192`, features `M`
- 11329 test queries
- 100 samples
- 100 diffusion timesteps and 20 DPM-Solver sampling steps
- seed `2021`
- condition and diffusion checkpoints selected using validation only

It is not the official D3U `seq_len=96` paper track.

## Metrics

| MSE | MAE | Sample CRPS | D3U quantile CRPS | D3U CRPS_SUM | PICP90 | Sample std |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.334384 | 0.371021 | 0.278857 | 0.367670 | 0.572685 | 0.822182 | 0.366348 |

The formal CRPS comparison uses sample CRPS, matching the frozen R3D protocol and D3U's ensemble-CRPS evaluation path. The normalized quantile CRPS is retained as an additional diagnostic. CRPS_SUM uses the frozen D3U-style 19-quantile channel-sum score.

## Matched ETTm1 Comparison

| Model | MSE | MAE | CRPS | CRPS_SUM |
| --- | ---: | ---: | ---: | ---: |
| Full R3D | 0.330447 | 0.367874 | 0.286004 | 0.542630 |
| D3U-local | 0.334384 | 0.371021 | 0.278857 | 0.572685 |
| MMPD-local | 0.312078 | 0.354997 | 0.257839 | 0.546865 |

Against D3U, R3D has 1.18% lower MSE, 0.85% lower MAE, and 5.25% lower CRPS_SUM, but 2.56% worse CRPS. The matched D3U comparison therefore adds one formal R3D win and one loss; it does not turn ETTm1 into a clean external-baseline win.

## Integrity Checks

- `2833/2833` durable metric parts exist.
- Aggregated rows are exactly `11329`; the final part contains one query.
- Every row uses 100 samples.
- An independent post-run aggregation reproduced every final metric exactly.
- The manifest fingerprints both validation-selected checkpoints.
- No test split was read during condition or diffusion training.

## Artifacts

Large ignored artifacts remain under:

- `r3ddiff_analysis/d3u_matched_336_192/ETTm1/pretrain_build/`
- `r3ddiff_analysis/d3u_matched_336_192/ETTm1/checkpoints/`
- `r3ddiff_analysis/d3u_matched_336_192/ETTm1/full_test_metrics/metric_parts/`
- `r3ddiff_analysis/d3u_matched_336_192/ETTm1/run_20260715T065737Z.log`

The lightweight machine-readable result is `r3ddiff_analysis/d3u_ettm1_336_192_metrics.json`.
