# Matched D3U ECL-336-192 Result

Date: `2026-07-15`

## Evidence Class

This is a local full-test, protocol-matched D3U baseline result:

- Electricity/ECL, `seq_len=336`, `pred_len=192`, features `M`
- 5069 test queries
- 100 samples and 20 DPM-Solver steps
- seed `2021`
- validation-only condition and diffusion checkpoint selection

It is not the official D3U `seq_len=96` paper track. The ECL R3D paper-level full test is now independently verified under the same local `336/192`, 5069-query, 100-sample evaluation protocol, so CRPS and CRPS_SUM form two formal comparison units.

## Metrics

| MSE | MAE | Sample CRPS | D3U quantile CRPS | D3U CRPS_SUM | PICP90 | Sample std |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.150567 | 0.246314 | 0.188479 | 0.236521 | 0.142378 | 0.950282 | 0.456911 |

## Formal ECL Comparison

| Model | Evidence | MSE | MAE | CRPS | CRPS_SUM |
| --- | --- | ---: | ---: | ---: | ---: |
| Full R3D | paper-level full test | 0.147321 | 0.241160 | 0.185989 | 0.122070 |
| D3U-local | full test | 0.150567 | 0.246314 | 0.188479 | 0.142378 |

R3D is lower on all four metrics and wins both formal probability comparison units. Its PICP90 is lower (`0.739346` versus `0.950282`), so the favorable CRPS result must not be described as uniformly better interval calibration.

D3U sample CRPS is below the MMPD Electricity paper-average target (`0.188479 < 0.191`), but the latter averages horizons and remains a target rather than a matched baseline.

## Integrity Checks

- Condition training early-stopped after epoch 7; the validation-selected checkpoint was saved at epoch 4 (`0.1281080`) under the frozen `delta=0.001` rule.
- Diffusion training early-stopped after epoch 67; best validation loss was `0.0365732` at epoch 52.
- `5069/5069` contiguous durable parts exist, one row per part and 100 samples per row.
- Independent aggregation reproduced every final metric exactly.
- Manifest fingerprints exactly match both checkpoint files.
- Test evaluation began only after validation-selected training completed.
- No OOM, CUDA, row-count, cache, or manifest failure occurred.

## Artifacts

Large ignored artifacts remain under:

- `r3ddiff_analysis/d3u_matched_336_192/ECL/pretrain_build/`
- `r3ddiff_analysis/d3u_matched_336_192/ECL/checkpoints/`
- `r3ddiff_analysis/d3u_matched_336_192/ECL/full_test_metrics/metric_parts/`
- `r3ddiff_analysis/d3u_matched_336_192/ECL/run_20260715T104010Z.log`

The lightweight machine-readable result is `r3ddiff_analysis/d3u_ecl_336_192_metrics.json`.
