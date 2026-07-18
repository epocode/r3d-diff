# ECL-336-192 Full-Test R3D-Diff Result

Date: `2026-07-18`

## Evidence Class

This is a paper-level full-test result under the frozen primary protocol:

- Electricity/ECL, `seq_len=336`, `pred_len=192`, features `M`;
- all 5069 test queries in authoritative memory order;
- 100 samples, 20 diffusion steps, seed 2021 and pair seed 2023;
- calibration selected only on the existing q2048 validation cache over the frozen 8 by 7 grid;
- selected `sum_scale=3.0`, `residual_scale=0.25` for both CRPS and CRPS_SUM.

## Independently Verified Metrics

| Backbone MSE | Backbone MAE | R3D MSE | R3D MAE | Sample CRPS | D3U CRPS_SUM | PICP90 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.153500 | 0.247189 | 0.147321 | 0.241160 | 0.185989 | 0.122070 | 0.739346 |

MSE improves by about 4.03% and MAE by about 2.44% relative to the complete-test PatchTST backbone. The frozen 1% non-regression gate passes.

## Matched D3U Comparison

| Model | Evidence | MSE | MAE | CRPS | CRPS_SUM | PICP90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R3D-Diff | paper-level full test | 0.147321 | 0.241160 | 0.185989 | 0.122070 | 0.739346 |
| D3U-local | paper-level full test | 0.150567 | 0.246314 | 0.188479 | 0.142378 | 0.950282 |

R3D-Diff wins both formal probability units: CRPS by `0.002490` and CRPS_SUM by `0.020308`. It also has lower MSE and MAE. However, its PICP90 is materially below nominal 90% coverage and substantially below D3U; this calibration limitation must remain explicit.

## Integrity And Safety Checks

- Parts are contiguous from `part_00000.npz` through `part_00316.npz`; the first 316 contain 16 rows and the last contains 13, totaling 5069.
- Every part has sample shape `(B,100,192,321)`.
- Independent code compared every part's target and backbone mean with the corresponding authoritative ECL memory slice by exact SHA256; query order and content match.
- Independent aggregation differs from the primary scorer by at most `3.21e-9` across MSE, MAE, CRPS, CRPS_SUM, PICP90, and backbone metrics.
- Checkpoint SHA256 is `21af4b593e28d0419a33f4e9270cd4fe0f205c1d61848264f29dc10fbd4900c0`.
- The validation sweep has 56 unique rows, all with 2048 validation queries and one compatible cache identity.
- Four-GPU sampling peaked at `55/49/47/45°C`; minimum free memory was `5339/9403/9403/9403 MiB`. No thermal slowdown, CUDA error, NVML failure, safety stop, or CPU fallback occurred.

## Artifacts

Lightweight metrics: `r3ddiff_analysis/ecl_192_full_r3d_metrics.json`.

Large ignored artifacts remain under:

- `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/sample_part_cache/` (approximately 229 GB);
- `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/independent_verification/`;
- `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/eval_full_4gpu_20260717T115924Z.log`;
- `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/gpu_monitor.tsv`.
