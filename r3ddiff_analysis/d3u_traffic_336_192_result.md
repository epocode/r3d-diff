# Matched D3U Traffic-336-192 Result

Date: `2026-07-17`

## Evidence Class

This is a local full-test, protocol-matched D3U baseline result:

- Traffic, `seq_len=336`, `pred_len=192`, features `M`
- 3317 test queries
- 100 samples and 20 DPM-Solver steps
- seed `2021`
- validation-only condition and diffusion checkpoint selection

It is not the official D3U `seq_len=96` paper track. The current Traffic R3D result is only a diagnostic q64/s4 row, so comparison with D3U is directional and not a formal comparison unit.

## Metrics

| MSE | MAE | Sample CRPS | D3U quantile CRPS | D3U CRPS_SUM | PICP90 | Sample std |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.404903 | 0.277472 | 0.212359 | 0.275340 | 0.171845 | 0.925123 | 0.499573 |

## Directional Traffic Comparison

| Model | Evidence | MSE | MAE | CRPS | CRPS_SUM |
| --- | --- | ---: | ---: | ---: | ---: |
| Full R3D | q64/s4 diagnostic | 0.354895 | 0.244972 | 0.229090 | 0.130240 |
| D3U-local | full test | 0.404903 | 0.277472 | 0.212359 | 0.171845 |

D3U is directionally lower on sample CRPS, while the diagnostic R3D row is lower on MSE, MAE, and CRPS_SUM. The query and sample budgets differ substantially, so these values cannot enter the formal 60% rate.

## Training and Integrity Checks

- Condition training early-stopped after epoch 9; its validation-selected checkpoint was saved at epoch 6 with validation loss `0.3363525` under `delta=0.001`.
- Diffusion training reached the configured epoch 100 limit; its retained validation-selected checkpoint was saved at epoch 99 with validation loss `0.0522432`.
- Test evaluation began only after both training phases completed.
- `3317/3317` contiguous parts exist from `part_00000.npz` through `part_03316.npz`.
- Every part contains one row and records exactly 100 samples; total rows equal 3317.
- Independent aggregation reproduced every stored metric exactly.
- Manifest checkpoint hashes exactly match both checkpoint files.
- No CUDA error, OOM, traceback, cache mismatch, or row-count failure occurred in the completed restart.

## Resource Caveats

- The run used four RTX 2080 Ti cards with global batch 4 and accumulation 4.
- Training exhibited thermal throttling, but completed normally.
- One test-stage snapshot showed only 939 MiB free on the DataParallel primary, below the predeclared 1.5 GiB monitoring threshold; sampling nevertheless remained stable and all durable parts finalized.
- NVML began returning `Unknown Error` near `2026-07-17T08:38Z`, during the final few minutes of sampling. CUDA evaluation continued and the wrapper exited normally after metrics were atomically written at `08:42Z`.

These are hardware-monitoring caveats rather than data/protocol failures. The exact durable coverage, independent metric reproduction, and checkpoint fingerprints support retaining the result as the completed local full-test D3U baseline.

## Artifacts

Large ignored artifacts remain under:

- `r3ddiff_analysis/d3u_matched_336_192/Traffic/pretrain_build/`
- `r3ddiff_analysis/d3u_matched_336_192/Traffic/checkpoints/`
- `r3ddiff_analysis/d3u_matched_336_192/Traffic/full_test_metrics/metric_parts/`
- `r3ddiff_analysis/d3u_matched_336_192/Traffic/run_20260716T031750Z.log`
- `r3ddiff_analysis/d3u_matched_336_192/Traffic/gpu_monitor_20260716T031750Z.tsv`

The lightweight machine-readable result is `r3ddiff_analysis/d3u_traffic_336_192_metrics.json`.
