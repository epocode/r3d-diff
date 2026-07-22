# Traffic Seed-2021 Single-Seed Diagnostic Standard Test

Date completed: `2026-07-22`

## Result And Evidence Class

The complete Traffic `336 -> 192`, features `M`, seed-2021 diagnostic test is complete over all `3,317` standard test queries with `100` samples/query. It is labeled `single_seed_diagnostic_standard_test`, `historically_test_exposed=1`, `prospective_untouched=0`, and `paper_level_eligible=0`. It is a valid diagnostic measurement of the frozen seed-2021 model, not a substitute for the unfinished three-seed Full R3D/No-Retrieval paper protocol.

The test did not select or change any checkpoint, power, scale, sample count, or model structure. It used validation-frozen power `2.0`, retained raw scales `(1.0,1.0)`, and evaluated the separately labeled validation-frozen CRPS and CRPS_SUM rows, both `(sum_scale=1.5,residual_scale=0.25)`.

## Metrics

| Row | Backbone MSE | Sample-mean MSE | Backbone MAE | Sample-mean MAE | Sample CRPS | D3U-style CRPS_SUM | PICP90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw `(1.0,1.0)` | 0.408752 | 0.405703 | 0.276138 | 0.272876 | 0.331733 | 0.155666 | 0.963228 |
| Validation-frozen `(1.5,0.25)` | same | same | same | same | **0.230029** | **0.151042** | 0.811061 |

The sample-mean MSE and MAE improve by about `0.746%` and `1.181%` relative to the matching backbone, so the frozen 1% non-regression gate passes. Calibration improves sample CRPS by about `30.66%` and CRPS_SUM by about `2.97%` relative to raw. However, calibrated PICP90 is only `0.8111`; the result remains materially undercovered despite the CRPS improvement.

Compared with validation, calibrated test CRPS is about `16.5%` higher and CRPS_SUM about `41.4%` higher. This is a real validation-to-test generalization gap and must not trigger test-driven retuning.

## Coverage And Identities

- Canonical output: `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_test_v1/20260721T022436Z/`.
- Test archive SHA256: `f4ffa96f7079a16938d3ddb875f595ebdfd377ae9b684e0968494f4eb73a53e3`.
- Compact test cache: identity `69e16a0d14a36c20aeda17e9068b663f5646d4036c3c1ab7530760de35760c11`; `26/26` shards and `3,317/3,317` rows.
- Samples: `830/830` immutable parts and `3,317/3,317` rows; sample manifest/completion SHA256 `c1a2936322248ce8b260e1e2fd129e4c9041174b1a4ed0902efcf27319b0d44b` / `f7840b8333d4b0ae9e3927bf054d53d65131c31630c30d0c56ba4289cea55446`.
- Raw/calibrated fixed score SHA256: `d22fb22c77133320e333083117dc7c2e535c324acff693c3f74d6ebd416a9448` / `89d604138821ad8a4910c654404206bde0a9c7d5f04e5bcb28c6c9b0ea3d7e79`.
- Final metrics SHA256: `db9b353a572d4b7bd763ac6c5eb9be21af5b34b8db73773b452332aa2c189730`.

## Runtime, Resources, And Recovery

The canonical run used about `15 h 9 m` of active wall time and produced `222,927,778,885 B` apparent output (`208 GiB` by `du`). Sampling itself took about `6 h 32 m`; each of the two fixed scoring passes took about two hours. Maximum observed GPU temperature, memory use, and utilization were `58 C`, `4,217 MiB`, and `53%`. Minimum MemAvailable and disk free were `293,006,560 KiB` and `37,323,301,888 KiB`. No CUDA/NVML/thermal/resource failure or CPU fallback occurred.

The initial `20260721T022200Z` launch failed before test access because direct script execution lacked repository-root `PYTHONPATH`; commit `2a5ce2c` fixed it. The corrected runner completed cache, sampling, and both fixed scoring passes, then failed only while mapping validation metric names during final JSON aggregation. Raw and calibrated score files were already immutable and identity-matched. Commit `678d425` corrected `crps`/`crps_sum` field handling, verified their metric keys and frozen scales, reused both existing fixed score files without recomputation, and produced the final metrics and completion marker.
