# Traffic Seed-2021 Single-Seed Diagnostic Validation Selection

Date: `2026-07-20`

## Disposition

The validation-only stage completed successfully and froze `power=2.0`. All three candidate powers passed the point-prediction non-regression gate. The complete 56-row calibration sweep selected `sum_scale=1.5` and `residual_scale=0.25` for both sample CRPS and D3U-style CRPS_SUM.

This is a **single-seed diagnostic validation result**, not a Traffic test result and not paper-level evidence. The two probability metrics were selected independently; their selecting the same row does not change the metric-specific protocol. Traffic test access remains confirmation-gated and was not used here.

## Frozen Inputs And Coverage

- Run ID/root: `20260719T103244Z`, `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_validation_v1/20260719T103244Z/`.
- Launch Git head: `065eb93126a23937e1b26bbbb2e0a42c1a87c9cd`.
- Protocol SHA256: `f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067`.
- Checkpoint/model SHA256: `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520` / `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`.
- Compact cache identity/manifest SHA256: `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43` / `cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73`.
- Each power has all `1565` validation queries, `100` samples per query, and `392/392` immutable parts. The final part contains one query.
- The selector completed `56/56` calibration rows. Selection SHA256 is `96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb`; sweep SHA256 is `47f468c8109865280b66bf869a327cce4ecee5ae642794d1b83b80dfadda37e3`.
- Every completion/selection record says `test_loaded=0`; the runner exposed only `allowed_split=val` and `test_access=forbidden`.

## Validation Results

The matching validation backbone is MSE `0.336849318` and MAE `0.237173028`.

| uncertainty power | sample-mean MSE | sample-mean MAE | MSE change vs backbone | MAE change vs backbone | raw sample CRPS | raw CRPS_SUM | raw PICP90 | point gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.5 | 0.334788359 | 0.234277950 | -0.612% | -1.221% | 0.333706966 | 0.108336851 | 0.973891 | pass |
| 1.0 | 0.334788359 | 0.234277951 | -0.612% | -1.221% | 0.317091725 | 0.108559899 | 0.973744 | pass |
| 2.0 | 0.334788359 | 0.234277951 | -0.612% | -1.221% | **0.303094774** | 0.109213142 | 0.973054 | pass |

Negative point changes are improvements. Because every power passed and raw sample CRPS is the frozen primary selector, `power=2.0` is selected. Its raw point prediction improves MSE by about `0.612%` and MAE by about `1.221%` versus the matching backbone.

Metric-specific calibration on the selected power produced:

| selection metric | sum scale | residual scale | validation value |
| --- | ---: | ---: | ---: |
| sample CRPS | 1.5 | 0.25 | **0.197436859** |
| D3U-style CRPS_SUM | 1.5 | 0.25 | **0.106798407** |

Calibration rescales deviations around the unchanged sample center, so it does not change the reported sample-mean MSE/MAE. The sweep does not report calibrated PICP90; the table's PICP90 values are raw only.

## Execution And Resource Evidence

- Final status: `exit_code=0`, reason `validation_selection_complete`, ended `2026-07-20T08:53:45Z`; no runner, sampler, or selector process remains.
- Wall time was about `80,461 s` (`22 h 21 m 1 s`), within the authorized 48-hour window.
- The canonical output is about `274 GiB`, within the accepted approximately 350 GiB budget.
- Across monitor samples, maximum GPU temperature was `54 C`, maximum used memory was `4217 MiB`, and maximum sampled utilization was `53%`; thermal slowdown was never active.
- Minimum MemAvailable was `350,717,264 KiB`; minimum disk free was `37,659,214,848 KiB`. No CUDA/NVML error, OOM, or CPU fallback occurred.
- The first bounded preflight stopped fail-closed because the initial thermal check treated harmless aggregate idle throttle bits as active thermal slowdown. The monitor was narrowed to the explicit software-thermal flag and committed at `065eb93`; the repeated bounded preflight and a full-shape `(4,100,192,862)` part both passed before the canonical launch.

## Conclusion And Next Gate

**PASS** for the requested seed-2021 validation selection. The model has a frozen single-seed diagnostic configuration and preserves the point-metric gate on validation. There is still no verified Traffic test performance for this newly trained checkpoint.

The next single stage is a read-only/lightweight frozen-test feasibility and launch-package audit. It may prepare an immutable protocol, test-only sampler/scorer/runner, storage/runtime estimates, dry runs, and an exact recoverable command. It must not load test targets, generate test samples, or launch the long test until the user separately confirms the disclosed resource budget and historical-exposure label.
