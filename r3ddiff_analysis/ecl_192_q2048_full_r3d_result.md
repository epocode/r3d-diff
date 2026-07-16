# ECL-336-192 q2048 Frozen Full R3D Result

Date completed: 2026-07-14

## Evidence Class

This is a predeclared q2048 fixed-query Stage A stability result. It is not the 5069-query paper-level full test and is not eligible for promotion to the paper main table.

Validation and test queries each use 2048 cached parts. Calibration selection used validation only over the frozen 8 `sum_scale` by 7 `residual_scale` grid. Both CRPS and CRPS_SUM selected the same configuration:

- `sum_scale=3.0`
- `residual_scale=0.25`

## Final Test Metrics

| MSE | MAE | CRPS | CRPS_SUM |
| ---: | ---: | ---: | ---: |
| 0.148496 | 0.241843 | 0.186631 | 0.123979 |

Frozen query-backbone point metrics were MSE `0.154789` and MAE `0.247953`. Sample-mean MSE improved by approximately `4.07%` and MAE by approximately `2.46%`, so the point non-regression gate passed.

CRPS `0.186631` is below the predeclared MMPD Electricity paper-average target `0.191` by `0.004369`. This passes the q2048 Stage A stability gate, but the target is not a protocol-matched local baseline.

## Integrity Checks

- Validation cache: `2048/2048` continuous parts.
- Test cache: `2048/2048` continuous parts.
- Calibration state: 56 completed, unique grid rows with one compatible cache identity and `num_rows=2048`.
- `calibration_index.json` references both `crps` and `crps_sum` selections.
- Both final metrics files exist and are readable.
- No scorer remains active after normal completion.

Primary ignored result directory:

`r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/`

The matched No-Retrieval comparison subsequently completed with the same q2048 query budget, 100 samples, validation-only selection, and 56-combination calibration budget. Full R3D wins both probability units; see `ecl_192_q2048_no_retrieval_result.md`. This remains fixed-query evidence.
