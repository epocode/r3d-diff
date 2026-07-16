# ECL-336-192 q2048 Matched No-Retrieval Result

Date completed: `2026-07-15`

## Evidence Class

This is a fixed-query q2048 internal ablation, not a paper-level full-test result. Full R3D and No-Retrieval use the same query ordering, 100 samples, validation/test budgets, and validation-only 8 by 7 calibration grid.

## Metric-Specific Results

| Model | Selection metric | sum scale | residual scale | Test CRPS | Test CRPS_SUM |
| --- | --- | ---: | ---: | ---: | ---: |
| Full R3D | CRPS | 3.0 | 0.25 | 0.186631 | 0.123979 |
| No-Retrieval | CRPS | 3.0 | 0.5 | 0.192022 | 0.127680 |
| Full R3D | CRPS_SUM | 3.0 | 0.25 | 0.186631 | 0.123979 |
| No-Retrieval | CRPS_SUM | 2.5 | 0.25 | 0.201901 | 0.129007 |

Under equal validation-only calibration budgets, Full R3D improves the primary CRPS unit by 2.81% and the metric-specific CRPS_SUM unit by 3.90% relative to No-Retrieval. The CRPS-selected Full R3D point metrics are also lower: MSE `0.148496` versus `0.154658`, and MAE `0.241843` versus `0.248241`.

This supports a retrieval contribution on the frozen ECL q2048 subset. It must remain labeled fixed-query evidence.

## Integrity Checks

- Validation and test sampling each completed `2048/2048` cached parts.
- Calibration state has exactly 56 compatible rows with one cache identity.
- Both metric-specific outputs report `status: complete` and `num_rows: 2048`.
- Selection used validation only; test values were scored after scale selection.
- No scorer remains active.

Large ignored artifacts remain under `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_no_retrieval/`.
