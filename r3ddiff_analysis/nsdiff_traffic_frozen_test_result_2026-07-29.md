# Traffic NsDiff Frozen Test Result

## Scope

Traffic matched NsDiff frozen-test export and standardized rescore completed
from the validation-frozen checkpoint selected by validation-only `val.crps`.
No post-hoc calibration, additional dataset test access, download, CPU
fallback, large artifact relocation, or `paper/` work occurred.

## Identity

- Train/validation run id: `20260728T073335Z`.
- Frozen-test id: `20260728T163019Z`.
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/`.
- Final wrapper status: `exit_code=0`,
  `reason=frozen_test_complete_after_standardized_rescore`,
  `ended_at=2026-07-29T03:55:12Z`.
- Monitor job `nsdiff-traffic-frozentest-20260728T163019Z` completed with
  notification outcome `complete`.
- Validation freeze SHA256:
  `84a742a9198e3f7a75954cf44ff63b5c328ef9534aad8b774b70f328f3842360`.
- Standardized metrics SHA256:
  `886d412eb1df676e8845afc670f7fc88b28e0b7eef8ebb54ad401622a5a74070`.
- Original-scale diagnostic metrics SHA256:
  `4e697644a7bf636080b24fa67245e6b56f788387f905012c75699507f0c00270`.

## Coverage

- Expected rows: `3317`.
- Exported rows: `3317`.
- Part count: `208`.
- Temporary parts remaining: `0`.
- Run-root size after completion: about `193G`.
- Test loader was instantiated only during the explicitly authorized frozen
  test export. Standardized rescore did not instantiate a test dataset/loader.

## Train-Standardized Matched Metrics

Metrics from `test_metrics_standardized.json`:

| MSE | MAE | sample CRPS | CRPS_SUM | PICP90 | sample std mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6670400566135615 | 0.3771315949270735 | 0.38011408060167673 | 0.21911756380451192 | 0.9710140010879295 | 1.0973192133104983 |

These are the formal train-standardized matched Traffic NsDiff metrics for
comparison with the other protocol-matched probability baselines.

## Original-Scale Diagnostic Metrics

Metrics from `test_metrics.json`; do not mix these with standardized matched
comparisons:

| MSE | MAE | sample CRPS | CRPS_SUM | PICP90 | sample std mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0010152205565445074 | 0.01623889070895016 | 0.01668886897516672 | 0.11848377138633363 | 0.9710140010879295 | 0.04888834250581393 |
