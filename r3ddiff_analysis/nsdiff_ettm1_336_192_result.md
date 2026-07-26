# Matched NsDiff ETTm1-336-192 Result

Date: `2026-07-26`

## Evidence Class

This is a local full-test, protocol-matched NsDiff result:

- ETTm1, `seq_len=336`, `pred_len=192`, features `M`
- 11329 test queries
- 100 raw probability samples
- `diffusion_steps=20`
- seed `2021`
- checkpoint selected by validation-only `val.crps`
- source `/root/coding/NsDiff` at commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`

## Metrics

Formal matched metrics are computed on the train-standardized scale, matching
the existing ETTm1 comparison tables. All metrics come from the same raw
100-sample ensemble with `sum_scale=1.0` and `residual_scale=1.0`.

| MSE | MAE | Sample CRPS | D3U CRPS_SUM | PICP90 | Sample std |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.430363 | 0.427795 | 0.323697 | 0.629418 | 0.805795 | 0.418838 |

The first automatic scoring file, `test_metrics.json`, used inverse-transformed
original-scale values and is retained only as a diagnostic. Its metrics are not
protocol-comparable with the matched ETTm1 D3U/R3D table. The formal candidate
result is `test_metrics_standardized.json`, produced by rescaling the same
exported raw ensemble back to train-standardized space without re-sampling.

## Matched ETTm1 Comparison

| Model | MSE | MAE | CRPS | CRPS_SUM |
| --- | ---: | ---: | ---: | ---: |
| Full R3D | 0.330447 | 0.367874 | 0.286004 | 0.542630 |
| D3U-local | 0.334384 | 0.371021 | 0.278857 | 0.572685 |
| NsDiff-local | 0.430363 | 0.427795 | 0.323697 | 0.629418 |

NsDiff is worse than the existing matched D3U and Full R3D entries on both
formal probability metrics for ETTm1-336-192.

## Integrity Checks

- Raw sample cache coverage: `89/89` parts, `11329/11329` rows.
- Sample shape: `(B,S,H,C)` with `S=100`, `H=192`, `C=7`.
- Train scaler hashes:
  - mean `712c99a937abfb9b357767fb13e64f77037f6664eff552617adfd1395cded6fd`
  - std `b364ba47743601035d6badfd3dbb0401618660c868a3f4870504341e51bd234a`
- Active attempt `20260725T181119Z` completed without traceback.
- Earlier startup failures occurred before sampling and produced no parts:
  missing parser defaults, then missing model setup.

## Artifacts

Large ignored artifacts remain under:

- `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/sample_part_cache/test_sample_parts/`
- `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/runs/`
- `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/frozen_test*.log`

Lightweight machine-readable results:

- `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/test_metrics_standardized.json`
- `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/test_metrics.json`
