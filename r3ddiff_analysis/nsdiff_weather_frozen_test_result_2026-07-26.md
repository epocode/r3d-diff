# Weather NsDiff Frozen Test Result

Date: `2026-07-26`

## Scope

- Dataset: Weather
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z/`
- Frozen validation selection: epoch `5`, validation-only
  `val.crps=0.2912599742412567`
- Protocol: `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`,
  `seed=2021`
- Test access authorization: user explicitly confirmed
  `确认执行 Weather NsDiff frozen test。`
- Forbidden during this stage: post-hoc calibration, other dataset test
  access, downloads, CPU fallback, artifact relocation, and `paper/` work

## Execution

- First attempt `20260726T064000Z` failed before sampling due a generated
  wrapper path quoting error. It produced no test parts or metrics.
- Corrected attempt `20260726T064105Z` exported and scored the Weather frozen
  test cache.
- Launch script: `frozen_test_20260726T064105Z_launch.sh`
- stdout/stderr:
  `frozen_test_20260726T064105Z.stdout.log`,
  `frozen_test_20260726T064105Z.stderr.log`
- Corrected status file:
  `frozen_test_20260726T064105Z_status.env`
- QQ monitor job: `nsdiff-weather-frozentest-20260726T064105Z`
- Final monitor outcome: `complete`, notification outcome `complete`

## False Failure Resolution

The corrected attempt initially left the wrapper status as
`exit_code=90` / `missing_test_metrics_after_success`. Investigation showed
this was a false failure: sample export had completed successfully and
`test_metrics.json` existed, but the wrapper expected the formal completion
marker `test_metrics_standardized.json`.

Root cause: the frozen-test runner wrote original-scale diagnostic metrics
after `inverse_transform=True`, while the matched protocol expects
train-standardized metrics for formal comparison.

Resolution:

```bash
.venv/bin/python tools/rescore_nsdiff_frozen_test_standardized.py \
  --dataset Weather \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z \
  --expected-rows 10348 \
  --score-chunk-size 64
```

The rescore streamed the existing `test_sample_parts`, reconstructed the
train-only Weather scaler from the train subset, transformed samples/targets
back to train-standardized space, and wrote
`test_metrics_standardized.json`. It did not resample and did not instantiate
a test loader during rescore.

## Coverage And Identity

- Exported rows: `10348/10348`
- Part count: `81`
- Part directory:
  `sample_part_cache/test_sample_parts`
- Data path: `/root/coding/dataset/weather/weather.csv`
- Data SHA256:
  `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`
- Split ranges:
  - train `[0, 36887]`
  - validation `[36551, 42157]`
  - test boundary `[41821, 52696]`
- Train-only scaler SHA256:
  - mean:
    `14ceb9d6e98eb520dd1e1348a419eb122e828eb505615a9b31fd030332bb337e`
  - std:
    `f7ca3c64e7514182755ec9109bad4290764f91cc7227643906e432a7c492ffd0`
- NsDiff source identity:
  `/root/coding/NsDiff` clean `main`
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`

## Formal Metrics

Formal matched metrics from `test_metrics_standardized.json`:

| Metric | Value |
| --- | ---: |
| MSE | `0.23170585196274557` |
| MAE | `0.2877276140291504` |
| sample CRPS | `0.2360228066607038` |
| D3U-style CRPS_SUM | `0.3012089478114434` |
| PICP90 | `0.8474969139424228` |
| sample std mean | `0.4119479856002435` |

Original-scale `test_metrics.json` is diagnostic only:

| Metric | Value |
| --- | ---: |
| MSE | `3196.7521988759427` |
| MAE | `18.955540841896447` |
| sample CRPS | `17.423604502547462` |
| CRPS_SUM | `0.06122112783044391` |
| PICP90 | `0.8474968660073874` |

## Conclusion

GO: Weather matched NsDiff frozen test is complete after correction. The
usable formal result is the train-standardized same-ensemble metric file
`test_metrics_standardized.json`. The earlier failed status was a wrapper
completion-marker mismatch, not a sampling, coverage, leakage, or metric
failure.

Large untracked/ignored artifacts remain under the run root, especially
`sample_part_cache/test_sample_parts`, `test_metrics.json`, and
`test_metrics_standardized.json`.
