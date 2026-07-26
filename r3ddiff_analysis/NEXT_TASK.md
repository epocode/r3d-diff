# Next Task: Prepare Next Matched NsDiff Baseline Step

## Objective

Use the completed ETTm1 and Weather matched NsDiff results to choose the next
single NsDiff action under the frozen R3D-Diff protocol. Do not start training,
downloads, post-hoc calibration, additional dataset test access, or `paper/`
work until the user explicitly confirms the next resource envelope.

## Completed NsDiff Matched Results

- ETTm1 train/validation freeze and frozen test are complete.
- Weather train/validation freeze and frozen test are complete.
- Weather frozen-test run:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z/`.
- Weather frozen-test attempt `20260726T064105Z` exported all expected test
  rows: `10348/10348`, `81` parts.
- The initial wrapper failure was a false failure:
  `missing_test_metrics_after_success`. The runner wrote original-scale
  `test_metrics.json`; the wrapper expected
  `test_metrics_standardized.json`.
- Formal Weather metrics were produced from the same cached raw ensemble by
  `tools/rescore_nsdiff_frozen_test_standardized.py`, without resampling or
  test-loader instantiation during rescore.

## Weather Formal Metrics

`test_metrics_standardized.json`:

- MSE: `0.23170585196274557`
- MAE: `0.2877276140291504`
- sample CRPS: `0.2360228066607038`
- D3U-style CRPS_SUM: `0.3012089478114434`
- PICP90: `0.8474969139424228`
- Coverage: `10348/10348`, `81` parts
- Data hash:
  `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`
- Train-only scaler hashes:
  `14ceb9d6e98eb520dd1e1348a419eb122e828eb505615a9b31fd030332bb337e` /
  `f7ca3c64e7514182755ec9109bad4290764f91cc7227643906e432a7c492ffd0`

Original-scale `test_metrics.json` is diagnostic only and must not be mixed
with train-standardized matched comparisons.

## Next Candidate Boundary

The likely next NsDiff candidates are ECL or Traffic. Before any execution,
perform a no-download/no-test-access local audit covering:

- data file path and SHA256;
- split ranges and expected train/val/test windows;
- train-only scaler hashes;
- NsDiff source identity;
- channel count and memory risk;
- expected four-GPU train/validation budget;
- expected frozen-test part count, disk budget, and stop conditions.

## Default Progress Command Rule

After any future long training, validation sampling, frozen-test sampling, or
similar script launch, provide a concise realtime progress command focused on
epoch/batch or part/query/sample coverage. Do not include GPU/process/monitor
status by default unless the user asks for debugging.
