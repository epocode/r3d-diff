# R3D-Diff cached calibration/scoring fast path validation

Date: 2026-07-14

## Scope and safety

This change optimizes cached validation calibration and final test scoring without changing sample generation, training, the frozen calibration grid, sample CRPS, or D3U-style CRPS_SUM. No existing sample/cache/checkpoint was modified, moved, deleted, or committed. PID `276386` was not terminated. The ECL q2048 cache was not used for a benchmark or a new scoring run.

## Implementation

`tools/score_cached_r3ddiff_samples.py` now:

- streams validation once across all pending calibration combinations;
- accumulates only validation sample CRPS and validation D3U-style channel-sum quantile CRPS during selection;
- omits MSE, MAE, RMSE, PICP90, sample standard deviation, sample channel-sum CRPS, and per-channel quantile CRPS from the sweep;
- calls `np.quantile` once with all 19 quantiles for each distinct `sum_scale` and chunk, reusing CRPS_SUM across residual scales;
- appends each completed combination to `calibration_sweep_state.jsonl`, flushes it, and calls `fsync`;
- fingerprints the validation cache and resumes only compatible completed rows;
- reports `[completed/total]`, validation source progress, elapsed time, and ETA;
- computes the complete metric set only on test for validation-selected configurations;
- caches test metrics by `(sum_scale, residual_scale)`, so CRPS and CRPS_SUM selection do not rescore an identical test scale;
- supports `--force_parts`, which requires part caches even when a merged NPZ exists;
- avoids the former eager full pass over every compressed part during `PartCache` construction.

The complete final test scorer also computes the 19 quantiles in vector form: one call for the per-channel tensor and one for the channel-sum tensor. `tools/score_cached_r3ddiff_single_scale.py` was reordered to preserve its part-cache compatibility with lazy row counting.

Selection remains validation-only. Test metrics are not available to the configuration-selection branch.

## Validation

Command:

```bash
/root/coding/Time-Series-Library/.venv/bin/python -m unittest -v tests.test_score_cached_r3ddiff_samples
```

Result: 5/5 tests passed.

Coverage:

- complete MSE, MAE, RMSE, sample CRPS, sample channel-sum CRPS, per-channel D3U quantile CRPS, D3U CRPS_SUM, PICP90, sample standard deviation, and backbone metrics match an independent legacy implementation within `2e-6` on identical samples and scale;
- merged cache and forced part-cache selection scores match within `2e-6`;
- a pre-existing JSONL combination is recovered and skipped without a duplicate state row;
- CRPS and CRPS_SUM select different configurations on a controlled fixture;
- the main path's validation sweep contains only the two selection metrics;
- when CRPS and CRPS_SUM select the same configuration, complete test scoring is called once.

Syntax command:

```bash
/root/coding/Time-Series-Library/.venv/bin/python -m py_compile \
  tools/score_cached_r3ddiff_samples.py \
  tools/score_cached_r3ddiff_single_scale.py \
  tools/benchmark_cached_r3ddiff_scoring.py
```

Result: passed.

## Small-cache benchmark

Command:

```bash
/root/coding/Time-Series-Library/.venv/bin/python tools/benchmark_cached_r3ddiff_scoring.py
```

Fixture: 96 rows, 60 samples, horizon 24, 16 channels, 9 calibration combinations (about 9 MiB of raw sample values). This is a synthetic CPU cache, not the q2048 cache.

Observed on this worktree:

| Path | Time |
| --- | ---: |
| legacy-style full metrics, one cache traversal per combination | 2.989627 s |
| optimized selection-only, one shared traversal | 0.802394 s |
| speedup | 3.73x |

The legacy benchmark uses the current vectorized complete scorer, so it does not include the old 19-call quantile loop and is a conservative comparison for the removed implementation.

## Frozen-grid resume command (not executed)

After the already-running scorer is handled separately, the new part-only path for the frozen ECL q2048 grid is:

```bash
/root/coding/Time-Series-Library/.venv/bin/python -u tools/score_cached_r3ddiff_samples.py \
  --cache_dir r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full \
  --output_dir r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full \
  --sum_scales 0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0 \
  --residual_scales 0.25 0.5 0.75 1.0 1.25 1.5 2.0 \
  --select_metrics crps crps_sum \
  --chunk_size 8 \
  --force_parts
```

This command preserves the 8 x 7 frozen grid and writes lightweight resume state under the existing output directory. It was documented only; it was not launched as part of this change.
