# MMPD Output Format Audit

日期：2026-07-11

本文档记录对 `/root/coding/MMPD` 的只读输出格式审计，决定 MMPD 如何进入 R3D-Diff 外部 baseline。

## Protocol Match

MMPD 与当前 R3D internal protocol 高度匹配：

| 项 | MMPD | R3D |
| --- | --- | --- |
| input length | `--in_len 336` | `seq_len=336` |
| horizon | scripts include `out_len=192` | `pred_len=192` |
| sample count | `--sample_num 100` | 100 |
| sampling steps | `--num_sampling_steps 20` | 20 |
| datasets | ETTm1, Weather, ECL, Traffic | ETTm1, Weather, ECL, Traffic |

Therefore MMPD is the best first external baseline candidate for the R3D strong-backbone track.

## Output Behavior

Audited file:
`/root/coding/MMPD/exp/exp_forecast.py`

MMPD test loop computes:

- CRPS via `metrics/prob_metrics.py`
- Top-1 to Top-5 MSE/MAE via `metrics/multi_mode_metrics.py`
- deterministic MSE/MAE via `metrics/deterministic_metrics.py`

Saved output:

- `out/results/<backbone>-<loss>/<setting>/metrics.txt`

The saved `metrics.txt` includes:

- CRPS
- Top-k MSE/MAE
- MSE
- MAE

It does **not** save:

- raw probabilistic samples
- targets
- D3U-style quantile CRPS
- D3U-style CRPS_SUM

## Metric Mismatch

MMPD CRPS is computed with Gneiting-Raftery sample CRPS over flattened per-channel time series:

- `prob_samples`: `[batch_size, data_dim, sample_num, seq_len]`
- CRPS averaged over `batch × channel × time`

R3D currently reports:

- sample CRPS
- D3U-style quantile CRPS
- D3U-style quantile CRPS_SUM over channel-summed series

The MMPD default output can be used for a marginal CRPS comparison, but not for CRPS_SUM.

## Decision

MMPD should enter in two phases:

1. **Output-format smoke**
   - Run ETTm1-336-192 with a tiny `test_batch_num` or existing checkpoint if available.
   - Confirm the exact output path and metrics text.
   - No claim yet.

2. **Unified-sample scoring patch**
   - Add or wrap an evaluation path that saves `prob_samples`, `batch_y`, and deterministic predictions.
   - Convert samples to R3D shape `(batch, sample, pred_len, channels)`.
   - Score with the same D3U-style CRPS and CRPS_SUM functions used by R3D.

Only after phase 2 can MMPD be fairly compared on CRPS_SUM.

## Next Task

Before running MMPD, inspect whether `/root/coding/MMPD/out/checkpoints` or equivalent trained checkpoints already exist. If none exist, run only a tiny ETTm1 smoke after GPU check, not the full MMPD sweep.
