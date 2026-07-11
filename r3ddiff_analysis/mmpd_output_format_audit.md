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

## ETTm1 Smoke Result

Smoke purpose:
- verify runtime;
- verify output path;
- confirm whether default MMPD writes enough information for D3U-style CRPS_SUM.

Smoke command characteristics:
- dataset: ETTm1
- `in_len=336`, `out_len=192`
- `train_epochs=1`
- `test_batch_num=0`
- `sample_num=4`
- `num_sampling_steps=2`
- small hidden sizes: `d_model=64`, `d_diffusion=64`
- `num_workers=0` required under the current Python 3.14 runtime.

Smoke fixes/notes:
- `/root/coding/MMPD/utils/tools.py` needed `np.Inf -> np.inf` for NumPy 2.x compatibility.
- This fix was committed in the MMPD repo as `151c685 Fix NumPy inf constant`.
- A first attempt with default DataLoader workers failed under Python 3.14 multiprocessing; `--num_workers 0` fixed it.

Smoke output:

- metrics: `/root/coding/MMPD/out/results/Decoder-MMPD/dataETTm1_il336_ol192_backboneDecoder_lossMMPD_weightedTrue_patch12_pointW0.01_diffH64_diffLayer1_radius3_diffStep100_betalinear/metrics.txt`
- checkpoint: `/root/coding/MMPD/out/checkpoints/Decoder-MMPD/dataETTm1_il336_ol192_backboneDecoder_lossMMPD_weightedTrue_patch12_pointW0.01_diffH64_diffLayer1_radius3_diffStep100_betalinear/model_checkpoint.pth`

Smoke metrics are not meaningful as baseline numbers because the model was trained for only one epoch with tiny sampling settings. The useful result is that MMPD runs locally and saves `metrics.txt`, but still does not save raw samples.

## Sample-Saving Patch

Added an optional MMPD evaluation export path:

- MMPD commit: `ec6ea98 Add optional probabilistic sample export`
- new args:
  - `--save_prob_samples`
  - `--sample_output_dir`
- default behavior: unchanged; sample export is off unless explicitly enabled.

Smoke export path:

`/root/coding/MMPD/out/sample_parts_smoke/ETTm1_336_192/part_00000.npz`

Exported shapes:

| Key | Shape | Meaning |
| --- | --- | --- |
| `samples` | `(32, 4, 192, 7)` | `(batch, sample, pred_len, channels)` |
| `target` | `(32, 192, 7)` | ground truth |
| `deterministic` | `(32, 192, 7)` | deterministic prediction |

This shape is directly compatible with R3D-style chunked scoring after adding a small scorer that reads MMPD part files and computes D3U-style CRPS/CRPS_SUM.

## Unified Scorer Smoke

Added local scorer:

`tools/score_mmpd_sample_parts.py`

Smoke command:

```bash
.venv/bin/python -u tools/score_mmpd_sample_parts.py \
  --parts_dir /root/coding/MMPD/out/sample_parts_smoke/ETTm1_336_192 \
  --output r3ddiff_analysis/mmpd_smoke_ettm1_336_192_d3u_score.json
```

Smoke scorer output:

- rows: `32`
- samples: `4`
- deterministic MSE: `1.120949`
- deterministic MAE: `0.691876`
- sample CRPS: `10.707900`
- D3U-style CRPS: `11.417463`
- D3U-style CRPS_SUM: `15.205044`

These numbers are not baseline results. The important validation is that the scorer reproduces MMPD's smoke CRPS scale and adds D3U-style CRPS_SUM from exported part files.

## Next Task

Run a slightly less tiny MMPD ETTm1-336-192 pilot only after deciding the allowed budget. The output path and scorer now exist, so the next MMPD run can be evaluated under the same CRPS/CRPS_SUM protocol as R3D.
