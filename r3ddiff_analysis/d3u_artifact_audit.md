# D3U Artifact Audit

日期：2026-07-11

本文档记录对 `/root/coding/D3U` 的只读资产审计，决定 D3U 在下一阶段 baseline 中如何使用。

## Available Assets

| Asset | Path | Status |
| --- | --- | --- |
| README | `/root/coding/D3U/README.md` | available |
| Metric implementation | `/root/coding/D3U/utils/metrics.py` | available and already mirrored conceptually |
| SVQ experiment scripts | `/root/coding/D3U/scripts/SVQ/exp_study/` | available |
| Weather checkpoint | `/root/coding/D3U/scripts/SVQ/exp_study/checkpoints/False_ts100_PatchDN_96_192_SVQ_weather_ftM_sl96_ll48_pl192_dm256_nh8_el2_dl1_df512_fc3_ebtimeF_dtTrue_Exp_0/checkpoint.pth` | available |
| Pretrain checkpoints | `/root/coding/D3U/pretrain_checkpoints/` | effectively empty |
| ETTm1/ECL trained checkpoints | searched under `/root/coding/D3U/checkpoints` and experiment checkpoints | not found |

## Script Protocol

D3U local SVQ scripts are configured for:

| Dataset | seq_len | pred_len | samples/steps clue | Notes |
| --- | ---: | ---: | --- | --- |
| ETTm1 | 96 | 192 | `timesteps=100`, `DPMsolver_step=20` | no checkpoint found |
| Weather | 96 | 192 | `timesteps=100`, `DPMsolver_step=20` | checkpoint found |
| ECL | 96 | 192 | `timesteps=100`, `DPMsolver_step=20` | no checkpoint found |
| Traffic | 96 | 192 | `timesteps=100`, `DPMsolver_step=20` | no checkpoint found |

This differs from the current R3D internal protocol:

- R3D internal evidence uses `seq_len=336`, `pred_len=192`.
- D3U local scripts use `seq_len=96`, `pred_len=192`.

## Metric Compatibility

D3U `utils/metrics.py` defines:

- standard MSE/MAE through `metric(pred, true)`;
- quantile CRPS using 19 quantiles from `0.05` to `0.95`;
- CRPS_SUM by first summing over channels, then computing quantile loss normalized by `sum(abs(target.sum(-1)))`.

Current R3D evaluation follows this D3U-style CRPS_SUM definition.

## Decision

D3U should be treated as two tracks:

1. **D3U-compatible track**
   - `seq_len=96`, `pred_len=192`
   - Use D3U reported numbers or locally reproducible Weather checkpoint if needed.
   - This track is best for paper comparison to D3U.

2. **R3D strong-backbone track**
   - `seq_len=336`, `pred_len=192`
   - Use current R3D internal evidence and MMPD-aligned comparisons.
   - Do not pretend this is directly comparable to D3U's local 96/192 scripts.

## Next Action

Do not train D3U immediately. The next external baseline action should be MMPD ETTm1-336-192 smoke or output-format audit, because MMPD already matches the current `336/192`, `100 samples`, `20 steps` protocol much more closely.
