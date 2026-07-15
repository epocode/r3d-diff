# Matched D3U Weather-336-192 Launch

Date: `2026-07-15`

## Protocol

- Weather, 21 channels, features `M`
- `seq_len=336`, `pred_len=192`
- SparseVQ condition model: 2 layers, 8 heads, `d_model=256`
- PatchDN diffusion: depth 1, `d_model_d=256`
- 100 diffusion timesteps, 100 samples, 20 DPM-Solver steps
- seed `2021`
- validation-only checkpoint selection
- expected full-test rows: `10348`

## Preflight

- The generic runner reproduced the completed ETTm1 smoke cache without a manifest mismatch.
- Weather smoke passed condition training, diffusion training, and one full 100-sample test query on physical GPU 2.
- Smoke values are diagnostic only.
- Unit tests, Python compilation, and shell syntax checks passed before launch.

## Launch

- runner commit: `7633f48`
- PID: `37509`
- command: `CONFIRM_LONG_D3U=1 GPU=2 bash scripts/r3ddiff/run_d3u_weather_336_192.sh`
- log: `r3ddiff_analysis/d3u_matched_336_192/Weather/run_20260715T073909Z.log`
- output: `r3ddiff_analysis/d3u_matched_336_192/Weather/`

The existing ECL q2048 No-Retrieval job continues independently on GPU 1.
