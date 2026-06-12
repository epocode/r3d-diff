# D3U ETTm1 96-192 Reproduction

This folder runs the official local D3U code at `third_party/D3U` for the only target case we need:

- dataset: `ETTm1`
- `seq_len=96`
- `pred_len=192`
- metrics printed by D3U: `MSE`, `MAE`, `CRPS`, `CRPS_sum`

Run:

```bash
bash scripts/freqbridge/D3U/pretrain_svq_ettm1_96_192.sh
bash scripts/freqbridge/D3U/ETTm1_96_192.sh
```

The main script is parameter-matched to D3U's official `scripts/SVQ/exp_study/ettm1.sh`: SVQ condition model, PatchDN denoiser, `timesteps=100`, `DPMsolver_step=20`, `parameterization=x_start`, residual `--bias`, batch size `128`, test batch size `64`, and 100 generated samples from D3U's diffusion config.

One official-script typo is corrected: D3U's code defines `--type_sampler`, while the released shell scripts use `--type_sample`. The reproduction script uses `--type_sampler DPM_solver`, otherwise the official Python parser rejects the command.

The pretraining script also works around another released-code mismatch without editing `third_party/D3U`: `cond_model_main.py` exposes `e_layers/d_model/n_heads`, while `SVQ.py` reads `e_layers_c/d_model_c/n_heads_c`. The local shim supplies both names and then calls D3U's original `Exp_Long_Term_Forecast`.

Useful overrides:

```bash
GPU=1 bash scripts/freqbridge/D3U/ETTm1_96_192.sh
DATA_ROOT=/path/to/ETT-small bash scripts/freqbridge/D3U/ETTm1_96_192.sh
```
