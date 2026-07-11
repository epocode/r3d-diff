# MMPD First Non-Smoke Pilot Budget

日期：2026-07-11

本文档定义 MMPD 第一轮非 smoke pilot。它用于验证“训练 -> sample export -> D3U-style scoring”的完整链路，不作为论文 baseline 数字。

## Goal

验证 MMPD 在 ETTm1-336-192 上可以：

1. 用接近官方结构的配置训练；
2. 导出 probabilistic sample parts；
3. 用 `tools/score_mmpd_sample_parts.py` 计算 D3U-style CRPS 和 CRPS_SUM；
4. 形成可复用的正式 baseline 运行模板。

## Why Not Full MMPD Yet

完整 MMPD baseline 需要：

- official model size；
- 20 training epochs with patience；
- full test set；
- 100 samples；
- 20 sampling steps；
- GMM iterations 10。

这会产生较高 GPU 成本。当前更重要的是先验证 sample-saving scorer 的全链路是否稳定。

## Pilot Settings

| Field | Pilot | Full Baseline |
| --- | --- | --- |
| dataset | ETTm1 | ETTm1 |
| input/output | 336/192 | 336/192 |
| model | Decoder + MMPD | Decoder + MMPD |
| d_model | 256 | 256 |
| d_ff | 512 | 512 |
| d_diffusion | 256 | 256 |
| train epochs | 3 | 20 |
| sample_num | 20 | 100 |
| sampling steps | 10 | 20 |
| test batches | 16 batches | full test |
| num_workers | 0 | 0 under current Python 3.14 |
| save samples | yes | yes |

Approximate test rows for pilot: `16 × 32 = 512`, matching the R3D q512 pilot scale.

## Command Template

```bash
CUDA_VISIBLE_DEVICES=0 /root/coding/Time-Series-Library/.venv/bin/python -u main_mmpd.py \
  --data ETTm1 \
  --root_path /root/coding/dataset/ETT-small/ \
  --backbone Decoder \
  --loss_func MMPD \
  --in_len 336 \
  --out_len 192 \
  --training True \
  --testing True \
  --prob_pred True \
  --test_batch_num 15 \
  --patch_size 12 \
  --d_layers 2 \
  --d_model 256 \
  --d_ff 512 \
  --n_heads 4 \
  --weighted True \
  --point_weight 0.01 \
  --d_diffusion 256 \
  --diffusion_layers 1 \
  --radius 3 \
  --max_diffusion_steps 1000 \
  --beta_schedule linear \
  --batch_size 32 \
  --learning_rate 1e-4 \
  --lradj cosine \
  --train_epochs 3 \
  --patience 2 \
  --gpu 0 \
  --num_workers 0 \
  --sample_num 20 \
  --num_sampling_steps 10 \
  --temperature 1.0 \
  --gmm_components 10 \
  --prior_pi_decay 0.5 \
  --prior_precision_shape 1e2 \
  --gmm_iterations 3 \
  --save_prob_samples True \
  --sample_output_dir ./out/sample_parts_pilot/ETTm1_336_192_e3_s20_step10
```

Scoring command:

```bash
.venv/bin/python -u tools/score_mmpd_sample_parts.py \
  --parts_dir /root/coding/MMPD/out/sample_parts_pilot/ETTm1_336_192_e3_s20_step10 \
  --output r3ddiff_analysis/mmpd_pilot_ettm1_336_192_e3_s20_step10_d3u_score.json
```

## Interpretation Rules

- Do not compare pilot numbers against R3D as final baseline.
- Use the pilot only to estimate runtime, output size, and metric sanity.
- If pilot metrics are wildly unstable, inspect sample export and normalization before any full MMPD run.
- If pilot completes cleanly, the next MMPD step is a full ETTm1-336-192 run with 20 epochs, 100 samples, 20 steps.
