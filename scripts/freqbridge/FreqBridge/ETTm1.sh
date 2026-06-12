#!/bin/bash
# FreqBridge/D3U clone: ETTm1, seq_len=96, pred_len=192
# Architecture: frozen PatchTST + time-domain PatchDN (D3U exact)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

model_name=FreqBridge
seq_len=96
pred_len=192
train_epochs=${TRAIN_EPOCHS:-100}
patience=${PATIENCE:-15}
fb_diffusion_steps=${FB_DIFFUSION_STEPS:-100}
fb_sample_steps=${FB_SAMPLE_STEPS:-20}
fb_enc_layers=${FB_ENC_LAYERS:-1}
num_samples=${FB_NUM_SAMPLES:-100}
sample_chunk_size=${FB_SAMPLE_CHUNK_SIZE:-10}
fb_parameterization=${FB_PARAMETERIZATION:-x_start}
fb_sample_mean_correction=${FB_SAMPLE_MEAN_CORRECTION:-0}
fb_x0_clamp=${FB_X0_CLAMP:-0}
fb_sample_residual_scale=${FB_SAMPLE_RESIDUAL_SCALE:-1.0}
fb_sampler=${FB_SAMPLER:-ddim}
fb_eval_residual_scales=${FB_EVAL_RESIDUAL_SCALES:-}

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_${seq_len}_${pred_len}_freqbridge \
  --model $model_name \
  --data ETTm1 \
  --features M \
  --seq_len $seq_len \
  --label_len 48 \
  --pred_len $pred_len \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des "FreqBridge" \
  --n_heads 16 \
  --d_model 128 \
  --d_ff 256 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --patch_len 16 \
  --stride 8 \
  --batch_size 128 \
  --train_epochs $train_epochs \
  --patience $patience \
  --learning_rate 0.0001 \
  --lradj type1 \
  --fb_diffusion_steps $fb_diffusion_steps \
  --fb_sample_steps $fb_sample_steps \
  --fb_d_model 128 \
  --fb_n_heads 8 \
  --fb_enc_layers $fb_enc_layers \
  --fb_beta_start 0.0001 \
  --fb_beta_end 0.1 \
  --fb_parameterization $fb_parameterization \
  --fb_sample_mean_correction $fb_sample_mean_correction \
  --fb_x0_clamp $fb_x0_clamp \
  --fb_sample_residual_scale $fb_sample_residual_scale \
  --fb_sampler $fb_sampler \
  --fb_eval_residual_scales "$fb_eval_residual_scales" \
  --fb_decoupled 1 \
  --fb_freeze_backbone 1 \
  --iard_num_samples $num_samples \
  --iard_sample_chunk_size $sample_chunk_size \
  --drop_last \
  --itr 1
