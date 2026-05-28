#!/bin/bash
# FreqBridge main experiment: ETTm1, seq_len=96, pred_len=192
# v3: min-SNR weighting + T=50 + higher lr + single-step sampling at t=50

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

model_name=FreqBridge
seq_len=96
pred_len=192
train_epochs=${TRAIN_EPOCHS:-100}
patience=${PATIENCE:-20}
fb_diffusion_steps=${FB_DIFFUSION_STEPS:-50}
fb_sample_steps=${FB_SAMPLE_STEPS:-50}
num_samples=${FB_NUM_SAMPLES:-100}
sample_chunk_size=${FB_SAMPLE_CHUNK_SIZE:-10}

python -u run.py \
  --task_name long_term_forecast \
  --is_training 0 \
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
  --learning_rate 0.0003 \
  --lradj type1 \
  --fb_diffusion_steps $fb_diffusion_steps \
  --fb_sample_steps $fb_sample_steps \
  --fb_d_model 128 \
  --fb_n_heads 8 \
  --fb_enc_layers 2 \
  --fb_dec_layers 4 \
  --fb_freq_patch_size 4 \
  --fb_lambda_det 0.0 \
  --fb_lambda_diff 1.0 \
  --fb_decoupled 1 \
  --fb_freeze_backbone 1 \
  --iard_num_samples $num_samples \
  --iard_sample_chunk_size $sample_chunk_size \
  --drop_last \
  --itr 1
