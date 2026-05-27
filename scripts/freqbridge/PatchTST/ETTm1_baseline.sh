#!/bin/bash
# PatchTST baseline for FreqBridge experiments
# This trains the PatchTST backbone that FreqBridge will load
# ETTm1, seq_len=96, pred_len=192

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

model_name=PatchTST
seq_len=96
pred_len=192

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_${seq_len}_${pred_len} \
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
  --des "Exp" \
  --n_heads 16 \
  --d_model 128 \
  --d_ff 256 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --patch_len 16 \
  --stride 8 \
  --batch_size 128 \
  --train_epochs 100 \
  --patience 20 \
  --learning_rate 0.0001 \
  --lradj type3 \
  --pct_start 0.3 \
  --drop_last \
  --itr 1
