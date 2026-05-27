#!/bin/bash
# FreqBridge Ablation Study on ETTm1 (seq=96, pred=192)
#
# Variants:
#   full:       complete model (freq-domain residual diffusion + channel attention + adaptive schedule)
#   no_chan:    disable channel attention → channel-independent sampling
#   no_freq:    do diffusion in TIME domain instead of freq domain (same denoiser architecture)
#
# All variants use the same pretrained PatchTST backbone (frozen)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

seq_len=96
pred_len=192
train_epochs=${TRAIN_EPOCHS:-100}
patience=${PATIENCE:-15}

COMMON_ARGS="--task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model FreqBridge \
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
  --fb_diffusion_steps 100 \
  --fb_sample_steps 20 \
  --fb_d_model 128 \
  --fb_n_heads 8 \
  --fb_enc_layers 2 \
  --fb_dec_layers 4 \
  --fb_freq_patch_size 4 \
  --fb_lambda_det 0.0 \
  --fb_lambda_diff 1.0 \
  --fb_decoupled 1 \
  --fb_freeze_backbone 1 \
  --iard_num_samples 100 \
  --iard_sample_chunk_size 10 \
  --drop_last \
  --itr 1"

echo "========== FreqBridge FULL (freq-domain + channel attn) =========="
python -u run.py $COMMON_ARGS \
  --model_id ETTm1_${seq_len}_${pred_len}_freqbridge_full \
  --des "FB_full"

echo ""
echo "========== FreqBridge NO_CHAN (freq-domain, no channel attn) =========="
python -u run.py $COMMON_ARGS \
  --model_id ETTm1_${seq_len}_${pred_len}_freqbridge_no_chan \
  --des "FB_no_chan" \
  --fb_no_chan_attn 1

echo ""
echo "Done. Compare CRPS_SUM between full and no_chan to validate channel attention contribution."
