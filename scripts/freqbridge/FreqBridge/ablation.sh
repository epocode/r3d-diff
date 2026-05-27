#!/bin/bash
# FreqBridge Ablation Study on ETTm1 (seq=96, pred=192)
# Variants:
#   full:       complete model (freq bridge + band-adaptive + channel attention)
#   no_chan:    disable channel attention (channel-independent)
#   iso:        isotropic schedule (all freq bands same)
#   no_bridge:  no bridge (start from pure noise, standard DDPM in freq domain)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

model_name=FreqBridge
seq_len=96
pred_len=192
train_epochs=${TRAIN_EPOCHS:-100}
patience=${PATIENCE:-15}

COMMON_ARGS="--task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model $model_name \
  --data ETTm1 \
  --features M \
  --seq_len $seq_len \
  --label_len 48 \
  --pred_len $pred_len \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --n_heads 8 \
  --d_model 128 \
  --d_ff 256 \
  --dropout 0.1 \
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
  --fb_lambda_time 1.0 \
  --fb_lambda_freq 1.0 \
  --iard_num_samples 100 \
  --iard_sample_chunk_size 10 \
  --drop_last \
  --itr 1"

echo "========== FreqBridge FULL =========="
python -u run.py $COMMON_ARGS \
  --model_id ETTm1_${seq_len}_${pred_len}_freqbridge_full \
  --des "FreqBridge_full"

echo "========== FreqBridge NO_CHAN (channel-independent) =========="
# TODO: implement --fb_no_chan_attn flag in model
python -u run.py $COMMON_ARGS \
  --model_id ETTm1_${seq_len}_${pred_len}_freqbridge_no_chan \
  --des "FreqBridge_no_chan" \
  --fb_no_chan_attn 1

echo "========== FreqBridge ISO (isotropic schedule) =========="
# TODO: implement --fb_iso_schedule flag in model
python -u run.py $COMMON_ARGS \
  --model_id ETTm1_${seq_len}_${pred_len}_freqbridge_iso \
  --des "FreqBridge_iso" \
  --fb_iso_schedule 1

echo "========== FreqBridge NO_BRIDGE (pure noise start) =========="
# TODO: implement --fb_no_bridge flag in model
python -u run.py $COMMON_ARGS \
  --model_id ETTm1_${seq_len}_${pred_len}_freqbridge_no_bridge \
  --des "FreqBridge_no_bridge" \
  --fb_no_bridge 1

uv --cache-dir /tmp/uv-cache run python tools/summarize_results.py \
  --metrics mse mae crps crps_sum qice picp
