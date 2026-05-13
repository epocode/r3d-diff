export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

model_name=IARDLite
seq_len=96
pred_len=192
train_epochs=${TRAIN_EPOCHS:-100}
patience=${PATIENCE:-15}
iard_steps=${IARD_STEPS:-100}
iard_sample_steps=${IARD_SAMPLE_STEPS:-20}
iard_num_samples=${IARD_NUM_SAMPLES:-100}
iard_sample_chunk_size=${IARD_SAMPLE_CHUNK_SIZE:-10}
iard_denoiser_layers=${IARD_DENOISER_LAYERS:-6}

python -u run.py \
  --task_name long_term_forecast \
  --is_training 0 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_${seq_len}_${pred_len}_iard \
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
  --des "IARD" \
  --n_heads 16 \
  --d_model 128 \
  --d_ff 256 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --patch_len 16 \
  --stride 8 \
  --batch_size 32 \
  --train_epochs $train_epochs \
  --patience $patience \
  --learning_rate 0.0001 \
  --lradj type1 \
  --iard_steps $iard_steps \
  --iard_sample_steps $iard_sample_steps \
  --iard_num_samples $iard_num_samples \
  --iard_sample_chunk_size $iard_sample_chunk_size \
  --iard_hidden 128 \
  --iard_denoiser_layers $iard_denoiser_layers \
  --iard_diff_weight 0.1 \
  --iard_decoupled 1 \
  --iard_freeze_backbone 1 \
  --iard_parameterization x_start \
  --iard_sampler dpm_solver \
  --drop_last \
  --itr 1

uv --cache-dir /tmp/uv-cache run python tools/summarize_results.py \
  --metrics mse mae crps crps_sum d3u_crps d3u_crps_sum
