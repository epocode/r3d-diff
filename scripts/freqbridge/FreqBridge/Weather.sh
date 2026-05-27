export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

model_name=FreqBridge
seq_len=96
train_epochs=${TRAIN_EPOCHS:-100}
patience=${PATIENCE:-15}
fb_diffusion_steps=${FB_DIFFUSION_STEPS:-100}
fb_sample_steps=${FB_SAMPLE_STEPS:-20}
num_samples=${FB_NUM_SAMPLES:-100}
sample_chunk_size=${FB_SAMPLE_CHUNK_SIZE:-10}

for pred_len in 96 192 336 720; do
  echo "========== Weather pred_len=$pred_len =========="
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/weather/ \
    --data_path weather.csv \
    --model_id weather_${seq_len}_${pred_len}_freqbridge \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --des "FreqBridge" \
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
    --fb_diffusion_steps $fb_diffusion_steps \
    --fb_sample_steps $fb_sample_steps \
    --fb_d_model 128 \
    --fb_n_heads 8 \
    --fb_enc_layers 2 \
    --fb_dec_layers 4 \
    --fb_freq_patch_size 4 \
    --fb_lambda_time 1.0 \
    --fb_lambda_freq 1.0 \
    --iard_num_samples $num_samples \
    --iard_sample_chunk_size $sample_chunk_size \
    --drop_last \
    --itr 1
done

uv --cache-dir /tmp/uv-cache run python tools/summarize_results.py \
  --metrics mse mae crps crps_sum qice picp
