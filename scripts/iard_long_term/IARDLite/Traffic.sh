export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

model_name=IARDLite
seq_len=${SEQ_LEN:-96}
pred_lens=${PRED_LENS:-"192"}
variants=${IARD_VARIANTS:-"fixed schedule full"}
train_epochs=${TRAIN_EPOCHS:-100}
patience=${PATIENCE:-15}
iard_steps=${IARD_STEPS:-100}
iard_sample_steps=${IARD_SAMPLE_STEPS:-20}
iard_num_samples=${IARD_NUM_SAMPLES:-100}
iard_sample_chunk_size=${IARD_SAMPLE_CHUNK_SIZE:-5}
iard_denoiser_layers=${IARD_DENOISER_LAYERS:-6}

for variant in $variants
do
  case "$variant" in
    fixed)
      adaptive_schedule=0
      gate=0
      ;;
    schedule)
      adaptive_schedule=1
      gate=0
      ;;
    full)
      adaptive_schedule=1
      gate=1
      ;;
    *)
      echo "Unknown IARD variant: $variant"
      exit 1
      ;;
  esac

  for pred_len in $pred_lens
  do
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/traffic/ \
      --data_path traffic.csv \
      --model_id traffic_${seq_len}_${pred_len}_iard_${variant} \
      --model $model_name \
      --data custom \
      --features M \
      --seq_len $seq_len \
      --label_len 48 \
      --pred_len $pred_len \
      --e_layers 3 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 862 \
      --dec_in 862 \
      --c_out 862 \
      --des "IARD_${variant}" \
      --n_heads 16 \
      --d_model 128 \
      --d_ff 256 \
      --dropout 0.2 \
      --fc_dropout 0.2 \
      --head_dropout 0 \
      --patch_len 16 \
      --stride 8 \
      --batch_size 6 \
      --accumulation_steps 4 \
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
      --iard_adaptive_schedule $adaptive_schedule \
      --iard_gate $gate \
      --iard_decoupled 1 \
      --iard_freeze_backbone 1 \
      --iard_parameterization x_start \
      --iard_sampler dpm_solver \
      --drop_last \
      --itr 1
  done
done

uv --cache-dir /tmp/uv-cache run python tools/summarize_results.py \
  --metrics mse mae crps crps_sum d3u_crps d3u_crps_sum
