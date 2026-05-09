export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

model_name=PatchTST
seq_len=${SEQ_LEN:-96}
pred_lens=${PRED_LENS:-"192"}
train_epochs=${TRAIN_EPOCHS:-100}
patience=${PATIENCE:-15}

for pred_len in $pred_lens
do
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
    --des 'Exp' \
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
    --lradj TST \
    --pct_start 0.4 \
    --drop_last \
    --itr 1
done

# Refresh the Markdown result summary after this experiment script finishes.
uv --cache-dir /tmp/uv-cache run python tools/summarize_results.py
