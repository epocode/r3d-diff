export CUDA_VISIBLE_DEVICES=5

model_name=PatchTST
seq_len=336

for pred_len in 96 192 336 720
do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/exchange_rate/ \
    --data_path exchange_rate.csv \
    --model_id Exchange_${seq_len}_${pred_len} \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 3 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 8 \
    --dec_in 8 \
    --c_out 8 \
    --des 'Exp' \
    --n_heads 4 \
    --d_model 16 \
    --d_ff 128 \
    --dropout 0.3 \
    --fc_dropout 0.3 \
    --head_dropout 0 \
    --patch_len 16 \
    --stride 8 \
    --batch_size 128 \
    --train_epochs 100 \
    --patience 100 \
    --learning_rate 0.0001 \
    --lradj type3 \
    --drop_last \
    --itr 1
done

# Refresh the Markdown result summary after this experiment script finishes.
uv --cache-dir /tmp/uv-cache run python tools/summarize_results.py
