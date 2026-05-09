export CUDA_VISIBLE_DEVICES=0

model_name=PatchTST
seq_len=336

for pred_len in 96 192 336 720
do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/traffic/ \
    --data_path traffic.csv \
    --model_id traffic_${seq_len}_${pred_len} \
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
    --des 'Exp' \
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
    --train_epochs 100 \
    --patience 10 \
    --learning_rate 0.0001 \
    --lradj TST \
    --pct_start 0.2 \
    --drop_last \
    --itr 1
done

# Refresh the Markdown result summary after this experiment script finishes.
uv --cache-dir /tmp/uv-cache run python tools/summarize_results.py
