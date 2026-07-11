#!/usr/bin/env bash

set -euo pipefail

GPU=${GPU:-0}
export CUDA_VISIBLE_DEVICES=$GPU

MODEL_NAME=DLinear
PYTHON=${PYTHON:-"uv run python"}
ROOT_PATH=./dataset/ETT-small/
DATA_PATH=ETTm1.csv
DATA=ETTm1
SEQ_LEN=96
LABEL_LEN=48
ENC_IN=7
DEC_IN=7
C_OUT=7
TRAIN_EPOCHS=${TRAIN_EPOCHS:-4}
BATCH_SIZE=${BATCH_SIZE:-256}
LR=${LR:-0.0005}
PATIENCE=${PATIENCE:-3}
DES=R3DDay1

for PRED_LEN in 96 192; do
  MODEL_ID=${DATA}_${SEQ_LEN}_${PRED_LEN}

  ${PYTHON} -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ${ROOT_PATH} \
    --data_path ${DATA_PATH} \
    --model_id ${MODEL_ID} \
    --model ${MODEL_NAME} \
    --data ${DATA} \
    --features M \
    --seq_len ${SEQ_LEN} \
    --label_len ${LABEL_LEN} \
    --pred_len ${PRED_LEN} \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in ${ENC_IN} \
    --dec_in ${DEC_IN} \
    --c_out ${C_OUT} \
    --des ${DES} \
    --batch_size ${BATCH_SIZE} \
    --learning_rate ${LR} \
    --train_epochs ${TRAIN_EPOCHS} \
    --patience ${PATIENCE} \
    --num_workers 0 \
    --no_use_gpu \
    --itr 1

  ${PYTHON} -u tools/export_residual_memory.py \
    --root_path ${ROOT_PATH} \
    --data_path ${DATA_PATH} \
    --model_id ${MODEL_ID} \
    --model ${MODEL_NAME} \
    --data ${DATA} \
    --features M \
    --seq_len ${SEQ_LEN} \
    --label_len ${LABEL_LEN} \
    --pred_len ${PRED_LEN} \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in ${ENC_IN} \
    --dec_in ${DEC_IN} \
    --c_out ${C_OUT} \
    --des ${DES} \
    --batch_size ${BATCH_SIZE} \
    --num_workers 0 \
    --no_use_gpu \
    --splits train,val,test
done
