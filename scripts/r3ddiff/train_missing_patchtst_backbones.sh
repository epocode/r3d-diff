#!/usr/bin/env bash

set -euo pipefail

GPU=${GPU:-2}
export CUDA_VISIBLE_DEVICES=$GPU

PYTHON=${PYTHON:-"uv run python"}
DATASETS=${DATASETS:-"Exchange Electricity"}
HORIZONS=${HORIZONS:-"96 192 336 720"}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
PATIENCE=${PATIENCE:-3}
ACCUMULATION_STEPS=${ACCUMULATION_STEPS:-1}
LRADJ=${LRADJ:-"type1"}
PCT_START=${PCT_START:-0.3}
DROP_LAST=${DROP_LAST:-0}
FORCE_BACKBONE=${FORCE_BACKBONE:-0}

run_patchtst() {
  local name=$1
  local root_path=$2
  local data_path=$3
  local model_prefix=$4
  local seq_len=$5
  local channels=$6
  local pred_len=$7
  local batch_size=$8
  local accumulation_steps=${9:-$ACCUMULATION_STEPS}
  local drop_last=${10:-$DROP_LAST}

  local drop_last_arg=()
  if [ "${drop_last}" = "1" ]; then
    drop_last_arg=(--drop_last)
  fi

  ${PYTHON} -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path "${root_path}" \
    --data_path "${data_path}" \
    --model_id "${model_prefix}_${seq_len}_${pred_len}" \
    --model PatchTST \
    --data custom \
    --features M \
    --seq_len "${seq_len}" \
    --label_len 48 \
    --pred_len "${pred_len}" \
    --e_layers 3 \
    --d_layers 1 \
    --factor 3 \
    --enc_in "${channels}" \
    --dec_in "${channels}" \
    --c_out "${channels}" \
    --d_model 128 \
    --n_heads 16 \
    --d_ff 256 \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --patch_len 16 \
    --stride 8 \
    --des Exp \
    --batch_size "${batch_size}" \
    --accumulation_steps "${accumulation_steps}" \
    --learning_rate 0.0001 \
    --train_epochs "${TRAIN_EPOCHS}" \
    --patience "${PATIENCE}" \
    --lradj "${LRADJ}" \
    --pct_start "${PCT_START}" \
    --num_workers 0 \
    --itr 1 \
    "${drop_last_arg[@]}"
}

for DATASET in ${DATASETS}; do
  for PRED_LEN in ${HORIZONS}; do
    case "${DATASET}" in
      Exchange)
        CKPT="checkpoints/long_term_forecast_Exchange_96_${PRED_LEN}_PatchTST_custom_ftM_sl96_ll48_pl${PRED_LEN}_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/checkpoint.pth"
        if [ "${FORCE_BACKBONE}" = "1" ] || [ ! -f "${CKPT}" ]; then
          run_patchtst Exchange ./dataset/exchange_rate/ exchange_rate.csv Exchange 96 8 "${PRED_LEN}" 128
        fi
        ;;
      Electricity)
        CKPT="checkpoints/long_term_forecast_ECL_96_${PRED_LEN}_PatchTST_custom_ftM_sl96_ll48_pl${PRED_LEN}_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/checkpoint.pth"
        if [ "${FORCE_BACKBONE}" = "1" ] || [ ! -f "${CKPT}" ]; then
          run_patchtst Electricity ./dataset/electricity/ electricity.csv ECL 96 321 "${PRED_LEN}" 16
        fi
        ;;
      Traffic)
        CKPT="checkpoints/long_term_forecast_traffic_336_${PRED_LEN}_PatchTST_custom_ftM_sl336_ll48_pl${PRED_LEN}_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/checkpoint.pth"
        if [ "${FORCE_BACKBONE}" = "1" ] || [ ! -f "${CKPT}" ]; then
          run_patchtst Traffic ./dataset/traffic/ traffic.csv traffic 336 862 "${PRED_LEN}" 6 4 1
        fi
        ;;
      *)
        echo "Unknown DATASET=${DATASET}" >&2
        exit 1
        ;;
    esac
  done
done
