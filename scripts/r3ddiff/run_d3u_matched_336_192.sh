#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
D3U_ROOT=${D3U_ROOT:-"${REPO_ROOT}/third_party/D3U"}
PYTHON=${PYTHON:-/root/coding/D3U/.venv/bin/python}
DATASET=${DATASET:?Set DATASET to ETTm1, Weather, ECL, or Traffic}
GPU=${GPU:-2}
MODE=${MODE:-full}

case "${DATASET}" in
  ETTm1)
    OUTPUT_LABEL=ETTm1
    DATA_NAME=ETTm1
    DATA_KIND=ETTm1
    DATA_DIR=ETT-small
    DATA_FILE=ETTm1.csv
    CHANNELS=7
    D_MODEL_C=512
    N_HEADS_C=8
    E_LAYERS_C=2
    D_FF=512
    DENOISE_DEPTH=1
    D_MODEL_D=128
    TRAIN_BATCH_SIZE=128
    DEFAULT_TEST_BATCH_SIZE=4
    NUM_CODEBOOK=1
    CODEBOOK_SIZE=256
    ;;
  Weather)
    OUTPUT_LABEL=Weather
    DATA_NAME=weather
    DATA_KIND=custom
    DATA_DIR=weather
    DATA_FILE=weather.csv
    CHANNELS=21
    D_MODEL_C=256
    N_HEADS_C=8
    E_LAYERS_C=2
    D_FF=512
    DENOISE_DEPTH=1
    D_MODEL_D=256
    TRAIN_BATCH_SIZE=128
    DEFAULT_TEST_BATCH_SIZE=4
    NUM_CODEBOOK=1
    CODEBOOK_SIZE=256
    ;;
  ECL)
    OUTPUT_LABEL=ECL
    DATA_NAME=ECL
    DATA_KIND=custom
    DATA_DIR=electricity
    DATA_FILE=electricity.csv
    CHANNELS=321
    D_MODEL_C=512
    N_HEADS_C=8
    E_LAYERS_C=2
    D_FF=512
    DENOISE_DEPTH=2
    D_MODEL_D=128
    TRAIN_BATCH_SIZE=4
    DEFAULT_TEST_BATCH_SIZE=1
    NUM_CODEBOOK=2
    CODEBOOK_SIZE=256
    ;;
  Traffic)
    OUTPUT_LABEL=Traffic
    DATA_NAME=traffic
    DATA_KIND=custom
    DATA_DIR=traffic
    DATA_FILE=traffic.csv
    CHANNELS=862
    D_MODEL_C=256
    N_HEADS_C=16
    E_LAYERS_C=3
    D_FF=256
    DENOISE_DEPTH=1
    D_MODEL_D=128
    TRAIN_BATCH_SIZE=16
    DEFAULT_TEST_BATCH_SIZE=1
    NUM_CODEBOOK=2
    CODEBOOK_SIZE=512
    ;;
  *)
    echo "Unsupported DATASET=${DATASET}; expected ETTm1, Weather, ECL, or Traffic" >&2
    exit 2
    ;;
esac

DATA_ROOT=${DATA_ROOT:-"/root/coding/dataset/${DATA_DIR}"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"${REPO_ROOT}/r3ddiff_analysis/d3u_matched_336_192/${OUTPUT_LABEL}"}
MODEL_ID="${DATA_NAME}_336_192"
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE_OVERRIDE:-${TRAIN_BATCH_SIZE}}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
USE_MULTI_GPU=${USE_MULTI_GPU:-0}
DEVICES=${DEVICES:-0,1,2,3}
NUM_SAMPLE_DEPARTURES=${NUM_SAMPLE_DEPARTURES:-0}

GPU_ARGS=(--gpu "${GPU}")
if [[ "${USE_MULTI_GPU}" == "1" ]]; then
  GPU_ARGS+=(--use_multi_gpu True --devices "${DEVICES}")
elif [[ "${USE_MULTI_GPU}" != "0" ]]; then
  echo "USE_MULTI_GPU must be 0 or 1" >&2
  exit 2
fi

SAMPLE_DEPARTURE_ARGS=()
if (( NUM_SAMPLE_DEPARTURES > 0 )); then
  SAMPLE_DEPARTURE_ARGS+=(--num_sample_departures "${NUM_SAMPLE_DEPARTURES}")
fi

if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "MODE must be smoke or full" >&2
  exit 2
fi
if [[ "${MODE}" == "full" && "${CONFIRM_LONG_D3U:-0}" != "1" ]]; then
  echo "Refusing full D3U training/evaluation without CONFIRM_LONG_D3U=1" >&2
  exit 2
fi
if [[ ! -x "${PYTHON}" ]]; then
  echo "Python environment not found: ${PYTHON}" >&2
  exit 2
fi
if [[ ! -f "${DATA_ROOT}/${DATA_FILE}" ]]; then
  echo "Dataset not found: ${DATA_ROOT}/${DATA_FILE}" >&2
  exit 2
fi

if [[ "${MODE}" == "smoke" ]]; then
  OUTPUT_ROOT="${OUTPUT_ROOT}/smoke"
  POINT_EPOCHS=1
  DIFFUSION_EPOCHS=1
  MAX_TRAIN_BATCHES=${SMOKE_MAX_TRAIN_BATCHES:-2}
  MAX_EVAL_BATCHES=${SMOKE_MAX_EVAL_BATCHES:-1}
  MAX_TEST_BATCHES=${SMOKE_MAX_TEST_BATCHES:-1}
  TEST_BATCH_SIZE=1
else
  POINT_EPOCHS=100
  DIFFUSION_EPOCHS=100
  MAX_TRAIN_BATCHES=0
  MAX_EVAL_BATCHES=0
  MAX_TEST_BATCHES=0
  TEST_BATCH_SIZE=${TEST_BATCH_SIZE:-${DEFAULT_TEST_BATCH_SIZE}}
fi

CONDITION_SETTING="${MODEL_ID}_SVQ_${DATA_KIND}_ftM_sl336_ll48_pl192_dm${D_MODEL_C}_nh${N_HEADS_C}_el${E_LAYERS_C}_dl1_df${D_FF}_fc3_ebtimeF_dtTrue_pretrain_0"
DIFFUSION_SETTING="False_ts100_PatchDN_${MODEL_ID}_SVQ_${DATA_NAME}_ftM_sl336_ll48_pl192_dm${D_MODEL_C}_nh${N_HEADS_C}_el${E_LAYERS_C}_dl1_df${D_FF}_fc3_ebtimeF_dtTrue_Exp_0"
CONDITION_CHECKPOINT=${CONDITION_CHECKPOINT_OVERRIDE:-"${OUTPUT_ROOT}/pretrain_build/${CONDITION_SETTING}/checkpoint.pth"}
DIFFUSION_CHECKPOINT="${OUTPUT_ROOT}/checkpoints/${DIFFUSION_SETTING}/checkpoint.pth"
EVAL_DIR="${OUTPUT_ROOT}/full_test_metrics"

mkdir -p "${OUTPUT_ROOT}/pretrain_build" "${OUTPUT_ROOT}/checkpoints" "${OUTPUT_ROOT}/results" "${EVAL_DIR}"
cd "${D3U_ROOT}"

if [[ ! -f "${CONDITION_CHECKPOINT}" ]]; then
  "${PYTHON}" -u cond_model_main.py \
    --is_training \
    --skip_test_after_train \
    --seed 2021 \
    --root_path "${DATA_ROOT}" \
    --data_path "${DATA_FILE}" \
    --model_id "${MODEL_ID}" \
    --model SVQ \
    --data "${DATA_KIND}" \
    --features M \
    --seq_len 336 \
    --length 336 \
    --label_len 48 \
    --pred_len 192 \
    --enc_in "${CHANNELS}" \
    --dec_in "${CHANNELS}" \
    --c_out "${CHANNELS}" \
    --e_layers "${E_LAYERS_C}" \
    --n_heads "${N_HEADS_C}" \
    --d_model "${D_MODEL_C}" \
    --d_ff "${D_FF}" \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook "${NUM_CODEBOOK}" \
    --codebook_size "${CODEBOOK_SIZE}" \
    --num_workers 4 \
    --itr 1 \
    --train_epochs "${POINT_EPOCHS}" \
    --batch_size "${TRAIN_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
    --test_batch_size "${DEFAULT_TEST_BATCH_SIZE}" \
    --patience 3 \
    --delta 0.001 \
    --des pretrain \
    --lradj type1 \
    --checkpoints "${OUTPUT_ROOT}/pretrain_build" \
    --max_train_batches "${MAX_TRAIN_BATCHES}" \
    --max_eval_batches "${MAX_EVAL_BATCHES}" \
    "${GPU_ARGS[@]}"
else
  echo "Reusing condition checkpoint: ${CONDITION_CHECKPOINT}"
fi

if [[ ! -f "${DIFFUSION_CHECKPOINT}" ]]; then
  "${PYTHON}" -u runner.py \
    --is_training \
    --skip_test_after_train \
    --seed 2021 \
    --root_path "${DATA_ROOT}" \
    --data_path "${DATA_FILE}" \
    --model_id "${MODEL_ID}" \
    --model SVQ \
    --data "${DATA_KIND}" \
    --data_name "${DATA_NAME}" \
    --features M \
    --seq_len 336 \
    --length 336 \
    --label_len 48 \
    --pred_len 192 \
    --enc_in "${CHANNELS}" \
    --dec_in "${CHANNELS}" \
    --c_out "${CHANNELS}" \
    --e_layers_c "${E_LAYERS_C}" \
    --n_heads_c "${N_HEADS_C}" \
    --d_model_c "${D_MODEL_C}" \
    --d_ff "${D_FF}" \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --depth "${DENOISE_DEPTH}" \
    --d_model_d "${D_MODEL_D}" \
    --num_workers 4 \
    --itr 1 \
    --train_epochs "${DIFFUSION_EPOCHS}" \
    --batch_size "${TRAIN_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
    --test_batch_size "${TEST_BATCH_SIZE}" \
    --patience 15 \
    --timesteps 100 \
    --des Exp \
    --lradj type1 \
    --denoise_model PatchDN \
    --kernel_size 15 \
    --fourier_factor 1.0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook "${NUM_CODEBOOK}" \
    --codebook_size "${CODEBOOK_SIZE}" \
    --type_sampler DPM_solver \
    --DPMsolver_step 20 \
    --parameterization x_start \
    --bias \
    --condition_checkpoint "${CONDITION_CHECKPOINT}" \
    --checkpoints "${OUTPUT_ROOT}/checkpoints" \
    --results_root "${OUTPUT_ROOT}/results" \
    --max_train_batches "${MAX_TRAIN_BATCHES}" \
    --max_eval_batches "${MAX_EVAL_BATCHES}" \
    "${SAMPLE_DEPARTURE_ARGS[@]}" \
    "${GPU_ARGS[@]}"
else
  echo "Reusing diffusion checkpoint: ${DIFFUSION_CHECKPOINT}"
fi

"${PYTHON}" -u runner.py \
  --seed 2021 \
  --root_path "${DATA_ROOT}" \
  --data_path "${DATA_FILE}" \
  --model_id "${MODEL_ID}" \
  --model SVQ \
  --data "${DATA_KIND}" \
  --data_name "${DATA_NAME}" \
  --features M \
  --seq_len 336 \
  --length 336 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in "${CHANNELS}" \
  --dec_in "${CHANNELS}" \
  --c_out "${CHANNELS}" \
  --e_layers_c "${E_LAYERS_C}" \
  --n_heads_c "${N_HEADS_C}" \
  --d_model_c "${D_MODEL_C}" \
  --d_ff "${D_FF}" \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --depth "${DENOISE_DEPTH}" \
  --d_model_d "${D_MODEL_D}" \
  --num_workers 4 \
  --test_batch_size "${TEST_BATCH_SIZE}" \
  --timesteps 100 \
  --des Exp \
  --denoise_model PatchDN \
  --kernel_size 15 \
  --fourier_factor 1.0 \
  --svq 1 \
  --wFFN 0 \
  --num_codebook "${NUM_CODEBOOK}" \
  --codebook_size "${CODEBOOK_SIZE}" \
  --type_sampler DPM_solver \
  --DPMsolver_step 20 \
  --parameterization x_start \
  --bias \
  --condition_checkpoint "${CONDITION_CHECKPOINT}" \
  --checkpoints "${OUTPUT_ROOT}/checkpoints" \
  --results_root "${OUTPUT_ROOT}/results" \
  --durable_eval_dir "${EVAL_DIR}" \
  --max_test_batches "${MAX_TEST_BATCHES}" \
  "${SAMPLE_DEPARTURE_ARGS[@]}" \
  "${GPU_ARGS[@]}"
