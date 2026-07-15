#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
D3U_ROOT=${D3U_ROOT:-"${REPO_ROOT}/third_party/D3U"}
PYTHON=${PYTHON:-/root/coding/D3U/.venv/bin/python}
DATA_ROOT=${DATA_ROOT:-/root/coding/dataset/ETT-small}
OUTPUT_ROOT=${OUTPUT_ROOT:-"${REPO_ROOT}/r3ddiff_analysis/d3u_matched_336_192/ETTm1"}
GPU=${GPU:-2}
MODE=${MODE:-full}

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
if [[ ! -f "${DATA_ROOT}/ETTm1.csv" ]]; then
  echo "Dataset not found: ${DATA_ROOT}/ETTm1.csv" >&2
  exit 2
fi

if [[ "${MODE}" == "smoke" ]]; then
  OUTPUT_ROOT="${OUTPUT_ROOT}/smoke"
  POINT_EPOCHS=1
  DIFFUSION_EPOCHS=1
  MAX_TRAIN_BATCHES=2
  MAX_EVAL_BATCHES=1
  MAX_TEST_BATCHES=1
  TEST_BATCH_SIZE=1
else
  POINT_EPOCHS=100
  DIFFUSION_EPOCHS=100
  MAX_TRAIN_BATCHES=0
  MAX_EVAL_BATCHES=0
  MAX_TEST_BATCHES=0
  TEST_BATCH_SIZE=${TEST_BATCH_SIZE:-4}
fi

CONDITION_SETTING="ETTm1_336_192_SVQ_ETTm1_ftM_sl336_ll48_pl192_dm512_nh8_el2_dl1_df512_fc3_ebtimeF_dtTrue_pretrain_0"
DIFFUSION_SETTING="False_ts100_PatchDN_ETTm1_336_192_SVQ_ETTm1_ftM_sl336_ll48_pl192_dm512_nh8_el2_dl1_df512_fc3_ebtimeF_dtTrue_Exp_0"
CONDITION_CHECKPOINT="${OUTPUT_ROOT}/pretrain_build/${CONDITION_SETTING}/checkpoint.pth"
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
    --data_path ETTm1.csv \
    --model_id ETTm1_336_192 \
    --model SVQ \
    --data ETTm1 \
    --features M \
    --seq_len 336 \
    --length 336 \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --e_layers 2 \
    --n_heads 8 \
    --d_model 512 \
    --d_ff 512 \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --svq 1 \
    --wFFN 0 \
    --num_codebook 1 \
    --codebook_size 256 \
    --num_workers 4 \
    --itr 1 \
    --train_epochs "${POINT_EPOCHS}" \
    --batch_size 128 \
    --test_batch_size 64 \
    --patience 3 \
    --delta 0.001 \
    --des pretrain \
    --lradj type1 \
    --checkpoints "${OUTPUT_ROOT}/pretrain_build" \
    --max_train_batches "${MAX_TRAIN_BATCHES}" \
    --max_eval_batches "${MAX_EVAL_BATCHES}" \
    --gpu "${GPU}"
else
  echo "Reusing condition checkpoint: ${CONDITION_CHECKPOINT}"
fi

if [[ ! -f "${DIFFUSION_CHECKPOINT}" ]]; then
  "${PYTHON}" -u runner.py \
    --is_training \
    --skip_test_after_train \
    --seed 2021 \
    --root_path "${DATA_ROOT}" \
    --data_path ETTm1.csv \
    --model_id ETTm1_336_192 \
    --model SVQ \
    --data ETTm1 \
    --data_name ETTm1 \
    --features M \
    --seq_len 336 \
    --length 336 \
    --label_len 48 \
    --pred_len 192 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --e_layers_c 2 \
    --n_heads_c 8 \
    --d_model_c 512 \
    --d_ff 512 \
    --dropout 0.2 \
    --fc_dropout 0.2 \
    --head_dropout 0 \
    --depth 1 \
    --d_model_d 128 \
    --num_workers 4 \
    --itr 1 \
    --train_epochs "${DIFFUSION_EPOCHS}" \
    --batch_size 128 \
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
    --num_codebook 1 \
    --codebook_size 256 \
    --type_sampler DPM_solver \
    --DPMsolver_step 20 \
    --parameterization x_start \
    --bias \
    --condition_checkpoint "${CONDITION_CHECKPOINT}" \
    --checkpoints "${OUTPUT_ROOT}/checkpoints" \
    --results_root "${OUTPUT_ROOT}/results" \
    --max_train_batches "${MAX_TRAIN_BATCHES}" \
    --max_eval_batches "${MAX_EVAL_BATCHES}" \
    --gpu "${GPU}"
else
  echo "Reusing diffusion checkpoint: ${DIFFUSION_CHECKPOINT}"
fi

"${PYTHON}" -u runner.py \
  --seed 2021 \
  --root_path "${DATA_ROOT}" \
  --data_path ETTm1.csv \
  --model_id ETTm1_336_192 \
  --model SVQ \
  --data ETTm1 \
  --data_name ETTm1 \
  --features M \
  --seq_len 336 \
  --length 336 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --e_layers_c 2 \
  --n_heads_c 8 \
  --d_model_c 512 \
  --d_ff 512 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --depth 1 \
  --d_model_d 128 \
  --num_workers 4 \
  --test_batch_size "${TEST_BATCH_SIZE}" \
  --timesteps 100 \
  --des Exp \
  --denoise_model PatchDN \
  --kernel_size 15 \
  --fourier_factor 1.0 \
  --svq 1 \
  --wFFN 0 \
  --num_codebook 1 \
  --codebook_size 256 \
  --type_sampler DPM_solver \
  --DPMsolver_step 20 \
  --parameterization x_start \
  --bias \
  --condition_checkpoint "${CONDITION_CHECKPOINT}" \
  --checkpoints "${OUTPUT_ROOT}/checkpoints" \
  --results_root "${OUTPUT_ROOT}/results" \
  --durable_eval_dir "${EVAL_DIR}" \
  --max_test_batches "${MAX_TEST_BATCHES}" \
  --gpu "${GPU}"
