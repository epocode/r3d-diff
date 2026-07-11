#!/usr/bin/env bash

set -euo pipefail

nvidia-smi

GPU=${GPU:-1}
export CUDA_VISIBLE_DEVICES=${GPU}

PYTHON=${PYTHON:-".venv/bin/python"}
MEMORY_DIR=${MEMORY_DIR:-"r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone"}
OUTPUT_DIR=${OUTPUT_DIR:-"r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_no_retrieval"}
EVAL_DIR=${EVAL_DIR:-"r3ddiff_analysis/ettm1_internal_eval_q512/no_retrieval_diffusion"}
RUN_TRAIN=${RUN_TRAIN:-1}
RUN_EVAL=${RUN_EVAL:-1}

MAX_TRAIN_QUERIES=${MAX_TRAIN_QUERIES:-8192}
MAX_VAL_QUERIES=${MAX_VAL_QUERIES:-2048}
MAX_TEST_QUERIES=${MAX_TEST_QUERIES:-2048}
EPOCHS=${EPOCHS:-10}
BATCH_SIZE=${BATCH_SIZE:-128}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-128}
MAX_CHANNELS=${MAX_CHANNELS:-0}

NUM_SAMPLES=${NUM_SAMPLES:-100}
SAMPLE_STEPS=${SAMPLE_STEPS:-20}
MAX_QUERIES=${MAX_QUERIES:-512}
SAMPLE_CHUNK_SIZE=${SAMPLE_CHUNK_SIZE:-10}
QUERY_CHUNK_SIZE=${QUERY_CHUNK_SIZE:-0}

if [ "${RUN_TRAIN}" = "1" ] && [ ! -f "${OUTPUT_DIR}/r3ddiff_v0.pt" ]; then
  ${PYTHON} -u tools/train_r3ddiff_v0.py \
    --memory_dir "${MEMORY_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --prior_mode zero \
    --shrink_alpha 0 \
    --top_k 5 \
    --max_train_queries "${MAX_TRAIN_QUERIES}" \
    --max_val_queries "${MAX_VAL_QUERIES}" \
    --max_test_queries "${MAX_TEST_QUERIES}" \
    --max_channels "${MAX_CHANNELS}" \
    --diffusion_mode ddpm \
    --diffusion_steps 50 \
    --sample_steps 20 \
    --num_samples 20 \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --hidden 128 \
    --layers 3 \
    --heads 4 \
    --init_mode prior \
    --start_t 30 \
    --x0_clip 3 \
    --base_noise_scale 1 \
    --uncert_noise_scale 3 \
    --common_noise_train 0 \
    --common_noise_sample 0 \
    --joint_uncert_weight 0 \
    --common_head_scale 0 \
    --center_samples zero \
    --device cuda
fi

if [ "${RUN_EVAL}" = "1" ]; then
  ${PYTHON} -u tools/calibrate_r3ddiff_all.py \
    --checkpoint "${OUTPUT_DIR}/r3ddiff_v0.pt" \
    --output_dir "${EVAL_DIR}" \
    --max_queries "${MAX_QUERIES}" \
    --top_k 5 \
    --prior_mode zero \
    --shrink_alpha 0 \
    --num_samples "${NUM_SAMPLES}" \
    --sample_steps "${SAMPLE_STEPS}" \
    --start_t 30 \
    --x0_clip 3 \
    --base_noise_scale 1.0 \
    --uncert_noise_scale 3.0 \
    --common_noise_sample 0.0 \
    --center_samples zero \
    --calibration_center sample_mean \
    --calibration_modes "sum_decomp" \
    --select_metrics "crps crps_sum" \
    --sum_scales "1.0 1.5" \
    --residual_scales "0.5" \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --sample_chunk_size "${SAMPLE_CHUNK_SIZE}" \
    --query_chunk_size "${QUERY_CHUNK_SIZE}" \
    --sample_part_cache_dir "${EVAL_DIR}/sample_part_cache" \
    --device cuda
fi
