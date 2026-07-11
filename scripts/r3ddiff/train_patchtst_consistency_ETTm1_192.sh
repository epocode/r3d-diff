#!/usr/bin/env bash

set -euo pipefail

GPU=${GPU:-2}
export CUDA_VISIBLE_DEVICES=$GPU

PYTHON=${PYTHON:-"uv run python"}
MEMORY_DIR=${MEMORY_DIR:-"r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone"}
BASE_OUT=${BASE_OUT:-"r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_consistency"}
TOP_KS=${TOP_KS:-"5"}
SHRINK_ALPHAS=${SHRINK_ALPHAS:-"0.08"}
PRIOR_SHRINK_MODES=${PRIOR_SHRINK_MODES:-"global"}
PRIOR_SHRINK_TAUS=${PRIOR_SHRINK_TAUS:-"0.5"}
SOFTMAX_TEMPERATURES=${SOFTMAX_TEMPERATURES:-"0.15"}
COMMON_NOISE_TRAINS=${COMMON_NOISE_TRAINS:-"0 0.25"}
JOINT_UNCERT_WEIGHTS=${JOINT_UNCERT_WEIGHTS:-"0 1"}
COMMON_HEAD_SCALES=${COMMON_HEAD_SCALES:-"0 0.5"}
MAX_TRAIN_QUERIES=${MAX_TRAIN_QUERIES:-8192}
MAX_VAL_QUERIES=${MAX_VAL_QUERIES:-2048}
MAX_TEST_QUERIES=${MAX_TEST_QUERIES:-2048}
EPOCHS=${EPOCHS:-10}
TRAIN_NUM_SAMPLES=${TRAIN_NUM_SAMPLES:-20}
TRAIN_SAMPLE_STEPS=${TRAIN_SAMPLE_STEPS:-20}
HIDDEN=${HIDDEN:-128}
LAYERS=${LAYERS:-3}

for CONSISTENCY_WEIGHT in ${CONSISTENCY_WEIGHTS:-"0.002 0.005 0.01"}; do
  for TOP_K in ${TOP_KS}; do
    for SHRINK_ALPHA in ${SHRINK_ALPHAS}; do
      for PRIOR_SHRINK_MODE in ${PRIOR_SHRINK_MODES}; do
        for PRIOR_SHRINK_TAU in ${PRIOR_SHRINK_TAUS}; do
          for SOFTMAX_TEMPERATURE in ${SOFTMAX_TEMPERATURES}; do
            for COMMON_NOISE_TRAIN in ${COMMON_NOISE_TRAINS}; do
              for JOINT_UNCERT_WEIGHT in ${JOINT_UNCERT_WEIGHTS}; do
                for COMMON_HEAD_SCALE in ${COMMON_HEAD_SCALES}; do
              OUT_DIR="${BASE_OUT}_tk${TOP_K}_sa${SHRINK_ALPHA}_ps${PRIOR_SHRINK_MODE}_pt${PRIOR_SHRINK_TAU}_st${SOFTMAX_TEMPERATURE}_cw${CONSISTENCY_WEIGHT}_cn${COMMON_NOISE_TRAIN}_ju${JOINT_UNCERT_WEIGHT}_ch${COMMON_HEAD_SCALE}"
              ${PYTHON} -u tools/train_r3ddiff_v0.py \
                --memory_dir "${MEMORY_DIR}" \
                --output_dir "${OUT_DIR}" \
                --prior_mode similarity \
                --shrink_alpha "${SHRINK_ALPHA}" \
                --prior_shrink_mode "${PRIOR_SHRINK_MODE}" \
                --prior_shrink_tau "${PRIOR_SHRINK_TAU}" \
                --softmax_temperature "${SOFTMAX_TEMPERATURE}" \
                --top_k "${TOP_K}" \
                --max_train_queries "${MAX_TRAIN_QUERIES}" \
                --max_val_queries "${MAX_VAL_QUERIES}" \
                --max_test_queries "${MAX_TEST_QUERIES}" \
                --diffusion_mode ddpm \
                --diffusion_steps 50 \
                --sample_steps "${TRAIN_SAMPLE_STEPS}" \
                --num_samples "${TRAIN_NUM_SAMPLES}" \
                --epochs "${EPOCHS}" \
                --batch_size 128 \
                --eval_batch_size 128 \
                --hidden "${HIDDEN}" \
                --layers "${LAYERS}" \
                --heads 4 \
                --init_mode prior \
                --start_t 30 \
                --x0_clip 3 \
                --base_noise_scale 1 \
                --uncert_noise_scale 3 \
                --common_noise_train "${COMMON_NOISE_TRAIN}" \
                --common_noise_sample "${COMMON_NOISE_TRAIN}" \
                --joint_uncert_weight "${JOINT_UNCERT_WEIGHT}" \
                --common_head_scale "${COMMON_HEAD_SCALE}" \
                --center_samples prior \
                --consistency_weight "${CONSISTENCY_WEIGHT}" \
                --consistency_tau 0.5 \
                --consistency_temperature 0.1 \
                --device cuda
                done
              done
            done
          done
        done
      done
    done
  done
done
