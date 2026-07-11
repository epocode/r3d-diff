#!/usr/bin/env bash

set -euo pipefail

GPU=${GPU:-2}
export CUDA_VISIBLE_DEVICES=$GPU

PYTHON=${PYTHON:-"uv run python"}

CHECKPOINT=${CHECKPOINT:?Set CHECKPOINT to an R3D checkpoint path}
OUTPUT_DIR=${OUTPUT_DIR:?Set OUTPUT_DIR to the metric-split calibration output directory}
TOP_K=${TOP_K:-5}
MAX_QUERIES=${MAX_QUERIES:-512}
NUM_SAMPLES=${NUM_SAMPLES:-10}
SAMPLE_STEPS=${SAMPLE_STEPS:-6}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-64}

LOW_BASE_NOISE=${LOW_BASE_NOISE:-0.75}
LOW_UNCERT_NOISE=${LOW_UNCERT_NOISE:-1.0}
LOW_COMMON_NOISE=${LOW_COMMON_NOISE:-0.0}

JOINT_BASE_NOISE=${JOINT_BASE_NOISE:-1.0}
JOINT_UNCERT_NOISE=${JOINT_UNCERT_NOISE:-3.0}
JOINT_COMMON_NOISE=${JOINT_COMMON_NOISE:-0.25}

COMMON_ARGS=(
  --checkpoint "${CHECKPOINT}"
  --top_k "${TOP_K}"
  --max_queries "${MAX_QUERIES}"
  --num_samples "${NUM_SAMPLES}"
  --sample_steps "${SAMPLE_STEPS}"
  --eta 0
  --init_mode prior
  --start_t 30
  --x0_clip 3
  --center_samples prior
  --calibration_center sample_mean
  --calibration_modes sum_decomp
  --sum_scales "0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0"
  --residual_scales "0.5 0.75 1.0 1.25 1.5 2.0"
  --eval_batch_size "${EVAL_BATCH_SIZE}"
  --device cuda
)

${PYTHON} tools/calibrate_r3ddiff_all.py \
  "${COMMON_ARGS[@]}" \
  --output_dir "${OUTPUT_DIR}/crps_low_noise" \
  --select_metrics crps \
  --base_noise_scale "${LOW_BASE_NOISE}" \
  --uncert_noise_scale "${LOW_UNCERT_NOISE}" \
  --common_noise_sample "${LOW_COMMON_NOISE}"

${PYTHON} tools/calibrate_r3ddiff_all.py \
  "${COMMON_ARGS[@]}" \
  --output_dir "${OUTPUT_DIR}/crps_sum_joint_noise" \
  --select_metrics crps_sum \
  --base_noise_scale "${JOINT_BASE_NOISE}" \
  --uncert_noise_scale "${JOINT_UNCERT_NOISE}" \
  --common_noise_sample "${JOINT_COMMON_NOISE}"
