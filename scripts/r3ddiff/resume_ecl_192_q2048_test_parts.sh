#!/usr/bin/env bash

set -euo pipefail

CONFIRM_LONG_EVAL=${CONFIRM_LONG_EVAL:-0}
GPU=${GPU:-0}
PYTHON=${PYTHON:-.venv/bin/python}

CHECKPOINT=r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt
OUTPUT_DIR=r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full
PART_CACHE_DIR=${OUTPUT_DIR}/sample_part_cache

if [ ! -x "${PYTHON}" ]; then
  echo "Python executable is missing: ${PYTHON}" >&2
  exit 1
fi
if [ ! -f "${CHECKPOINT}" ]; then
  echo "Frozen checkpoint is missing: ${CHECKPOINT}" >&2
  exit 1
fi
if [ ! -f "${OUTPUT_DIR}/val_samples.npz" ]; then
  echo "Completed frozen q2048 validation cache is missing; refusing to change the protocol." >&2
  exit 1
fi

count_parts() {
  local part_dir=$1
  if [ ! -d "${part_dir}" ]; then
    echo 0
    return
  fi
  find "${part_dir}" -maxdepth 1 -type f -name 'part_*.npz' | wc -l
}

val_parts=$(count_parts "${PART_CACHE_DIR}/val_sample_parts")
test_parts=$(count_parts "${PART_CACHE_DIR}/test_sample_parts")

echo "Frozen ECL-336-192 q2048 test-part resume"
echo "checkpoint=${CHECKPOINT}"
echo "output_dir=${OUTPUT_DIR}"
echo "validation_parts=${val_parts}/2048 (reused; never loaded by this command)"
echo "test_parts=${test_parts}/2048 (resumed)"
echo "num_samples=100"
echo "sample_steps=20"
echo "gpu=${GPU}"

if [ "${val_parts}" != "2048" ]; then
  echo "Expected exactly 2048 completed validation parts, found ${val_parts}; refusing to launch." >&2
  exit 1
fi
if [ "${CONFIRM_LONG_EVAL}" != "1" ]; then
  echo "Dry run only. Set CONFIRM_LONG_EVAL=1 after explicit user confirmation."
  exit 0
fi

nvidia-smi

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" -u tools/calibrate_r3ddiff_all.py \
  --checkpoint "${CHECKPOINT}" \
  --output_dir "${OUTPUT_DIR}" \
  --max_queries 2048 \
  --top_k 5 \
  --num_samples 100 \
  --sample_steps 20 \
  --start_t 30 \
  --x0_clip 3 \
  --base_noise_scale 0.75 \
  --uncert_noise_scale 1.0 \
  --uncert_noise_power 2.0 \
  --common_noise_sample 0.0 \
  --joint_uncert_weight 1.0 \
  --center_samples prior \
  --calibration_center sample_mean \
  --shrink_alpha 1.5 \
  --prior_shrink_mode element_adaptive \
  --prior_shrink_tau 1.5 \
  --retrieval_bank_scale 1.5 \
  --eval_batch_size 16 \
  --sample_chunk_size 1 \
  --query_chunk_size 1 \
  --sample_part_cache_dir "${PART_CACHE_DIR}" \
  --seed 2021 \
  --device cuda \
  --generate_only_split test \
  --parts_only

final_test_parts=$(find "${PART_CACHE_DIR}/test_sample_parts" -maxdepth 1 -type f -name 'part_*.npz' | wc -l)
if [ "${final_test_parts}" != "2048" ]; then
  echo "Test generation ended with ${final_test_parts}/2048 parts; rerun the same command to resume." >&2
  exit 1
fi

echo "Completed ${final_test_parts}/2048 test parts."
echo "Next: stream validation/test parts with tools/score_cached_r3ddiff_samples.py; do not assemble a merged test cache."
