#!/usr/bin/env bash

set -euo pipefail

GPU=${GPU:-2}
export CUDA_VISIBLE_DEVICES=$GPU

PYTHON=${PYTHON:-"uv run python"}
CHECKPOINT=${CHECKPOINT:-"r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_ddpm_calibrated/r3ddiff_v0.pt"}
BASE_OUT=${BASE_OUT:-"r3ddiff_analysis/ETTm1_336_192_PatchTST_R3DDiff_calibrated_scale"}
CALIBRATION_MODES=${CALIBRATION_MODES:-"sum_decomp retrieval_blend"}
RETRIEVAL_BANK_SCALE=${RETRIEVAL_BANK_SCALE:-"1.0"}

for CALIBRATION_MODE in ${CALIBRATION_MODES}; do
  for SELECT_METRIC in ${CALIBRATION_METRICS:-"crps crps_sum"}; do
    ${PYTHON} -u tools/calibrate_r3ddiff_sampling.py \
      --checkpoint "${CHECKPOINT}" \
      --output_dir "${BASE_OUT}_${CALIBRATION_MODE}_${SELECT_METRIC}" \
      --max_queries 2048 \
      --top_k 5 \
      --num_samples 50 \
      --sample_steps 20 \
      --start_t 30 \
      --x0_clip 3 \
      --base_noise_scale 1 \
      --uncert_noise_scale 3 \
      --center_samples prior \
      --calibration_center sample_mean \
      --calibration_mode "${CALIBRATION_MODE}" \
      --retrieval_bank_scale "${RETRIEVAL_BANK_SCALE}" \
      --scales "0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.35 1.5 1.75 2.0" \
      --sum_scales "0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0" \
      --residual_scales "0.5 0.75 1.0 1.25 1.5 2.0" \
      --gen_scales "0.0 0.5 0.75 1.0 1.25 1.5" \
      --retrieval_scales "0.0 0.25 0.5 0.75 1.0 1.5 2.0" \
      --select_metric "${SELECT_METRIC}" \
      --eval_batch_size 128 \
      --device cuda
  done
done
