#!/usr/bin/env bash

set -euo pipefail

PYTHON=${PYTHON:-"uv run python"}
GPU=${GPU:-2}
DEVICE=${DEVICE:-cuda}
export CUDA_VISIBLE_DEVICES=$GPU

MAX_TRAIN_QUERIES=${MAX_TRAIN_QUERIES:-8192}
MAX_VAL_QUERIES=${MAX_VAL_QUERIES:-2048}
MAX_TEST_QUERIES=${MAX_TEST_QUERIES:-2048}
EPOCHS=${EPOCHS:-40}
TOP_K=${TOP_K:-5}
PRIOR_MODE=${PRIOR_MODE:-mean}

for PRED_LEN in 96 192; do
  MEMORY_DIR=$(find r3ddiff_memory -maxdepth 1 -type d -name "long_term_forecast_ETTm1_96_${PRED_LEN}_DLinear_ETTm1_ftM_sl96_ll48_pl${PRED_LEN}_*_R3DDay1_0" | head -n 1)
  if [[ -z "${MEMORY_DIR}" ]]; then
    echo "Missing memory dir for pred_len=${PRED_LEN}" >&2
    exit 1
  fi

  ${PYTHON} -u tools/train_alpha_shrink_only.py \
    --memory_dir "${MEMORY_DIR}" \
    --output_dir "r3ddiff_analysis/ETTm1_96_${PRED_LEN}_DLinear_day6_alpha_shrink_${PRIOR_MODE}" \
    --prior_mode ${PRIOR_MODE} \
    --top_k ${TOP_K} \
    --max_train_queries ${MAX_TRAIN_QUERIES} \
    --max_val_queries ${MAX_VAL_QUERIES} \
    --max_test_queries ${MAX_TEST_QUERIES} \
    --epochs ${EPOCHS} \
    --device ${DEVICE}
done
