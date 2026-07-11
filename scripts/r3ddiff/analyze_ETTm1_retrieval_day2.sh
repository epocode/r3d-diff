#!/usr/bin/env bash

set -euo pipefail

PYTHON=${PYTHON:-"uv run python"}
MAX_QUERIES=${MAX_QUERIES:-2048}
TOP_K=${TOP_K:-5}

for PRED_LEN in 96 192; do
  MEMORY_DIR=$(find r3ddiff_memory -maxdepth 1 -type d -name "long_term_forecast_ETTm1_96_${PRED_LEN}_DLinear_ETTm1_ftM_sl96_ll48_pl${PRED_LEN}_*_R3DDay1_0" | head -n 1)
  if [[ -z "${MEMORY_DIR}" ]]; then
    echo "Missing memory dir for pred_len=${PRED_LEN}" >&2
    exit 1
  fi

  ${PYTHON} -u tools/analyze_residual_retrieval.py \
    --memory_dir "${MEMORY_DIR}" \
    --query_split test \
    --output_dir "r3ddiff_analysis/ETTm1_96_${PRED_LEN}_DLinear_day2" \
    --top_k ${TOP_K} \
    --max_queries ${MAX_QUERIES}
done
