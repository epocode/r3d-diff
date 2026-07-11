#!/usr/bin/env bash

set -euo pipefail

PYTHON=${PYTHON:-"uv run python"}
DATASETS=${DATASETS:-"ETTm1 Weather Traffic"}
HORIZONS=${HORIZONS:-"192"}
TOP_KS=${TOP_KS:-"1 3 5"}
TEMPERATURES=${TEMPERATURES:-"0.05 0.15 0.3"}
SHRINK_ALPHAS=${SHRINK_ALPHAS:-"0 0.02 0.05 0.08 0.12 0.2"}
MAX_VAL_QUERIES=${MAX_VAL_QUERIES:-512}
MAX_TEST_QUERIES=${MAX_TEST_QUERIES:-512}

run_one() {
  local dataset=$1
  local pred_len=$2
  local memory_dir=$3
  local output_dir=$4

  if [ ! -f "${memory_dir}/train.npz" ] || [ ! -f "${memory_dir}/val.npz" ] || [ ! -f "${memory_dir}/test.npz" ]; then
    echo "Missing residual memory for ${dataset}-${pred_len}: ${memory_dir}" >&2
    echo "Run scripts/r3ddiff/run_existing_patchtst_r3d.sh first to export memory." >&2
    return 0
  fi

  ${PYTHON} -u tools/sweep_retrieval_prior.py \
    --memory_dir "${memory_dir}" \
    --output_dir "${output_dir}" \
    --top_ks "${TOP_KS}" \
    --temperatures "${TEMPERATURES}" \
    --shrink_alphas "${SHRINK_ALPHAS}" \
    --max_val_queries "${MAX_VAL_QUERIES}" \
    --max_test_queries "${MAX_TEST_QUERIES}"
}

for dataset in ${DATASETS}; do
  for pred_len in ${HORIZONS}; do
    case "${dataset}" in
      ETTm1)
        run_one ETTm1 "${pred_len}" \
          "r3ddiff_memory/long_term_forecast_ETTm1_336_${pred_len}_PatchTST_R3DStrongBackbone" \
          "r3ddiff_analysis/ETTm1_336_${pred_len}_retrieval_prior_sweep"
        ;;
      Weather)
        run_one Weather "${pred_len}" \
          "r3ddiff_memory/long_term_forecast_weather_336_${pred_len}_PatchTST_R3DStrongBackbone" \
          "r3ddiff_analysis/weather_336_${pred_len}_retrieval_prior_sweep"
        ;;
      Traffic)
        run_one Traffic "${pred_len}" \
          "r3ddiff_memory/long_term_forecast_traffic_336_${pred_len}_PatchTST_R3DStrongBackbone" \
          "r3ddiff_analysis/traffic_336_${pred_len}_retrieval_prior_sweep"
        ;;
      *)
        echo "Unknown dataset ${dataset}" >&2
        exit 1
        ;;
    esac
  done
done
