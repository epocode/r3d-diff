#!/usr/bin/env bash

set -euo pipefail

nvidia-smi

GPU=${GPU:-2}
export CUDA_VISIBLE_DEVICES=${GPU}

PYTHON=${PYTHON:-".venv/bin/python"}
DATASETS=${DATASETS:-"Weather ECL"}
MAX_QUERIES=${MAX_QUERIES:-0}
NUM_SAMPLES=${NUM_SAMPLES:-100}
SAMPLE_STEPS=${SAMPLE_STEPS:-20}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-128}
SAMPLE_CHUNK_SIZE=${SAMPLE_CHUNK_SIZE:-10}
QUERY_CHUNK_SIZE=${QUERY_CHUNK_SIZE:-0}
OUTPUT_ROOT=${OUTPUT_ROOT:-"r3ddiff_analysis/full_budget_eval_192"}
REFRESH_REPORTS=${REFRESH_REPORTS:-1}
ENABLE_PART_CACHE=${ENABLE_PART_CACHE:-1}
SCALES=${SCALES:-"0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.35 1.5 1.75 2.0"}
SUM_SCALES=${SUM_SCALES:-"0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0"}
RESIDUAL_SCALES=${RESIDUAL_SCALES:-"0.5 0.75 1.0 1.25 1.5 2.0"}
GEN_SCALES=${GEN_SCALES:-"0.0 0.5 0.75 1.0 1.25 1.5"}
RETRIEVAL_SCALES=${RETRIEVAL_SCALES:-"0.0 0.25 0.5 0.75 1.0 1.5 2.0"}
CALIBRATION_MODES=${CALIBRATION_MODES:-"sum_decomp retrieval_blend"}
CALIBRATION_METRICS=${CALIBRATION_METRICS:-"crps crps_sum"}

run_eval() {
  local name=$1
  local checkpoint=$2
  local output_dir=$3
  shift 3

  if [ ! -f "${checkpoint}" ]; then
    echo "Missing checkpoint for ${name}: ${checkpoint}" >&2
    exit 1
  fi

  mkdir -p "${output_dir}"
  local part_cache_arg=()
  if [ "${ENABLE_PART_CACHE}" = "1" ]; then
    part_cache_arg=(--sample_part_cache_dir "${output_dir}/sample_part_cache")
  fi
  {
    echo "dataset=${name}"
    echo "checkpoint=${checkpoint}"
    echo "max_queries=${MAX_QUERIES}"
    echo "num_samples=${NUM_SAMPLES}"
    echo "sample_steps=${SAMPLE_STEPS}"
    echo "eval_batch_size=${EVAL_BATCH_SIZE}"
    echo "sample_chunk_size=${SAMPLE_CHUNK_SIZE}"
    echo "query_chunk_size=${QUERY_CHUNK_SIZE}"
    echo "gpu=${GPU}"
    echo "enable_part_cache=${ENABLE_PART_CACHE}"
    echo "scales=${SCALES}"
    echo "sum_scales=${SUM_SCALES}"
    echo "residual_scales=${RESIDUAL_SCALES}"
    echo "gen_scales=${GEN_SCALES}"
    echo "retrieval_scales=${RETRIEVAL_SCALES}"
    echo "calibration_modes=${CALIBRATION_MODES}"
    echo "calibration_metrics=${CALIBRATION_METRICS}"
    if [ "${ENABLE_PART_CACHE}" = "1" ]; then
      echo "sample_part_cache_dir=${output_dir}/sample_part_cache"
    fi
    echo "command=CUDA_VISIBLE_DEVICES=${GPU} ${PYTHON} -u tools/calibrate_r3ddiff_all.py --checkpoint ${checkpoint} --output_dir ${output_dir} --max_queries ${MAX_QUERIES} --num_samples ${NUM_SAMPLES} --sample_steps ${SAMPLE_STEPS} ..."
  } > "${output_dir}/run_manifest.txt"

  ${PYTHON} -u tools/calibrate_r3ddiff_all.py \
    --checkpoint "${checkpoint}" \
    --output_dir "${output_dir}" \
    --max_queries "${MAX_QUERIES}" \
    --top_k 5 \
    --num_samples "${NUM_SAMPLES}" \
    --sample_steps "${SAMPLE_STEPS}" \
    --start_t 30 \
    --x0_clip 3 \
    --center_samples prior \
    --calibration_center sample_mean \
    --calibration_modes "${CALIBRATION_MODES}" \
    --select_metrics "${CALIBRATION_METRICS}" \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --sample_chunk_size "${SAMPLE_CHUNK_SIZE}" \
    --query_chunk_size "${QUERY_CHUNK_SIZE}" \
    --device cuda \
    "${part_cache_arg[@]}" \
    "$@"
}

for dataset in ${DATASETS}; do
  case "${dataset}" in
    Weather|weather)
      run_eval \
        Weather \
        "r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5/r3ddiff_v0.pt" \
        "${OUTPUT_ROOT}/weather_336_192_best_full" \
        --base_noise_scale 1.0 \
        --uncert_noise_scale 3.0 \
        --common_noise_sample 0.25 \
        --joint_uncert_weight 1.0 \
        --prior_shrink_mode global \
        --prior_shrink_tau 0.5 \
        --retrieval_bank_scale 1.0 \
        --scales "${SCALES}" \
        --sum_scales "${SUM_SCALES}" \
        --residual_scales "${RESIDUAL_SCALES}" \
        --gen_scales "${GEN_SCALES}" \
        --retrieval_scales "${RETRIEVAL_SCALES}"
      ;;
    ECL|Electricity|electricity)
      run_eval \
        ECL \
        "r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt" \
        "${OUTPUT_ROOT}/ECL_336_192_best_full" \
        --base_noise_scale 0.75 \
        --uncert_noise_scale 1.0 \
        --uncert_noise_power 2.0 \
        --common_noise_sample 0.0 \
        --joint_uncert_weight 1.0 \
        --shrink_alpha 1.5 \
        --prior_shrink_mode element_adaptive \
        --prior_shrink_tau 1.5 \
        --retrieval_bank_scale 1.5 \
        --scales "${SCALES}" \
        --sum_scales "${SUM_SCALES}" \
        --residual_scales "${RESIDUAL_SCALES}" \
        --gen_scales "${GEN_SCALES}" \
        --retrieval_scales "${RETRIEVAL_SCALES}"
      ;;
    *)
      echo "Unknown dataset ${dataset}" >&2
      exit 1
      ;;
  esac
done

if [ "${REFRESH_REPORTS}" = "1" ]; then
  ${PYTHON} tools/audit_r3ddiff_coverage.py --output r3ddiff_analysis/coverage_audit.json
  ${PYTHON} tools/summarize_r3ddiff_results.py --root r3ddiff_analysis --output r3ddiff_analysis/r3ddiff_results_summary.json --sort_by crps --top 30 > r3ddiff_analysis/r3ddiff_results_summary.tsv
  ${PYTHON} tools/make_r3ddiff_benchmark_report.py --root r3ddiff_analysis --coverage r3ddiff_analysis/coverage_audit.json --output r3ddiff_analysis/benchmark_report.md
fi
