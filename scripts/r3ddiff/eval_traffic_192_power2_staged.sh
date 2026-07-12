#!/usr/bin/env bash

set -euo pipefail

STAGE=${STAGE:-q64}
CONFIRM_LONG_EVAL=${CONFIRM_LONG_EVAL:-0}
GPU=${GPU:-1}
PYTHON=${PYTHON:-.venv/bin/python}
CHECKPOINT=r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10/r3ddiff_v0.pt
CHECKPOINT_METRICS=r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10/metrics.json

case "${STAGE}" in
  q64)
    MAX_QUERIES=64
    NUM_SAMPLES=4
    SAMPLE_STEPS=4
    ;;
  q128)
    MAX_QUERIES=128
    NUM_SAMPLES=8
    SAMPLE_STEPS=8
    ;;
  q512)
    MAX_QUERIES=512
    NUM_SAMPLES=100
    SAMPLE_STEPS=20
    ;;
  *)
    echo "STAGE must be q64, q128, or q512, got: ${STAGE}" >&2
    exit 2
    ;;
esac

OUTPUT_DIR="r3ddiff_analysis/traffic_336_192_element_adaptive_power2_${STAGE}_s${NUM_SAMPLES}_frozen"

if [ ! -x "${PYTHON}" ]; then
  echo "Python executable is missing: ${PYTHON}" >&2
  exit 1
fi
if [ ! -f "${CHECKPOINT}" ]; then
  echo "Frozen checkpoint is missing: ${CHECKPOINT}" >&2
  exit 1
fi
"${PYTHON}" - "${CHECKPOINT_METRICS}" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    common_head_scale = float(json.load(handle)["common_head_scale"])
if common_head_scale != 0.5:
    raise SystemExit("Frozen checkpoint common_head_scale must be 0.5, got {}".format(common_head_scale))
PY

echo "Frozen Traffic-336-192 power-2 evaluation"
echo "stage=${STAGE}"
echo "max_queries=${MAX_QUERIES}"
echo "num_samples=${NUM_SAMPLES}"
echo "sample_steps=${SAMPLE_STEPS}"
echo "output_dir=${OUTPUT_DIR}"
echo "checkpoint=${CHECKPOINT}"

if [ "${CONFIRM_LONG_EVAL}" != "1" ]; then
  echo "Dry run only. Set CONFIRM_LONG_EVAL=1 after user confirmation to launch GPU evaluation."
  exit 0
fi

nvidia-smi
mkdir -p "${OUTPUT_DIR}"

{
  echo "stage=${STAGE}"
  echo "checkpoint=${CHECKPOINT}"
  echo "max_queries=${MAX_QUERIES}"
  echo "num_samples=${NUM_SAMPLES}"
  echo "sample_steps=${SAMPLE_STEPS}"
  echo "gpu=${GPU}"
  echo "prior_shrink_mode=element_adaptive"
  echo "shrink_alpha=1.5"
  echo "prior_shrink_tau=1.5"
  echo "base_noise_scale=0.75"
  echo "uncert_noise_scale=1.0"
  echo "uncert_noise_power=2.0"
  echo "common_noise_sample=0.0"
  echo "joint_uncert_weight=1.0"
  echo "common_head_scale=0.5"
  echo "retrieval_bank_scale=1.5"
  echo "sum_scales=0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0"
  echo "residual_scales=0.25 0.5 0.75 1.0 1.25 1.5 2.0"
} > "${OUTPUT_DIR}/run_manifest.txt"

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" -u tools/calibrate_r3ddiff_all.py \
  --checkpoint "${CHECKPOINT}" \
  --output_dir "${OUTPUT_DIR}" \
  --max_queries "${MAX_QUERIES}" \
  --top_k 5 \
  --num_samples "${NUM_SAMPLES}" \
  --sample_steps "${SAMPLE_STEPS}" \
  --start_t 30 \
  --x0_clip 3 \
  --center_samples prior \
  --calibration_center sample_mean \
  --calibration_modes sum_decomp \
  --select_metrics crps crps_sum \
  --eval_batch_size 1 \
  --sample_chunk_size 1 \
  --query_chunk_size 1 \
  --sample_part_cache_dir "${OUTPUT_DIR}/sample_part_cache" \
  --device cuda \
  --base_noise_scale 0.75 \
  --uncert_noise_scale 1.0 \
  --uncert_noise_power 2.0 \
  --common_noise_sample 0.0 \
  --joint_uncert_weight 1.0 \
  --shrink_alpha 1.5 \
  --prior_shrink_mode element_adaptive \
  --prior_shrink_tau 1.5 \
  --retrieval_bank_scale 1.5 \
  --sum_scales 0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0 \
  --residual_scales 0.25 0.5 0.75 1.0 1.25 1.5 2.0 \
  --gen_scales 0.0 0.5 0.75 1.0 1.25 1.5 \
  --retrieval_scales 0.0 0.25 0.5 0.75 1.0 1.5 2.0
