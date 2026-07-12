#!/usr/bin/env bash

set -euo pipefail

MODE=${MODE:-q2048}
CONFIRM_LONG_EVAL=${CONFIRM_LONG_EVAL:-0}
GPU=${GPU:-1}
PYTHON=${PYTHON:-.venv/bin/python}

case "${MODE}" in
  q2048)
    MAX_QUERIES=2048
    OUTPUT_ROOT=r3ddiff_analysis/frozen_eval_192_q2048
    ;;
  full)
    MAX_QUERIES=0
    OUTPUT_ROOT=r3ddiff_analysis/formal_eval_192_full
    ;;
  *)
    echo "MODE must be q2048 or full, got: ${MODE}" >&2
    exit 2
    ;;
esac

CHECKPOINT=r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt

if [ ! -x "${PYTHON}" ]; then
  echo "Python executable is missing: ${PYTHON}" >&2
  exit 1
fi
if [ ! -f "${CHECKPOINT}" ]; then
  echo "Frozen checkpoint is missing: ${CHECKPOINT}" >&2
  exit 1
fi

echo "Frozen ECL-336-192 evaluation"
echo "mode=${MODE}"
echo "max_queries=${MAX_QUERIES}"
echo "output_root=${OUTPUT_ROOT}"
echo "checkpoint=${CHECKPOINT}"
echo "num_samples=100"
echo "sample_steps=20"
echo "residual_scales=0.25 0.5 0.75 1.0 1.25 1.5 2.0"

if [ "${CONFIRM_LONG_EVAL}" != "1" ]; then
  echo "Dry run only. Set CONFIRM_LONG_EVAL=1 after user confirmation to launch the long GPU evaluation."
  exit 0
fi

nvidia-smi

GPU="${GPU}" \
PYTHON="${PYTHON}" \
DATASETS=ECL \
MAX_QUERIES="${MAX_QUERIES}" \
NUM_SAMPLES=100 \
SAMPLE_STEPS=20 \
EVAL_BATCH_SIZE=16 \
SAMPLE_CHUNK_SIZE=1 \
QUERY_CHUNK_SIZE=1 \
OUTPUT_ROOT="${OUTPUT_ROOT}" \
REFRESH_REPORTS=0 \
ENABLE_PART_CACHE=1 \
SCALES="0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.35 1.5 1.75 2.0" \
SUM_SCALES="0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0" \
RESIDUAL_SCALES="0.25 0.5 0.75 1.0 1.25 1.5 2.0" \
GEN_SCALES="0.0 0.5 0.75 1.0 1.25 1.5" \
RETRIEVAL_SCALES="0.0 0.25 0.5 0.75 1.0 1.5 2.0" \
CALIBRATION_MODES=sum_decomp \
CALIBRATION_METRICS="crps crps_sum" \
bash scripts/r3ddiff/eval_best_192_full_budget.sh
