#!/usr/bin/env bash

set -euo pipefail

CONFIRM_LONG_EVAL=${CONFIRM_LONG_EVAL:-0}
GPU=${GPU:-1}
PYTHON=${PYTHON:-.venv/bin/python}

CHECKPOINT=r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_no_retrieval/r3ddiff_v0.pt
MEMORY_DIR=r3ddiff_memory/long_term_forecast_ECL_336_192_PatchTST_R3DStrongBackbone
OUTPUT_DIR=r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_no_retrieval
PART_CACHE_DIR=${OUTPUT_DIR}/sample_part_cache
FULL_REFERENCE_DIR=r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full

MAX_QUERIES=2048
NUM_SAMPLES=100
SAMPLE_STEPS=20
EVAL_BATCH_SIZE=16
SAMPLE_CHUNK_SIZE=10
QUERY_CHUNK_SIZE=1
SEED=2021
SUM_SCALES="0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0"
RESIDUAL_SCALES="0.25 0.5 0.75 1.0 1.25 1.5 2.0"

if [ ! -x "${PYTHON}" ]; then
  echo "Python executable is missing: ${PYTHON}" >&2
  exit 1
fi
if [ ! -f "${CHECKPOINT}" ]; then
  echo "Frozen No-Retrieval checkpoint is missing: ${CHECKPOINT}" >&2
  exit 1
fi
for split in train val test; do
  if [ ! -f "${MEMORY_DIR}/${split}.npz" ]; then
    echo "Required memory split is missing: ${MEMORY_DIR}/${split}.npz" >&2
    exit 1
  fi
done
if [ ! -f "${FULL_REFERENCE_DIR}/calibration_index.json" ]; then
  echo "Completed Full R3D q2048 reference is missing: ${FULL_REFERENCE_DIR}/calibration_index.json" >&2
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

validate_existing_parts() {
  local split=$1
  local part_dir="${PART_CACHE_DIR}/${split}_sample_parts"
  "${PYTHON}" - "${part_dir}" "${MAX_QUERIES}" "${NUM_SAMPLES}" "${SAMPLE_CHUNK_SIZE}" <<'PY'
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from numpy.lib import format as npformat

part_dir = Path(sys.argv[1])
expected_parts = int(sys.argv[2])
num_samples = int(sys.argv[3])
sample_chunk_size = int(sys.argv[4])
if not part_dir.exists():
    print(f"validated 0/{expected_parts} existing parts: {part_dir}")
    raise SystemExit(0)

paths = sorted(part_dir.glob("part_*.npz"))
indices = []
for path in paths:
    match = re.fullmatch(r"part_(\d{5})\.npz", path.name)
    if not match:
        raise SystemExit(f"unexpected part filename: {path}")
    index = int(match.group(1))
    if index >= expected_parts:
        raise SystemExit(f"out-of-range part file: {path}")
    indices.append(index)
if indices != list(range(len(indices))):
    raise SystemExit(f"part cache is not a continuous prefix: {part_dir}")

def array_shape(archive, member):
    with archive.open(member) as handle:
        version = npformat.read_magic(handle)
        shape, _fortran, _dtype = npformat._read_array_header(handle, version)
        return tuple(shape)

for path in paths:
    with zipfile.ZipFile(path) as archive:
        expected_members = {"samples.npy", "target.npy", "mu.npy", "prior_y.npy", "sample_chunk_size.npy"}
        if not expected_members.issubset(archive.namelist()):
            raise SystemExit(f"incomplete sample part: {path}")
        if array_shape(archive, "samples.npy") != (1, num_samples, 192, 321):
            raise SystemExit(f"unexpected samples shape: {path}")
        for member in ("target.npy", "mu.npy", "prior_y.npy"):
            if array_shape(archive, member) != (1, 192, 321):
                raise SystemExit(f"unexpected {member} shape: {path}")
    with np.load(path, allow_pickle=False) as loaded:
        if int(loaded["sample_chunk_size"].item()) != sample_chunk_size:
            raise SystemExit(f"sample chunk mismatch: {path}")
print(f"validated {len(paths)}/{expected_parts} existing parts: {part_dir}")
PY
}

echo "Matched ECL-336-192 q2048 No-Retrieval evaluation"
echo "checkpoint=${CHECKPOINT}"
echo "memory_dir=${MEMORY_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "gpu=${GPU}"
echo "max_queries=${MAX_QUERIES}"
echo "num_samples=${NUM_SAMPLES}"
echo "sample_steps=${SAMPLE_STEPS}"
echo "sample_chunk_size=${SAMPLE_CHUNK_SIZE}"
echo "query_chunk_size=${QUERY_CHUNK_SIZE}"
echo "seed=${SEED} (val pair seed 2022; test pair seed 2023)"
echo "sum_scales=${SUM_SCALES}"
echo "residual_scales=${RESIDUAL_SCALES}"
echo "evidence_class=fixed_query"
echo "validation_parts=$(count_parts "${PART_CACHE_DIR}/val_sample_parts")/${MAX_QUERIES}"
echo "test_parts=$(count_parts "${PART_CACHE_DIR}/test_sample_parts")/${MAX_QUERIES}"

validate_existing_parts val
validate_existing_parts test

if [ "${CONFIRM_LONG_EVAL}" != "1" ]; then
  echo "Dry run only. Set CONFIRM_LONG_EVAL=1 after explicit user confirmation."
  exit 0
fi

"${PYTHON}" tools/check_r3ddiff_workspace.py --require-artifacts
nvidia-smi

mkdir -p "${OUTPUT_DIR}"
if [ ! -f "${OUTPUT_DIR}/run_manifest.txt" ]; then
  {
    echo "dataset=ECL"
    echo "model=no_retrieval_residual_diffusion"
    echo "checkpoint=${CHECKPOINT}"
    echo "memory_dir=${MEMORY_DIR}"
    echo "max_queries=${MAX_QUERIES}"
    echo "num_samples=${NUM_SAMPLES}"
    echo "sample_steps=${SAMPLE_STEPS}"
    echo "eval_batch_size=${EVAL_BATCH_SIZE}"
    echo "sample_chunk_size=${SAMPLE_CHUNK_SIZE}"
    echo "query_chunk_size=${QUERY_CHUNK_SIZE}"
    echo "seed=${SEED}"
    echo "val_pair_seed=2022"
    echo "test_pair_seed=2023"
    echo "sum_scales=${SUM_SCALES}"
    echo "residual_scales=${RESIDUAL_SCALES}"
    echo "calibration_metrics=crps crps_sum"
    echo "calibration_selection=validation_only"
    echo "evidence_class=fixed_query"
  } > "${OUTPUT_DIR}/run_manifest.txt"
fi

generate_split() {
  local split=$1
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" -u tools/calibrate_r3ddiff_all.py \
    --checkpoint "${CHECKPOINT}" \
    --output_dir "${OUTPUT_DIR}" \
    --max_queries "${MAX_QUERIES}" \
    --top_k 5 \
    --num_samples "${NUM_SAMPLES}" \
    --sample_steps "${SAMPLE_STEPS}" \
    --start_t 30 \
    --x0_clip 3 \
    --base_noise_scale 1.0 \
    --uncert_noise_scale 3.0 \
    --uncert_noise_power 1.0 \
    --common_noise_sample 0.0 \
    --joint_uncert_weight 0.0 \
    --center_samples zero \
    --calibration_center sample_mean \
    --prior_mode zero \
    --shrink_alpha 0 \
    --prior_shrink_mode global \
    --prior_shrink_tau 0.5 \
    --softmax_temperature 0.15 \
    --retrieval_bank_scale 0 \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --sample_chunk_size "${SAMPLE_CHUNK_SIZE}" \
    --query_chunk_size "${QUERY_CHUNK_SIZE}" \
    --sample_part_cache_dir "${PART_CACHE_DIR}" \
    --seed "${SEED}" \
    --device cuda \
    --generate_only_split "${split}" \
    --parts_only
  validate_existing_parts "${split}"
  local completed
  completed=$(count_parts "${PART_CACHE_DIR}/${split}_sample_parts")
  if [ "${completed}" != "${MAX_QUERIES}" ]; then
    echo "${split} generation ended with ${completed}/${MAX_QUERIES} parts; rerun this script to resume." >&2
    exit 1
  fi
}

generate_split val
generate_split test

"${PYTHON}" -u tools/score_cached_r3ddiff_samples.py \
  --cache_dir "${OUTPUT_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --sum_scales "${SUM_SCALES}" \
  --residual_scales "${RESIDUAL_SCALES}" \
  --select_metrics "crps crps_sum" \
  --chunk_size 8 \
  --force_parts

echo "Matched q2048 No-Retrieval sampling and scoring completed."
