#!/usr/bin/env bash

set -euo pipefail

CONFIRM_LONG_EVAL=${CONFIRM_LONG_EVAL:-0}
PYTHON=${PYTHON:-.venv/bin/python}
PHYSICAL_GPUS=${PHYSICAL_GPUS:-0,1,2,3}
DATA_PARALLEL_DEVICES=${DATA_PARALLEL_DEVICES:-0,1,2,3}
MAX_TEMP_C=${MAX_TEMP_C:-83}
MIN_FREE_MIB=${MIN_FREE_MIB:-1536}
MONITOR_INTERVAL=${MONITOR_INTERVAL:-5}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-16}
QUERY_CHUNK_SIZE=${QUERY_CHUNK_SIZE:-16}
SAMPLE_CHUNK_SIZE=${SAMPLE_CHUNK_SIZE:-100}

CHECKPOINT=r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt
VALIDATION_ROOT=r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full
OUTPUT_DIR=r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full
PART_CACHE_DIR=${OUTPUT_DIR}/sample_part_cache
SUM_SCALES="0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0"
RESIDUAL_SCALES="0.25 0.5 0.75 1.0 1.25 1.5 2.0"

if [ ! -x "${PYTHON}" ]; then
  echo "Python executable is missing: ${PYTHON}" >&2
  exit 1
fi
for path in \
  "${CHECKPOINT}" \
  "${VALIDATION_ROOT}/calibration_index.json" \
  "${VALIDATION_ROOT}/sum_decomp_crps/calibration_metrics.txt" \
  "${VALIDATION_ROOT}/sum_decomp_crps_sum/calibration_metrics.txt"; do
  if [ ! -f "${path}" ]; then
    echo "Required frozen artifact is missing: ${path}" >&2
    exit 1
  fi
done

"${PYTHON}" - "${VALIDATION_ROOT}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
index = json.loads((root / "calibration_index.json").read_text())
if len(index) != 2 or {row["metric"] for row in index} != {"crps", "crps_sum"}:
    raise SystemExit("frozen calibration index is incomplete")
for name in ("sum_decomp_crps", "sum_decomp_crps_sum"):
    text = (root / name / "calibration_metrics.txt").read_text()
    if "best_sum_scale: 3.0" not in text or "best_residual_scale: 0.25" not in text:
        raise SystemExit("unexpected frozen validation-selected scale in {}".format(name))
PY

echo "Frozen ECL-336-192 Stage B full-test"
echo "physical_gpus=${PHYSICAL_GPUS}"
echo "logical_data_parallel_devices=${DATA_PARALLEL_DEVICES}"
echo "queries=5069 samples=100 steps=20"
echo "query_chunk_size=${QUERY_CHUNK_SIZE} sample_chunk_size=${SAMPLE_CHUNK_SIZE}"
echo "thermal_stop_c=${MAX_TEMP_C} min_free_mib=${MIN_FREE_MIB}"
echo "validation_cache=${VALIDATION_ROOT}"
echo "output=${OUTPUT_DIR}"

if [ "${CONFIRM_LONG_EVAL}" != "1" ]; then
  echo "Dry run only. Set CONFIRM_LONG_EVAL=1 after explicit user confirmation."
  exit 0
fi

"${PYTHON}" tools/check_r3ddiff_workspace.py --require-artifacts
mkdir -p "${OUTPUT_DIR}" "${PART_CACHE_DIR}"

if [ ! -f "${OUTPUT_DIR}/run_manifest.txt" ]; then
  {
    echo "dataset=ECL"
    echo "evidence_class=paper_level_full_test"
    echo "checkpoint=${CHECKPOINT}"
    echo "checkpoint_sha256=$(sha256sum "${CHECKPOINT}" | awk '{print $1}')"
    echo "max_queries=0"
    echo "expected_test_queries=5069"
    echo "num_samples=100"
    echo "sample_steps=20"
    echo "seed=2021"
    echo "test_pair_seed=2023"
    echo "physical_gpus=${PHYSICAL_GPUS}"
    echo "logical_data_parallel_devices=${DATA_PARALLEL_DEVICES}"
    echo "eval_batch_size=${EVAL_BATCH_SIZE}"
    echo "query_chunk_size=${QUERY_CHUNK_SIZE}"
    echo "sample_chunk_size=${SAMPLE_CHUNK_SIZE}"
    echo "max_temp_c=${MAX_TEMP_C}"
    echo "min_free_mib=${MIN_FREE_MIB}"
    echo "calibration_selection=validation_only_q2048_frozen"
    echo "validation_cache_dir=${VALIDATION_ROOT}"
    echo "sum_scales=${SUM_SCALES}"
    echo "residual_scales=${RESIDUAL_SCALES}"
  } > "${OUTPUT_DIR}/run_manifest.txt"
fi

monitor_file=${OUTPUT_DIR}/gpu_monitor.tsv
printf 'timestamp\tindex\ttemp_c\tutil_pct\tused_mib\tfree_mib\tthermal_slowdown\n' >> "${monitor_file}"

generate_test() {
  CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}" "${PYTHON}" -u tools/calibrate_r3ddiff_all.py \
    --checkpoint "${CHECKPOINT}" \
    --output_dir "${OUTPUT_DIR}" \
    --max_queries 0 \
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
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --sample_chunk_size "${SAMPLE_CHUNK_SIZE}" \
    --query_chunk_size "${QUERY_CHUNK_SIZE}" \
    --sample_part_cache_dir "${PART_CACHE_DIR}" \
    --seed 2021 \
    --device cuda \
    --data_parallel_devices "${DATA_PARALLEL_DEVICES}" \
    --generate_only_split test \
    --parts_only
}

generate_test &
child_pid=$!
monitor_failed=0
while kill -0 "${child_pid}" 2>/dev/null; do
  snapshot=$(nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null) || {
    echo "NVML monitoring failed; stopping generation safely." >&2
    monitor_failed=1
    kill -TERM "${child_pid}" 2>/dev/null || true
    break
  }
  now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  while IFS=',' read -r idx temp util used free thermal; do
    idx=${idx// /}; temp=${temp// /}; util=${util// /}; used=${used// /}; free=${free// /}; thermal=${thermal# }
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${now}" "${idx}" "${temp}" "${util}" "${used}" "${free}" "${thermal}" >> "${monitor_file}"
    if [ "${temp}" -ge "${MAX_TEMP_C}" ] || [ "${free}" -lt "${MIN_FREE_MIB}" ] || [ "${thermal}" != "Not Active" ]; then
      echo "GPU safety stop: gpu=${idx} temp=${temp}C free=${free}MiB thermal=${thermal}" >&2
      monitor_failed=1
      kill -TERM "${child_pid}" 2>/dev/null || true
    fi
  done <<< "${snapshot}"
  [ "${monitor_failed}" = "0" ] || break
  sleep "${MONITOR_INTERVAL}"
done
set +e
wait "${child_pid}"
child_rc=$?
set -e
if [ "${monitor_failed}" != "0" ]; then
  exit 86
fi
if [ "${child_rc}" != "0" ]; then
  exit "${child_rc}"
fi

parts=$(find "${PART_CACHE_DIR}/test_sample_parts" -maxdepth 1 -type f -name 'part_*.npz' | wc -l)
rows=$("${PYTHON}" - "${PART_CACHE_DIR}/test_sample_parts" <<'PY'
import pathlib
import sys
import zipfile
import numpy.lib.format as fmt

rows = 0
for path in sorted(pathlib.Path(sys.argv[1]).glob("part_*.npz")):
    with zipfile.ZipFile(path) as archive:
        with archive.open("samples.npy") as member:
            version = fmt.read_magic(member)
            shape = fmt._read_array_header(member, version)[0]
    if shape[1:] != (100, 192, 321):
        raise SystemExit("unexpected samples shape {} in {}".format(shape, path))
    rows += shape[0]
print(rows)
PY
)
if [ "${rows}" != "5069" ]; then
  echo "Generation ended with ${parts} parts / ${rows} rows; rerun to resume." >&2
  exit 1
fi

"${PYTHON}" -u tools/score_cached_r3ddiff_samples.py \
  --cache_dir "${OUTPUT_DIR}" \
  --validation_cache_dir "${VALIDATION_ROOT}" \
  --test_cache_dir "${OUTPUT_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --sum_scales "${SUM_SCALES}" \
  --residual_scales "${RESIDUAL_SCALES}" \
  --select_metrics "crps crps_sum" \
  --chunk_size 8 \
  --force_parts

echo "ECL-336-192 Stage B full-test sampling and scoring completed."
