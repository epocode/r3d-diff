#!/usr/bin/env bash

set -euo pipefail
umask 077

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${REPO_ROOT}"
RUNNER_PID=${BASHPID}

MODE=${MODE:-dry-run}
RUN_ID=${RUN_ID:-}
ATTEMPT_ID=${ATTEMPT_ID:-${RUN_ID}}
PYTHON=${PYTHON:-.venv/bin/python}
PHYSICAL_GPUS=${PHYSICAL_GPUS:-0,1,2,3}
OUTPUT_ROOT=${OUTPUT_ROOT:-r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_raw_test/seed_2021/${RUN_ID:-RUN_ID_REQUIRED}}

CHECKPOINT=r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T231750Z/training/trainer/best.pt
TRAINING_CACHE_DIR=r3ddiff_analysis/traffic_standard_benchmark/compact_cache_full_v1
MEMORY_DIR=r3ddiff_memory/long_term_forecast_traffic_336_192_PatchTST_R3DStrongBackbone
RAW_CONTRACT=r3ddiff_analysis/traffic_no_retrieval_raw_evaluation_contract_v1.json
TEST_PROTOCOL=r3ddiff_analysis/traffic_no_retrieval_raw_test_protocol_v1.json
SAMPLER=tools/sample_r3ddiff_compact_test.py
SCORER=tools/score_r3ddiff_frozen_test.py

EXPECTED_CHECKPOINT_SHA256=3d19a48ebf6e15ae1600050cae824dd2250dcab4e824933d3b9d054092637003
EXPECTED_MODEL_SHA256=b674ea53e0145a81fc4a748194c78ca978b7876c391fcb849e9dad28fe0d754d
EXPECTED_TRAINING_CACHE_IDENTITY=6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43
EXPECTED_TRAINING_CACHE_MANIFEST_SHA256=cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73
EXPECTED_TRAIN_SHA256=c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650
EXPECTED_TRAIN_SIZE=33438091819
EXPECTED_TEST_SIZE=9444728787
EXPECTED_TRAIN_ZIP_IDENTITY=45fac26e51bdeac03a3deed05a97f695330cc4d5fdef8cbc1b3c7e82d437530f
EXPECTED_TEST_ZIP_IDENTITY=534895be59ab163aa513c84059b67bffb105b59c331d6ee3de46fad27740e7fe
EXPECTED_RAW_CONTRACT_SHA256=5055e561e6065b9c46be1c98b0f11ddf38af51ea118f5595709f46cac124c44b
EXPECTED_TEST_PROTOCOL_SHA256=ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c
EXPECTED_TEST_CACHE_BUILDER_SHA256=5f90472177b374049b4ab539d44b7a622aa8f0373ea978fc2990e8e7aed12d1a
EXPECTED_SAMPLER_SHA256=a229c2a5aa0423918dde67f65e93488e532cd84c7c1f08de4bc5e450b34169c7
EXPECTED_SCORER_SHA256=79bf34b8ace69405e8b85e81b61bc79211c3b7db67d5ea6505dc1aabb27f501f

MAX_WALL_SECONDS=86400
MAX_OUTPUT_GIB=240
MIN_START_HOST_GIB=200
MIN_RUNTIME_HOST_GIB=64
MIN_START_DISK_GIB=320
MIN_RUNTIME_DISK_GIB=64
MAX_TEMP_C=83
MONITOR_INTERVAL=5

die() { echo "ERROR: $*" >&2; exit 1; }

sample_command() {
  printf 'env PYTHONPATH=%q CUDA_VISIBLE_DEVICES=%q CUBLAS_WORKSPACE_CONFIG=%q PYTHONHASHSEED=2021 %q -u %q' \
    "${REPO_ROOT}" "${PHYSICAL_GPUS}" ':4096:8' "${PYTHON}" "${SAMPLER}"
  printf ' %q' \
    --checkpoint "${CHECKPOINT}" --training_cache_dir "${TRAINING_CACHE_DIR}" \
    --memory_dir "${MEMORY_DIR}" --output_dir "${OUTPUT_ROOT}" \
    --validation_selection "${RAW_CONTRACT}" \
    --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" \
    --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
    --expected_prior_mode zero --expected_shrink_alpha 0.0 --expected_joint_uncert_weight 0.0 \
    --expected_training_cache_identity "${EXPECTED_TRAINING_CACHE_IDENTITY}" \
    --expected_training_cache_manifest_sha256 "${EXPECTED_TRAINING_CACHE_MANIFEST_SHA256}" \
    --expected_train_sha256 "${EXPECTED_TRAIN_SHA256}" --expected_train_size "${EXPECTED_TRAIN_SIZE}" \
    --expected_test_size "${EXPECTED_TEST_SIZE}" --expected_train_zip_identity "${EXPECTED_TRAIN_ZIP_IDENTITY}" \
    --expected_test_zip_identity "${EXPECTED_TEST_ZIP_IDENTITY}" \
    --expected_validation_selection_sha256 "${EXPECTED_RAW_CONTRACT_SHA256}" \
    --expected_validation_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
    --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" --expected_test_queries 3317 \
    --num_samples 100 --sample_steps 20 --query_chunk_size 4 --test_cache_shard_size 128 --seed 2021 \
    --dataset Traffic --sample_schema traffic_no_retrieval_raw_test_samples_v1 \
    --evidence_class single_seed_protocol_matched_standard_test_evidence \
    --selection_schema traffic_no_retrieval_raw_evaluation_contract_v1 --selected_power 1.0 \
    --crps_sum_scale 1.0 --crps_residual_scale 1.0 \
    --crps_sum_metric_sum_scale 1.0 --crps_sum_metric_residual_scale 1.0 \
    --historically_test_exposed 1 --prospective_untouched 0 --paper_level_eligible 1 \
    --async_part_writes --uncompressed_parts
  printf '\n'
}

score_command() {
  printf 'env PYTHONPATH=%q %q -u %q' "${REPO_ROOT}" "${PYTHON}" "${SCORER}"
  printf ' %q' \
    --sample_root "${OUTPUT_ROOT}" --validation_selection "${RAW_CONTRACT}" \
    --expected_validation_selection_sha256 "${EXPECTED_RAW_CONTRACT_SHA256}" \
    --expected_validation_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
    --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
    --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" \
    --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" --expected_test_queries 3317 \
    --expected_num_samples 100 --query_chunk_size 4 --dataset Traffic \
    --sample_schema traffic_no_retrieval_raw_test_samples_v1 \
    --result_schema traffic_no_retrieval_raw_test_metrics_v1 \
    --evidence_class single_seed_protocol_matched_standard_test_evidence \
    --selection_schema traffic_no_retrieval_raw_evaluation_contract_v1 --selected_power 1.0 \
    --crps_sum_scale 1.0 --crps_residual_scale 1.0 \
    --crps_sum_metric_sum_scale 1.0 --crps_sum_metric_residual_scale 1.0 \
    --historically_test_exposed 1 --prospective_untouched 0 --paper_level_eligible 1
  printf '\n'
}

if [ "${MODE}" = dry-run ]; then
  echo "Traffic-336-192 latest-flow No-Retrieval direct raw-test runner"
  echo "Dry run only. No output was created and Traffic test was not opened."
  echo "checkpoint_sha256=${EXPECTED_CHECKPOINT_SHA256} model_sha256=${EXPECTED_MODEL_SHA256}"
  echo "raw_scales=1.0,1.0 validation_selection=disabled samples=100 steps=20 queries=3317 parts=830 seed=2021"
  echo "resources=4xRTX2080Ti expected=14-17h/208-220GiB hard=24h/240GiB no_CPU_fallback"
  echo "recovery=one canonical root; immutable parts; same-root resume with a new ATTEMPT_ID"
  echo "protocol_sha256=${EXPECTED_TEST_PROTOCOL_SHA256}"
  sample_command
  score_command
  exit 0
fi
[ "${MODE}" = full ] || die "MODE must be dry-run or full"

[ "${CONFIRM_LONG_TRAFFIC_RAW_TEST:-0}" = 1 ] || die "full mode requires CONFIRM_LONG_TRAFFIC_RAW_TEST=1"
[ "${ACK_DIRECT_RAW_NO_CALIBRATION:-0}" = 1 ] || die "full mode requires ACK_DIRECT_RAW_NO_CALIBRATION=1"
[ "${ACK_HISTORICALLY_TEST_EXPOSED:-0}" = 1 ] || die "full mode requires ACK_HISTORICALLY_TEST_EXPOSED=1"
[ "${ACK_RESOURCE_BUDGET:-}" = 24H_240G ] || die "full mode requires ACK_RESOURCE_BUDGET=24H_240G"
[ "${ACK_PROTOCOL_SHA256:-}" = "${EXPECTED_TEST_PROTOCOL_SHA256}" ] || die "raw-test protocol acknowledgement differs"
[ "${PHYSICAL_GPUS}" = 0,1,2,3 ] || die "physical GPUs are frozen to 0,1,2,3"
[ -x "${PYTHON}" ] || die "Python executable is missing: ${PYTHON}"

for value in "${RUN_ID}" "${ATTEMPT_ID}"; do
  "${PYTHON}" - "${value}" <<'PY'
import datetime, sys
value = sys.argv[1]
parsed = datetime.datetime.strptime(value, "%Y%m%dT%H%M%SZ")
if parsed.strftime("%Y%m%dT%H%M%SZ") != value:
    raise SystemExit("invalid strict UTC identifier")
PY
done

for path in "${CHECKPOINT}" "${TRAINING_CACHE_DIR}/manifest.json" "${MEMORY_DIR}/train.npz" \
  "${MEMORY_DIR}/test.npz" "${RAW_CONTRACT}" "${TEST_PROTOCOL}" "${SAMPLER}" "${SCORER}"; do
  [ -f "${path}" ] || die "required artifact is missing: ${path}"
done
[ "$(sha256sum "${CHECKPOINT}" | awk '{print $1}')" = "${EXPECTED_CHECKPOINT_SHA256}" ] || die "checkpoint SHA256 differs"
[ "$(sha256sum "${TRAINING_CACHE_DIR}/manifest.json" | awk '{print $1}')" = "${EXPECTED_TRAINING_CACHE_MANIFEST_SHA256}" ] || die "training cache manifest differs"
[ "$(sha256sum "${RAW_CONTRACT}" | awk '{print $1}')" = "${EXPECTED_RAW_CONTRACT_SHA256}" ] || die "raw evaluation contract differs"
[ "$(sha256sum "${TEST_PROTOCOL}" | awk '{print $1}')" = "${EXPECTED_TEST_PROTOCOL_SHA256}" ] || die "raw-test protocol differs"
[ "$(sha256sum tools/r3ddiff_compact_test_cache.py | awk '{print $1}')" = "${EXPECTED_TEST_CACHE_BUILDER_SHA256}" ] || die "test cache builder differs"
[ "$(sha256sum "${SAMPLER}" | awk '{print $1}')" = "${EXPECTED_SAMPLER_SHA256}" ] || die "test sampler differs"
[ "$(sha256sum "${SCORER}" | awk '{print $1}')" = "${EXPECTED_SCORER_SHA256}" ] || die "test scorer differs"
[ -z "$(git status --porcelain)" ] || die "worktree must be clean"
"${PYTHON}" tools/check_r3ddiff_workspace.py --require-artifacts
"${PYTHON}" - "${CHECKPOINT}" "${EXPECTED_MODEL_SHA256}" <<'PY'
import sys, torch
value = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
args = value["args"]
if value.get("model_sha256") != sys.argv[2]:
    raise SystemExit("model SHA256 differs")
if (args.get("dataset"), args.get("seq_len"), args.get("pred_len"), args.get("seed")) != ("Traffic", 336, 192, 2021):
    raise SystemExit("checkpoint data or seed identity differs")
if (args.get("prior_mode"), float(args.get("shrink_alpha", -1)), float(args.get("joint_uncert_weight", -1))) != ("zero", 0.0, 0.0):
    raise SystemExit("checkpoint is not the frozen No-Retrieval variant")
PY

start_mem=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
start_disk=$(df -Pk . | awk 'NR==2 {print $4}')
[ "${start_mem}" -ge $((MIN_START_HOST_GIB*1024*1024)) ] || die "start MemAvailable is below 200 GiB"
[ "${start_disk}" -ge $((MIN_START_DISK_GIB*1024*1024)) ] || die "start disk free is below 320 GiB"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ] || die "GPU compute process already exists"
mapfile -t gpu_rows < <(nvidia-smi --query-gpu=index,name,temperature.gpu,memory.used,utilization.gpu,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits)
[ "${#gpu_rows[@]}" -eq 4 ] || die "expected four GPUs"
for row in "${gpu_rows[@]}"; do
  IFS=',' read -r index name temp used util slow <<<"${row}"
  name=$(echo "${name}"|xargs); temp=$(echo "${temp}"|xargs); used=$(echo "${used}"|xargs)
  util=$(echo "${util}"|xargs); slow=$(echo "${slow}"|xargs)
  [ "${name}" = "NVIDIA GeForce RTX 2080 Ti" ] || die "unexpected GPU ${index}: ${name}"
  [ "${temp}" -lt 45 ] && [ "${used}" -le 256 ] && [ "${util}" -le 5 ] || die "GPU ${index} is not idle/cool"
  [ "${slow}" = "Not Active" ] || die "GPU ${index} thermal slowdown is active"
done
env CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}" "${PYTHON}" - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
    raise SystemExit("four CUDA devices unavailable; refusing CPU fallback")
for index in range(4):
    if torch.cuda.get_device_properties(index).name != "NVIDIA GeForce RTX 2080 Ti":
        raise SystemExit("unexpected CUDA device identity")
PY

case "${OUTPUT_ROOT}" in ""|/|"${REPO_ROOT}") die "unsafe OUTPUT_ROOT" ;; esac
mkdir -p "$(dirname "${OUTPUT_ROOT}")"
if [ -e "${OUTPUT_ROOT}" ]; then
  [ -f "${OUTPUT_ROOT}/runner_manifest.txt" ] || die "existing output lacks immutable runner manifest"
  MANIFEST_GIT_HEAD=$(awk -F= '$1 == "git_head" {print $2}' "${OUTPUT_ROOT}/runner_manifest.txt")
else
  mkdir "${OUTPUT_ROOT}"
  MANIFEST_GIT_HEAD=$(git rev-parse HEAD)
fi
exec 9>>r3ddiff_analysis/traffic_standard_benchmark/.four_gpu.lock
flock -n 9 || die "four-GPU experiment lock is busy"
exec 8>>"${OUTPUT_ROOT}/.runner.lock"
flock -n 8 || die "output runner lock is busy"

LOG=${OUTPUT_ROOT}/raw_test_${ATTEMPT_ID}.log
PID_FILE=${OUTPUT_ROOT}/raw_test_${ATTEMPT_ID}.pid
STATUS=${OUTPUT_ROOT}/raw_test_${ATTEMPT_ID}.status
MONITOR=${OUTPUT_ROOT}/gpu_monitor_${ATTEMPT_ID}.tsv
MANIFEST=${OUTPUT_ROOT}/runner_manifest.txt
COMPLETE=${OUTPUT_ROOT}/COMPLETE
for path in "${LOG}" "${PID_FILE}" "${STATUS}" "${MONITOR}"; do
  [ ! -e "${path}" ] || die "attempt-specific artifact already exists: ${path}"
done
manifest_value=$(printf '%s\n' \
  "schema=traffic_no_retrieval_raw_test_runner_v1" "run_id=${RUN_ID}" \
  "output_root=$(realpath "${OUTPUT_ROOT}")" "git_head=${MANIFEST_GIT_HEAD}" \
  "protocol_sha256=${EXPECTED_TEST_PROTOCOL_SHA256}" "raw_contract_sha256=${EXPECTED_RAW_CONTRACT_SHA256}" \
  "checkpoint_sha256=${EXPECTED_CHECKPOINT_SHA256}" "model_sha256=${EXPECTED_MODEL_SHA256}" \
  "training_cache_identity=${EXPECTED_TRAINING_CACHE_IDENTITY}" \
  "test_queries=3317" "num_samples=100" "sample_steps=20" "expected_parts=830" "seed=2021" \
  "validation_selection=disabled" "raw_scales=1.0,1.0" "selected_power=1.0" \
  "evidence_class=single_seed_protocol_matched_standard_test_evidence" \
  "historically_test_exposed=1" "prospective_untouched=0" "paper_level_eligible=1" \
  "physical_gpus=${PHYSICAL_GPUS}" "max_wall_seconds=${MAX_WALL_SECONDS}" \
  "max_output_gib=${MAX_OUTPUT_GIB}" "max_temp_c=${MAX_TEMP_C}" \
  "sampler_sha256=${EXPECTED_SAMPLER_SHA256}" "scorer_sha256=${EXPECTED_SCORER_SHA256}" \
  "test_cache_builder_sha256=${EXPECTED_TEST_CACHE_BUILDER_SHA256}")
if [ -f "${MANIFEST}" ]; then
  [ "$(cat "${MANIFEST}")" = "${manifest_value}" ] || die "immutable runner manifest differs"
else
  ( set -o noclobber; printf '%s\n' "${manifest_value}" >"${MANIFEST}" )
fi
( set -o noclobber; printf '%s\n' "${RUNNER_PID}" >"${PID_FILE}" )
printf 'timestamp\tphase\tchild_pid\tindex\ttemp_c\tutil_pct\tused_mib\tfree_mib\tthermal_slowdown\tmem_available_kib\tdisk_free_kib\toutput_kib\telapsed_seconds\n' >"${MONITOR}"
started_epoch=$(stat -c %Y "${MANIFEST}")
child_pid=
phase=initializing
finalized=0

finalize_failure() {
  local rc=$?
  if [ -n "${child_pid}" ] && kill -0 "${child_pid}" 2>/dev/null; then kill -TERM "${child_pid}" 2>/dev/null || true; fi
  if [ "${finalized}" -eq 0 ]; then
    local tmp=${STATUS}.tmp.${RUNNER_PID}
    printf 'run_id=%s\nattempt_id=%s\npid=%s\nexit_code=%s\nreason=failed_closed\nphase=%s\nended_at=%s\nlog=%s\nmonitor=%s\n' \
      "${RUN_ID}" "${ATTEMPT_ID}" "${RUNNER_PID}" "${rc}" "${phase}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp}" || true
    mv "${tmp}" "${STATUS}" 2>/dev/null || true
  fi
}
trap 'exit 143' TERM INT HUP
trap finalize_failure EXIT
exec > >(tee -a "${LOG}") 2>&1

measure_output_kib() {
  local value
  for _attempt in 1 2 3 4 5; do
    value=$(du -sk --exclude='*.tmp.*' "${OUTPUT_ROOT}" 2>/dev/null | awk '{print $1}' || true)
    if [[ "${value}" =~ ^[0-9]+$ ]]; then printf '%s\n' "${value}"; return 0; fi
    sleep 1
  done
  return 1
}

run_guarded() {
  phase=$1
  shift
  "$@" &
  child_pid=$!
  local bad=0
  while kill -0 "${child_pid}" 2>/dev/null; do
    local now mem disk output elapsed rows gpu_count
    now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    mem=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
    disk=$(df -Pk "${OUTPUT_ROOT}" | awk 'NR==2 {print $4}')
    output=$(measure_output_kib) || output=-1
    elapsed=$(( $(date -u +%s) - started_epoch ))
    bad=0
    [[ "${mem}:${disk}:${output}:${elapsed}" =~ ^[0-9]+:[0-9]+:[0-9]+:[0-9]+$ ]] || bad=1
    [ "${mem}" -ge $((MIN_RUNTIME_HOST_GIB*1024*1024)) ] || bad=1
    [ "${disk}" -ge $((MIN_RUNTIME_DISK_GIB*1024*1024)) ] || bad=1
    [ "${output}" -le $((MAX_OUTPUT_GIB*1024*1024)) ] || bad=1
    [ "${elapsed}" -lt "${MAX_WALL_SECONDS}" ] || bad=1
    rows=$(nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null) || bad=1
    gpu_count=0
    while IFS=',' read -r index temp util used free slow; do
      [ -n "${index}" ] || continue
      gpu_count=$((gpu_count+1))
      index=$(echo "${index}"|xargs); temp=$(echo "${temp}"|xargs); util=$(echo "${util}"|xargs)
      used=$(echo "${used}"|xargs); free=$(echo "${free}"|xargs); slow=$(echo "${slow}"|xargs)
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${now}" "${phase}" "${child_pid}" "${index}" "${temp}" "${util}" "${used}" "${free}" \
        "${slow}" "${mem}" "${disk}" "${output}" "${elapsed}" >>"${MONITOR}"
      [ "${temp}" -lt "${MAX_TEMP_C}" ] && [ "${slow}" = "Not Active" ] || bad=1
    done <<<"${rows}"
    [ "${gpu_count}" -eq 4 ] || bad=1
    if [ "${bad}" -ne 0 ]; then
      echo "Fail-closed resource/NVML/thermal stop in ${phase}." >&2
      kill -TERM "${child_pid}" 2>/dev/null || true
      break
    fi
    sleep "${MONITOR_INTERVAL}"
  done
  set +e
  wait "${child_pid}"
  local rc=$?
  set -e
  child_pid=
  [ "${bad}" -eq 0 ] || return 86
  return "${rc}"
}

echo "Traffic No-Retrieval direct raw test run_id=${RUN_ID} attempt_id=${ATTEMPT_ID} pid=${RUNNER_PID}"
phase=test_cache_and_sampling
run_guarded "${phase}" env PYTHONPATH="${REPO_ROOT}" CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}" \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=2021 "${PYTHON}" -u "${SAMPLER}" \
  --checkpoint "${CHECKPOINT}" --training_cache_dir "${TRAINING_CACHE_DIR}" \
  --memory_dir "${MEMORY_DIR}" --output_dir "${OUTPUT_ROOT}" --validation_selection "${RAW_CONTRACT}" \
  --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
  --expected_prior_mode zero --expected_shrink_alpha 0.0 --expected_joint_uncert_weight 0.0 \
  --expected_training_cache_identity "${EXPECTED_TRAINING_CACHE_IDENTITY}" \
  --expected_training_cache_manifest_sha256 "${EXPECTED_TRAINING_CACHE_MANIFEST_SHA256}" \
  --expected_train_sha256 "${EXPECTED_TRAIN_SHA256}" --expected_train_size "${EXPECTED_TRAIN_SIZE}" \
  --expected_test_size "${EXPECTED_TEST_SIZE}" --expected_train_zip_identity "${EXPECTED_TRAIN_ZIP_IDENTITY}" \
  --expected_test_zip_identity "${EXPECTED_TEST_ZIP_IDENTITY}" \
  --expected_validation_selection_sha256 "${EXPECTED_RAW_CONTRACT_SHA256}" \
  --expected_validation_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
  --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" --expected_test_queries 3317 \
  --num_samples 100 --sample_steps 20 --query_chunk_size 4 --test_cache_shard_size 128 --seed 2021 \
  --dataset Traffic --sample_schema traffic_no_retrieval_raw_test_samples_v1 \
  --evidence_class single_seed_protocol_matched_standard_test_evidence \
  --selection_schema traffic_no_retrieval_raw_evaluation_contract_v1 --selected_power 1.0 \
  --crps_sum_scale 1.0 --crps_residual_scale 1.0 \
  --crps_sum_metric_sum_scale 1.0 --crps_sum_metric_residual_scale 1.0 \
  --historically_test_exposed 1 --prospective_untouched 0 --paper_level_eligible 1 \
  --async_part_writes --uncompressed_parts

phase=raw_test_scoring
run_guarded "${phase}" env PYTHONPATH="${REPO_ROOT}" "${PYTHON}" -u "${SCORER}" \
  --sample_root "${OUTPUT_ROOT}" --validation_selection "${RAW_CONTRACT}" \
  --expected_validation_selection_sha256 "${EXPECTED_RAW_CONTRACT_SHA256}" \
  --expected_validation_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
  --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
  --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
  --expected_test_queries 3317 --expected_num_samples 100 --query_chunk_size 4 --dataset Traffic \
  --sample_schema traffic_no_retrieval_raw_test_samples_v1 \
  --result_schema traffic_no_retrieval_raw_test_metrics_v1 \
  --evidence_class single_seed_protocol_matched_standard_test_evidence \
  --selection_schema traffic_no_retrieval_raw_evaluation_contract_v1 --selected_power 1.0 \
  --crps_sum_scale 1.0 --crps_residual_scale 1.0 \
  --crps_sum_metric_sum_scale 1.0 --crps_sum_metric_residual_scale 1.0 \
  --historically_test_exposed 1 --prospective_untouched 0 --paper_level_eligible 1

[ -f "${OUTPUT_ROOT}/test_metrics.json" ] || die "final raw test metrics are absent"
metrics_sha=$(sha256sum "${OUTPUT_ROOT}/test_metrics.json" | awk '{print $1}')
complete_value=$(printf 'schema=traffic_no_retrieval_raw_test_complete_v1\nmetrics_sha256=%s\nprotocol_sha256=%s\ncheckpoint_sha256=%s\nmodel_sha256=%s\nvalidation_selection=disabled\nraw_scales=1.0,1.0\nevidence_class=single_seed_protocol_matched_standard_test_evidence\npaper_level_eligible=1' \
  "${metrics_sha}" "${EXPECTED_TEST_PROTOCOL_SHA256}" "${EXPECTED_CHECKPOINT_SHA256}" "${EXPECTED_MODEL_SHA256}")
if [ -f "${COMPLETE}" ]; then
  [ "$(cat "${COMPLETE}")" = "${complete_value}" ] || die "immutable completion marker differs"
else
  tmp_complete=${COMPLETE}.tmp.${RUNNER_PID}
  printf '%s\n' "${complete_value}" >"${tmp_complete}"
  mv "${tmp_complete}" "${COMPLETE}"
fi
tmp_status=${STATUS}.tmp.${RUNNER_PID}
printf 'run_id=%s\nattempt_id=%s\npid=%s\nexit_code=0\nreason=raw_test_complete\nended_at=%s\nlog=%s\nmonitor=%s\n' \
  "${RUN_ID}" "${ATTEMPT_ID}" "${RUNNER_PID}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp_status}"
mv "${tmp_status}" "${STATUS}"
finalized=1
echo "Traffic No-Retrieval direct raw test completed."
