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
PROTOCOL=r3ddiff_analysis/traffic_no_retrieval_end_to_end_protocol_v1.json
EXPECTED_PROTOCOL_SHA256=532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d
BASE_VALIDATION_PROTOCOL_SHA256=7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b
OUTPUT_ROOT=${OUTPUT_ROOT:-r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_end_to_end/seed_2021/${RUN_ID:-RUN_ID_REQUIRED}}
TRAIN_ROOT=${OUTPUT_ROOT}/training
VALIDATION_ROOT=${OUTPUT_ROOT}/validation
TEST_ROOT=${OUTPUT_ROOT}/test
CACHE_DIR=r3ddiff_analysis/traffic_standard_benchmark/compact_cache_full_v1
MEMORY_DIR=r3ddiff_memory/long_term_forecast_traffic_336_192_PatchTST_R3DStrongBackbone
MAX_WALL_SECONDS=172800
MAX_OUTPUT_GIB=400
MIN_START_HOST_GIB=200
MIN_RUNTIME_HOST_GIB=64
MIN_START_DISK_GIB=512
MIN_RUNTIME_DISK_GIB=64
MONITOR_INTERVAL=5
MAX_PHASE_COOLDOWN_SECONDS=${MAX_PHASE_COOLDOWN_SECONDS:-900}

EXPECTED_CACHE_IDENTITY=6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43
EXPECTED_CACHE_MANIFEST_SHA256=cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73
EXPECTED_TRAIN_SHA256=c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650
EXPECTED_TRAIN_SIZE=33438091819
EXPECTED_TEST_SIZE=9444728787
EXPECTED_TRAIN_ZIP_IDENTITY=45fac26e51bdeac03a3deed05a97f695330cc4d5fdef8cbc1b3c7e82d437530f
EXPECTED_TEST_ZIP_IDENTITY=534895be59ab163aa513c84059b67bffb105b59c331d6ee3de46fad27740e7fe

die() { echo "ERROR: $*" >&2; exit 1; }

if [ "${MODE}" = dry-run ]; then
  echo "Traffic-336-192 latest-flow No-Retrieval end-to-end runner"
  echo "Dry run only. No directory, GPU work, validation samples, or test access occurred."
  echo "phases=training -> validation_1565x100_and_56_scale_rows -> immutable_freeze -> frozen_test_3317x100 -> metrics"
  echo "variant=prior_mode_zero,shrink_alpha_0,joint_uncert_weight_0 seed=2021"
  echo "resources=4xRTX2080Ti,48h_total,400GiB_total,no_numeric_temperature_cap,thermal_slowdown_fail_closed,no_CPU_fallback"
  echo "recovery=one canonical root; atomic phase artifacts; SHA256-bound same-root resume"
  echo "protocol_sha256=${EXPECTED_PROTOCOL_SHA256}"
  exit 0
fi
[ "${MODE}" = full ] || die "MODE must be dry-run or full"

# Confirmation and immutable identity checks precede output creation and test access.
[ "${CONFIRM_LONG_TRAFFIC_NO_RETRIEVAL:-0}" = 1 ] || die "full mode requires CONFIRM_LONG_TRAFFIC_NO_RETRIEVAL=1"
[ "${ACK_END_TO_END_TRAIN_VALIDATION_TEST:-0}" = 1 ] || die "full mode requires ACK_END_TO_END_TRAIN_VALIDATION_TEST=1"
[ "${ACK_STANDARD_TEST_REPORTING_POLICY:-0}" = 1 ] || die "full mode requires ACK_STANDARD_TEST_REPORTING_POLICY=1"
[ "${ACK_RESOURCE_BUDGET:-}" = 48H_400G ] || die "full mode requires ACK_RESOURCE_BUDGET=48H_400G"
[ "${ACK_PROTOCOL_SHA256:-}" = "${EXPECTED_PROTOCOL_SHA256}" ] || die "end-to-end protocol acknowledgement differs"
[ "${PHYSICAL_GPUS}" = 0,1,2,3 ] || die "physical GPUs are frozen to 0,1,2,3"
[ -x "${PYTHON}" ] || die "Python executable is missing: ${PYTHON}"
[ "$(sha256sum "${PROTOCOL}" | awk '{print $1}')" = "${EXPECTED_PROTOCOL_SHA256}" ] || die "end-to-end protocol SHA256 differs"
[ "$(sha256sum "${CACHE_DIR}/manifest.json" | awk '{print $1}')" = "${EXPECTED_CACHE_MANIFEST_SHA256}" ] || die "reusable compact-cache manifest differs"
"${PYTHON}" - "${CACHE_DIR}/manifest.json" "${EXPECTED_CACHE_IDENTITY}" <<'PY'
import json, sys
value=json.load(open(sys.argv[1], encoding="utf-8"))
if value.get("identity") != sys.argv[2] or value.get("state") != "complete" or value.get("test_loaded") != 0:
    raise SystemExit("reusable compact cache identity/state differs")
PY
[ -z "$(git status --porcelain)" ] || die "worktree must be clean"

for value in "${RUN_ID}" "${ATTEMPT_ID}"; do
  "${PYTHON}" - "${value}" <<'PY'
import datetime
import sys
value = sys.argv[1]
parsed = datetime.datetime.strptime(value, "%Y%m%dT%H%M%SZ")
if parsed.strftime("%Y%m%dT%H%M%SZ") != value:
    raise SystemExit("invalid strict UTC identifier")
PY
done

"${PYTHON}" tools/check_r3ddiff_workspace.py --require-artifacts
for path in \
  scripts/r3ddiff/train_traffic_standard_benchmark.sh \
  scripts/r3ddiff/sample_traffic_no_retrieval_validation.sh \
  tools/sample_r3ddiff_compact_test.py \
  tools/score_r3ddiff_frozen_test.py \
  "${MEMORY_DIR}/train.npz" "${MEMORY_DIR}/val.npz" "${MEMORY_DIR}/test.npz"; do
  [ -f "${path}" ] || die "required implementation/artifact is missing: ${path}"
done

start_mem=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
start_disk=$(df -Pk . | awk 'NR==2 {print $4}')
[ "${start_mem}" -ge $((MIN_START_HOST_GIB*1024*1024)) ] || die "start MemAvailable is below 200 GiB"
[ "${start_disk}" -ge $((MIN_START_DISK_GIB*1024*1024)) ] || die "start disk free is below 512 GiB"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ] || die "GPU compute process already exists"
mapfile -t start_gpus < <(nvidia-smi --query-gpu=index,name,temperature.gpu,memory.used,utilization.gpu,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits)
[ "${#start_gpus[@]}" -eq 4 ] || die "expected four GPUs"
for row in "${start_gpus[@]}"; do
  IFS=',' read -r index name temp used util slow <<<"${row}"
  name=$(echo "${name}" | xargs); temp=$(echo "${temp}" | xargs)
  used=$(echo "${used}" | xargs); util=$(echo "${util}" | xargs); slow=$(echo "${slow}" | xargs)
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
exec 7>>r3ddiff_analysis/traffic_standard_benchmark/.no_retrieval_end_to_end.lock
flock -n 7 || die "another Traffic No-Retrieval end-to-end runner owns the lock"

LOG=${OUTPUT_ROOT}/end_to_end_${ATTEMPT_ID}.log
PID_FILE=${OUTPUT_ROOT}/end_to_end_${ATTEMPT_ID}.pid
STATUS=${OUTPUT_ROOT}/end_to_end_${ATTEMPT_ID}.status
MONITOR=${OUTPUT_ROOT}/end_to_end_${ATTEMPT_ID}_monitor.tsv
MANIFEST=${OUTPUT_ROOT}/runner_manifest.txt
COMPLETE=${OUTPUT_ROOT}/COMPLETE
for path in "${LOG}" "${PID_FILE}" "${STATUS}" "${MONITOR}"; do
  [ ! -e "${path}" ] || die "attempt-specific artifact already exists: ${path}"
done

manifest_value=$(printf '%s\n' \
  "schema=traffic_no_retrieval_end_to_end_runner_v1" \
  "run_id=${RUN_ID}" "output_root=$(realpath "${OUTPUT_ROOT}")" \
  "git_head=${MANIFEST_GIT_HEAD}" "protocol_sha256=${EXPECTED_PROTOCOL_SHA256}" \
  "seed=2021" "num_samples=100" "physical_gpus=${PHYSICAL_GPUS}" \
  "max_wall_seconds=${MAX_WALL_SECONDS}" "max_output_gib=${MAX_OUTPUT_GIB}" \
  "numeric_temperature_cap=none" "hardware_thermal_slowdown_fail_closed=1" \
  "minimum_runtime_host_gib=${MIN_RUNTIME_HOST_GIB}" "minimum_runtime_disk_gib=${MIN_RUNTIME_DISK_GIB}" \
  "training_cache_identity=${EXPECTED_CACHE_IDENTITY}" \
  "training_cache_manifest_sha256=${EXPECTED_CACHE_MANIFEST_SHA256}" \
  "train_runner_sha256=$(sha256sum scripts/r3ddiff/train_traffic_standard_benchmark.sh | awk '{print $1}')" \
  "validation_runner_sha256=$(sha256sum scripts/r3ddiff/sample_traffic_no_retrieval_validation.sh | awk '{print $1}')" \
  "validation_sampler_sha256=$(sha256sum tools/sample_r3ddiff_compact_validation.py | awk '{print $1}')" \
  "validation_selector_sha256=$(sha256sum tools/select_r3ddiff_single_seed_validation.py | awk '{print $1}')" \
  "test_sampler_sha256=$(sha256sum tools/sample_r3ddiff_compact_test.py | awk '{print $1}')" \
  "test_scorer_sha256=$(sha256sum tools/score_r3ddiff_frozen_test.py | awk '{print $1}')")
if [ -f "${MANIFEST}" ]; then
  [ "$(cat "${MANIFEST}")" = "${manifest_value}" ] || die "immutable end-to-end manifest differs"
else
  ( set -o noclobber; printf '%s\n' "${manifest_value}" >"${MANIFEST}" )
fi
( set -o noclobber; printf '%s\n' "${RUNNER_PID}" >"${PID_FILE}" )
printf 'timestamp\tphase\tchild_pid\tindex\ttemp_c\tutil_pct\tused_mib\tfree_mib\tthermal_slowdown\tmem_available_kib\tdisk_free_kib\toutput_kib\telapsed_seconds\n' >"${MONITOR}"
started_epoch=$(stat -c %Y "${MANIFEST}")
active_child=
phase=initializing
finalized=0
write_failure() {
  local rc=$?
  if [ -n "${active_child}" ] && kill -0 "${active_child}" 2>/dev/null; then kill -TERM "${active_child}" 2>/dev/null || true; fi
  if [ "${finalized}" -eq 0 ]; then
    local tmp=${STATUS}.tmp.${RUNNER_PID}
    printf 'run_id=%s\nattempt_id=%s\npid=%s\nexit_code=%s\nreason=failed_closed\nphase=%s\nended_at=%s\nlog=%s\nmonitor=%s\n' \
      "${RUN_ID}" "${ATTEMPT_ID}" "${RUNNER_PID}" "${rc}" "${phase}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp}" || true
    mv "${tmp}" "${STATUS}" 2>/dev/null || true
  fi
}
trap 'exit 143' TERM INT HUP
trap write_failure EXIT
exec > >(tee -a "${LOG}") 2>&1
echo "Traffic latest-flow No-Retrieval run_id=${RUN_ID} attempt_id=${ATTEMPT_ID} pid=${RUNNER_PID}"

measure_output_kib() {
  local value
  for _attempt in 1 2 3 4 5; do
    value=$(du -sk --exclude='*.tmp.*' "${OUTPUT_ROOT}" 2>/dev/null | awk '{print $1}' || true)
    if [[ "${value}" =~ ^[0-9]+$ ]]; then printf '%s\n' "${value}"; return 0; fi
    sleep 1
  done
  return 1
}

check_budget() {
  local mem disk output elapsed
  mem=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  disk=$(df -Pk "${OUTPUT_ROOT}" | awk 'NR==2 {print $4}')
  output=$(measure_output_kib) || return 1
  elapsed=$(( $(date -u +%s) - started_epoch ))
  [[ "${mem}:${disk}:${output}:${elapsed}" =~ ^[0-9]+:[0-9]+:[0-9]+:[0-9]+$ ]] || return 1
  [ "${mem}" -ge $((MIN_RUNTIME_HOST_GIB*1024*1024)) ] \
    && [ "${disk}" -ge $((MIN_RUNTIME_DISK_GIB*1024*1024)) ] \
    && [ "${output}" -le $((MAX_OUTPUT_GIB*1024*1024)) ] \
    && [ "${elapsed}" -lt "${MAX_WALL_SECONDS}" ]
}

wait_for_idle_gpus() {
  local next_phase=$1 wait_started ready gpu_count rows compute
  wait_started=$(date -u +%s)
  phase="cooldown_before_${next_phase}"
  while true; do
    check_budget || die "resource budget exhausted before ${next_phase}"
    ready=1
    compute=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null) || ready=0
    [ -z "${compute//[[:space:]]/}" ] || ready=0
    rows=$(nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null) || ready=0
    gpu_count=0
    while IFS=',' read -r index temp util used slow; do
      [ -n "${index}" ] || continue
      gpu_count=$((gpu_count+1))
      temp=$(echo "${temp}"|xargs); util=$(echo "${util}"|xargs); used=$(echo "${used}"|xargs); slow=$(echo "${slow}"|xargs)
      [ "${temp}" -lt 45 ] && [ "${util}" -le 5 ] && [ "${used}" -le 256 ] && [ "${slow}" = "Not Active" ] || ready=0
    done <<<"${rows}"
    [ "${gpu_count}" -eq 4 ] || ready=0
    [ "${ready}" -eq 1 ] && return 0
    [ $(( $(date -u +%s) - wait_started )) -lt "${MAX_PHASE_COOLDOWN_SECONDS}" ] || die "GPU idle gate timed out before ${next_phase}"
    sleep "${MONITOR_INTERVAL}"
  done
}

run_phase() {
  phase=$1
  shift
  "$@" &
  active_child=$!
  local bad=0
  while kill -0 "${active_child}" 2>/dev/null; do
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
        "${now}" "${phase}" "${active_child}" "${index}" "${temp}" "${util}" "${used}" "${free}" \
        "${slow}" "${mem}" "${disk}" "${output}" "${elapsed}" >>"${MONITOR}"
      [ "${slow}" = "Not Active" ] || bad=1
    done <<<"${rows}"
    [ "${gpu_count}" -eq 4 ] || bad=1
    if [ "${bad}" -ne 0 ]; then
      echo "Fail-closed resource/NVML/thermal stop in ${phase}." >&2
      kill -TERM "${active_child}" 2>/dev/null || true
      break
    fi
    sleep "${MONITOR_INTERVAL}"
  done
  set +e
  wait "${active_child}"
  local rc=$?
  set -e
  active_child=
  [ "${bad}" -eq 0 ] || return 86
  return "${rc}"
}

training_complete=0
if [ -d "${TRAIN_ROOT}" ]; then
  for prior_status in "${TRAIN_ROOT}"/train_full_*.status; do
    [ -f "${prior_status}" ] || continue
    if grep -qx 'exit_code=0' "${prior_status}" && grep -qx 'reason=full_training_complete' "${prior_status}"; then
      training_complete=1
    fi
  done
fi
if [ "${training_complete}" -eq 1 ]; then
  phase=verify_completed_training
  "${PYTHON}" - "${TRAIN_ROOT}" <<'PY'
import json, pathlib, torch
root=pathlib.Path(__import__("sys").argv[1])
metrics=json.loads((root/"trainer/training_metrics.json").read_text())
ckpt=torch.load(root/"trainer/best.pt", map_location="cpu", weights_only=False)
args=ckpt["args"]
if metrics.get("test_loaded") != 0 or metrics.get("test_access") != "forbidden":
    raise SystemExit("training completion lacks test-free proof")
if (args.get("prior_mode"), float(args.get("shrink_alpha",-1)), float(args.get("joint_uncert_weight",-1)), args.get("seed")) != ("zero",0.0,0.0,2021):
    raise SystemExit("completed checkpoint differs from No-Retrieval seed-2021 identity")
PY
else
  run_phase training env MODE=full RUN_ID="${ATTEMPT_ID}" OUTPUT_ROOT="${TRAIN_ROOT}" \
    CACHE_DIR="${CACHE_DIR}" VARIANT=no_retrieval MANIFEST_GIT_HEAD="${MANIFEST_GIT_HEAD}" \
    TRAIN_SEED=2021 CACHE_SEED=2021 PHYSICAL_GPUS="${PHYSICAL_GPUS}" \
    DISABLE_NUMERIC_TEMP_CAP=1 MIN_HOST_AVAILABLE_GIB=64 EXPECTED_MIN_HOST_AVAILABLE_GIB=64 \
    MIN_DISK_FREE_GIB=64 EXPECTED_MIN_DISK_FREE_GIB=64 \
    CONFIRM_LONG_TRAFFIC_TRAIN=1 ACK_TEST_FREE_SELECTION=1 \
    ACK_FROZEN_PROTOCOL_SHA256="${BASE_VALIDATION_PROTOCOL_SHA256}" PYTHON="${PYTHON}" \
    bash scripts/r3ddiff/train_traffic_standard_benchmark.sh
fi

CHECKPOINT=${TRAIN_ROOT}/trainer/best.pt
mapfile -t checkpoint_identity < <("${PYTHON}" - "${CHECKPOINT}" <<'PY'
import hashlib, sys, torch
p=sys.argv[1]; v=torch.load(p,map_location="cpu",weights_only=False); a=v["args"]
if (a["prior_mode"],float(a["shrink_alpha"]),float(a["joint_uncert_weight"])) != ("zero",0.0,0.0):
    raise SystemExit("checkpoint is not frozen No-Retrieval")
print(hashlib.sha256(open(p,"rb").read()).hexdigest()); print(v["model_sha256"])
PY
)
EXPECTED_CHECKPOINT_SHA256=${checkpoint_identity[0]}
EXPECTED_MODEL_SHA256=${checkpoint_identity[1]}

wait_for_idle_gpus validation
run_phase validation env MODE=full RUN_ID="${ATTEMPT_ID}" OUTPUT_ROOT="${VALIDATION_ROOT}" \
  MANIFEST_GIT_HEAD="${MANIFEST_GIT_HEAD}" CHECKPOINT="${CHECKPOINT}" \
  EXPECTED_CHECKPOINT_SHA256="${EXPECTED_CHECKPOINT_SHA256}" EXPECTED_MODEL_SHA256="${EXPECTED_MODEL_SHA256}" \
  CONFIRM_LONG_STANDARD_VALIDATION=1 ACK_SINGLE_SEED_VALIDATION=1 ACK_TEST_FREE_SELECTION=1 \
  ACK_PROTOCOL_SHA256="${EXPECTED_PROTOCOL_SHA256}" PHYSICAL_GPUS="${PHYSICAL_GPUS}" PYTHON="${PYTHON}" \
  bash scripts/r3ddiff/sample_traffic_no_retrieval_validation.sh

VALIDATION_SELECTION=${VALIDATION_ROOT}/validation_selection.json
VALIDATION_SELECTION_SHA256=$(sha256sum "${VALIDATION_SELECTION}" | awk '{print $1}')
mapfile -t frozen_scales < <("${PYTHON}" - "${VALIDATION_SELECTION}" "${EXPECTED_CHECKPOINT_SHA256}" "${EXPECTED_MODEL_SHA256}" <<'PY'
import json, sys
v=json.load(open(sys.argv[1])); checkpoint_sha,model_sha=sys.argv[2:]
if (v.get("schema")!="traffic_no_retrieval_validation_selection_v1" or v.get("test_loaded")!=0
    or v.get("test_access")!="forbidden" or v.get("validation_queries")!=1565
    or v.get("num_samples")!=100 or v.get("power_grid")!=[1.0] or v.get("selected_power")!=1.0
    or v.get("checkpoint_sha256")!=checkpoint_sha or v.get("model_sha256")!=model_sha
    or len(v.get("calibration_sweep",[]))!=56):
    raise SystemExit("validation selection differs from frozen complete No-Retrieval protocol")
rows={r["metric"]:r for r in v["metric_specific_calibration"]}
for metric in ("crps","crps_sum"):
    print(rows[metric]["best_sum_scale"]); print(rows[metric]["best_residual_scale"])
PY
)
CRPS_SUM_SCALE=${frozen_scales[0]}; CRPS_RESIDUAL_SCALE=${frozen_scales[1]}
CRPS_SUM_METRIC_SUM_SCALE=${frozen_scales[2]}; CRPS_SUM_METRIC_RESIDUAL_SCALE=${frozen_scales[3]}
"${PYTHON}" - "${OUTPUT_ROOT}/validation_freeze.json" "${VALIDATION_SELECTION}" "${VALIDATION_SELECTION_SHA256}" \
  "${EXPECTED_CHECKPOINT_SHA256}" "${EXPECTED_MODEL_SHA256}" "${CRPS_SUM_SCALE}" "${CRPS_RESIDUAL_SCALE}" \
  "${CRPS_SUM_METRIC_SUM_SCALE}" "${CRPS_SUM_METRIC_RESIDUAL_SCALE}" <<'PY'
import json, os, sys, tempfile
from pathlib import Path
out,selection,selection_sha,checkpoint_sha,model_sha,a,b,c,d=sys.argv[1:]
value={"schema":"traffic_no_retrieval_validation_freeze_v1","state":"immutable_before_test_access",
       "test_loaded":0,"validation_selection":selection,"validation_selection_sha256":selection_sha,
       "checkpoint_sha256":checkpoint_sha,"model_sha256":model_sha,
       "crps_scales":[float(a),float(b)],"crps_sum_scales":[float(c),float(d)]}
p=Path(out)
if p.exists():
    if json.loads(p.read_text())!=value: raise SystemExit("immutable validation freeze differs")
else:
    fd,tmp=tempfile.mkstemp(prefix=p.name+".tmp.",dir=p.parent)
    with os.fdopen(fd,"w") as h: json.dump(value,h,indent=2,sort_keys=True); h.write("\n"); h.flush(); os.fsync(h.fileno())
    os.replace(tmp,p)
PY
[ -f "${OUTPUT_ROOT}/validation_freeze.json" ] || die "validation freeze is absent; test access forbidden"

common_test_args=(
  --dataset Traffic --sample_schema r3ddiff_compact_standard_test_samples_v1
  --evidence_class single_seed_protocol_matched_standard_test_evidence
  --selection_schema traffic_no_retrieval_validation_selection_v1 --selected_power 1.0
  --crps_sum_scale "${CRPS_SUM_SCALE}" --crps_residual_scale "${CRPS_RESIDUAL_SCALE}"
  --crps_sum_metric_sum_scale "${CRPS_SUM_METRIC_SUM_SCALE}"
  --crps_sum_metric_residual_scale "${CRPS_SUM_METRIC_RESIDUAL_SCALE}"
  --historically_test_exposed 1 --prospective_untouched 0 --paper_level_eligible 1
)
wait_for_idle_gpus frozen_test
run_phase frozen_test flock -n r3ddiff_analysis/traffic_standard_benchmark/.four_gpu.lock \
  env PYTHONPATH="${REPO_ROOT}" CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}" \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=2021 "${PYTHON}" -u tools/sample_r3ddiff_compact_test.py \
  --checkpoint "${CHECKPOINT}" --training_cache_dir "${CACHE_DIR}" --memory_dir "${MEMORY_DIR}" \
  --output_dir "${TEST_ROOT}" --validation_selection "${VALIDATION_SELECTION}" \
  --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
  --expected_training_cache_identity "${EXPECTED_CACHE_IDENTITY}" \
  --expected_training_cache_manifest_sha256 "${EXPECTED_CACHE_MANIFEST_SHA256}" \
  --expected_train_sha256 "${EXPECTED_TRAIN_SHA256}" --expected_train_size "${EXPECTED_TRAIN_SIZE}" \
  --expected_test_size "${EXPECTED_TEST_SIZE}" --expected_train_zip_identity "${EXPECTED_TRAIN_ZIP_IDENTITY}" \
  --expected_test_zip_identity "${EXPECTED_TEST_ZIP_IDENTITY}" \
  --expected_validation_selection_sha256 "${VALIDATION_SELECTION_SHA256}" \
  --expected_validation_protocol_sha256 "${EXPECTED_PROTOCOL_SHA256}" \
  --test_protocol_sha256 "${EXPECTED_PROTOCOL_SHA256}" --expected_test_queries 3317 \
  --num_samples 100 --sample_steps 20 --query_chunk_size 4 --test_cache_shard_size 128 --seed 2021 \
  --expected_prior_mode zero --expected_shrink_alpha 0.0 --expected_joint_uncert_weight 0.0 \
  --async_part_writes --uncompressed_parts "${common_test_args[@]}"

run_phase frozen_test_scoring "${PYTHON}" -u tools/score_r3ddiff_frozen_test.py --sample_root "${TEST_ROOT}" \
  --validation_selection "${VALIDATION_SELECTION}" \
  --expected_validation_selection_sha256 "${VALIDATION_SELECTION_SHA256}" \
  --expected_validation_protocol_sha256 "${EXPECTED_PROTOCOL_SHA256}" \
  --test_protocol_sha256 "${EXPECTED_PROTOCOL_SHA256}" \
  --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
  --expected_test_queries 3317 --expected_num_samples 100 --query_chunk_size 4 \
  --result_schema traffic_no_retrieval_standard_test_metrics_v1 "${common_test_args[@]}"

TEST_METRICS_SHA256=$(sha256sum "${TEST_ROOT}/test_metrics.json" | awk '{print $1}')
complete_value=$(printf 'schema=traffic_no_retrieval_end_to_end_complete_v1\nrun_id=%s\ncheckpoint_sha256=%s\nmodel_sha256=%s\nvalidation_selection_sha256=%s\ntest_metrics_sha256=%s\npaper_level_eligible=1' \
  "${RUN_ID}" "${EXPECTED_CHECKPOINT_SHA256}" "${EXPECTED_MODEL_SHA256}" "${VALIDATION_SELECTION_SHA256}" "${TEST_METRICS_SHA256}")
if [ -f "${COMPLETE}" ]; then
  [ "$(cat "${COMPLETE}")" = "${complete_value}" ] || die "immutable end-to-end completion differs"
else
  tmp_complete=${COMPLETE}.tmp.${RUNNER_PID}
  printf '%s\n' "${complete_value}" >"${tmp_complete}"
  mv "${tmp_complete}" "${COMPLETE}"
fi
tmp_status=${STATUS}.tmp.${RUNNER_PID}
printf 'run_id=%s\nattempt_id=%s\npid=%s\nexit_code=0\nreason=end_to_end_complete\nended_at=%s\nlog=%s\nmonitor=%s\n' \
  "${RUN_ID}" "${ATTEMPT_ID}" "${RUNNER_PID}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp_status}"
mv "${tmp_status}" "${STATUS}"
finalized=1
echo "Traffic latest-flow No-Retrieval end-to-end experiment completed."
