#!/usr/bin/env bash

set -euo pipefail
umask 077

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${REPO_ROOT}"
RUNNER_PID=${BASHPID}

MODE=${MODE:-dry-run}
RUN_ID=${RUN_ID:-}
PYTHON=${PYTHON:-.venv/bin/python}
PHYSICAL_GPUS=${PHYSICAL_GPUS:-0,1,2,3}
LOGICAL_GPUS=${LOGICAL_GPUS:-0,1,2,3}
TRAIN_SEED=${TRAIN_SEED:-2021}
CACHE_SEED=${CACHE_SEED:-2021}
VARIANT=${VARIANT:-full_r3d}
MANIFEST_GIT_HEAD=${MANIFEST_GIT_HEAD:-$(git rev-parse HEAD)}
MONITOR_INTERVAL=${MONITOR_INTERVAL:-5}
MAX_START_TEMP_C=${MAX_START_TEMP_C:-45}
MAX_START_UTIL_PCT=${MAX_START_UTIL_PCT:-5}
MAX_START_USED_MIB=${MAX_START_USED_MIB:-256}
MIN_START_FREE_MIB=${MIN_START_FREE_MIB:-8192}
MAX_TEMP_C=${MAX_TEMP_C:-83}
EXPECTED_MAX_TEMP_C=${EXPECTED_MAX_TEMP_C:-83}
DISABLE_NUMERIC_TEMP_CAP=${DISABLE_NUMERIC_TEMP_CAP:-0}
MIN_FREE_MIB=${MIN_FREE_MIB:-2048}
MIN_HOST_AVAILABLE_GIB=${MIN_HOST_AVAILABLE_GIB:-200}
MIN_DISK_FREE_GIB=${MIN_DISK_FREE_GIB:-256}
EXPECTED_MIN_HOST_AVAILABLE_GIB=${EXPECTED_MIN_HOST_AVAILABLE_GIB:-200}
EXPECTED_MIN_DISK_FREE_GIB=${EXPECTED_MIN_DISK_FREE_GIB:-256}
PREFLIGHT_TIMEOUT_SECONDS=${PREFLIGHT_TIMEOUT_SECONDS:-1800}
MAX_PREFLIGHT_OUTPUT_KIB=${MAX_PREFLIGHT_OUTPUT_KIB:-2097152}

DATASET_NAME=${DATASET_NAME:-Traffic}
DATASET_SLUG=${DATASET_SLUG:-traffic}
CHANNELS=${CHANNELS:-862}
TRAIN_ROWS=${TRAIN_ROWS:-11753}
VAL_ROWS=${VAL_ROWS:-1565}
ALLOWED_TRAIN_SEEDS=${ALLOWED_TRAIN_SEEDS:-2021,2022,2023}
LONG_CONFIRMATION_VAR=${LONG_CONFIRMATION_VAR:-CONFIRM_LONG_TRAFFIC_TRAIN}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-r3ddiff_analysis/traffic_standard_benchmark}
GUARD_SCHEMA=${GUARD_SCHEMA:-traffic_standard_guard_v1}
MEMORY_ROOT=${MEMORY_ROOT:-r3ddiff_memory/long_term_forecast_traffic_336_192_PatchTST_R3DStrongBackbone}
TRAINER=tools/train_r3ddiff_standard.py
CACHE_BUILDER=tools/r3ddiff_compact_cache.py
PROTOCOL_FILE=${PROTOCOL_FILE:-r3ddiff_analysis/traffic_standard_validation_protocol_v1.json}
EXPECTED_PROTOCOL_SHA256=${EXPECTED_PROTOCOL_SHA256:-7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b}
EXPECTED_SETTING_SHA256=${EXPECTED_SETTING_SHA256:-f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269}
EXPECTED_TRAIN_SHA256=${EXPECTED_TRAIN_SHA256:-c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650}
EXPECTED_VAL_SHA256=${EXPECTED_VAL_SHA256:-3a613538c1867ebb2b6a74323a8d80fb2a6b8ea8a84625601092f2609e9452e2}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

DRY_RUN=0
case "${MODE}" in
  dry-run|preflight)
    RUN_KIND=preflight
    [ "${MODE}" = "dry-run" ] && DRY_RUN=1
    DEFAULT_OUTPUT_BASE=${BENCHMARK_ROOT}/preflight
    MAX_TRAIN_QUERIES=${PREFLIGHT_TRAIN_QUERIES:-32}
    MAX_VAL_QUERIES=${PREFLIGHT_VAL_QUERIES:-16}
    CACHE_SHARD_SIZE=${PREFLIGHT_CACHE_SHARD_SIZE:-16}
    RETRIEVAL_CHUNK_SIZE=256
    BATCH_SIZE=${PREFLIGHT_BATCH_SIZE:-8}
    EPOCHS=2
    MIN_EPOCHS=1
    PATIENCE=2
    MAX_TRAIN_BATCHES=2
    MAX_VAL_BATCHES=1
    MODE_TRAINER_ARGS=(--preflight_only)
    ;;
  full-dry-run|full)
    RUN_KIND=full
    [ "${MODE}" = "full-dry-run" ] && DRY_RUN=1
    DEFAULT_OUTPUT_BASE=${BENCHMARK_ROOT}/full_candidate_v1/${VARIANT}/seed_${TRAIN_SEED}
    MAX_TRAIN_QUERIES=0
    MAX_VAL_QUERIES=0
    CACHE_SHARD_SIZE=${FULL_CACHE_SHARD_SIZE:-128}
    RETRIEVAL_CHUNK_SIZE=256
    BATCH_SIZE=${FULL_BATCH_SIZE:-16}
    EPOCHS=50
    MIN_EPOCHS=5
    PATIENCE=5
    MAX_TRAIN_BATCHES=0
    MAX_VAL_BATCHES=0
    MODE_TRAINER_ARGS=()
    ;;
  *)
    die "MODE must be dry-run, preflight, full-dry-run, or full"
    ;;
esac

DEFAULT_RUN_COMPONENT=${RUN_ID:-RUN_ID_REQUIRED}
OUTPUT_ROOT=${OUTPUT_ROOT:-${DEFAULT_OUTPUT_BASE}/${DEFAULT_RUN_COMPONENT}}
GLOBAL_GPU_LOCK=${GLOBAL_GPU_LOCK:-r3ddiff_analysis/traffic_standard_benchmark/.four_gpu.lock}
if [ "${RUN_KIND}" = "full" ]; then
  CACHE_DIR=${CACHE_DIR:-${BENCHMARK_ROOT}/compact_cache_full_v1}
else
  CACHE_DIR=${CACHE_DIR:-${OUTPUT_ROOT}/compact_cache}
fi
TRAIN_OUTPUT_DIR=${OUTPUT_ROOT}/trainer

case "${VARIANT}" in
  full_r3d)
    VARIANT_TRAIN_ARGS=(
      --prior_mode similarity
      --shrink_alpha 0.5
      --joint_uncert_weight 1.0
    )
    ;;
  no_retrieval)
    VARIANT_TRAIN_ARGS=(
      --prior_mode zero
      --shrink_alpha 0.0
      --joint_uncert_weight 0.0
    )
    ;;
  *) die "VARIANT must be full_r3d or no_retrieval" ;;
esac

COMMON_TRAIN_ARGS=(
  --dataset "${DATASET_NAME}"
  --seq_len 336
  --memory_dir "${MEMORY_ROOT}"
  --cache_dir "${CACHE_DIR}"
  --output_dir "${TRAIN_OUTPUT_DIR}"
  --expected_train_sha256 "${EXPECTED_TRAIN_SHA256}"
  --expected_val_sha256 "${EXPECTED_VAL_SHA256}"
  --expected_setting_sha256 "${EXPECTED_SETTING_SHA256}"
  --max_train_queries "${MAX_TRAIN_QUERIES}"
  --max_val_queries "${MAX_VAL_QUERIES}"
  --cache_shard_size "${CACHE_SHARD_SIZE}"
  --retrieval_chunk_size "${RETRIEVAL_CHUNK_SIZE}"
  --top_k 5
  --seed "${TRAIN_SEED}"
  --cache_seed "${CACHE_SEED}"
  --pred_len 192
  --channels "${CHANNELS}"
  --train_rows "${TRAIN_ROWS}"
  --val_rows "${VAL_ROWS}"
  --hidden 64
  --layers 2
  --heads 4
  --dropout 0.1
  --diffusion_steps 50
  --diffusion_mode ddpm
  --softmax_temperature 0.15
  --prior_shrink_mode element_adaptive
  --prior_shrink_tau 1.0
  --common_noise_train 0.25
  --common_head_scale 0.5
  --consistency_weight 0.0
  --batch_size "${BATCH_SIZE}"
  --epochs "${EPOCHS}"
  --min_epochs "${MIN_EPOCHS}"
  --patience "${PATIENCE}"
  --min_delta 0.0001
  --lr 0.001
  --weight_decay 0.0001
  --grad_clip 1.0
  --max_train_batches "${MAX_TRAIN_BATCHES}"
  --max_val_batches "${MAX_VAL_BATCHES}"
  --device_ids "${LOGICAL_GPUS}"
  "${VARIANT_TRAIN_ARGS[@]}"
  "${MODE_TRAINER_ARGS[@]}"
)

print_command() {
  printf '  env CUDA_VISIBLE_DEVICES=%q CUBLAS_WORKSPACE_CONFIG=%q PYTHONHASHSEED=%q' \
    "${PHYSICAL_GPUS}" ':4096:8' "${TRAIN_SEED}"
  printf ' %q' "${PYTHON}" -u "${TRAINER}" "${COMMON_TRAIN_ARGS[@]}" "$@"
  printf '\n'
}

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "${DATASET_NAME}-336-192 standard benchmark train/validation runner"
  echo "Dry run only. No directory or artifact was created."
  echo "target_mode=${RUN_KIND}"
  echo "allowed_splits=train,val"
  echo "test_access=forbidden"
  echo "physical_gpus=${PHYSICAL_GPUS}; logical_gpus=${LOGICAL_GPUS}"
  if [ "${RUN_KIND}" = "preflight" ]; then
    echo "timeout_seconds=${PREFLIGHT_TIMEOUT_SECONDS}; monitor_interval=${MONITOR_INTERVAL}"
  else
    echo "timeout_seconds=none; monitor_interval=${MONITOR_INTERVAL}; runtime_guards=enabled"
  fi
  echo "controlled phase (must return 75):"
  print_command --stop_after_epoch 1
  echo "resume phase:"
  print_command --resume
  if [ "${RUN_KIND}" = "preflight" ]; then
    echo "Launch requires MODE=preflight, a strict UTC RUN_ID, CONFIRM_BOUNDED_PREFLIGHT=1, and ACK_TEST_FREE_SELECTION=1."
  else
    echo "Launch requires MODE=full, a strict UTC RUN_ID, the long-run confirmations, and the exact frozen protocol SHA256 acknowledgement."
  fi
  exit 0
fi

# Confirmation and identifier checks intentionally precede every mkdir and GPU
# query so negative gates are side-effect free and cheap to test.
if [ "${MODE}" = "preflight" ]; then
  [ "${CONFIRM_BOUNDED_PREFLIGHT:-0}" = "1" ] || die "preflight requires CONFIRM_BOUNDED_PREFLIGHT=1"
  [ "${ACK_TEST_FREE_SELECTION:-0}" = "1" ] || die "preflight requires ACK_TEST_FREE_SELECTION=1"
else
  [ "${!LONG_CONFIRMATION_VAR:-0}" = "1" ] || die "full training requires ${LONG_CONFIRMATION_VAR}=1"
  [ "${ACK_TEST_FREE_SELECTION:-0}" = "1" ] || die "full training requires ACK_TEST_FREE_SELECTION=1"
  [ "${ACK_FROZEN_PROTOCOL_SHA256:-}" = "${EXPECTED_PROTOCOL_SHA256}" ] || \
    die "full training requires ACK_FROZEN_PROTOCOL_SHA256=${EXPECTED_PROTOCOL_SHA256}"
fi

case "${RUN_ID}" in
  20[0-9][0-9][01][0-9][0-3][0-9]T[0-2][0-9][0-5][0-9][0-5][0-9]Z) ;;
  *) die "RUN_ID must have UTC form YYYYMMDDTHHMMSSZ" ;;
esac
[ -x "${PYTHON}" ] || die "Python executable is missing: ${PYTHON}"
"${PYTHON}" - "${RUN_ID}" <<'PY'
import datetime
import sys

value = sys.argv[1]
try:
    parsed = datetime.datetime.strptime(value, "%Y%m%dT%H%M%SZ")
except ValueError as exc:
    raise SystemExit("invalid UTC RUN_ID: {}".format(exc))
if parsed.strftime("%Y%m%dT%H%M%SZ") != value:
    raise SystemExit("RUN_ID does not round-trip as strict UTC")
PY

[ "${PHYSICAL_GPUS}" = "0,1,2,3" ] || die "PHYSICAL_GPUS is frozen to 0,1,2,3"
[ "${LOGICAL_GPUS}" = "0,1,2,3" ] || die "LOGICAL_GPUS is frozen to 0,1,2,3"
[ "${CACHE_SEED}" = "2021" ] || die "CACHE_SEED is frozen to 2021"
case ",${ALLOWED_TRAIN_SEEDS}," in *",${TRAIN_SEED},"*) ;; *) die "TRAIN_SEED must be one of ${ALLOWED_TRAIN_SEEDS}" ;; esac
[ "${MONITOR_INTERVAL}" = "5" ] || die "MONITOR_INTERVAL is frozen to 5 seconds"
[ "${MAX_START_TEMP_C}" = "45" ] || die "MAX_START_TEMP_C is frozen to 45"
[ "${MAX_START_UTIL_PCT}" = "5" ] || die "MAX_START_UTIL_PCT is frozen to 5"
[ "${MAX_START_USED_MIB}" = "256" ] || die "MAX_START_USED_MIB is frozen to 256"
[ "${MIN_START_FREE_MIB}" = "8192" ] || die "MIN_START_FREE_MIB is frozen to 8192"
[ "${MAX_TEMP_C}" = "${EXPECTED_MAX_TEMP_C}" ] || die "MAX_TEMP_C is frozen to ${EXPECTED_MAX_TEMP_C}"
[ "${DISABLE_NUMERIC_TEMP_CAP}" = "0" ] || [ "${DISABLE_NUMERIC_TEMP_CAP}" = "1" ] || die "DISABLE_NUMERIC_TEMP_CAP must be 0 or 1"
[ "${MIN_FREE_MIB}" = "2048" ] || die "MIN_FREE_MIB is frozen to 2048"
[ "${MIN_HOST_AVAILABLE_GIB}" = "${EXPECTED_MIN_HOST_AVAILABLE_GIB}" ] || die "MIN_HOST_AVAILABLE_GIB differs from the expected runtime guard"
[ "${MIN_DISK_FREE_GIB}" = "${EXPECTED_MIN_DISK_FREE_GIB}" ] || die "MIN_DISK_FREE_GIB differs from the expected runtime guard"
[ "${PREFLIGHT_TIMEOUT_SECONDS}" = "1800" ] || die "preflight timeout is frozen to 1800 seconds"
[ "${MAX_PREFLIGHT_OUTPUT_KIB}" = "2097152" ] || die "preflight output cap is frozen to 2 GiB"

for required_command in flock nvidia-smi timeout sha256sum stat df awk du ps realpath; do
  command -v "${required_command}" >/dev/null 2>&1 || die "required command is missing: ${required_command}"
done
for required_path in \
  "${TRAINER}" \
  "${CACHE_BUILDER}" \
  "${PROTOCOL_FILE}" \
  "${MEMORY_ROOT}/setting.txt" \
  "${MEMORY_ROOT}/train.npz" \
  "${MEMORY_ROOT}/val.npz"; do
  [ -f "${required_path}" ] || die "required train/validation artifact is missing: ${required_path}"
  [ ! -L "${required_path}" ] || die "required artifact must not be a symbolic link: ${required_path}"
done
[ "$(sha256sum "${MEMORY_ROOT}/setting.txt" | awk '{print $1}')" = "${EXPECTED_SETTING_SHA256}" ] || \
  die "${DATASET_NAME} setting.txt SHA256 differs from the frozen protocol"
[ "$(sha256sum "${PROTOCOL_FILE}" | awk '{print $1}')" = "${EXPECTED_PROTOCOL_SHA256}" ] || \
  die "${DATASET_NAME} validation protocol SHA256 differs from the frozen runner"

case "${OUTPUT_ROOT}" in
  ""|/|"${REPO_ROOT}") die "unsafe OUTPUT_ROOT: ${OUTPUT_ROOT}" ;;
esac

mkdir -p "${OUTPUT_ROOT}"
mkdir -p "$(dirname "${GLOBAL_GPU_LOCK}")"
exec 8>>"${GLOBAL_GPU_LOCK}"
flock -n 8 || die "another R3D standard runner owns the four-GPU lock"
exec 9>>"${OUTPUT_ROOT}/.r3ddiff_standard_runner.lock"
flock -n 9 || die "another R3D standard runner owns the output lock"

LOG_FILE=${OUTPUT_ROOT}/train_${RUN_KIND}_${RUN_ID}.log
PID_FILE=${OUTPUT_ROOT}/train_${RUN_KIND}_${RUN_ID}.pid
STATUS_FILE=${OUTPUT_ROOT}/train_${RUN_KIND}_${RUN_ID}.status
MONITOR_FILE=${OUTPUT_ROOT}/gpu_monitor_${RUN_KIND}_${RUN_ID}.tsv
RUNNER_MANIFEST=${OUTPUT_ROOT}/runner_manifest.txt

for unique_path in "${LOG_FILE}" "${PID_FILE}" "${STATUS_FILE}" "${MONITOR_FILE}"; do
  [ ! -e "${unique_path}" ] || die "run-specific artifact already exists: ${unique_path}"
done
( set -o noclobber; : > "${LOG_FILE}" ) || die "cannot reserve log: ${LOG_FILE}"
exec >>"${LOG_FILE}" 2>&1
( set -o noclobber; printf '%s\n' "${RUNNER_PID}" > "${PID_FILE}" ) || die "cannot create PID file"
( set -o noclobber; printf 'timestamp\tphase\tchild_pid\tindex\ttemp_c\tutil_pct\tused_mib\tfree_mib\tthermal_slowdown\tmem_available_kib\tdisk_free_kib\tprocess_tree_rss_kib\toutput_kib\n' > "${MONITOR_FILE}" ) || die "cannot create monitor file"

active_child=""
signal_rc=0
final_reason=runner_error

write_status() {
  local rc=$1
  if ! ( set -o noclobber; printf '%s\n' \
      "run_id=${RUN_ID}" \
      "mode=${RUN_KIND}" \
      "pid=${RUNNER_PID}" \
      "exit_code=${rc}" \
      "reason=${final_reason}" \
      "ended_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      "log=${LOG_FILE}" \
      "monitor=${MONITOR_FILE}" > "${STATUS_FILE}" ); then
    echo "ERROR: could not write noclobber status ${STATUS_FILE}" >&2
  fi
}

on_exit() {
  local rc=$?
  trap - EXIT
  if [ -n "${active_child}" ] && kill -0 "${active_child}" 2>/dev/null; then
    kill -TERM "${active_child}" 2>/dev/null || true
    wait "${active_child}" 2>/dev/null || true
  fi
  write_status "${rc}"
  exit "${rc}"
}

on_signal() {
  local name=$1
  case "${name}" in
    HUP) signal_rc=129 ;;
    INT) signal_rc=130 ;;
    TERM) signal_rc=143 ;;
  esac
  final_reason=signal_${name}
  if [ -n "${active_child}" ] && kill -0 "${active_child}" 2>/dev/null; then
    kill -TERM "${active_child}" 2>/dev/null || true
  else
    exit "${signal_rc}"
  fi
}

trap on_exit EXIT
trap 'on_signal HUP' HUP
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM

echo "${DATASET_NAME} standard benchmark guarded runner"
echo "run_id=${RUN_ID} mode=${RUN_KIND} pid=${RUNNER_PID}"
echo "allowed_splits=train,val test_access=forbidden"
echo "output_root=${OUTPUT_ROOT}"
echo "log=${LOG_FILE} monitor=${MONITOR_FILE}"

"${PYTHON}" tools/check_r3ddiff_workspace.py --require-artifacts

read_host_kib() {
  awk '/^MemAvailable:/ {print $2}' /proc/meminfo
}

read_disk_kib() {
  df -Pk "${OUTPUT_ROOT}" | awk 'NR==2 {print $4}'
}

read_output_kib() {
  du -sk "${OUTPUT_ROOT}" | awk '{print $1}'
}

read_process_tree_rss_kib() {
  ps -o rss= -p "${active_child}" --ppid "${active_child}" 2>/dev/null | awk '{sum += $1} END {print sum + 0}'
}

check_host_disk() {
  local mem_kib disk_kib
  mem_kib=$(read_host_kib)
  disk_kib=$(read_disk_kib)
  [[ "${mem_kib}" =~ ^[0-9]+$ ]] || die "cannot read numeric MemAvailable"
  [[ "${disk_kib}" =~ ^[0-9]+$ ]] || die "cannot read numeric disk availability"
  [ "${mem_kib}" -ge $((MIN_HOST_AVAILABLE_GIB * 1024 * 1024)) ] || die "MemAvailable is below ${MIN_HOST_AVAILABLE_GIB} GiB"
  [ "${disk_kib}" -ge $((MIN_DISK_FREE_GIB * 1024 * 1024)) ] || die "disk free is below ${MIN_DISK_FREE_GIB} GiB"
}

check_host_disk
compute_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null) || die "NVML compute-process query failed"
if [ -n "${compute_pids//[[:space:]]/}" ]; then
  die "GPU compute processes are already active: ${compute_pids}"
fi

trim() {
  local value=$1
  value=${value#"${value%%[![:space:]]*}"}
  value=${value%"${value##*[![:space:]]}"}
  printf '%s' "${value}"
}

start_snapshot=$(nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null) || die "NVML start preflight failed"
start_seen=0
while IFS=',' read -r idx name temp util used free_mib thermal; do
  idx=$(trim "${idx}"); name=$(trim "${name}"); temp=$(trim "${temp}"); util=$(trim "${util}")
  used=$(trim "${used}"); free_mib=$(trim "${free_mib}"); thermal=$(trim "${thermal}")
  case ",${PHYSICAL_GPUS}," in
    *,"${idx}",*) ;;
    *) continue ;;
  esac
  start_seen=$((start_seen + 1))
  [ "${name}" = "NVIDIA GeForce RTX 2080 Ti" ] || die "unexpected GPU ${idx}: ${name}"
  [[ "${temp}:${util}:${used}:${free_mib}" =~ ^[0-9]+:[0-9]+:[0-9]+:[0-9]+$ ]] || die "malformed numeric start snapshot for GPU ${idx}"
  [ "${temp}" -le "${MAX_START_TEMP_C}" ] || die "GPU ${idx} start temperature is too high: ${temp}C"
  [ "${util}" -le "${MAX_START_UTIL_PCT}" ] || die "GPU ${idx} is busy: ${util}%"
  [ "${used}" -le "${MAX_START_USED_MIB}" ] || die "GPU ${idx} start used memory is too high: ${used} MiB"
  [ "${free_mib}" -ge "${MIN_START_FREE_MIB}" ] || die "GPU ${idx} start free memory is too low: ${free_mib} MiB"
  [ "${thermal}" = "Not Active" ] || die "GPU ${idx} thermal slowdown is active"
done <<< "${start_snapshot}"
[ "${start_seen}" -eq 4 ] || die "expected four selected GPUs in start snapshot, found ${start_seen}"

env CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}" "${PYTHON}" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable; refusing CPU fallback")
if torch.cuda.device_count() != 4:
    raise SystemExit("expected exactly four visible CUDA devices, got {}".format(torch.cuda.device_count()))
for index in range(4):
    name = torch.cuda.get_device_properties(index).name
    if name != "NVIDIA GeForce RTX 2080 Ti":
        raise SystemExit("unexpected CUDA device {}: {}".format(index, name))
print("four-GPU CUDA preflight passed")
PY

runner_manifest_value=$(
  printf '%s\n' \
    "schema=${GUARD_SCHEMA}" \
    "dataset=${DATASET_NAME}" \
    "seq_len=336" \
    "pred_len=192" \
    "features=M" \
    "channels=${CHANNELS}" \
    "train_rows=${TRAIN_ROWS}" \
    "val_rows=${VAL_ROWS}" \
    "allowed_splits=train,val" \
    "test_access=forbidden" \
    "mode=${RUN_KIND}" \
    "output_root=$(realpath "${OUTPUT_ROOT}")" \
    "cache_dir=$(realpath -m "${CACHE_DIR}")" \
    "train_output_dir=$(realpath -m "${TRAIN_OUTPUT_DIR}")" \
    "memory_root=$(realpath "${MEMORY_ROOT}")" \
    "train_archive_size=$(stat -c %s "${MEMORY_ROOT}/train.npz")" \
    "val_archive_size=$(stat -c %s "${MEMORY_ROOT}/val.npz")" \
    "memory_setting_sha256=$(sha256sum "${MEMORY_ROOT}/setting.txt" | awk '{print $1}')" \
    "trainer_sha256=$(sha256sum "${TRAINER}" | awk '{print $1}')" \
    "cache_builder_sha256=$(sha256sum "${CACHE_BUILDER}" | awk '{print $1}')" \
    "protocol_sha256=${EXPECTED_PROTOCOL_SHA256}" \
    "runner_sha256=$(sha256sum "${BASH_SOURCE[0]}" | awk '{print $1}')" \
    "git_head=${MANIFEST_GIT_HEAD}" \
    "physical_gpus=${PHYSICAL_GPUS}" \
    "logical_gpus=${LOGICAL_GPUS}" \
    "variant=${VARIANT}" \
    "train_seed=${TRAIN_SEED}" \
    "cache_seed=${CACHE_SEED}" \
    "expected_train_sha256=${EXPECTED_TRAIN_SHA256}" \
    "expected_val_sha256=${EXPECTED_VAL_SHA256}" \
    "expected_setting_sha256=${EXPECTED_SETTING_SHA256}" \
    "max_train_queries=${MAX_TRAIN_QUERIES}" \
    "max_val_queries=${MAX_VAL_QUERIES}" \
    "cache_shard_size=${CACHE_SHARD_SIZE}" \
    "retrieval_chunk_size=${RETRIEVAL_CHUNK_SIZE}" \
    "batch_size=${BATCH_SIZE}" \
    "epochs=${EPOCHS}" \
    "min_epochs=${MIN_EPOCHS}" \
    "patience=${PATIENCE}" \
    "max_train_batches=${MAX_TRAIN_BATCHES}" \
    "max_val_batches=${MAX_VAL_BATCHES}" \
    "monitor_interval=${MONITOR_INTERVAL}" \
    "numeric_temp_cap=$([ "${DISABLE_NUMERIC_TEMP_CAP}" = 1 ] && echo none || echo "${MAX_TEMP_C}")" \
    "min_free_mib=${MIN_FREE_MIB}" \
    "min_host_available_gib=${MIN_HOST_AVAILABLE_GIB}" \
    "min_disk_free_gib=${MIN_DISK_FREE_GIB}"
)
if [ -f "${RUNNER_MANIFEST}" ]; then
  existing_manifest=$(<"${RUNNER_MANIFEST}")
  [ "${existing_manifest}" = "${runner_manifest_value}" ] || die "immutable runner manifest differs; refusing resume"
else
  ( set -o noclobber; printf '%s\n' "${runner_manifest_value}" > "${RUNNER_MANIFEST}" ) || die "cannot create immutable runner manifest"
fi

stop_active_child() {
  if [ -n "${active_child}" ] && kill -0 "${active_child}" 2>/dev/null; then
    kill -TERM "${active_child}" 2>/dev/null || true
  fi
}

run_monitored() {
  local phase=$1
  local limit_seconds=$2
  shift 2
  if [ "${limit_seconds}" -gt 0 ]; then
    timeout --signal=TERM --kill-after=30s "${limit_seconds}s" "$@" &
  else
    "$@" &
  fi
  active_child=$!
  local monitor_failed=0
  while kill -0 "${active_child}" 2>/dev/null; do
    if [ "${signal_rc}" -ne 0 ]; then
      stop_active_child
      break
    fi
    local snapshot now mem_kib disk_kib rss_kib output_kib seen
    snapshot=$(nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null) || {
      echo "NVML runtime monitoring failed; stopping ${phase}." >&2
      monitor_failed=1
      stop_active_child
      break
    }
    mem_kib=$(read_host_kib)
    disk_kib=$(read_disk_kib)
    rss_kib=$(read_process_tree_rss_kib)
    output_kib=$(read_output_kib)
    if ! [[ "${mem_kib}" =~ ^[0-9]+$ && "${disk_kib}" =~ ^[0-9]+$ && "${rss_kib}" =~ ^[0-9]+$ && "${output_kib}" =~ ^[0-9]+$ ]]; then
      echo "Host-memory, disk, RSS, or output-size runtime query failed; stopping ${phase}." >&2
      monitor_failed=1
      stop_active_child
      break
    fi
    if [ "${mem_kib}" -lt $((MIN_HOST_AVAILABLE_GIB * 1024 * 1024)) ] || [ "${disk_kib}" -lt $((MIN_DISK_FREE_GIB * 1024 * 1024)) ]; then
      echo "Host-memory/disk safety stop: mem_kib=${mem_kib} disk_kib=${disk_kib}" >&2
      monitor_failed=1
      stop_active_child
      break
    fi
    if [ "${RUN_KIND}" = "preflight" ] && [ "${output_kib}" -ge "${MAX_PREFLIGHT_OUTPUT_KIB}" ]; then
      echo "Preflight output cap reached: output_kib=${output_kib}" >&2
      monitor_failed=1
      stop_active_child
      break
    fi
    now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    seen=0
    while IFS=',' read -r idx temp util used free_mib thermal; do
      idx=$(trim "${idx}"); temp=$(trim "${temp}"); util=$(trim "${util}")
      used=$(trim "${used}"); free_mib=$(trim "${free_mib}"); thermal=$(trim "${thermal}")
      case ",${PHYSICAL_GPUS}," in
        *,"${idx}",*) ;;
        *) continue ;;
      esac
      seen=$((seen + 1))
      if ! [[ "${temp}:${util}:${used}:${free_mib}" =~ ^[0-9]+:[0-9]+:[0-9]+:[0-9]+$ ]]; then
        echo "Malformed NVML runtime field for GPU ${idx}; stopping ${phase}." >&2
        monitor_failed=1
        stop_active_child
        continue
      fi
      if ! printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
          "${now}" "${phase}" "${active_child}" "${idx}" "${temp}" "${util}" "${used}" "${free_mib}" "${thermal}" "${mem_kib}" "${disk_kib}" "${rss_kib}" "${output_kib}" >> "${MONITOR_FILE}"; then
        echo "Monitor append failed; stopping ${phase}." >&2
        monitor_failed=1
        stop_active_child
      fi
      if { [ "${DISABLE_NUMERIC_TEMP_CAP}" = 0 ] && [ "${temp}" -ge "${MAX_TEMP_C}" ]; } \
          || [ "${free_mib}" -lt "${MIN_FREE_MIB}" ] || [ "${thermal}" != "Not Active" ]; then
        echo "GPU safety stop: phase=${phase} gpu=${idx} temp=${temp}C free=${free_mib}MiB thermal=${thermal}" >&2
        monitor_failed=1
        stop_active_child
      fi
    done <<< "${snapshot}"
    if [ "${seen}" -ne 4 ]; then
      echo "NVML runtime snapshot omitted a selected GPU; stopping ${phase}." >&2
      monitor_failed=1
      stop_active_child
    fi
    [ "${monitor_failed}" -eq 0 ] || break
    sleep "${MONITOR_INTERVAL}" || true
  done
  local child_rc=0
  if wait "${active_child}"; then
    child_rc=0
  else
    child_rc=$?
  fi
  active_child=""
  if [ "${signal_rc}" -ne 0 ]; then
    return "${signal_rc}"
  fi
  if [ "${monitor_failed}" -ne 0 ]; then
    return 86
  fi
  return "${child_rc}"
}

phase_limit() {
  if [ "${RUN_KIND}" != "preflight" ]; then
    echo 0
    return
  fi
  local remaining=$((preflight_deadline - $(date +%s)))
  [ "${remaining}" -gt 0 ] || return 124
  echo "${remaining}"
}

run_phase() {
  local phase=$1
  shift
  local limit
  local limit_rc=0
  if limit=$(phase_limit); then
    limit_rc=0
  else
    limit_rc=$?
  fi
  if [ "${limit_rc}" -ne 0 ]; then
    return "${limit_rc}"
  fi
  run_monitored "${phase}" "${limit}" env \
    CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}" \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    PYTHONHASHSEED="${TRAIN_SEED}" \
    "${PYTHON}" -u "${TRAINER}" "${COMMON_TRAIN_ARGS[@]}" "$@"
}

preflight_deadline=0
if [ "${RUN_KIND}" = "preflight" ]; then
  preflight_deadline=$(($(date +%s) + PREFLIGHT_TIMEOUT_SECONDS))
fi

if [ ! -f "${TRAIN_OUTPUT_DIR}/last.pt" ]; then
  echo "Starting controlled-stop phase; expected exit code 75 after atomic epoch 1."
  controlled_rc=0
  if run_phase controlled_stop --stop_after_epoch 1; then
    controlled_rc=0
  else
    controlled_rc=$?
  fi
  if [ "${signal_rc}" -ne 0 ]; then
    exit "${signal_rc}"
  fi
  if [ "${controlled_rc}" -eq 124 ]; then
    final_reason=preflight_timeout
    die "controlled-stop phase exceeded the total 30-minute preflight budget"
  fi
  if [ "${controlled_rc}" -eq 86 ]; then
    final_reason=runtime_safety_stop
    die "controlled-stop phase was stopped by a fail-closed runtime guard"
  fi
  [ "${controlled_rc}" -eq 75 ] || {
    final_reason=controlled_stop_unexpected_rc
    die "controlled-stop phase returned ${controlled_rc}, expected 75"
  }
  for durable_path in "${TRAIN_OUTPUT_DIR}/last.pt" "${TRAIN_OUTPUT_DIR}/best.pt" "${TRAIN_OUTPUT_DIR}/training_metrics.json"; do
    [ -f "${durable_path}" ] || die "controlled stop did not commit durable artifact: ${durable_path}"
  done
  echo "Controlled stop committed epoch 1 successfully."
else
  echo "Existing last checkpoint found; skipping controlled-stop phase and validating it through --resume."
fi

echo "Starting resume phase."
resume_rc=0
if run_phase resume --resume; then
  resume_rc=0
else
  resume_rc=$?
fi
if [ "${signal_rc}" -ne 0 ]; then
  exit "${signal_rc}"
fi
if [ "${resume_rc}" -eq 124 ]; then
  final_reason=preflight_timeout
  die "resume phase exceeded the total 30-minute preflight budget"
fi
if [ "${resume_rc}" -eq 86 ]; then
  final_reason=runtime_safety_stop
  die "resume phase was stopped by a fail-closed runtime guard"
fi
[ "${resume_rc}" -eq 0 ] || {
  final_reason=resume_failed
  die "resume phase returned ${resume_rc}"
}

"${PYTHON}" - "${TRAIN_OUTPUT_DIR}/training_metrics.json" "${RUN_KIND}" <<'PY'
import json
import sys

path, run_kind = sys.argv[1:]
metrics = json.load(open(path, encoding="utf-8"))
if metrics.get("test_loaded") != 0 or metrics.get("test_access") != "forbidden":
    raise SystemExit("training metrics do not prove test-free selection")
if metrics.get("paper_level_eligible") != 0:
    raise SystemExit("selection-stage checkpoint was incorrectly marked paper-level")
if run_kind == "preflight" and metrics.get("preflight_only") != 1:
    raise SystemExit("preflight metrics are missing preflight_only=1")
if int(metrics.get("completed_epoch", 0)) < 2:
    raise SystemExit("resume did not complete the bounded second epoch")
print("train/validation-only recovery metrics verified")
PY

if [ "${RUN_KIND}" = "preflight" ]; then
  final_output_kib=$(read_output_kib)
  [ "${final_output_kib}" -lt "${MAX_PREFLIGHT_OUTPUT_KIB}" ] || die "preflight output reached the 2 GiB cap"
  for gpu_index in 0 1 2 3; do
    max_util=$(awk -F '\t' -v gpu="${gpu_index}" 'NR > 1 && $4 == gpu {if ($6 > max) max=$6} END {print max + 0}' "${MONITOR_FILE}")
    [ "${max_util}" -gt 0 ] || die "GPU ${gpu_index} had no sampled compute utilization"
  done
  final_reason=preflight_complete
  echo "${DATASET_NAME} bounded preflight completed within the 30-minute guard."
else
  final_reason=full_training_complete
  echo "${DATASET_NAME} validation-only full training completed."
fi
