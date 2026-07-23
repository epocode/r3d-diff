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
MANIFEST_GIT_HEAD=${MANIFEST_GIT_HEAD:-$(git rev-parse HEAD)}
OUTPUT_ROOT=${OUTPUT_ROOT:-r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_validation_v1/${RUN_ID:-RUN_ID_REQUIRED}}
PROFILE_NAME=${PROFILE_NAME:-Traffic}
FULL_QUERIES=${FULL_QUERIES:-1565}
EVIDENCE_CLASS=${EVIDENCE_CLASS:-single_seed_diagnostic_validation_only}
SELECTION_SCHEMA=${SELECTION_SCHEMA:-traffic_single_seed_diagnostic_validation_selection_v1}
MONITOR_INTERVAL=${MONITOR_INTERVAL:-5}
MAX_TEMP_C=${MAX_TEMP_C:-83}
MIN_HOST_AVAILABLE_GIB=${MIN_HOST_AVAILABLE_GIB:-200}
MIN_DISK_FREE_GIB=${MIN_DISK_FREE_GIB:-512}
MAX_OUTPUT_GIB=${MAX_OUTPUT_GIB:-400}
MAX_WALL_SECONDS=${MAX_WALL_SECONDS:-0}
PART_IO_MODE=${PART_IO_MODE:-legacy}
POWER_SPECS=${POWER_SPECS:-"0.5 power_0p5;1.0 power_1p0;2.0 power_2p0"}
SELECTOR_POWERS=${SELECTOR_POWERS:-"0.5,1.0,2.0"}
POWER_SELECTION_MODE=${POWER_SELECTION_MODE:-validation_selected}
EXPECTED_PRIOR_MODE=${EXPECTED_PRIOR_MODE:-similarity}
EXPECTED_SHRINK_ALPHA=${EXPECTED_SHRINK_ALPHA:-0.5}
EXPECTED_JOINT_UNCERT_WEIGHT=${EXPECTED_JOINT_UNCERT_WEIGHT:-1.0}

CHECKPOINT=${CHECKPOINT:-r3ddiff_analysis/traffic_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260718T114028Z/trainer/best.pt}
CACHE_DIR=${CACHE_DIR:-r3ddiff_analysis/traffic_standard_benchmark/compact_cache_full_v1}
PROTOCOL=${PROTOCOL:-r3ddiff_analysis/traffic_single_seed_diagnostic_validation_protocol_v1.json}
SAMPLER=tools/sample_r3ddiff_compact_validation.py
SELECTOR=tools/select_r3ddiff_single_seed_validation.py
EXPECTED_CHECKPOINT_SHA256=${EXPECTED_CHECKPOINT_SHA256:-752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520}
EXPECTED_MODEL_SHA256=${EXPECTED_MODEL_SHA256:-97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0}
EXPECTED_CACHE_IDENTITY=${EXPECTED_CACHE_IDENTITY:-6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43}
EXPECTED_CACHE_MANIFEST_SHA256=${EXPECTED_CACHE_MANIFEST_SHA256:-cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73}
EXPECTED_PROTOCOL_SHA256=${EXPECTED_PROTOCOL_SHA256:-f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067}

die() { echo "ERROR: $*" >&2; exit 1; }

case "${PART_IO_MODE}" in
  legacy) PART_IO_ARGS=() ;;
  optimized) PART_IO_ARGS=(--async_part_writes --uncompressed_parts) ;;
  *) die "PART_IO_MODE must be legacy or optimized" ;;
esac

case "${MODE}" in
  dry-run)
    MAX_QUERIES=${FULL_QUERIES}; NUM_SAMPLES=100; RUN_KIND=full; DRY_RUN=1 ;;
  preflight)
    MAX_QUERIES=4; NUM_SAMPLES=4; RUN_KIND=preflight; DRY_RUN=0 ;;
  full)
    MAX_QUERIES=${FULL_QUERIES}; NUM_SAMPLES=100; RUN_KIND=full; DRY_RUN=0 ;;
  *) die "MODE must be dry-run, preflight, or full" ;;
esac

sample_command() {
  local power=$1 name=$2
  printf 'env CUDA_VISIBLE_DEVICES=%q CUBLAS_WORKSPACE_CONFIG=%q PYTHONHASHSEED=2021 %q -u %q' "${PHYSICAL_GPUS}" ':4096:8' "${PYTHON}" "${SAMPLER}"
  printf ' %q' \
    --checkpoint "${CHECKPOINT}" --cache_dir "${CACHE_DIR}" --output_dir "${OUTPUT_ROOT}/${name}" \
    --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
    --expected_cache_identity "${EXPECTED_CACHE_IDENTITY}" --expected_cache_manifest_sha256 "${EXPECTED_CACHE_MANIFEST_SHA256}" \
    --expected_prior_mode "${EXPECTED_PRIOR_MODE}" --expected_shrink_alpha "${EXPECTED_SHRINK_ALPHA}" \
    --expected_joint_uncert_weight "${EXPECTED_JOINT_UNCERT_WEIGHT}" \
    --protocol_sha256 "${EXPECTED_PROTOCOL_SHA256}" --uncert_noise_power "${power}" \
    --num_samples "${NUM_SAMPLES}" --sample_steps 20 --query_chunk_size 4 --max_queries "${MAX_QUERIES}" --seed 2021 \
    --dataset "${PROFILE_NAME}" --evidence_class "${EVIDENCE_CLASS}" \
    "${PART_IO_ARGS[@]}"
  printf '\n'
}

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "${PROFILE_NAME} single-seed validation runner"
  echo "Dry run only. No file or directory was created."
  echo "allowed_split=val test_access=forbidden powers=${SELECTOR_POWERS} samples=100"
  IFS=';' read -ra power_specs <<<"${POWER_SPECS}"
  for spec in "${power_specs[@]}"; do
    read -r power name <<<"${spec}"
    sample_command "${power}" "${name}"
  done
  printf '%q -u %q' "${PYTHON}" "${SELECTOR}"
  printf ' %q' --output_root "${OUTPUT_ROOT}" --protocol_sha256 "${EXPECTED_PROTOCOL_SHA256}" \
    --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
    --expected_queries "${FULL_QUERIES}" --chunk_size 1 --dataset "${PROFILE_NAME}" \
    --selection_schema "${SELECTION_SCHEMA}" --evidence_class "${EVIDENCE_CLASS}" \
    --powers "${SELECTOR_POWERS}" --power_selection_mode "${POWER_SELECTION_MODE}"
  printf '\n'
  exit 0
fi

[ -n "${RUN_ID}" ] || die "RUN_ID is required"
"${PYTHON}" - "${RUN_ID}" <<'PY'
import datetime, sys
value=sys.argv[1]
parsed=datetime.datetime.strptime(value, "%Y%m%dT%H%M%SZ")
if parsed.strftime("%Y%m%dT%H%M%SZ") != value: raise SystemExit("invalid RUN_ID")
PY

if [ "${MODE}" = full ]; then
  [ "${CONFIRM_LONG_STANDARD_VALIDATION:-${CONFIRM_LONG_TRAFFIC_VALIDATION:-0}}" = 1 ] || die "full mode requires CONFIRM_LONG_STANDARD_VALIDATION=1"
  [ "${ACK_SINGLE_SEED_VALIDATION:-${ACK_SINGLE_SEED_DIAGNOSTIC:-0}}" = 1 ] || die "full mode requires ACK_SINGLE_SEED_VALIDATION=1"
  [ "${ACK_TEST_FREE_SELECTION:-0}" = 1 ] || die "full mode requires ACK_TEST_FREE_SELECTION=1"
else
  [ "${CONFIRM_BOUNDED_PREFLIGHT:-0}" = 1 ] || die "preflight requires CONFIRM_BOUNDED_PREFLIGHT=1"
fi
[ "${ACK_PROTOCOL_SHA256:-}" = "${EXPECTED_PROTOCOL_SHA256}" ] || die "protocol acknowledgement differs"
[ "$(sha256sum "${PROTOCOL}" | awk '{print $1}')" = "${EXPECTED_PROTOCOL_SHA256}" ] || die "protocol SHA256 differs"
[ "$(sha256sum "${CHECKPOINT}" | awk '{print $1}')" = "${EXPECTED_CHECKPOINT_SHA256}" ] || die "checkpoint SHA256 differs"
[ "$(sha256sum "${CACHE_DIR}/manifest.json" | awk '{print $1}')" = "${EXPECTED_CACHE_MANIFEST_SHA256}" ] || die "cache manifest SHA256 differs"
[ "${PHYSICAL_GPUS}" = 0,1,2,3 ] || die "physical GPUs are frozen to 0,1,2,3"
[ -z "$(git status --porcelain)" ] || die "worktree must be clean"

mapfile -t gpu_rows < <(nvidia-smi --query-gpu=index,name,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader,nounits)
[ "${#gpu_rows[@]}" -eq 4 ] || die "expected four GPUs"
for row in "${gpu_rows[@]}"; do
  IFS=',' read -r index name temp used util <<<"${row}"
  name=$(echo "${name}" | xargs); temp=$(echo "${temp}" | xargs); used=$(echo "${used}" | xargs); util=$(echo "${util}" | xargs)
  [ "${name}" = "NVIDIA GeForce RTX 2080 Ti" ] || die "unexpected GPU ${index}: ${name}"
  [ "${temp}" -lt 45 ] && [ "${used}" -le 256 ] && [ "${util}" -le 5 ] || die "GPU ${index} is not idle/cool"
done
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ] || die "GPU compute process already exists"
awk -v minimum=$((MIN_HOST_AVAILABLE_GIB*1024*1024)) '/MemAvailable:/ {exit !($2>=minimum)}' /proc/meminfo || die "insufficient host memory"
disk_kib=$(df -Pk . | awk 'NR==2 {print $4}')
[ "${disk_kib}" -ge $((MIN_DISK_FREE_GIB*1024*1024)) ] || die "insufficient disk"

mkdir -p "$(dirname "${OUTPUT_ROOT}")"
if [ -e "${OUTPUT_ROOT}" ]; then
  [ -f "${OUTPUT_ROOT}/runner_manifest.txt" ] || die "existing output lacks immutable manifest"
else
  mkdir "${OUTPUT_ROOT}"
fi
GLOBAL_LOCK=r3ddiff_analysis/traffic_standard_benchmark/.four_gpu.lock
exec 9>"${GLOBAL_LOCK}"
flock -n 9 || die "four-GPU experiment lock is busy"
exec 8>"${OUTPUT_ROOT}/.runner.lock"
flock -n 8 || die "output runner lock is busy"

LOG=${OUTPUT_ROOT}/validation_${RUN_ID}.log
PID_FILE=${OUTPUT_ROOT}/validation_${RUN_ID}.pid
STATUS=${OUTPUT_ROOT}/validation_${RUN_ID}.status
MONITOR=${OUTPUT_ROOT}/gpu_monitor_${RUN_ID}.tsv
MANIFEST=${OUTPUT_ROOT}/runner_manifest.txt
child_pid=
finalized=0
runner_started_epoch=$(date -u +%s)
finalize_failure() {
  local rc=$?
  if [ -n "${child_pid}" ]; then kill -TERM "${child_pid}" 2>/dev/null || true; fi
  if [ "${finalized}" -eq 0 ]; then
    local tmp_status=${STATUS}.tmp.${RUNNER_PID}
    printf 'run_id=%s\nmode=%s\npid=%s\nexit_code=%s\nreason=failed_closed\nended_at=%s\nlog=%s\nmonitor=%s\n' \
      "${RUN_ID}" "${MODE}" "${RUNNER_PID}" "${rc}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp_status}" || true
    mv "${tmp_status}" "${STATUS}" 2>/dev/null || true
  fi
}
trap finalize_failure EXIT
manifest_value=$(printf '%s\n' \
  "schema=standard_single_seed_validation_runner_v1" "mode=${MODE}" "dataset=${PROFILE_NAME}" \
  "git_head=${MANIFEST_GIT_HEAD}" "output_root=$(realpath "${OUTPUT_ROOT}")" \
  "protocol_sha256=${EXPECTED_PROTOCOL_SHA256}" "checkpoint_sha256=${EXPECTED_CHECKPOINT_SHA256}" \
  "model_sha256=${EXPECTED_MODEL_SHA256}" "cache_identity=${EXPECTED_CACHE_IDENTITY}" \
  "cache_manifest_sha256=${EXPECTED_CACHE_MANIFEST_SHA256}" "allowed_split=val" "test_access=forbidden" \
  "max_queries=${MAX_QUERIES}" "num_samples=${NUM_SAMPLES}" "powers=${SELECTOR_POWERS}" \
  "power_selection_mode=${POWER_SELECTION_MODE}" \
  "expected_prior_mode=${EXPECTED_PRIOR_MODE}" "expected_shrink_alpha=${EXPECTED_SHRINK_ALPHA}" \
  "expected_joint_uncert_weight=${EXPECTED_JOINT_UNCERT_WEIGHT}" \
  "evidence_class=${EVIDENCE_CLASS}" "selection_schema=${SELECTION_SCHEMA}" "max_wall_seconds=${MAX_WALL_SECONDS}" \
  "part_io_mode=${PART_IO_MODE}" \
  "sampler_sha256=$(sha256sum "${SAMPLER}" | awk '{print $1}')" "selector_sha256=$(sha256sum "${SELECTOR}" | awk '{print $1}')")
if [ -f "${MANIFEST}" ]; then
  [ "$(cat "${MANIFEST}")" = "${manifest_value}" ] || die "immutable runner manifest differs"
else
  ( set -o noclobber; printf '%s\n' "${manifest_value}" >"${MANIFEST}" )
fi
( set -o noclobber; printf '%s\n' "${RUNNER_PID}" >"${PID_FILE}" ) || die "PID file exists"
printf 'timestamp\tphase\tchild_pid\tindex\ttemp_c\tutil_pct\tused_mib\tfree_mib\tthermal_slowdown\tmem_available_kib\tdisk_free_kib\toutput_kib\n' >"${MONITOR}"

phase=initializing
measure_output_kib() {
  local _attempt value
  for _attempt in 1 2 3 4 5; do
    value=$(du -sk "${OUTPUT_ROOT}" 2>/dev/null | awk '{print $1}' || true)
    if [[ "${value}" =~ ^[0-9]+$ ]]; then
      printf '%s\n' "${value}"
      return 0
    fi
    sleep 1
  done
  return 1
}

monitor() {
  while [ -n "${child_pid}" ] && kill -0 "${child_pid}" 2>/dev/null; do
    now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    mem=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
    disk=$(df -Pk . | awk 'NR==2 {print $4}')
    elapsed=$(( $(date -u +%s) - runner_started_epoch ))
    bad=0
    if ! output=$(measure_output_kib); then
      output=-1
      bad=1
    fi
    while IFS=',' read -r index temp util used free slow; do
      index=$(echo "${index}"|xargs); temp=$(echo "${temp}"|xargs); util=$(echo "${util}"|xargs); used=$(echo "${used}"|xargs); free=$(echo "${free}"|xargs); slow=$(echo "${slow}"|xargs)
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${now}" "${phase}" "${child_pid}" "${index}" "${temp}" "${util}" "${used}" "${free}" "${slow}" "${mem}" "${disk}" "${output}" >>"${MONITOR}"
      [ "${temp}" -lt "${MAX_TEMP_C}" ] && [ "${slow}" = "Not Active" ] || bad=1
    done < <(nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits) || bad=1
    [ "${mem}" -ge $((MIN_HOST_AVAILABLE_GIB*1024*1024)) ] || bad=1
    [ "${disk}" -ge $((MIN_DISK_FREE_GIB*1024*1024)) ] || bad=1
    [ "${output}" -ge 0 ] && [ "${output}" -le $((MAX_OUTPUT_GIB*1024*1024)) ] || bad=1
    [ "${MAX_WALL_SECONDS}" -eq 0 ] || [ "${elapsed}" -lt "${MAX_WALL_SECONDS}" ] || bad=1
    if [ "${bad}" -ne 0 ]; then kill -TERM "${child_pid}" 2>/dev/null || true; return 1; fi
    sleep "${MONITOR_INTERVAL}"
  done
}

run_guarded() {
  phase=$1; shift
  "$@" & child_pid=$!
  monitor & local monitor_pid=$!
  set +e; wait "${child_pid}"; local rc=$?; set -e
  wait "${monitor_pid}" || { [ "${rc}" -ne 0 ] || rc=70; }
  child_pid=
  [ "${rc}" -eq 0 ] || return "${rc}"
}

exec > >(tee -a "${LOG}") 2>&1
echo "${PROFILE_NAME} single-seed validation runner run_id=${RUN_ID} mode=${MODE} pid=${RUNNER_PID}"
IFS=';' read -ra power_specs <<<"${POWER_SPECS}"
for spec in "${power_specs[@]}"; do
  read -r power name <<<"${spec}"
  phase="sample_${name}"
  run_guarded "${phase}" env CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}" CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=2021 \
    "${PYTHON}" -u "${SAMPLER}" --checkpoint "${CHECKPOINT}" --cache_dir "${CACHE_DIR}" --output_dir "${OUTPUT_ROOT}/${name}" \
    --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
    --expected_cache_identity "${EXPECTED_CACHE_IDENTITY}" --expected_cache_manifest_sha256 "${EXPECTED_CACHE_MANIFEST_SHA256}" \
    --expected_prior_mode "${EXPECTED_PRIOR_MODE}" --expected_shrink_alpha "${EXPECTED_SHRINK_ALPHA}" \
    --expected_joint_uncert_weight "${EXPECTED_JOINT_UNCERT_WEIGHT}" \
    --protocol_sha256 "${EXPECTED_PROTOCOL_SHA256}" --uncert_noise_power "${power}" --num_samples "${NUM_SAMPLES}" \
    --sample_steps 20 --query_chunk_size 4 --max_queries "${MAX_QUERIES}" --seed 2021 \
    --dataset "${PROFILE_NAME}" --evidence_class "${EVIDENCE_CLASS}" "${PART_IO_ARGS[@]}"
done
phase=validation_selection
run_guarded "${phase}" "${PYTHON}" -u "${SELECTOR}" --output_root "${OUTPUT_ROOT}" \
  --protocol_sha256 "${EXPECTED_PROTOCOL_SHA256}" --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" \
  --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" --expected_queries "${MAX_QUERIES}" --chunk_size 1 \
  --dataset "${PROFILE_NAME}" --selection_schema "${SELECTION_SCHEMA}" --evidence_class "${EVIDENCE_CLASS}" \
  --powers "${SELECTOR_POWERS}" --power_selection_mode "${POWER_SELECTION_MODE}"

reason=$([ "${MODE}" = full ] && echo validation_selection_complete || echo preflight_complete)
tmp_status=${STATUS}.tmp.${RUNNER_PID}
printf 'run_id=%s\nmode=%s\npid=%s\nexit_code=0\nreason=%s\nended_at=%s\nlog=%s\nmonitor=%s\n' \
  "${RUN_ID}" "${MODE}" "${RUNNER_PID}" "${reason}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp_status}"
mv "${tmp_status}" "${STATUS}"
finalized=1
echo "${PROFILE_NAME} single-seed validation selection completed."
