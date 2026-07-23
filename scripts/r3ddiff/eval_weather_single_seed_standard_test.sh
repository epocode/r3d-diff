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
MANIFEST_GIT_HEAD=${MANIFEST_GIT_HEAD:-$(git rev-parse HEAD)}
OUTPUT_ROOT=${OUTPUT_ROOT:-r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/${RUN_ID:-RUN_ID_REQUIRED}}
PART_IO_MODE=${PART_IO_MODE:-optimized}
MONITOR_INTERVAL=${MONITOR_INTERVAL:-5}
MAX_TEMP_C=${MAX_TEMP_C:-80}
MIN_HOST_AVAILABLE_GIB=${MIN_HOST_AVAILABLE_GIB:-64}
MIN_DISK_FREE_GIB=${MIN_DISK_FREE_GIB:-64}
MAX_OUTPUT_GIB=${MAX_OUTPUT_GIB:-32}
MAX_WALL_SECONDS=${MAX_WALL_SECONDS:-28800}
DISABLE_NUMERIC_TEMP_CAP=${DISABLE_NUMERIC_TEMP_CAP:-0}
TEMPERATURE_POLICY_AMENDMENT=r3ddiff_analysis/weather_no_retrieval_temperature_policy_amendment_2026-07-23.json
EXPECTED_TEMPERATURE_POLICY_SHA256=29b0ccbb27888d3821017a8f6c8d439627f0b33f951078626db0fb4b787e815f

CHECKPOINT=${CHECKPOINT:-r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/trainer/best.pt}
TRAINING_CACHE_DIR=${TRAINING_CACHE_DIR:-r3ddiff_analysis/weather_standard_benchmark/compact_cache_full_v1}
MEMORY_DIR=${MEMORY_DIR:-r3ddiff_memory/long_term_forecast_weather_336_192_PatchTST_R3DStrongBackbone}
VALIDATION_SELECTION=${VALIDATION_SELECTION:-r3ddiff_analysis/weather_standard_benchmark/single_seed_validation/seed_2021/20260722T154003Z/validation_selection.json}
VALIDATION_PROTOCOL=${VALIDATION_PROTOCOL:-r3ddiff_analysis/weather_standard_validation_protocol_v1.json}
TEST_PROTOCOL=${TEST_PROTOCOL:-r3ddiff_analysis/weather_single_seed_standard_test_protocol_v1.json}
SAMPLER=tools/sample_r3ddiff_compact_test.py
SCORER=tools/score_r3ddiff_frozen_test.py

EXPECTED_CHECKPOINT_SHA256=${EXPECTED_CHECKPOINT_SHA256:-017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f}
EXPECTED_MODEL_SHA256=${EXPECTED_MODEL_SHA256:-f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2}
EXPECTED_TRAINING_CACHE_IDENTITY=582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf
EXPECTED_TRAINING_CACHE_MANIFEST_SHA256=a97e0d2739531a2686ad29c281d481319351a2f188c4245126c56d782cdd8350
EXPECTED_TRAIN_SHA256=ce748e7fcde782700d2323ed29e1f0b476a6317e6ffd8e07f941c4e15234a950
EXPECTED_TRAIN_SIZE=2208114305
EXPECTED_TEST_SIZE=307007589
EXPECTED_TRAIN_ZIP_IDENTITY=32bdc0fda04cbf5a38dc4aadc2cda422b1f0af551bd63b927ac64fcdcd27c304
EXPECTED_TEST_ZIP_IDENTITY=3e7e9c8c67675050e3ecf4eb87c2a3df60615c35affb19749df429fe41cedc8b
EXPECTED_VALIDATION_SELECTION_SHA256=${EXPECTED_VALIDATION_SELECTION_SHA256:-51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3}
EXPECTED_VALIDATION_PROTOCOL_SHA256=${EXPECTED_VALIDATION_PROTOCOL_SHA256:-415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e}
EXPECTED_TEST_PROTOCOL_SHA256=${EXPECTED_TEST_PROTOCOL_SHA256:-92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835}
EXPECTED_TEST_CACHE_BUILDER_SHA256=5f90472177b374049b4ab539d44b7a622aa8f0373ea978fc2990e8e7aed12d1a
EXPECTED_SAMPLER_SHA256=a229c2a5aa0423918dde67f65e93488e532cd84c7c1f08de4bc5e450b34169c7
EXPECTED_SCORER_SHA256=79bf34b8ace69405e8b85e81b61bc79211c3b7db67d5ea6505dc1aabb27f501f
[ -z "${EXPECTED_SAMPLER_SHA256_OVERRIDE:-}" ] || EXPECTED_SAMPLER_SHA256=${EXPECTED_SAMPLER_SHA256_OVERRIDE}

EXPECTED_TEST_QUERIES=10348
EXPECTED_PARTS=2587
SELECTED_POWER=${SELECTED_POWER:-0.5}
CRPS_SUM_SCALE=${CRPS_SUM_SCALE:-3.0}
CRPS_RESIDUAL_SCALE=${CRPS_RESIDUAL_SCALE:-0.5}
CRPS_SUM_METRIC_SUM_SCALE=${CRPS_SUM_METRIC_SUM_SCALE:-1.5}
CRPS_SUM_METRIC_RESIDUAL_SCALE=${CRPS_SUM_METRIC_RESIDUAL_SCALE:-0.75}
SAMPLE_SCHEMA=${SAMPLE_SCHEMA:-r3ddiff_compact_standard_test_samples_v1}
RESULT_SCHEMA=${RESULT_SCHEMA:-weather_single_seed_standard_test_metrics_v1}
SELECTION_SCHEMA=${SELECTION_SCHEMA:-weather_single_seed_validation_selection_v1}
EVIDENCE_CLASS=${EVIDENCE_CLASS:-single_seed_standard_benchmark_test}
COMPLETE_SCHEMA=${COMPLETE_SCHEMA:-weather_single_seed_standard_test_complete_v1}
EXPECTED_PRIOR_MODE=${EXPECTED_PRIOR_MODE:-similarity}
EXPECTED_SHRINK_ALPHA=${EXPECTED_SHRINK_ALPHA:-0.5}
EXPECTED_JOINT_UNCERT_WEIGHT=${EXPECTED_JOINT_UNCERT_WEIGHT:-1.0}
RESOURCE_BUDGET_ACK=${RESOURCE_BUDGET_ACK:-8H_32G}
EXPECTED_MAX_OUTPUT_GIB=${EXPECTED_MAX_OUTPUT_GIB:-32}
EXPECTED_MAX_WALL_SECONDS=${EXPECTED_MAX_WALL_SECONDS:-28800}
MODEL_LABEL=${MODEL_LABEL:-Full R3D}

die() { echo "ERROR: $*" >&2; exit 1; }

case "${PART_IO_MODE}" in
  optimized) PART_IO_ARGS=(--async_part_writes --uncompressed_parts) ;;
  *) die "Weather standard test requires PART_IO_MODE=optimized" ;;
esac

common_profile_args=(
  --dataset Weather
  --sample_schema "${SAMPLE_SCHEMA}"
  --evidence_class "${EVIDENCE_CLASS}"
  --selection_schema "${SELECTION_SCHEMA}"
  --selected_power "${SELECTED_POWER}"
  --crps_sum_scale "${CRPS_SUM_SCALE}"
  --crps_residual_scale "${CRPS_RESIDUAL_SCALE}"
  --crps_sum_metric_sum_scale "${CRPS_SUM_METRIC_SUM_SCALE}"
  --crps_sum_metric_residual_scale "${CRPS_SUM_METRIC_RESIDUAL_SCALE}"
  --historically_test_exposed 1
  --prospective_untouched 0
  --paper_level_eligible 0
)
sampler_variant_args=(
  --expected_prior_mode "${EXPECTED_PRIOR_MODE}"
  --expected_shrink_alpha "${EXPECTED_SHRINK_ALPHA}"
  --expected_joint_uncert_weight "${EXPECTED_JOINT_UNCERT_WEIGHT}"
)

sample_command() {
  printf 'env PYTHONPATH=%q CUDA_VISIBLE_DEVICES=%q CUBLAS_WORKSPACE_CONFIG=%q PYTHONHASHSEED=2021 %q -u %q' \
    "${REPO_ROOT}" "${PHYSICAL_GPUS}" ':4096:8' "${PYTHON}" "${SAMPLER}"
  printf ' %q' \
    --checkpoint "${CHECKPOINT}" --training_cache_dir "${TRAINING_CACHE_DIR}" \
    --memory_dir "${MEMORY_DIR}" --output_dir "${OUTPUT_ROOT}" \
    --validation_selection "${VALIDATION_SELECTION}" \
    --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" \
    --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
    --expected_training_cache_identity "${EXPECTED_TRAINING_CACHE_IDENTITY}" \
    --expected_training_cache_manifest_sha256 "${EXPECTED_TRAINING_CACHE_MANIFEST_SHA256}" \
    --expected_train_sha256 "${EXPECTED_TRAIN_SHA256}" --expected_train_size "${EXPECTED_TRAIN_SIZE}" \
    --expected_test_size "${EXPECTED_TEST_SIZE}" --expected_train_zip_identity "${EXPECTED_TRAIN_ZIP_IDENTITY}" \
    --expected_test_zip_identity "${EXPECTED_TEST_ZIP_IDENTITY}" \
    --expected_validation_selection_sha256 "${EXPECTED_VALIDATION_SELECTION_SHA256}" \
    --expected_validation_protocol_sha256 "${EXPECTED_VALIDATION_PROTOCOL_SHA256}" \
    --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
    --expected_test_queries "${EXPECTED_TEST_QUERIES}" --num_samples 100 --sample_steps 20 \
    --query_chunk_size 4 --test_cache_shard_size 128 --seed 2021 \
    "${common_profile_args[@]}" "${sampler_variant_args[@]}" "${PART_IO_ARGS[@]}"
  printf '\n'
}

score_command() {
  printf 'env PYTHONPATH=%q %q -u %q' "${REPO_ROOT}" "${PYTHON}" "${SCORER}"
  printf ' %q' \
    --sample_root "${OUTPUT_ROOT}" --validation_selection "${VALIDATION_SELECTION}" \
    --expected_validation_selection_sha256 "${EXPECTED_VALIDATION_SELECTION_SHA256}" \
    --expected_validation_protocol_sha256 "${EXPECTED_VALIDATION_PROTOCOL_SHA256}" \
    --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
    --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" \
    --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
    --expected_test_queries "${EXPECTED_TEST_QUERIES}" --expected_num_samples 100 \
    --query_chunk_size 4 --result_schema "${RESULT_SCHEMA}" "${common_profile_args[@]}"
  printf '\n'
}

case "${MODE}" in
  dry-run)
    echo "Weather seed-2021 ${MODEL_LABEL} standard-test runner"
    echo "Dry run only. Weather test archive was not opened and no output was created."
    echo "frozen power=0.5 samples=100 parts=2587"
    echo "CRPS scales=(3.0,0.5); CRPS_SUM scales=(1.5,0.75); validation reselection forbidden"
    echo "reserve=8 hours/32 GiB; no CPU fallback; no other seed"
    if [ "${DISABLE_NUMERIC_TEMP_CAP}" = 1 ]; then
      echo "temperature_policy=no numeric runtime cap; hardware thermal slowdown remains fail-closed"
    fi
    sample_command
    score_command
    exit 0
    ;;
  full) ;;
  *) die "MODE must be dry-run or full" ;;
esac

[ -n "${RUN_ID}" ] || die "RUN_ID is required"
"${PYTHON}" - "${RUN_ID}" <<'PY'
import datetime, sys
value = sys.argv[1]
parsed = datetime.datetime.strptime(value, "%Y%m%dT%H%M%SZ")
if parsed.strftime("%Y%m%dT%H%M%SZ") != value:
    raise SystemExit("invalid RUN_ID")
PY
"${PYTHON}" - "${ATTEMPT_ID}" <<'PY'
import datetime, sys
value = sys.argv[1]
parsed = datetime.datetime.strptime(value, "%Y%m%dT%H%M%SZ")
if parsed.strftime("%Y%m%dT%H%M%SZ") != value:
    raise SystemExit("invalid ATTEMPT_ID")
PY
[ "${CONFIRM_LONG_WEATHER_TEST:-0}" = 1 ] || die "full mode requires CONFIRM_LONG_WEATHER_TEST=1"
[ "${ACK_SINGLE_SEED_STANDARD_TEST:-0}" = 1 ] || die "full mode requires ACK_SINGLE_SEED_STANDARD_TEST=1"
[ "${ACK_HISTORICALLY_TEST_EXPOSED:-0}" = 1 ] || die "full mode requires ACK_HISTORICALLY_TEST_EXPOSED=1"
[ "${ACK_RESOURCE_BUDGET:-}" = "${RESOURCE_BUDGET_ACK}" ] || die "full mode requires ACK_RESOURCE_BUDGET=${RESOURCE_BUDGET_ACK}"
[ "${ACK_PROTOCOL_SHA256:-}" = "${EXPECTED_TEST_PROTOCOL_SHA256}" ] || die "test protocol acknowledgement differs"
[ "${PHYSICAL_GPUS}" = 0,1,2,3 ] || die "physical GPUs are frozen to 0,1,2,3"
[ "${DISABLE_NUMERIC_TEMP_CAP}" = 0 ] || [ "${DISABLE_NUMERIC_TEMP_CAP}" = 1 ] || die "DISABLE_NUMERIC_TEMP_CAP must be 0 or 1"
if [ "${DISABLE_NUMERIC_TEMP_CAP}" = 1 ]; then
  [ "${ACK_NO_NUMERIC_GPU_TEMP_CAP:-0}" = 1 ] || die "temperature policy amendment acknowledgement is missing"
  [ "$(sha256sum "${TEMPERATURE_POLICY_AMENDMENT}" | awk '{print $1}')" = "${EXPECTED_TEMPERATURE_POLICY_SHA256}" ] || die "temperature policy amendment SHA256 differs"
else
  [ "${MAX_TEMP_C}" = 80 ] || die "numeric temperature gate differs"
fi
[ "${MIN_HOST_AVAILABLE_GIB}" = 64 ] || die "host-memory gate differs"
[ "${MIN_DISK_FREE_GIB}" = 64 ] && [ "${MAX_OUTPUT_GIB}" = "${EXPECTED_MAX_OUTPUT_GIB}" ] || die "disk/output gates are frozen"
[ "${MAX_WALL_SECONDS}" = "${EXPECTED_MAX_WALL_SECONDS}" ] && [ "${MONITOR_INTERVAL}" = 5 ] || die "wall/monitor gates are frozen"
[ -x "${PYTHON}" ] || die "Python executable is missing"
for path in "${CHECKPOINT}" "${TRAINING_CACHE_DIR}/manifest.json" "${MEMORY_DIR}/train.npz" \
  "${MEMORY_DIR}/test.npz" "${MEMORY_DIR}/setting.txt" "${VALIDATION_SELECTION}" \
  "${VALIDATION_PROTOCOL}" "${TEST_PROTOCOL}" "${SAMPLER}" "${SCORER}"; do
  [ -f "${path}" ] || die "required artifact is missing: ${path}"
done
[ "$(sha256sum "${CHECKPOINT}" | awk '{print $1}')" = "${EXPECTED_CHECKPOINT_SHA256}" ] || die "checkpoint SHA256 differs"
[ "$(sha256sum "${TRAINING_CACHE_DIR}/manifest.json" | awk '{print $1}')" = "${EXPECTED_TRAINING_CACHE_MANIFEST_SHA256}" ] || die "training cache manifest differs"
[ "$(sha256sum "${VALIDATION_SELECTION}" | awk '{print $1}')" = "${EXPECTED_VALIDATION_SELECTION_SHA256}" ] || die "validation selection differs"
[ "$(sha256sum "${VALIDATION_PROTOCOL}" | awk '{print $1}')" = "${EXPECTED_VALIDATION_PROTOCOL_SHA256}" ] || die "validation protocol differs"
[ "$(sha256sum "${TEST_PROTOCOL}" | awk '{print $1}')" = "${EXPECTED_TEST_PROTOCOL_SHA256}" ] || die "test protocol differs"
[ "$(sha256sum tools/r3ddiff_compact_test_cache.py | awk '{print $1}')" = "${EXPECTED_TEST_CACHE_BUILDER_SHA256}" ] || die "test cache builder differs"
[ "$(sha256sum "${SAMPLER}" | awk '{print $1}')" = "${EXPECTED_SAMPLER_SHA256}" ] || die "test sampler differs"
[ "$(sha256sum "${SCORER}" | awk '{print $1}')" = "${EXPECTED_SCORER_SHA256}" ] || die "test scorer differs"
[ -z "$(git status --porcelain)" ] || die "worktree must be clean"
"${PYTHON}" tools/check_r3ddiff_workspace.py --require-artifacts

mapfile -t gpu_rows < <(nvidia-smi --query-gpu=index,name,temperature.gpu,memory.used,utilization.gpu,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits)
[ "${#gpu_rows[@]}" -eq 4 ] || die "expected four GPUs"
for row in "${gpu_rows[@]}"; do
  IFS=',' read -r index name temp used util slow <<<"${row}"
  name=$(echo "${name}" | xargs); temp=$(echo "${temp}" | xargs); used=$(echo "${used}" | xargs)
  util=$(echo "${util}" | xargs); slow=$(echo "${slow}" | xargs)
  [ "${name}" = "NVIDIA GeForce RTX 2080 Ti" ] || die "unexpected GPU ${index}: ${name}"
  [ "${temp}" -lt 45 ] && [ "${used}" -le 256 ] && [ "${util}" -le 5 ] || die "GPU ${index} is not idle/cool"
  [ "${slow}" = "Not Active" ] || die "GPU ${index} thermal slowdown is active"
done
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ] || die "GPU compute process already exists"
awk -v minimum=$((MIN_HOST_AVAILABLE_GIB*1024*1024)) '/MemAvailable:/ {exit !($2>=minimum)}' /proc/meminfo || die "insufficient host memory"
disk_kib=$(df -Pk . | awk 'NR==2 {print $4}')
[ "${disk_kib}" -ge $((MIN_DISK_FREE_GIB*1024*1024)) ] || die "insufficient disk"

mkdir -p "$(dirname "${OUTPUT_ROOT}")"
if [ -e "${OUTPUT_ROOT}" ]; then
  [ -f "${OUTPUT_ROOT}/runner_manifest.txt" ] || die "existing output lacks immutable runner manifest"
else
  mkdir "${OUTPUT_ROOT}"
fi
GLOBAL_LOCK=r3ddiff_analysis/traffic_standard_benchmark/.four_gpu.lock
exec 9>"${GLOBAL_LOCK}"
flock -n 9 || die "four-GPU experiment lock is busy"
exec 8>"${OUTPUT_ROOT}/.runner.lock"
flock -n 8 || die "output runner lock is busy"

LOG=${OUTPUT_ROOT}/test_${ATTEMPT_ID}.log
PID_FILE=${OUTPUT_ROOT}/test_${ATTEMPT_ID}.pid
STATUS=${OUTPUT_ROOT}/test_${ATTEMPT_ID}.status
MONITOR=${OUTPUT_ROOT}/gpu_monitor_${ATTEMPT_ID}.tsv
MANIFEST=${OUTPUT_ROOT}/runner_manifest.txt
COMPLETE=${OUTPUT_ROOT}/COMPLETE
child_pid=
finalized=0
runner_started_epoch=$(date -u +%s)
finalize_failure() {
  local rc=$?
  if [ -n "${child_pid}" ]; then kill -TERM "${child_pid}" 2>/dev/null || true; fi
  if [ "${finalized}" -eq 0 ]; then
    local tmp=${STATUS}.tmp.${RUNNER_PID}
    printf 'run_id=%s\nattempt_id=%s\npid=%s\nexit_code=%s\nreason=failed_closed\nended_at=%s\nlog=%s\nmonitor=%s\n' \
      "${RUN_ID}" "${ATTEMPT_ID}" "${RUNNER_PID}" "${rc}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp}" || true
    mv "${tmp}" "${STATUS}" 2>/dev/null || true
  fi
}
trap finalize_failure EXIT
manifest_value=$(printf '%s\n' \
  "schema=weather_single_seed_standard_test_runner_v1" "git_head=${MANIFEST_GIT_HEAD}" \
  "output_root=$(realpath "${OUTPUT_ROOT}")" "evidence_class=${EVIDENCE_CLASS}" \
  "historically_test_exposed=1" "prospective_untouched=0" "paper_level_eligible=0" \
  "test_protocol_sha256=${EXPECTED_TEST_PROTOCOL_SHA256}" \
  "validation_selection_sha256=${EXPECTED_VALIDATION_SELECTION_SHA256}" \
  "checkpoint_sha256=${EXPECTED_CHECKPOINT_SHA256}" "model_sha256=${EXPECTED_MODEL_SHA256}" \
  "expected_prior_mode=${EXPECTED_PRIOR_MODE}" "expected_shrink_alpha=${EXPECTED_SHRINK_ALPHA}" \
  "expected_joint_uncert_weight=${EXPECTED_JOINT_UNCERT_WEIGHT}" \
  "training_cache_identity=${EXPECTED_TRAINING_CACHE_IDENTITY}" \
  "training_cache_manifest_sha256=${EXPECTED_TRAINING_CACHE_MANIFEST_SHA256}" \
  "test_queries=${EXPECTED_TEST_QUERIES}" "num_samples=100" "sample_steps=20" \
  "query_chunk_size=4" "expected_parts=${EXPECTED_PARTS}" "part_io_mode=${PART_IO_MODE}" \
  "uncert_noise_power=${SELECTED_POWER}" "raw_scales=1.0,1.0" \
  "crps_scales=${CRPS_SUM_SCALE},${CRPS_RESIDUAL_SCALE}" \
  "crps_sum_scales=${CRPS_SUM_METRIC_SUM_SCALE},${CRPS_SUM_METRIC_RESIDUAL_SCALE}" \
  "physical_gpus=${PHYSICAL_GPUS}" \
  "numeric_temp_cap=$([ "${DISABLE_NUMERIC_TEMP_CAP}" = 1 ] && echo none || echo "${MAX_TEMP_C}")" \
  "temperature_policy_sha256=$([ "${DISABLE_NUMERIC_TEMP_CAP}" = 1 ] && echo "${EXPECTED_TEMPERATURE_POLICY_SHA256}" || echo none)" \
  "minimum_host_available_gib=${MIN_HOST_AVAILABLE_GIB}" \
  "minimum_disk_free_gib=${MIN_DISK_FREE_GIB}" "maximum_output_gib=${MAX_OUTPUT_GIB}" \
  "maximum_wall_seconds=${MAX_WALL_SECONDS}" \
  "sampler_sha256=$(sha256sum "${SAMPLER}" | awk '{print $1}')" \
  "scorer_sha256=$(sha256sum "${SCORER}" | awk '{print $1}')" \
  "test_cache_builder_sha256=$(sha256sum tools/r3ddiff_compact_test_cache.py | awk '{print $1}')")
if [ -f "${MANIFEST}" ]; then
  [ "$(cat "${MANIFEST}")" = "${manifest_value}" ] || die "immutable runner manifest differs"
else
  ( set -o noclobber; printf '%s\n' "${manifest_value}" >"${MANIFEST}" )
fi
tmp_pid=${PID_FILE}.tmp.${RUNNER_PID}
printf '%s\n' "${RUNNER_PID}" >"${tmp_pid}"
mv "${tmp_pid}" "${PID_FILE}"
printf 'timestamp\tphase\tchild_pid\tindex\ttemp_c\tutil_pct\tused_mib\tfree_mib\tthermal_slowdown\tmem_available_kib\tdisk_free_kib\toutput_kib\n' >"${MONITOR}"

measure_output_kib() {
  local _attempt value
  for _attempt in 1 2 3 4 5; do
    value=$(du -sk "${OUTPUT_ROOT}" 2>/dev/null | awk '{print $1}' || true)
    if [[ "${value}" =~ ^[0-9]+$ ]]; then printf '%s\n' "${value}"; return 0; fi
    sleep 1
  done
  return 1
}

phase=initializing
monitor() {
  while [ -n "${child_pid}" ] && kill -0 "${child_pid}" 2>/dev/null; do
    now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    mem=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
    disk=$(df -Pk . | awk 'NR==2 {print $4}')
    elapsed=$(( $(date -u +%s) - runner_started_epoch ))
    bad=0
    if ! output=$(measure_output_kib); then output=-1; bad=1; fi
    gpu_output=
    if ! gpu_output=$(nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits); then
      bad=1
    fi
    gpu_count=0
    while IFS=',' read -r index temp util used free slow; do
      [ -n "${index}" ] || continue
      gpu_count=$((gpu_count + 1))
      index=$(echo "${index}"|xargs); temp=$(echo "${temp}"|xargs); util=$(echo "${util}"|xargs)
      used=$(echo "${used}"|xargs); free=$(echo "${free}"|xargs); slow=$(echo "${slow}"|xargs)
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${now}" "${phase}" "${child_pid}" "${index}" "${temp}" "${util}" "${used}" "${free}" \
        "${slow}" "${mem}" "${disk}" "${output}" >>"${MONITOR}"
      if [ "${DISABLE_NUMERIC_TEMP_CAP}" = 0 ]; then
        [ "${temp}" -lt "${MAX_TEMP_C}" ] || bad=1
      fi
      [ "${slow}" = "Not Active" ] || bad=1
    done <<<"${gpu_output}"
    [ "${gpu_count}" -eq 4 ] || bad=1
    [ "${mem}" -ge $((MIN_HOST_AVAILABLE_GIB*1024*1024)) ] || bad=1
    [ "${disk}" -ge $((MIN_DISK_FREE_GIB*1024*1024)) ] || bad=1
    [ "${output}" -ge 0 ] && [ "${output}" -le $((MAX_OUTPUT_GIB*1024*1024)) ] || bad=1
    [ "${elapsed}" -lt "${MAX_WALL_SECONDS}" ] || bad=1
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
echo "Weather single-seed standard test runner run_id=${RUN_ID} attempt_id=${ATTEMPT_ID} pid=${RUNNER_PID}"
phase=test_cache_and_sampling
run_guarded "${phase}" env PYTHONPATH="${REPO_ROOT}" CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}" CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=2021 \
  "${PYTHON}" -u "${SAMPLER}" --checkpoint "${CHECKPOINT}" --training_cache_dir "${TRAINING_CACHE_DIR}" \
  --memory_dir "${MEMORY_DIR}" --output_dir "${OUTPUT_ROOT}" --validation_selection "${VALIDATION_SELECTION}" \
  --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
  --expected_training_cache_identity "${EXPECTED_TRAINING_CACHE_IDENTITY}" \
  --expected_training_cache_manifest_sha256 "${EXPECTED_TRAINING_CACHE_MANIFEST_SHA256}" \
  --expected_train_sha256 "${EXPECTED_TRAIN_SHA256}" --expected_train_size "${EXPECTED_TRAIN_SIZE}" \
  --expected_test_size "${EXPECTED_TEST_SIZE}" --expected_train_zip_identity "${EXPECTED_TRAIN_ZIP_IDENTITY}" \
  --expected_test_zip_identity "${EXPECTED_TEST_ZIP_IDENTITY}" \
  --expected_validation_selection_sha256 "${EXPECTED_VALIDATION_SELECTION_SHA256}" \
  --expected_validation_protocol_sha256 "${EXPECTED_VALIDATION_PROTOCOL_SHA256}" \
  --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
  --expected_test_queries "${EXPECTED_TEST_QUERIES}" --num_samples 100 --sample_steps 20 \
  --query_chunk_size 4 --test_cache_shard_size 128 --seed 2021 \
  "${common_profile_args[@]}" "${sampler_variant_args[@]}" "${PART_IO_ARGS[@]}"
phase=frozen_test_scoring
run_guarded "${phase}" env PYTHONPATH="${REPO_ROOT}" "${PYTHON}" -u "${SCORER}" \
  --sample_root "${OUTPUT_ROOT}" --validation_selection "${VALIDATION_SELECTION}" \
  --expected_validation_selection_sha256 "${EXPECTED_VALIDATION_SELECTION_SHA256}" \
  --expected_validation_protocol_sha256 "${EXPECTED_VALIDATION_PROTOCOL_SHA256}" \
  --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
  --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" \
  --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
  --expected_test_queries "${EXPECTED_TEST_QUERIES}" --expected_num_samples 100 \
  --query_chunk_size 4 --result_schema "${RESULT_SCHEMA}" "${common_profile_args[@]}"

[ -f "${OUTPUT_ROOT}/test_metrics.json" ] || die "final test metrics are absent"
metrics_sha=$(sha256sum "${OUTPUT_ROOT}/test_metrics.json" | awk '{print $1}')
complete_value=$(printf 'schema=%s\nmetrics_sha256=%s\nevidence_class=%s\npaper_level_eligible=0' "${COMPLETE_SCHEMA}" "${metrics_sha}" "${EVIDENCE_CLASS}")
if [ -f "${COMPLETE}" ]; then
  [ "$(cat "${COMPLETE}")" = "${complete_value}" ] || die "immutable completion marker differs"
else
  tmp_complete=${COMPLETE}.tmp.${RUNNER_PID}
  printf '%s\n' "${complete_value}" >"${tmp_complete}"
  mv "${tmp_complete}" "${COMPLETE}"
fi
tmp_status=${STATUS}.tmp.${RUNNER_PID}
printf 'run_id=%s\nattempt_id=%s\npid=%s\nexit_code=0\nreason=standard_test_complete\nended_at=%s\nlog=%s\nmonitor=%s\n' \
  "${RUN_ID}" "${ATTEMPT_ID}" "${RUNNER_PID}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp_status}"
mv "${tmp_status}" "${STATUS}"
finalized=1
echo "Weather single-seed standard test completed."
