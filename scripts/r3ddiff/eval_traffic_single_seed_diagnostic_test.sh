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
OUTPUT_ROOT=${OUTPUT_ROOT:-r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_test_v1/${RUN_ID:-RUN_ID_REQUIRED}}
PART_IO_MODE=${PART_IO_MODE:-legacy}
MONITOR_INTERVAL=${MONITOR_INTERVAL:-5}
MAX_TEMP_C=${MAX_TEMP_C:-83}
MIN_HOST_AVAILABLE_GIB=${MIN_HOST_AVAILABLE_GIB:-200}
MIN_DISK_FREE_GIB=${MIN_DISK_FREE_GIB:-320}
MAX_OUTPUT_GIB=${MAX_OUTPUT_GIB:-240}

CHECKPOINT=r3ddiff_analysis/traffic_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260718T114028Z/trainer/best.pt
TRAINING_CACHE_DIR=r3ddiff_analysis/traffic_standard_benchmark/compact_cache_full_v1
MEMORY_DIR=r3ddiff_memory/long_term_forecast_traffic_336_192_PatchTST_R3DStrongBackbone
VALIDATION_SELECTION=r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_validation_v1/20260719T103244Z/validation_selection.json
TEST_PROTOCOL=r3ddiff_analysis/traffic_single_seed_diagnostic_test_protocol_v1.json
SAMPLER=tools/sample_r3ddiff_compact_test.py
SCORER=tools/score_r3ddiff_frozen_test.py

EXPECTED_CHECKPOINT_SHA256=752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520
EXPECTED_MODEL_SHA256=97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0
EXPECTED_TRAINING_CACHE_IDENTITY=6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43
EXPECTED_TRAINING_CACHE_MANIFEST_SHA256=cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73
EXPECTED_TRAIN_SHA256=c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650
EXPECTED_TRAIN_SIZE=33438091819
EXPECTED_TEST_SIZE=9444728787
EXPECTED_TRAIN_ZIP_IDENTITY=45fac26e51bdeac03a3deed05a97f695330cc4d5fdef8cbc1b3c7e82d437530f
EXPECTED_TEST_ZIP_IDENTITY=534895be59ab163aa513c84059b67bffb105b59c331d6ee3de46fad27740e7fe
EXPECTED_VALIDATION_SELECTION_SHA256=96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb
EXPECTED_VALIDATION_PROTOCOL_SHA256=f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067
EXPECTED_TEST_PROTOCOL_SHA256=3e9dc88350d67d6a1385392234edf2c4ca91d9752039d6e46749bc2393a60164
EXPECTED_TEST_CACHE_BUILDER_SHA256=5f90472177b374049b4ab539d44b7a622aa8f0373ea978fc2990e8e7aed12d1a
EXPECTED_SAMPLER_SHA256=21120208d6aa29fe0b1ae256790681d4220826aa6a051d06ed9e76cd83157ce0
EXPECTED_SCORER_SHA256=14fb018e19e7e356331a26b57382e4ac44c84c5e014be70941e3cd7d836eca97

die() { echo "ERROR: $*" >&2; exit 1; }

case "${PART_IO_MODE}" in
  legacy) PART_IO_ARGS=() ;;
  optimized) PART_IO_ARGS=(--async_part_writes --uncompressed_parts) ;;
  *) die "PART_IO_MODE must be legacy or optimized" ;;
esac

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
    --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" --expected_test_queries 3317 \
    --num_samples 100 --sample_steps 20 --query_chunk_size 4 --test_cache_shard_size 128 --seed 2021 \
    "${PART_IO_ARGS[@]}"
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
    --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" --expected_test_queries 3317 --expected_num_samples 100
  printf '\n'
}

case "${MODE}" in
  dry-run)
    echo "Traffic seed-2021 single-seed diagnostic standard-test runner"
    echo "Dry run only. Traffic test archive was not opened and no output was created."
    echo "evidence_class=single_seed_diagnostic_standard_test historically_test_exposed=1 paper_level_eligible=0"
    echo "frozen power=2.0 samples=100 parts=830 raw=(1,1) calibrated=(1.5,0.25)"
    echo "estimated new output about 210 GiB; reserve 240 GiB and 24 hours"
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
[ "${CONFIRM_LONG_TRAFFIC_TEST:-0}" = 1 ] || die "full mode requires CONFIRM_LONG_TRAFFIC_TEST=1"
[ "${ACK_SINGLE_SEED_DIAGNOSTIC_TEST:-0}" = 1 ] || die "full mode requires ACK_SINGLE_SEED_DIAGNOSTIC_TEST=1"
[ "${ACK_HISTORICALLY_TEST_EXPOSED:-0}" = 1 ] || die "full mode requires ACK_HISTORICALLY_TEST_EXPOSED=1"
[ "${ACK_RESOURCE_BUDGET:-}" = 24H_240G ] || die "full mode requires ACK_RESOURCE_BUDGET=24H_240G"
[ "${ACK_PROTOCOL_SHA256:-}" = "${EXPECTED_TEST_PROTOCOL_SHA256}" ] || die "test protocol acknowledgement differs"
[ "${PHYSICAL_GPUS}" = 0,1,2,3 ] || die "physical GPUs are frozen to 0,1,2,3"
[ "${MAX_TEMP_C}" = 83 ] && [ "${MIN_HOST_AVAILABLE_GIB}" = 200 ] || die "resource gates are frozen"
[ "${MIN_DISK_FREE_GIB}" = 320 ] && [ "${MAX_OUTPUT_GIB}" = 240 ] || die "disk/output gates are frozen"
[ "${MONITOR_INTERVAL}" = 5 ] || die "monitor interval is frozen"
[ -x "${PYTHON}" ] || die "Python executable is missing"
for path in "${CHECKPOINT}" "${TRAINING_CACHE_DIR}/manifest.json" "${MEMORY_DIR}/train.npz" \
  "${MEMORY_DIR}/test.npz" "${MEMORY_DIR}/setting.txt" "${VALIDATION_SELECTION}" \
  "${TEST_PROTOCOL}" "${SAMPLER}" "${SCORER}"; do
  [ -f "${path}" ] || die "required artifact is missing: ${path}"
done
[ "$(sha256sum "${CHECKPOINT}" | awk '{print $1}')" = "${EXPECTED_CHECKPOINT_SHA256}" ] || die "checkpoint SHA256 differs"
[ "$(sha256sum "${TRAINING_CACHE_DIR}/manifest.json" | awk '{print $1}')" = "${EXPECTED_TRAINING_CACHE_MANIFEST_SHA256}" ] || die "training cache manifest differs"
[ "$(sha256sum "${VALIDATION_SELECTION}" | awk '{print $1}')" = "${EXPECTED_VALIDATION_SELECTION_SHA256}" ] || die "validation selection differs"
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

LOG=${OUTPUT_ROOT}/test_${RUN_ID}.log
PID_FILE=${OUTPUT_ROOT}/test_${RUN_ID}.pid
STATUS=${OUTPUT_ROOT}/test_${RUN_ID}.status
MONITOR=${OUTPUT_ROOT}/gpu_monitor_${RUN_ID}.tsv
MANIFEST=${OUTPUT_ROOT}/runner_manifest.txt
COMPLETE=${OUTPUT_ROOT}/COMPLETE
child_pid=
finalized=0
finalize_failure() {
  local rc=$?
  if [ -n "${child_pid}" ]; then kill -TERM "${child_pid}" 2>/dev/null || true; fi
  if [ "${finalized}" -eq 0 ]; then
    local tmp=${STATUS}.tmp.${RUNNER_PID}
    printf 'run_id=%s\npid=%s\nexit_code=%s\nreason=failed_closed\nended_at=%s\nlog=%s\nmonitor=%s\n' \
      "${RUN_ID}" "${RUNNER_PID}" "${rc}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp}" || true
    mv "${tmp}" "${STATUS}" 2>/dev/null || true
  fi
}
trap finalize_failure EXIT
manifest_value=$(printf '%s\n' \
  "schema=traffic_single_seed_diagnostic_test_runner_v1" "output_root=$(realpath "${OUTPUT_ROOT}")" \
  "evidence_class=single_seed_diagnostic_standard_test" "historically_test_exposed=1" \
  "prospective_untouched=0" "paper_level_eligible=0" \
  "test_protocol_sha256=${EXPECTED_TEST_PROTOCOL_SHA256}" \
  "validation_selection_sha256=${EXPECTED_VALIDATION_SELECTION_SHA256}" \
  "checkpoint_sha256=${EXPECTED_CHECKPOINT_SHA256}" "model_sha256=${EXPECTED_MODEL_SHA256}" \
  "training_cache_identity=${EXPECTED_TRAINING_CACHE_IDENTITY}" \
  "training_cache_manifest_sha256=${EXPECTED_TRAINING_CACHE_MANIFEST_SHA256}" \
  "test_queries=3317" "num_samples=100" "sample_steps=20" "query_chunk_size=4" "expected_parts=830" \
  "part_io_mode=${PART_IO_MODE}" \
  "uncert_noise_power=2.0" "raw_scales=1.0,1.0" "calibrated_scales=1.5,0.25" \
  "physical_gpus=${PHYSICAL_GPUS}" "max_temp_c=${MAX_TEMP_C}" \
  "minimum_host_available_gib=${MIN_HOST_AVAILABLE_GIB}" "minimum_disk_free_gib=${MIN_DISK_FREE_GIB}" \
  "maximum_output_gib=${MAX_OUTPUT_GIB}" "sampler_sha256=$(sha256sum "${SAMPLER}" | awk '{print $1}')" \
  "scorer_sha256=$(sha256sum "${SCORER}" | awk '{print $1}')" \
  "test_cache_builder_sha256=$(sha256sum tools/r3ddiff_compact_test_cache.py | awk '{print $1}')")
if [ -f "${MANIFEST}" ]; then
  [ "$(cat "${MANIFEST}")" = "${manifest_value}" ] || die "immutable runner manifest differs"
else
  ( set -o noclobber; printf '%s\n' "${manifest_value}" >"${MANIFEST}" )
fi
( set -o noclobber; printf '%s\n' "${RUNNER_PID}" >"${PID_FILE}" ) || die "PID file exists"
printf 'timestamp\tphase\tchild_pid\tindex\ttemp_c\tutil_pct\tused_mib\tfree_mib\tthermal_slowdown\tmem_available_kib\tdisk_free_kib\toutput_kib\n' >"${MONITOR}"

phase=initializing
monitor() {
  while [ -n "${child_pid}" ] && kill -0 "${child_pid}" 2>/dev/null; do
    now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    mem=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
    disk=$(df -Pk . | awk 'NR==2 {print $4}')
    output=$(du -sk "${OUTPUT_ROOT}" | awk '{print $1}')
    bad=0
    while IFS=',' read -r index temp util used free slow; do
      index=$(echo "${index}"|xargs); temp=$(echo "${temp}"|xargs); util=$(echo "${util}"|xargs)
      used=$(echo "${used}"|xargs); free=$(echo "${free}"|xargs); slow=$(echo "${slow}"|xargs)
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${now}" "${phase}" "${child_pid}" "${index}" "${temp}" "${util}" "${used}" "${free}" \
        "${slow}" "${mem}" "${disk}" "${output}" >>"${MONITOR}"
      [ "${temp}" -lt "${MAX_TEMP_C}" ] && [ "${slow}" = "Not Active" ] || bad=1
    done < <(nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits) || bad=1
    [ "${mem}" -ge $((MIN_HOST_AVAILABLE_GIB*1024*1024)) ] || bad=1
    [ "${disk}" -ge $((MIN_DISK_FREE_GIB*1024*1024)) ] || bad=1
    [ "${output}" -le $((MAX_OUTPUT_GIB*1024*1024)) ] || bad=1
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
echo "Traffic single-seed diagnostic test runner run_id=${RUN_ID} pid=${RUNNER_PID}"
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
  --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" --expected_test_queries 3317 \
  --num_samples 100 --sample_steps 20 --query_chunk_size 4 --test_cache_shard_size 128 --seed 2021 \
  "${PART_IO_ARGS[@]}"
phase=frozen_test_scoring
run_guarded "${phase}" env PYTHONPATH="${REPO_ROOT}" "${PYTHON}" -u "${SCORER}" --sample_root "${OUTPUT_ROOT}" \
  --validation_selection "${VALIDATION_SELECTION}" \
  --expected_validation_selection_sha256 "${EXPECTED_VALIDATION_SELECTION_SHA256}" \
  --expected_validation_protocol_sha256 "${EXPECTED_VALIDATION_PROTOCOL_SHA256}" \
  --test_protocol_sha256 "${EXPECTED_TEST_PROTOCOL_SHA256}" \
  --expected_checkpoint_sha256 "${EXPECTED_CHECKPOINT_SHA256}" --expected_model_sha256 "${EXPECTED_MODEL_SHA256}" \
  --expected_test_queries 3317 --expected_num_samples 100

[ -f "${OUTPUT_ROOT}/test_metrics.json" ] || die "final test metrics are absent"
metrics_sha=$(sha256sum "${OUTPUT_ROOT}/test_metrics.json" | awk '{print $1}')
complete_value=$(printf 'schema=traffic_single_seed_diagnostic_test_complete_v1\nmetrics_sha256=%s\nevidence_class=single_seed_diagnostic_standard_test\npaper_level_eligible=0' "${metrics_sha}")
if [ -f "${COMPLETE}" ]; then
  [ "$(cat "${COMPLETE}")" = "${complete_value}" ] || die "immutable completion marker differs"
else
  tmp_complete=${COMPLETE}.tmp.${RUNNER_PID}
  printf '%s\n' "${complete_value}" >"${tmp_complete}"
  mv "${tmp_complete}" "${COMPLETE}"
fi
tmp_status=${STATUS}.tmp.${RUNNER_PID}
printf 'run_id=%s\npid=%s\nexit_code=0\nreason=diagnostic_test_complete\nended_at=%s\nlog=%s\nmonitor=%s\n' \
  "${RUN_ID}" "${RUNNER_PID}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp_status}"
mv "${tmp_status}" "${STATUS}"
finalized=1
echo "Traffic single-seed diagnostic standard test completed."
