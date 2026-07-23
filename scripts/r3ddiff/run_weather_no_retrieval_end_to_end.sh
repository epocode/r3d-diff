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
PROTOCOL=r3ddiff_analysis/weather_no_retrieval_end_to_end_protocol_v1.json
EXPECTED_PROTOCOL_SHA256=2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5
BASE_VALIDATION_PROTOCOL_SHA256=415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e
OUTPUT_ROOT=${OUTPUT_ROOT:-r3ddiff_analysis/weather_standard_benchmark/no_retrieval_end_to_end/seed_2021/${RUN_ID:-RUN_ID_REQUIRED}}
TRAIN_ROOT=${OUTPUT_ROOT}/training
VALIDATION_ROOT=${OUTPUT_ROOT}/validation
TEST_ROOT=${OUTPUT_ROOT}/test
MAX_WALL_SECONDS=43200
MAX_OUTPUT_GIB=40
MAX_TEMP_C=80
MIN_HOST_AVAILABLE_GIB=64
MIN_DISK_FREE_GIB=64
MONITOR_INTERVAL=5

die() { echo "ERROR: $*" >&2; exit 1; }

if [ "${MODE}" = dry-run ]; then
  echo "Weather-336-192 No-Retrieval end-to-end runner"
  echo "Dry run only. No directory, GPU work, validation samples, or test access occurred."
  echo "phases=training -> validation_5079x100_and_56_scale_rows -> frozen_test_10348x100 -> metrics"
  echo "variant=prior_mode_zero,shrink_alpha_0,joint_uncert_weight_0 seed=2021"
  echo "resources=4xRTX2080Ti,12h_total,40GiB_total,max_temp_80C,no_CPU_fallback"
  echo "protocol_sha256=${EXPECTED_PROTOCOL_SHA256}"
  echo "full launch requires all five explicit acknowledgements from the frozen feasibility report."
  exit 0
fi
[ "${MODE}" = full ] || die "MODE must be dry-run or full"

[ "${CONFIRM_LONG_WEATHER_NO_RETRIEVAL:-0}" = 1 ] || die "full mode requires CONFIRM_LONG_WEATHER_NO_RETRIEVAL=1"
[ "${ACK_END_TO_END_TRAIN_VALIDATION_TEST:-0}" = 1 ] || die "full mode requires ACK_END_TO_END_TRAIN_VALIDATION_TEST=1"
[ "${ACK_HISTORICALLY_TEST_EXPOSED:-0}" = 1 ] || die "full mode requires ACK_HISTORICALLY_TEST_EXPOSED=1"
[ "${ACK_RESOURCE_BUDGET:-}" = 12H_40G ] || die "full mode requires ACK_RESOURCE_BUDGET=12H_40G"
[ "${ACK_PROTOCOL_SHA256:-}" = "${EXPECTED_PROTOCOL_SHA256}" ] || die "end-to-end protocol acknowledgement differs"
[ "${PHYSICAL_GPUS}" = 0,1,2,3 ] || die "physical GPUs are frozen to 0,1,2,3"
[ -x "${PYTHON}" ] || die "Python executable is missing"
[ "$(sha256sum "${PROTOCOL}" | awk '{print $1}')" = "${EXPECTED_PROTOCOL_SHA256}" ] || die "end-to-end protocol SHA256 differs"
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
  scripts/r3ddiff/train_weather_standard_benchmark.sh \
  scripts/r3ddiff/sample_weather_no_retrieval_validation.sh \
  scripts/r3ddiff/eval_weather_single_seed_standard_test.sh \
  tools/sample_r3ddiff_compact_validation.py \
  tools/select_r3ddiff_single_seed_validation.py \
  tools/sample_r3ddiff_compact_test.py \
  tools/score_r3ddiff_frozen_test.py \
  r3ddiff_analysis/weather_standard_benchmark/compact_cache_full_v1/manifest.json; do
  [ -f "${path}" ] || die "required implementation/artifact is missing: ${path}"
done

case "${OUTPUT_ROOT}" in ""|/|"${REPO_ROOT}") die "unsafe OUTPUT_ROOT" ;; esac
mkdir -p "$(dirname "${OUTPUT_ROOT}")"
if [ -e "${OUTPUT_ROOT}" ]; then
  [ -f "${OUTPUT_ROOT}/runner_manifest.txt" ] || die "existing output lacks immutable runner manifest"
  MANIFEST_GIT_HEAD=$(awk -F= '$1 == "git_head" {print $2}' "${OUTPUT_ROOT}/runner_manifest.txt")
  [ -n "${MANIFEST_GIT_HEAD}" ] || die "existing manifest lacks git_head"
else
  mkdir "${OUTPUT_ROOT}"
  MANIFEST_GIT_HEAD=$(git rev-parse HEAD)
fi
exec 7>>r3ddiff_analysis/weather_standard_benchmark/.no_retrieval_end_to_end.lock
flock -n 7 || die "another Weather No-Retrieval end-to-end runner owns the lock"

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
  "schema=weather_no_retrieval_end_to_end_runner_v1" \
  "run_id=${RUN_ID}" "output_root=$(realpath "${OUTPUT_ROOT}")" \
  "git_head=${MANIFEST_GIT_HEAD}" "protocol_sha256=${EXPECTED_PROTOCOL_SHA256}" \
  "seed=2021" "num_samples=100" "physical_gpus=${PHYSICAL_GPUS}" \
  "max_wall_seconds=${MAX_WALL_SECONDS}" "max_output_gib=${MAX_OUTPUT_GIB}" \
  "max_temp_c=${MAX_TEMP_C}" "minimum_host_available_gib=${MIN_HOST_AVAILABLE_GIB}" \
  "minimum_disk_free_gib=${MIN_DISK_FREE_GIB}" \
  "train_runner_sha256=$(sha256sum scripts/r3ddiff/train_weather_standard_benchmark.sh | awk '{print $1}')" \
  "validation_runner_sha256=$(sha256sum scripts/r3ddiff/sample_weather_no_retrieval_validation.sh | awk '{print $1}')" \
  "test_runner_sha256=$(sha256sum scripts/r3ddiff/eval_weather_single_seed_standard_test.sh | awk '{print $1}')" \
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

started_epoch=$(date -u +%s)
active_child=
phase=initializing
finalized=0
write_failure() {
  local rc=$?
  if [ -n "${active_child}" ] && kill -0 "${active_child}" 2>/dev/null; then
    kill -TERM "${active_child}" 2>/dev/null || true
  fi
  if [ "${finalized}" -eq 0 ]; then
    local tmp=${STATUS}.tmp.${RUNNER_PID}
    printf 'run_id=%s\nattempt_id=%s\npid=%s\nexit_code=%s\nreason=failed_closed\nphase=%s\nended_at=%s\nlog=%s\nmonitor=%s\n' \
      "${RUN_ID}" "${ATTEMPT_ID}" "${RUNNER_PID}" "${rc}" "${phase}" \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${LOG}" "${MONITOR}" >"${tmp}" || true
    mv "${tmp}" "${STATUS}" 2>/dev/null || true
  fi
}
trap write_failure EXIT

exec > >(tee -a "${LOG}") 2>&1
echo "Weather No-Retrieval end-to-end run_id=${RUN_ID} attempt_id=${ATTEMPT_ID} pid=${RUNNER_PID}"

run_phase() {
  phase=$1
  shift
  "$@" &
  active_child=$!
  local bad=0
  while kill -0 "${active_child}" 2>/dev/null; do
    local now mem disk output elapsed gpu_output gpu_count
    now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    mem=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
    disk=$(df -Pk "${OUTPUT_ROOT}" | awk 'NR==2 {print $4}')
    output=$(du -sk "${OUTPUT_ROOT}" | awk '{print $1}')
    elapsed=$(( $(date -u +%s) - started_epoch ))
    bad=0
    [[ "${mem}:${disk}:${output}:${elapsed}" =~ ^[0-9]+:[0-9]+:[0-9]+:[0-9]+$ ]] || bad=1
    [ "${mem}" -ge $((MIN_HOST_AVAILABLE_GIB*1024*1024)) ] || bad=1
    [ "${disk}" -ge $((MIN_DISK_FREE_GIB*1024*1024)) ] || bad=1
    [ "${output}" -le $((MAX_OUTPUT_GIB*1024*1024)) ] || bad=1
    [ "${elapsed}" -lt "${MAX_WALL_SECONDS}" ] || bad=1
    gpu_output=$(nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null) || bad=1
    gpu_count=0
    while IFS=',' read -r index temp util used free slow; do
      [ -n "${index}" ] || continue
      gpu_count=$((gpu_count + 1))
      index=$(echo "${index}" | xargs); temp=$(echo "${temp}" | xargs)
      util=$(echo "${util}" | xargs); used=$(echo "${used}" | xargs)
      free=$(echo "${free}" | xargs); slow=$(echo "${slow}" | xargs)
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${now}" "${phase}" "${active_child}" "${index}" "${temp}" "${util}" "${used}" "${free}" \
        "${slow}" "${mem}" "${disk}" "${output}" "${elapsed}" >>"${MONITOR}"
      [[ "${temp}:${util}:${used}:${free}" =~ ^[0-9]+:[0-9]+:[0-9]+:[0-9]+$ ]] || bad=1
      [ "${temp}" -lt "${MAX_TEMP_C}" ] && [ "${slow}" = "Not Active" ] || bad=1
    done <<<"${gpu_output}"
    [ "${gpu_count}" -eq 4 ] || bad=1
    if [ "${bad}" -ne 0 ]; then
      echo "Fail-closed cumulative budget/health stop in phase ${phase}." >&2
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

run_phase training env \
  MODE=full RUN_ID="${ATTEMPT_ID}" OUTPUT_ROOT="${TRAIN_ROOT}" VARIANT=no_retrieval \
  MANIFEST_GIT_HEAD="${MANIFEST_GIT_HEAD}" \
  TRAIN_SEED=2021 CACHE_SEED=2021 PHYSICAL_GPUS="${PHYSICAL_GPUS}" \
  CONFIRM_LONG_WEATHER_TRAIN=1 ACK_TEST_FREE_SELECTION=1 \
  ACK_FROZEN_PROTOCOL_SHA256="${BASE_VALIDATION_PROTOCOL_SHA256}" \
  PYTHON="${PYTHON}" bash scripts/r3ddiff/train_weather_standard_benchmark.sh

CHECKPOINT=${TRAIN_ROOT}/trainer/best.pt
[ -f "${CHECKPOINT}" ] || die "completed training lacks best.pt"
mapfile -t checkpoint_identity < <("${PYTHON}" - "${CHECKPOINT}" <<'PY'
import hashlib
import sys
import torch
path = sys.argv[1]
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
value = torch.load(path, map_location="cpu", weights_only=False)
args = value["args"]
observed = (args["prior_mode"], float(args["shrink_alpha"]), float(args["joint_uncert_weight"]))
if observed != ("zero", 0.0, 0.0):
    raise SystemExit("trained checkpoint is not the frozen No-Retrieval variant")
print(digest)
print(value["model_sha256"])
PY
)
EXPECTED_CHECKPOINT_SHA256=${checkpoint_identity[0]}
EXPECTED_MODEL_SHA256=${checkpoint_identity[1]}

run_phase validation env \
  MODE=full RUN_ID="${ATTEMPT_ID}" OUTPUT_ROOT="${VALIDATION_ROOT}" \
  MANIFEST_GIT_HEAD="${MANIFEST_GIT_HEAD}" \
  CHECKPOINT="${CHECKPOINT}" EXPECTED_CHECKPOINT_SHA256="${EXPECTED_CHECKPOINT_SHA256}" \
  EXPECTED_MODEL_SHA256="${EXPECTED_MODEL_SHA256}" PHYSICAL_GPUS="${PHYSICAL_GPUS}" \
  CONFIRM_LONG_STANDARD_VALIDATION=1 ACK_SINGLE_SEED_VALIDATION=1 ACK_TEST_FREE_SELECTION=1 \
  ACK_PROTOCOL_SHA256="${EXPECTED_PROTOCOL_SHA256}" PYTHON="${PYTHON}" \
  bash scripts/r3ddiff/sample_weather_no_retrieval_validation.sh

VALIDATION_SELECTION=${VALIDATION_ROOT}/validation_selection.json
[ -f "${VALIDATION_SELECTION}" ] || die "validation selection is absent"
VALIDATION_SELECTION_SHA256=$(sha256sum "${VALIDATION_SELECTION}" | awk '{print $1}')
mapfile -t frozen_scales < <("${PYTHON}" - "${VALIDATION_SELECTION}" "${EXPECTED_CHECKPOINT_SHA256}" "${EXPECTED_MODEL_SHA256}" <<'PY'
import json
import sys
path, checkpoint_sha, model_sha = sys.argv[1:]
value = json.load(open(path, encoding="utf-8"))
if (
    value.get("schema") != "weather_no_retrieval_validation_selection_v1"
    or value.get("test_loaded") != 0
    or value.get("test_access") != "forbidden"
    or value.get("validation_queries") != 5079
    or value.get("num_samples") != 100
    or value.get("power_grid") != [1.0]
    or value.get("selected_power") != 1.0
    or value.get("power_selection_metric") != "not_applicable_zero_retrieval_uncertainty"
    or value.get("checkpoint_sha256") != checkpoint_sha
    or value.get("model_sha256") != model_sha
    or len(value.get("calibration_sweep", [])) != 56
):
    raise SystemExit("validation selection is not the frozen complete No-Retrieval selection")
rows = {row["metric"]: row for row in value["metric_specific_calibration"]}
print(rows["crps"]["best_sum_scale"])
print(rows["crps"]["best_residual_scale"])
print(rows["crps_sum"]["best_sum_scale"])
print(rows["crps_sum"]["best_residual_scale"])
PY
)
CRPS_SUM_SCALE=${frozen_scales[0]}
CRPS_RESIDUAL_SCALE=${frozen_scales[1]}
CRPS_SUM_METRIC_SUM_SCALE=${frozen_scales[2]}
CRPS_SUM_METRIC_RESIDUAL_SCALE=${frozen_scales[3]}
"${PYTHON}" - "${OUTPUT_ROOT}/validation_freeze.json" "${VALIDATION_SELECTION}" \
  "${VALIDATION_SELECTION_SHA256}" "${EXPECTED_CHECKPOINT_SHA256}" "${EXPECTED_MODEL_SHA256}" \
  "${CRPS_SUM_SCALE}" "${CRPS_RESIDUAL_SCALE}" "${CRPS_SUM_METRIC_SUM_SCALE}" \
  "${CRPS_SUM_METRIC_RESIDUAL_SCALE}" <<'PY'
import json
import os
import sys
import tempfile
from pathlib import Path
out, selection, selection_sha, checkpoint_sha, model_sha, a, b, c, d = sys.argv[1:]
value = {
    "schema": "weather_no_retrieval_validation_freeze_v1",
    "state": "immutable_before_test_access",
    "test_loaded": 0,
    "validation_selection": selection,
    "validation_selection_sha256": selection_sha,
    "checkpoint_sha256": checkpoint_sha,
    "model_sha256": model_sha,
    "crps_scales": [float(a), float(b)],
    "crps_sum_scales": [float(c), float(d)],
}
path = Path(out)
if path.exists():
    if json.loads(path.read_text()) != value:
        raise SystemExit("immutable validation freeze differs")
else:
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
PY

run_phase frozen_test env \
  MODE=full RUN_ID="${RUN_ID}" ATTEMPT_ID="${ATTEMPT_ID}" OUTPUT_ROOT="${TEST_ROOT}" \
  MANIFEST_GIT_HEAD="${MANIFEST_GIT_HEAD}" \
  CHECKPOINT="${CHECKPOINT}" VALIDATION_SELECTION="${VALIDATION_SELECTION}" \
  VALIDATION_PROTOCOL="${PROTOCOL}" TEST_PROTOCOL="${PROTOCOL}" \
  EXPECTED_CHECKPOINT_SHA256="${EXPECTED_CHECKPOINT_SHA256}" EXPECTED_MODEL_SHA256="${EXPECTED_MODEL_SHA256}" \
  EXPECTED_VALIDATION_SELECTION_SHA256="${VALIDATION_SELECTION_SHA256}" \
  EXPECTED_VALIDATION_PROTOCOL_SHA256="${EXPECTED_PROTOCOL_SHA256}" \
  EXPECTED_TEST_PROTOCOL_SHA256="${EXPECTED_PROTOCOL_SHA256}" \
  EXPECTED_SAMPLER_SHA256_OVERRIDE="$(sha256sum tools/sample_r3ddiff_compact_test.py | awk '{print $1}')" \
  EXPECTED_SCORER_SHA256="$(sha256sum tools/score_r3ddiff_frozen_test.py | awk '{print $1}')" \
  SELECTED_POWER=1.0 CRPS_SUM_SCALE="${CRPS_SUM_SCALE}" CRPS_RESIDUAL_SCALE="${CRPS_RESIDUAL_SCALE}" \
  CRPS_SUM_METRIC_SUM_SCALE="${CRPS_SUM_METRIC_SUM_SCALE}" \
  CRPS_SUM_METRIC_RESIDUAL_SCALE="${CRPS_SUM_METRIC_RESIDUAL_SCALE}" \
  SELECTION_SCHEMA=weather_no_retrieval_validation_selection_v1 \
  EVIDENCE_CLASS=single_seed_standard_benchmark_no_retrieval \
  RESULT_SCHEMA=weather_no_retrieval_standard_test_metrics_v1 \
  COMPLETE_SCHEMA=weather_no_retrieval_standard_test_complete_v1 \
  EXPECTED_PRIOR_MODE=zero EXPECTED_SHRINK_ALPHA=0.0 EXPECTED_JOINT_UNCERT_WEIGHT=0.0 \
  MODEL_LABEL=No-Retrieval RESOURCE_BUDGET_ACK=12H_40G \
  MAX_OUTPUT_GIB=40 EXPECTED_MAX_OUTPUT_GIB=40 \
  MAX_WALL_SECONDS=43200 EXPECTED_MAX_WALL_SECONDS=43200 \
  CONFIRM_LONG_WEATHER_TEST=1 ACK_SINGLE_SEED_STANDARD_TEST=1 ACK_HISTORICALLY_TEST_EXPOSED=1 \
  ACK_RESOURCE_BUDGET=12H_40G ACK_PROTOCOL_SHA256="${EXPECTED_PROTOCOL_SHA256}" \
  PHYSICAL_GPUS="${PHYSICAL_GPUS}" PYTHON="${PYTHON}" \
  bash scripts/r3ddiff/eval_weather_single_seed_standard_test.sh

[ -f "${TEST_ROOT}/test_metrics.json" ] || die "end-to-end test metrics are absent"
TEST_METRICS_SHA256=$(sha256sum "${TEST_ROOT}/test_metrics.json" | awk '{print $1}')
complete_value=$(printf 'schema=weather_no_retrieval_end_to_end_complete_v1\nrun_id=%s\ncheckpoint_sha256=%s\nmodel_sha256=%s\nvalidation_selection_sha256=%s\ntest_metrics_sha256=%s\npaper_level_eligible=0' \
  "${RUN_ID}" "${EXPECTED_CHECKPOINT_SHA256}" "${EXPECTED_MODEL_SHA256}" \
  "${VALIDATION_SELECTION_SHA256}" "${TEST_METRICS_SHA256}")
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
echo "Weather No-Retrieval end-to-end experiment completed."
