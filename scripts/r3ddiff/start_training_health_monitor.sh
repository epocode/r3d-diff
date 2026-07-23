#!/usr/bin/env bash

set -euo pipefail
umask 077

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${REPO_ROOT}"

: "${MONITOR_NAME:?MONITOR_NAME is required}"
: "${TARGET_PID:?TARGET_PID is required}"
: "${RUN_DIR:?RUN_DIR is required}"
: "${PROGRESS_FILE:?PROGRESS_FILE is required}"
: "${COMPLETION_MARKER:?COMPLETION_MARKER is required}"
: "${STATUS_FILE:?STATUS_FILE is required}"

[[ "${MONITOR_NAME}" =~ ^[A-Za-z0-9_.-]+$ ]] || {
  echo "MONITOR_NAME contains unsafe characters" >&2
  exit 2
}
[[ "${TARGET_PID}" =~ ^[0-9]+$ ]] || {
  echo "TARGET_PID must be numeric" >&2
  exit 2
}

PYTHON=${PYTHON:-.venv/bin/python}
STATE_ROOT=${STATE_ROOT:-/root/.local/state/r3ddiff-training-monitor}
STATE_DIR=${STATE_ROOT}/${MONITOR_NAME}
ALERT_ENV_FILE=${ALERT_ENV_FILE:-/root/.config/r3ddiff-monitor/alert.env}
EXPECTED_COMMAND_FRAGMENT=${EXPECTED_COMMAND_FRAGMENT:-}
GPU_INDICES=${GPU_INDICES:-0,1,2,3}
MAX_TEMP_C=${MAX_TEMP_C:-80}
INTERVAL_SECONDS=${INTERVAL_SECONDS:-30}
PROGRESS_STALE_SECONDS=${PROGRESS_STALE_SECONDS:-180}
FAILURE_THRESHOLD=${FAILURE_THRESHOLD:-2}
REPEAT_ALERT_SECONDS=${REPEAT_ALERT_SECONDS:-1800}
HEARTBEAT_SECONDS=${HEARTBEAT_SECONDS:-300}
EXIT_STATUS_GRACE_SECONDS=${EXIT_STATUS_GRACE_SECONDS:-10}

[ -x "${PYTHON}" ] || {
  echo "Python executable is missing: ${PYTHON}" >&2
  exit 2
}
[ -d "${RUN_DIR}" ] || {
  echo "RUN_DIR is missing: ${RUN_DIR}" >&2
  exit 2
}
mkdir -p "${STATE_DIR}"
chmod 700 "${STATE_ROOT}" "${STATE_DIR}"

if [ -f "${STATE_DIR}/monitor.pid" ]; then
  old_pid=$(tr -d '[:space:]' <"${STATE_DIR}/monitor.pid")
  if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "monitor already running: pid=${old_pid} state=${STATE_DIR}"
    exit 0
  fi
fi

args=(
  --job-name "${MONITOR_NAME}"
  --target-pid "${TARGET_PID}"
  --run-dir "${RUN_DIR}"
  --progress-file "${PROGRESS_FILE}"
  --completion-marker "${COMPLETION_MARKER}"
  --status-file "${STATUS_FILE}"
  --state-dir "${STATE_DIR}"
  --gpu-indices "${GPU_INDICES}"
  --max-temp-c "${MAX_TEMP_C}"
  --interval-seconds "${INTERVAL_SECONDS}"
  --progress-stale-seconds "${PROGRESS_STALE_SECONDS}"
  --failure-threshold "${FAILURE_THRESHOLD}"
  --repeat-alert-seconds "${REPEAT_ALERT_SECONDS}"
  --heartbeat-seconds "${HEARTBEAT_SECONDS}"
  --exit-status-grace-seconds "${EXIT_STATUS_GRACE_SECONDS}"
)
if [ -n "${EXPECTED_COMMAND_FRAGMENT}" ]; then
  args+=(--expected-command-fragment "${EXPECTED_COMMAND_FRAGMENT}")
fi
if [ -f "${ALERT_ENV_FILE}" ]; then
  [ "$(stat -c '%a' "${ALERT_ENV_FILE}")" = 600 ] || {
    echo "alert env file must have mode 600: ${ALERT_ENV_FILE}" >&2
    exit 2
  }
  args+=(--env-file "${ALERT_ENV_FILE}")
fi

setsid "${PYTHON}" -u tools/monitor_training_health.py "${args[@]}" \
  >>"${STATE_DIR}/monitor.log" 2>&1 </dev/null &
launcher_pid=$!

for _attempt in 1 2 3 4 5; do
  if [ -s "${STATE_DIR}/monitor.pid" ]; then
    monitor_pid=$(tr -d '[:space:]' <"${STATE_DIR}/monitor.pid")
    if [[ "${monitor_pid}" =~ ^[0-9]+$ ]] && kill -0 "${monitor_pid}" 2>/dev/null; then
      echo "monitor started: pid=${monitor_pid} state=${STATE_DIR}"
      exit 0
    fi
  fi
  kill -0 "${launcher_pid}" 2>/dev/null || break
  sleep 1
done

echo "monitor failed to start; inspect ${STATE_DIR}/monitor.log" >&2
exit 1
