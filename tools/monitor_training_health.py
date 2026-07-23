#!/usr/bin/env python3
"""Out-of-band health monitor for a long-running training/evaluation process.

The monitor intentionally uses only the Python standard library.  It observes a
specific Linux PID identity, probes ``nvidia-smi``, checks a progress file, and
can notify a generic webhook or a OneBot v11 HTTP endpoint.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STOP_REQUESTED = False


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"{path}:{line_number}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip()
        if (
            not key
            or not key.replace("_", "").isalnum()
            or not key[0].isalpha()
        ):
            raise ValueError(f"{path}:{line_number}: invalid environment key")
        tokens = shlex.split(value, comments=False, posix=True)
        if len(tokens) > 1:
            raise ValueError(f"{path}:{line_number}: quote values containing spaces")
        values[key] = tokens[0] if tokens else ""
    return values


def read_key_values(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in raw_line:
            key, value = raw_line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    start_ticks: str
    command: str


def read_process_identity(pid: int) -> ProcessIdentity | None:
    proc = Path("/proc") / str(pid)
    try:
        stat_fields = (proc / "stat").read_text(encoding="utf-8").split()
        command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(
            "utf-8", errors="replace"
        ).strip()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    if len(stat_fields) < 22:
        return None
    return ProcessIdentity(pid=pid, start_ticks=stat_fields[21], command=command)


def parse_nvidia_smi(output: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_line in output.splitlines():
        if not raw_line.strip():
            continue
        fields = [item.strip() for item in raw_line.split(",")]
        if len(fields) != 8:
            raise ValueError(f"unexpected nvidia-smi row: {raw_line!r}")
        index, uuid, name, temperature, utilization, used, free, slowdown = fields
        rows.append(
            {
                "index": int(index),
                "uuid": uuid,
                "name": name,
                "temperature_c": int(temperature),
                "utilization_pct": int(utilization),
                "used_mib": int(used),
                "free_mib": int(free),
                "thermal_slowdown": slowdown,
            }
        )
    return rows


def query_gpus(timeout_seconds: float) -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,temperature.gpu,utilization.gpu,memory.used,"
        "memory.free,clocks_throttle_reasons.sw_thermal_slowdown",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"nvidia-smi rc={completed.returncode}: {detail}")
    return parse_nvidia_smi(completed.stdout)


class EventLog:
    def __init__(self, path: Path, job_name: str) -> None:
        self.path = path
        self.job_name = job_name
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, severity: str, message: str, **details: Any) -> None:
        payload = {
            "timestamp": utc_now(),
            "job": self.job_name,
            "host": socket.gethostname(),
            "event": event,
            "severity": severity,
            "message": message,
            "details": details,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)


class Notifier:
    def __init__(self, env: dict[str, str], event_log: EventLog) -> None:
        self.env = env
        self.event_log = event_log

    @property
    def configured_channels(self) -> list[str]:
        channels: list[str] = []
        if self.env.get("MONITOR_WEBHOOK_URL"):
            channels.append("webhook")
        if self.env.get("MONITOR_ONEBOT_BASE_URL") and (
            self.env.get("MONITOR_QQ_GROUP_ID") or self.env.get("MONITOR_QQ_USER_ID")
        ):
            channels.append("onebot")
        return channels

    def _post_json(
        self, url: str, payload: dict[str, Any], bearer_token: str = ""
    ) -> dict[str, Any] | None:
        headers = {"Content-Type": "application/json", "User-Agent": "r3ddiff-monitor/1"}
        if bearer_token:
            headers["Authorization"] = f"Bearer {bearer_token}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            body = response.read().decode("utf-8", errors="replace")
        if not body:
            return None
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return None

    def send(self, event: str, severity: str, message: str, details: dict[str, Any]) -> bool:
        payload = {
            "timestamp": utc_now(),
            "job": self.event_log.job_name,
            "host": socket.gethostname(),
            "event": event,
            "severity": severity,
            "message": message,
            "details": details,
        }
        rendered = (
            f"[R3D训练{('告警' if severity != 'info' else '通知')}] "
            f"{payload['job']} @ {payload['host']}\n{message}\n"
            f"时间: {payload['timestamp']}"
        )
        attempted = 0
        succeeded = 0

        webhook_url = self.env.get("MONITOR_WEBHOOK_URL", "")
        if webhook_url:
            attempted += 1
            try:
                self._post_json(
                    webhook_url,
                    payload,
                    self.env.get("MONITOR_WEBHOOK_BEARER_TOKEN", ""),
                )
                succeeded += 1
            except (OSError, urllib.error.URLError, TimeoutError) as exc:
                self.event_log.write(
                    "notification_error", "warning", "通用 webhook 通知失败", error=str(exc)
                )

        base_url = self.env.get("MONITOR_ONEBOT_BASE_URL", "").rstrip("/")
        onebot_token = self.env.get("MONITOR_ONEBOT_ACCESS_TOKEN", "")
        onebot_targets = (
            ("send_group_msg", "group_id", self.env.get("MONITOR_QQ_GROUP_ID", "")),
            ("send_private_msg", "user_id", self.env.get("MONITOR_QQ_USER_ID", "")),
        )
        if base_url:
            for endpoint, target_key, target_value in onebot_targets:
                if not target_value:
                    continue
                attempted += 1
                try:
                    response = self._post_json(
                        f"{base_url}/{endpoint}",
                        {target_key: int(target_value), "message": rendered},
                        onebot_token,
                    )
                    if response and response.get("retcode") not in (None, 0):
                        raise RuntimeError(f"OneBot retcode={response.get('retcode')}")
                    succeeded += 1
                except (OSError, ValueError, RuntimeError, urllib.error.URLError, TimeoutError) as exc:
                    self.event_log.write(
                        "notification_error",
                        "warning",
                        "OneBot QQ 通知失败",
                        endpoint=endpoint,
                        error=str(exc),
                    )

        self.event_log.write(
            "notification_result",
            "info" if attempted == succeeded else "warning",
            "通知投递结束",
            attempted=attempted,
            succeeded=succeeded,
            configured_channels=self.configured_channels,
        )
        return attempted > 0 and succeeded > 0

    def heartbeat(self) -> None:
        url = self.env.get("MONITOR_HEARTBEAT_URL", "")
        if not url:
            return
        request = urllib.request.Request(url, headers={"User-Agent": "r3ddiff-monitor/1"})
        try:
            with urllib.request.urlopen(request, timeout=10):
                pass
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            self.event_log.write(
                "heartbeat_error", "warning", "外部 heartbeat 发送失败", error=str(exc)
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--target-pid", required=True, type=int)
    parser.add_argument("--expected-command-fragment", default="")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--progress-file", type=Path)
    parser.add_argument("--completion-marker", type=Path)
    parser.add_argument("--status-file", type=Path)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--gpu-indices", default="0,1,2,3")
    parser.add_argument("--max-temp-c", type=int, default=80)
    parser.add_argument("--interval-seconds", type=float, default=30)
    parser.add_argument("--nvidia-timeout-seconds", type=float, default=10)
    parser.add_argument("--failure-threshold", type=int, default=2)
    parser.add_argument("--progress-stale-seconds", type=float, default=180)
    parser.add_argument("--repeat-alert-seconds", type=float, default=1800)
    parser.add_argument("--heartbeat-seconds", type=float, default=300)
    parser.add_argument("--exit-status-grace-seconds", type=float, default=10)
    parser.add_argument("--notify-start", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--test-notification", action="store_true")
    return parser


def status_outcome(status_file: Path | None, completion_marker: Path | None) -> tuple[str, str]:
    if completion_marker and completion_marker.exists():
        return "complete", f"检测到完成标记 {completion_marker}"
    if status_file and status_file.exists():
        values = read_key_values(status_file)
        if values.get("exit_code") == "0":
            return "complete", f"训练正常结束：{values.get('reason', 'exit_code=0')}"
        return (
            "failed",
            f"训练状态失败：exit_code={values.get('exit_code', 'unknown')} "
            f"reason={values.get('reason', 'unknown')}",
        )
    return "unknown", "目标进程已经消失，且没有正常完成标记或状态文件"


def _handle_stop(_signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


def main() -> int:
    args = build_parser().parse_args()
    if args.interval_seconds <= 0 or args.failure_threshold <= 0:
        raise SystemExit("interval and failure threshold must be positive")
    expected_indices = {int(value) for value in args.gpu_indices.split(",") if value.strip()}
    args.state_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.state_dir, 0o700)
    lock_handle = (args.state_dir / "monitor.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"monitor already active: {args.state_dir}")
    (args.state_dir / "monitor.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    event_log = EventLog(args.state_dir / "events.jsonl", args.job_name)

    env = dict(os.environ)
    if args.env_file:
        env.update(parse_env_file(args.env_file))
    notifier = Notifier(env, event_log)
    original_identity = read_process_identity(args.target_pid)
    if original_identity is None:
        outcome, message = status_outcome(args.status_file, args.completion_marker)
        severity = "info" if outcome == "complete" else "critical"
        event_log.write("target_not_running", severity, message, pid=args.target_pid)
        notifier.send("target_not_running", severity, message, {"pid": args.target_pid})
        return 0 if outcome == "complete" else 2
    if (
        args.expected_command_fragment
        and args.expected_command_fragment not in original_identity.command
    ):
        raise SystemExit(
            "target command identity mismatch: "
            f"{args.expected_command_fragment!r} not found in {original_identity.command!r}"
        )

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    event_log.write(
        "monitor_started",
        "info",
        "训练健康监控已启动",
        target_pid=args.target_pid,
        target_command=original_identity.command,
        expected_gpu_indices=sorted(expected_indices),
        configured_channels=notifier.configured_channels,
    )
    if args.notify_start or args.test_notification:
        notifier.send(
            "monitor_started",
            "info",
            "训练健康监控已启动；这是一条通知链路测试。",
            {"target_pid": args.target_pid, "run_dir": str(args.run_dir)},
        )
    if args.test_notification:
        return 0

    consecutive_failures: dict[str, int] = {}
    active_issue = ""
    last_alert_at = 0.0
    last_heartbeat_at = 0.0

    while not STOP_REQUESTED:
        now = time.time()
        current_identity = read_process_identity(args.target_pid)
        if (
            current_identity is None
            or current_identity.start_ticks != original_identity.start_ticks
        ):
            outcome, message = status_outcome(args.status_file, args.completion_marker)
            deadline = time.monotonic() + args.exit_status_grace_seconds
            while outcome == "unknown" and time.monotonic() < deadline:
                time.sleep(1)
                outcome, message = status_outcome(args.status_file, args.completion_marker)
            severity = "info" if outcome == "complete" else "critical"
            event = "training_complete" if outcome == "complete" else "training_stopped"
            event_log.write(event, severity, message, target_pid=args.target_pid)
            notifier.send(event, severity, message, {"target_pid": args.target_pid})
            return 0 if outcome == "complete" else 2

        issue = ""
        issue_message = ""
        issue_details: dict[str, Any] = {}
        try:
            gpu_rows = query_gpus(args.nvidia_timeout_seconds)
            actual_indices = {row["index"] for row in gpu_rows}
            if actual_indices != expected_indices:
                issue = "gpu_set_mismatch"
                issue_message = (
                    f"GPU 集合异常：期望 {sorted(expected_indices)}，实际 {sorted(actual_indices)}"
                )
                issue_details = {"gpu_rows": gpu_rows}
            else:
                hot = [row for row in gpu_rows if row["temperature_c"] >= args.max_temp_c]
                throttled = [
                    row for row in gpu_rows if row["thermal_slowdown"] != "Not Active"
                ]
                if hot or throttled:
                    issue = "gpu_thermal"
                    issue_message = (
                        f"GPU 温度/降频异常：阈值 {args.max_temp_c}°C，"
                        f"hot={len(hot)} throttled={len(throttled)}"
                    )
                    issue_details = {"gpu_rows": gpu_rows}
        except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
            issue = "nvml_unavailable"
            issue_message = f"显卡驱动/NVML 探测失败：{exc}"
            issue_details = {"error": str(exc)}

        if not issue and args.progress_file:
            try:
                age = now - args.progress_file.stat().st_mtime
            except FileNotFoundError:
                age = None
            if age is None or age >= args.progress_stale_seconds:
                issue = "progress_stalled"
                issue_message = (
                    f"训练进度文件已 {int(age) if age is not None else '无限'} 秒未更新："
                    f"{args.progress_file}"
                )
                issue_details = {"progress_age_seconds": age}

        if issue:
            consecutive_failures[issue] = consecutive_failures.get(issue, 0) + 1
            count = consecutive_failures[issue]
            if count >= args.failure_threshold and (
                issue != active_issue or now - last_alert_at >= args.repeat_alert_seconds
            ):
                event_log.write(
                    issue,
                    "critical",
                    issue_message,
                    consecutive_failures=count,
                    **issue_details,
                )
                notifier.send(
                    issue,
                    "critical",
                    issue_message,
                    {"consecutive_failures": count, **issue_details},
                )
                active_issue = issue
                last_alert_at = now
        else:
            consecutive_failures.clear()
            if active_issue:
                event_log.write(
                    "health_recovered",
                    "info",
                    f"训练健康检查已恢复；此前事件：{active_issue}",
                )
                notifier.send(
                    "health_recovered",
                    "info",
                    f"训练健康检查已恢复；此前事件：{active_issue}",
                    {},
                )
                active_issue = ""
                last_alert_at = 0.0

        if now - last_heartbeat_at >= args.heartbeat_seconds:
            notifier.heartbeat()
            last_heartbeat_at = now
        if args.once:
            return 0 if not issue else 1
        time.sleep(args.interval_seconds)

    event_log.write("monitor_stopped", "info", "训练健康监控收到停止信号")
    return 0


if __name__ == "__main__":
    sys.exit(main())
