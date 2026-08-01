#!/usr/bin/env python3
"""Launch and supervise the confirmed four-dataset SARAF campaign."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "tools" / "run_saraf_matched_336_192.py"
DATASETS = ("ETTm1", "Weather", "ECL", "Traffic")
DEFAULT_PYTHON = "/home/epoc/coding/SimDiff/.venv/bin/python"
DEFAULT_MONITOR = "/root/.local/bin/training-completion-monitor"
DEFAULT_DATA_ROOT = "/home/epoc/coding/dataset"
DEFAULT_SARAF_ROOT = "/home/epoc/coding/SARAF"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "r3ddiff_analysis" / "saraf_matched_336_192"
MONITOR_SESSION = "training-completion-monitor"


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(command, check=True):
    return subprocess.run(
        [str(value) for value in command],
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def pid_start_ticks(pid):
    fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
    return int(fields[21])


def directory_size(root):
    total = 0
    for directory, _, files in os.walk(root):
        for name in files:
            path = Path(directory) / name
            try:
                total += path.stat().st_size
            except FileNotFoundError:
                pass
    return total


def process_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def terminate_group(pid):
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + 30
    while process_alive(pid) and time.time() < deadline:
        time.sleep(0.5)
    if process_alive(pid):
        os.killpg(pid, signal.SIGKILL)


def monitor_command(args, *values, check=True):
    return run([args.monitor_bin, *values], check=check)


def verify_monitor_binary(args):
    if args.monitor_disabled:
        return
    monitor = Path(args.monitor_bin)
    if not monitor.is_file() or not os.access(monitor, os.X_OK):
        raise RuntimeError(f"QQ monitor is not executable: {monitor}")


def ensure_monitor_daemon(args):
    if args.monitor_disabled:
        return
    verify_monitor_binary(args)
    present = subprocess.run(
        ["tmux", "has-session", "-t", MONITOR_SESSION],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0
    if not present:
        command = (
            f"{args.monitor_bin} daemon --interval-seconds 30 "
            "--retry-seconds 300"
        )
        run(["tmux", "new-session", "-d", "-s", MONITOR_SESSION, command])
        time.sleep(1)
    monitor_command(args, "status")


def register_monitor(args, name, display_name, pid, fragment, run_dir, status_file, marker):
    if args.monitor_disabled:
        return {
            "name": None,
            "status": "disabled_by_explicit_user_instruction_for_this_server",
            "target_pid": pid,
            "pid_start_ticks": pid_start_ticks(pid),
            "expected_command_fragment": fragment,
            "run_dir": str(run_dir),
            "status_file": str(status_file),
            "completion_marker": str(marker),
        }
    result = monitor_command(
        args,
        "register",
        "--name", name,
        "--display-name", display_name,
        "--target-pid", str(pid),
        "--expected-command-fragment", fragment,
        "--run-dir", str(run_dir),
        "--status-file", str(status_file),
        "--completion-marker", str(marker),
        "--replace",
    )
    monitor_command(args, "daemon", "--once")
    status = monitor_command(args, "status")
    if name not in status.stdout:
        raise RuntimeError(
            f"monitor registration was not visible for {name}: "
            f"register={result.stdout!r}, status={status.stdout!r}"
        )
    return {
        "name": name,
        "target_pid": pid,
        "pid_start_ticks": pid_start_ticks(pid),
        "expected_command_fragment": fragment,
        "run_dir": str(run_dir),
        "status_file": str(status_file),
        "completion_marker": str(marker),
        "register_stdout": result.stdout.strip(),
    }


def gpu_snapshot():
    query = run([
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ])
    rows = [line.strip() for line in query.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one GPU, found {len(rows)}")
    values = [value.strip() for value in rows[0].split(",")]
    snapshot = {
        "index": int(values[0]),
        "name": values[1],
        "memory_used_mib": int(values[2]),
        "memory_total_mib": int(values[3]),
        "utilization_percent": int(values[4]),
        "temperature_c": int(values[5]),
    }
    if snapshot["index"] != 0 or "RTX 5070" not in snapshot["name"]:
        raise RuntimeError(f"unexpected frozen GPU identity: {snapshot}")
    if snapshot["utilization_percent"] > 10 or snapshot["temperature_c"] >= 60:
        raise RuntimeError(f"GPU is not idle enough for exclusive launch: {snapshot}")
    compute = run([
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ], check=False)
    compute_rows = [line.strip() for line in compute.stdout.splitlines() if line.strip()]
    if compute_rows:
        raise RuntimeError(f"GPU has active compute processes: {compute_rows}")
    snapshot["compute_processes"] = compute_rows
    return snapshot


def runner_preflight(args):
    command = [
        args.python_bin,
        str(RUNNER),
        "preflight",
        "--data-root", args.data_root,
        "--saraf-root", args.saraf_root,
    ]
    result = run(command)
    payload = json.loads(result.stdout)
    if payload["status"] != "pass":
        raise RuntimeError(f"SARAF preflight failed: {payload['errors']}")
    return payload


def build_preflight(args):
    errors = []
    facts = {}
    monitor_fact = (
        {"status": "disabled_by_explicit_user_instruction_for_this_server"}
        if args.monitor_disabled
        else {"path": args.monitor_bin}
    )
    for name, operation in (
        ("monitor", lambda: verify_monitor_binary(args) or monitor_fact),
        ("gpu", gpu_snapshot),
        ("runner", lambda: runner_preflight(args)),
    ):
        try:
            facts[name] = operation()
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return {
        "status": "pass" if not errors else "fail",
        "checked_at_utc": utc_now(),
        "facts": facts,
        "errors": errors,
        "launch_authorized": False,
        "test_accessed": False,
    }


def watchdog_wait(process, campaign_dir, started_at, max_hours, max_bytes):
    while process.poll() is None:
        elapsed = time.time() - started_at
        used = directory_size(campaign_dir)
        if elapsed > max_hours * 3600:
            terminate_group(process.pid)
            raise RuntimeError(f"time budget exceeded: {elapsed / 3600:.3f} h")
        if used > max_bytes:
            terminate_group(process.pid)
            raise RuntimeError(f"disk budget exceeded: {used} bytes")
        time.sleep(30)
    if process.returncode != 0:
        raise RuntimeError(f"child exited with code {process.returncode}")


def phase_command(args, dataset, run_dir, phase):
    command = [
        args.python_bin,
        "-u",
        str(RUNNER),
        phase,
        "--run-dir", str(run_dir),
        "--data-root", args.data_root,
        "--saraf-root", args.saraf_root,
        "--device", "cuda:0",
        "--candidate-block", "256" if dataset in {"ECL", "Traffic"} else "512",
        "--query-block", "32" if dataset == "Traffic" else "128",
        "--batch-size", "32",
        "--confirm-long-run",
    ]
    if phase == "train-val":
        command.extend(["--dataset", dataset, "--epochs", "10"])
    else:
        command.append("--confirm-test-access")
    return command


def run_phase(args, campaign_dir, campaign_id, dataset, phase, started_at):
    run_dir = campaign_dir / dataset / "seed_2021"
    run_dir.mkdir(parents=True, exist_ok=True)
    if phase == "train-val":
        status_file = run_dir / "train_val_status.json"
        marker = run_dir / "validation_freeze.json"
        progress_file = run_dir / "progress.json"
        label = "trainval"
    else:
        status_file = run_dir / "test_status.json"
        marker = run_dir / "test_metrics.json"
        progress_file = run_dir / "test_progress.json"
        label = "frozentest"
    atomic_json(status_file, {
        "status": "running",
        "dataset": dataset,
        "phase": phase,
        "started_at_utc": utc_now(),
    })
    stdout_path = run_dir / f"{label}.stdout.log"
    stderr_path = run_dir / f"{label}.stderr.log"
    command = phase_command(args, dataset, run_dir, phase)
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        process = subprocess.Popen(
            command,
            cwd=str(REPO_ROOT),
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    (run_dir / f"{label}.pid").write_text(f"{process.pid}\n", encoding="utf-8")
    monitor_name = f"saraf-{dataset.lower()}-{label}-{campaign_id}"
    fragment = f"run_saraf_matched_336_192.py {phase}"
    try:
        registration = register_monitor(
            args,
            monitor_name,
            f"SARAF {dataset} {phase} {campaign_id}",
            process.pid,
            fragment,
            run_dir,
            status_file,
            marker,
        )
    except Exception:
        terminate_group(process.pid)
        raise
    atomic_json(run_dir / f"{label}_monitor.json", registration)
    atomic_json(campaign_dir / "campaign_status.json", {
        "status": "running",
        "campaign_id": campaign_id,
        "dataset": dataset,
        "phase": phase,
        "child_pid": process.pid,
        "progress_file": str(progress_file),
        "updated_at_utc": utc_now(),
    })
    watchdog_wait(
        process,
        campaign_dir,
        started_at,
        args.max_hours,
        int(args.max_gib * 1024 ** 3),
    )
    if not marker.is_file():
        raise RuntimeError(f"phase exited zero without completion marker: {marker}")


def worker(args):
    campaign_dir = Path(args.campaign_dir).resolve()
    campaign_id = args.campaign_id
    started_at = time.time()
    status_file = campaign_dir / "campaign_status.json"
    try:
        for dataset in DATASETS:
            run_phase(args, campaign_dir, campaign_id, dataset, "train-val", started_at)
            run_phase(args, campaign_dir, campaign_id, dataset, "frozen-test", started_at)
        metrics = {}
        for dataset in DATASETS:
            path = campaign_dir / dataset / "seed_2021" / "test_metrics.json"
            metrics[dataset] = json.loads(path.read_text(encoding="utf-8"))
        complete = {
            "status": "complete",
            "reason": "four_dataset_frozen_test_complete",
            "campaign_id": campaign_id,
            "completed_at_utc": utc_now(),
            "elapsed_seconds": time.time() - started_at,
            "disk_bytes": directory_size(campaign_dir),
            "metrics": metrics,
        }
        atomic_json(campaign_dir / "campaign_complete.json", complete)
        atomic_json(status_file, complete)
        return complete
    except Exception as exc:
        failure = {
            "status": "failed",
            "reason": str(exc),
            "campaign_id": campaign_id,
            "failed_at_utc": utc_now(),
            "elapsed_seconds": time.time() - started_at,
            "disk_bytes": directory_size(campaign_dir),
        }
        atomic_json(status_file, failure)
        atomic_json(campaign_dir / "campaign_failed.json", failure)
        raise


def launch(args):
    if not args.confirm_resources or not args.confirm_test_access:
        raise RuntimeError("launch requires --confirm-resources and --confirm-test-access")
    preflight = build_preflight(args)
    if preflight["status"] != "pass":
        raise RuntimeError("campaign preflight failed: " + "; ".join(preflight["errors"]))
    ensure_monitor_daemon(args)
    campaign_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    campaign_dir = Path(args.output_root).resolve() / f"campaign_{campaign_id}"
    campaign_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(campaign_dir / "launch_preflight.json", preflight)
    atomic_json(campaign_dir / "campaign_status.json", {
        "status": "launching",
        "campaign_id": campaign_id,
        "started_at_utc": utc_now(),
    })
    command = [
        args.python_bin,
        "-u",
        str(Path(__file__).resolve()),
        "worker",
        "--campaign-dir", str(campaign_dir),
        "--campaign-id", campaign_id,
        "--python-bin", args.python_bin,
        "--monitor-bin", args.monitor_bin,
        "--data-root", args.data_root,
        "--saraf-root", args.saraf_root,
        "--max-hours", str(args.max_hours),
        "--max-gib", str(args.max_gib),
    ]
    if args.monitor_disabled:
        command.append("--monitor-disabled")
    stdout = (campaign_dir / "campaign.stdout.log").open("ab")
    stderr = (campaign_dir / "campaign.stderr.log").open("ab")
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
    )
    stdout.close()
    stderr.close()
    (campaign_dir / "campaign.pid").write_text(f"{process.pid}\n", encoding="utf-8")
    try:
        registration = register_monitor(
            args,
            f"saraf-campaign-{campaign_id}",
            f"SARAF four-dataset matched campaign {campaign_id}",
            process.pid,
            "launch_saraf_matched_campaign.py worker",
            campaign_dir,
            campaign_dir / "campaign_status.json",
            campaign_dir / "campaign_complete.json",
        )
    except Exception:
        terminate_group(process.pid)
        raise
    atomic_json(campaign_dir / "campaign_monitor.json", registration)
    return {
        "status": "launched",
        "campaign_id": campaign_id,
        "campaign_dir": str(campaign_dir),
        "pid": process.pid,
        "pid_start_ticks": pid_start_ticks(process.pid),
        "monitor_job": registration["name"],
        "monitor_status": registration.get("status", "registered"),
        "progress_command": (
            f"{args.python_bin} {Path(__file__).resolve()} progress "
            f"--campaign-dir {campaign_dir}"
        ),
        "diagnostic_command": (
            f"ps -p {process.pid} -o pid,ppid,stat,etime,%cpu,%mem,rss,cmd; "
            "nvidia-smi"
            + ("" if args.monitor_disabled else f"; {args.monitor_bin} status")
        ),
    }


def progress(args):
    campaign_dir = Path(args.campaign_dir).resolve()
    status_path = campaign_dir / "campaign_status.json"
    if not status_path.is_file():
        return {"status": "not_started", "campaign_dir": str(campaign_dir)}
    status = json.loads(status_path.read_text(encoding="utf-8"))
    progress_path = status.get("progress_file")
    if progress_path and Path(progress_path).is_file():
        status["progress"] = json.loads(Path(progress_path).read_text(encoding="utf-8"))
    return status


def add_paths(parser):
    parser.add_argument("--python-bin", default=DEFAULT_PYTHON)
    parser.add_argument("--monitor-bin", default=DEFAULT_MONITOR)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--saraf-root", default=DEFAULT_SARAF_ROOT)
    parser.add_argument("--monitor-disabled", action="store_true")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    preflight_parser = sub.add_parser("preflight")
    add_paths(preflight_parser)
    preflight_parser.add_argument("--output")

    launch_parser = sub.add_parser("launch")
    add_paths(launch_parser)
    launch_parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    launch_parser.add_argument("--max-hours", type=float, default=12.0)
    launch_parser.add_argument("--max-gib", type=float, default=5.0)
    launch_parser.add_argument("--confirm-resources", action="store_true")
    launch_parser.add_argument("--confirm-test-access", action="store_true")

    worker_parser = sub.add_parser("worker")
    add_paths(worker_parser)
    worker_parser.add_argument("--campaign-dir", required=True)
    worker_parser.add_argument("--campaign-id", required=True)
    worker_parser.add_argument("--max-hours", type=float, required=True)
    worker_parser.add_argument("--max-gib", type=float, required=True)

    progress_parser = sub.add_parser("progress")
    progress_parser.add_argument("--campaign-dir", required=True)

    args = parser.parse_args(argv)
    if args.command == "preflight":
        payload = build_preflight(args)
        if args.output:
            atomic_json(args.output, payload)
    elif args.command == "launch":
        payload = launch(args)
    elif args.command == "worker":
        payload = worker(args)
    else:
        payload = progress(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status") != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
