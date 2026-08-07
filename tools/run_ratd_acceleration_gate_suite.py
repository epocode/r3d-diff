#!/usr/bin/env python3
"""Run the bounded Weather RATD validation-only acceleration gate suite."""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


VARIANTS = ("eager_fp32", "compile_fp32", "compile_tf32")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def tree_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--training-run-root", required=True)
    parser.add_argument("--query-index-file", required=True)
    parser.add_argument("--max-hours", type=float, default=3.0)
    parser.add_argument("--max-bytes", type=int, default=1073741824)
    args = parser.parse_args()
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "acceleration_gate_status.json"
    completion_marker = root / "acceleration_gate_complete.json"
    if completion_marker.exists():
        raise RuntimeError(f"completion marker already exists: {completion_marker}")
    started = time.monotonic()
    status = {
        "status": "running",
        "phase": "initializing",
        "started_at": utc_now(),
        "current_variant": None,
        "variants_done": 0,
        "variants_total": len(VARIANTS),
        "test_access": "forbidden",
    }
    write_json(status_path, status)
    try:
        for variant_index, variant in enumerate(VARIANTS):
            elapsed = time.monotonic() - started
            remaining = args.max_hours * 3600 - elapsed
            if remaining <= 0:
                raise TimeoutError("3-hour suite limit reached before next variant")
            if tree_bytes(root) > args.max_bytes:
                raise RuntimeError("1-GiB suite disk limit exceeded")
            variant_root = root / variant
            variant_root.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                "tools/run_ratd_matched_336_192.py",
                "validation-audit",
                "--dataset", "Weather",
                "--output-root", str(variant_root),
                "--training-run-root", str(Path(args.training_run_root).resolve()),
                "--batch-size", "8",
                "--sample-chunk-size", "50",
                "--device", "cuda:0,1",
                "--reference-mode", "nearest_train_history",
                "--adapter-reproduction",
                "--confirm-long-run",
                "--acceleration-gate",
                "--query-index-file", str(Path(args.query_index_file).resolve()),
                "--sampling-backend", variant,
                "--progress-interval", "1",
                "--score-chunk-size", "64",
            ]
            status.update(
                phase="running_variant",
                current_variant=variant,
                variants_done=variant_index,
                child_status_file=str(variant_root / "validation_audit_recovery_status.json"),
                command=command,
                elapsed_seconds=elapsed,
            )
            write_json(status_path, status)
            with (variant_root / "stdout.log").open("a", encoding="utf-8") as stdout, (
                variant_root / "stderr.log"
            ).open("a", encoding="utf-8") as stderr:
                completed = subprocess.run(
                    command,
                    cwd=Path(__file__).resolve().parents[1],
                    stdout=stdout,
                    stderr=stderr,
                    timeout=remaining,
                    check=False,
                )
            if completed.returncode != 0:
                raise RuntimeError(f"{variant} exited with code {completed.returncode}")
            if tree_bytes(root) > args.max_bytes:
                raise RuntimeError("1-GiB suite disk limit exceeded")
            status.update(variants_done=variant_index + 1, elapsed_seconds=time.monotonic() - started)
            write_json(status_path, status)
        evaluator = [
            sys.executable,
            "tools/evaluate_ratd_acceleration_gate.py",
            "--root", str(root),
            "--output", str(completion_marker),
        ]
        subprocess.run(evaluator, cwd=Path(__file__).resolve().parents[1], check=True)
        result = json.loads(completion_marker.read_text(encoding="utf-8"))
        status.update(
            status="complete",
            phase="acceleration_gate_complete",
            ended_at=utc_now(),
            current_variant=None,
            variants_done=len(VARIANTS),
            elapsed_seconds=time.monotonic() - started,
            disk_bytes=tree_bytes(root),
            disposition=result["disposition"],
            selected_backend=result["selected_backend"],
        )
        write_json(status_path, status)
        return 0
    except Exception as exc:
        status.update(
            status="failed",
            phase="acceleration_gate_failed",
            ended_at=utc_now(),
            elapsed_seconds=time.monotonic() - started,
            disk_bytes=tree_bytes(root),
            error=f"{type(exc).__name__}: {exc}",
        )
        write_json(status_path, status)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
