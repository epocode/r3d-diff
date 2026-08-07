#!/usr/bin/env python3
"""Run a bounded two-worker Weather RATD validation acceleration gate."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


VARIANTS = ("eager_fp32", "compile_fp32", "compile_tf32")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def tree_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def write_query_shards(root: Path, source_path: Path, limit: int | None = None) -> list[Path]:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    indices = source["indices"][:limit] if limit is not None else source["indices"]
    if len(indices) % 2:
        raise RuntimeError("query count must divide evenly across two workers")
    shard_dir = root / "query_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    midpoint = len(indices) // 2
    for worker, shard in enumerate((indices[:midpoint], indices[midpoint:])):
        raw = np.asarray(shard, dtype=np.int64)
        payload = {
            "schema": "r3ddiff_fixed_query_set_v1",
            "dataset": "Weather",
            "split": "validation",
            "full_query_count": source["full_query_count"],
            "selection_method": f"worker {worker} contiguous shard of frozen q{len(indices)} acceleration set",
            "indices_int64_sha256": hashlib.sha256(raw.tobytes(order="C")).hexdigest(),
            "indices": shard,
        }
        path = shard_dir / f"worker{worker}.json"
        write_json(path, payload)
        paths.append(path)
    return paths


def child_summary(path: Path) -> dict:
    if not path.is_file():
        return {"phase": "starting", "part": 0, "parts_total": None, "rows": 0, "rows_total": None}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "status": data.get("status"),
        "phase": data.get("phase"),
        "part": data.get("val_part", 0),
        "parts_total": data.get("val_parts_total"),
        "rows": data.get("val_rows_done", 0),
        "rows_total": data.get("val_rows_total"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--training-run-root", required=True)
    parser.add_argument("--query-index-file", required=True)
    parser.add_argument("--max-hours", type=float, default=3.0)
    parser.add_argument("--max-bytes", type=int, default=1073741824)
    parser.add_argument("--resume-after-eager", action="store_true")
    parser.add_argument("--prior-elapsed-seconds", type=float, default=0.0)
    args = parser.parse_args()
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_query = Path(args.query_index_file).resolve()
    variants = ("compile_fp32", "compile_tf32") if args.resume_after_eager else VARIANTS
    status_path = root / (
        "acceleration_gate_resume_status.json" if args.resume_after_eager else "acceleration_gate_status.json"
    )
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
        "variants_total": len(variants),
        "test_access": "forbidden",
        "worker_architecture": "two_independent_single_gpu_processes",
        "resume_after_eager": args.resume_after_eager,
        "prior_elapsed_seconds": args.prior_elapsed_seconds,
    }
    write_json(status_path, status)

    def enforce_limits() -> float:
        resume_elapsed = time.monotonic() - started
        elapsed = args.prior_elapsed_seconds + resume_elapsed
        if elapsed >= args.max_hours * 3600:
            raise TimeoutError("3-hour suite limit reached")
        size = tree_bytes(root)
        if size > args.max_bytes:
            raise RuntimeError("1-GiB suite disk limit exceeded")
        return args.max_hours * 3600 - elapsed

    def run_pair(stage_root: Path, backend: str, query_paths: list[Path], stage_name: str) -> None:
        processes = []
        streams = []
        try:
            for worker in range(2):
                worker_root = stage_root / f"worker{worker}"
                worker_root.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable, "tools/run_ratd_matched_336_192.py", "validation-audit",
                    "--dataset", "Weather", "--output-root", str(worker_root),
                    "--training-run-root", str(Path(args.training_run_root).resolve()),
                    "--batch-size", "4", "--sample-chunk-size", "50",
                    "--device", f"cuda:{worker}", "--reference-mode", "nearest_train_history",
                    "--adapter-reproduction", "--confirm-long-run", "--acceleration-gate",
                    "--query-index-file", str(query_paths[worker]),
                    "--sampling-backend", backend, "--progress-interval", "1",
                    "--score-chunk-size", "32",
                ]
                stdout = (worker_root / "stdout.log").open("a", encoding="utf-8")
                stderr = (worker_root / "stderr.log").open("a", encoding="utf-8")
                streams.extend((stdout, stderr))
                env = os.environ.copy()
                env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "compile_cache" / stage_name / f"worker{worker}")
                processes.append(subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], stdout=stdout, stderr=stderr, env=env))
            while True:
                enforce_limits()
                codes = [process.poll() for process in processes]
                worker_status = [
                    child_summary(stage_root / f"worker{worker}" / "validation_audit_recovery_status.json")
                    for worker in range(2)
                ]
                status.update(
                    phase="compile_smoke" if stage_name == "compile_smoke" else "running_variant",
                    current_variant=stage_name,
                    workers=worker_status,
                    resume_elapsed_seconds=time.monotonic() - started,
                    cumulative_elapsed_seconds=args.prior_elapsed_seconds + time.monotonic() - started,
                    disk_bytes=tree_bytes(root),
                )
                write_json(status_path, status)
                if all(code is not None for code in codes):
                    if any(code != 0 for code in codes):
                        raise RuntimeError(f"{stage_name} worker exit codes {codes}")
                    return
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(f"{stage_name} worker failed with exit codes {codes}")
                time.sleep(5)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for stream in streams:
                stream.close()

    try:
        smoke_root = root / "compile_smoke"
        if args.resume_after_eager:
            required = [
                root / "eager_fp32" / "acceleration_gate_validation_complete.json",
                smoke_root / "worker0" / "acceleration_gate_validation_complete.json",
                smoke_root / "worker1" / "acceleration_gate_validation_complete.json",
            ]
            for marker in required:
                if not marker.is_file():
                    raise RuntimeError(f"required completed resume marker missing: {marker}")
            eager = json.loads(required[0].read_text(encoding="utf-8"))
            if eager.get("recovery", {}).get("coverage") != 64:
                raise RuntimeError("completed eager aggregate does not cover q64")
            if eager.get("test_access_before_freeze") is not False:
                raise RuntimeError("completed eager aggregate violates test boundary")
        else:
            smoke_queries = write_query_shards(smoke_root, source_query, limit=8)
            run_pair(smoke_root, "compile_fp32", smoke_queries, "compile_smoke")
            for worker in range(2):
                marker = smoke_root / f"worker{worker}" / "acceleration_gate_validation_complete.json"
                if not marker.is_file():
                    raise RuntimeError(f"compile smoke worker{worker} marker missing")
        full_queries = write_query_shards(root, source_query)
        for variant_index, variant in enumerate(variants):
            enforce_limits()
            variant_root = root / variant
            if args.resume_after_eager and variant_root.exists():
                raise RuntimeError(f"resume refuses pre-existing variant root: {variant_root}")
            run_pair(variant_root, variant, full_queries, variant)
            subprocess.run(
                [sys.executable, "tools/aggregate_ratd_acceleration_workers.py", "--variant-root", str(variant_root), "--full-query-file", str(source_query)],
                cwd=Path(__file__).resolve().parents[1], check=True,
            )
            status.update(variants_done=variant_index + 1)
            write_json(status_path, status)
        subprocess.run(
            [sys.executable, "tools/evaluate_ratd_acceleration_gate.py", "--root", str(root), "--output", str(completion_marker)],
            cwd=Path(__file__).resolve().parents[1], check=True,
        )
        result = json.loads(completion_marker.read_text(encoding="utf-8"))
        status.update(
            status="complete", phase="acceleration_gate_complete", ended_at=utc_now(),
            current_variant=None, variants_done=len(variants),
            resume_elapsed_seconds=time.monotonic() - started,
            cumulative_elapsed_seconds=args.prior_elapsed_seconds + time.monotonic() - started,
            disk_bytes=tree_bytes(root),
            disposition=result["disposition"], selected_backend=result["selected_backend"],
        )
        write_json(status_path, status)
        return 0
    except Exception as exc:
        status.update(
            status="failed", phase="acceleration_gate_failed", ended_at=utc_now(),
            resume_elapsed_seconds=time.monotonic() - started,
            cumulative_elapsed_seconds=args.prior_elapsed_seconds + time.monotonic() - started,
            disk_bytes=tree_bytes(root),
            error=f"{type(exc).__name__}: {exc}",
        )
        write_json(status_path, status)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
