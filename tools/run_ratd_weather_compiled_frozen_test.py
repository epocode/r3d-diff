#!/usr/bin/env python3
"""Resumable two-process Weather RATD compile-TF32 full frozen test."""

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

TOOLS_ROOT = Path(__file__).resolve().parent
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))
from score_cached_r3ddiff_samples import PartCache, evaluate_scaled


REPO_ROOT = Path(__file__).resolve().parents[1]
FULL_ROWS = 10348
WORKER_ROWS = FULL_ROWS // 2
SAMPLES = 100
PRED_LEN = 192
CHANNELS = 21
CHECKPOINT_SHA256 = "f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_int64(values: np.ndarray) -> str:
    return hashlib.sha256(values.astype(np.int64, copy=False).tobytes(order="C")).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def tree_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def query_payload(worker: int) -> dict:
    begin = worker * WORKER_ROWS
    end = begin + WORKER_ROWS
    indices = np.arange(begin, end, dtype=np.int64)
    return {
        "schema": "r3ddiff_fixed_query_set_v1",
        "dataset": "Weather",
        "split": "test",
        "full_query_count": FULL_ROWS,
        "selection_method": f"contiguous full-test worker shard {worker}: [{begin},{end}); frozen after validation/backend freeze",
        "indices_int64_sha256": sha256_int64(indices),
        "indices": indices.tolist(),
    }


def ensure_query_file(path: Path, payload: dict) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise RuntimeError(f"immutable query shard mismatch: {path}")
        return
    write_json(path, payload)


def validate_freezes(validation_path: Path, backend_path: Path) -> dict:
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    backend = json.loads(backend_path.read_text(encoding="utf-8"))
    if validation.get("status") != "validation_freeze_complete":
        raise RuntimeError("Weather validation freeze is incomplete")
    selection = validation.get("selection", {})
    checkpoint = Path(selection.get("checkpoint_path", "")).resolve()
    if not checkpoint.is_file() or sha256_file(checkpoint) != CHECKPOINT_SHA256:
        raise RuntimeError("Weather checkpoint identity mismatch")
    if selection.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise RuntimeError("validation freeze checkpoint hash mismatch")
    if validation.get("test_access_before_freeze") is not False:
        raise RuntimeError("validation freeze does not prove pre-freeze test prohibition")
    if backend.get("status") != "inference_backend_frozen":
        raise RuntimeError("inference backend is not frozen")
    selected = backend.get("selected_backend", {})
    expected = {
        "name": "compile_tf32",
        "worker_architecture": "two_independent_single_gpu_processes",
        "batch_size_per_worker": 4,
        "sample_chunk_size": 50,
        "torch_compile_diffmodel": True,
        "matmul_tf32": True,
        "amp": False,
    }
    for key, value in expected.items():
        if selected.get(key) != value:
            raise RuntimeError(f"backend freeze mismatch for {key}")
    if backend.get("test_access_before_backend_freeze") is not False:
        raise RuntimeError("backend freeze does not prove test prohibition")
    if backend.get("identities", {}).get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise RuntimeError("backend freeze checkpoint mismatch")
    return {
        "validation_freeze_sha256": sha256_file(validation_path),
        "backend_freeze_sha256": sha256_file(backend_path),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": CHECKPOINT_SHA256,
    }


def child_progress(path: Path) -> dict:
    if not path.is_file():
        return {"status": "starting", "phase": "initializing", "part": 0, "parts_total": None, "rows": 0, "rows_total": None}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "status": data.get("status"),
        "phase": data.get("phase"),
        "part": data.get("part", 0),
        "parts_total": data.get("parts_total"),
        "rows": data.get("rows_done", 0),
        "rows_total": data.get("rows_total"),
        "last_part": data.get("last_part"),
        "skipped_rows": data.get("skipped_rows", 0),
    }


def validate_worker_marker(root: Path, worker: int, expected_query_sha: str) -> dict:
    marker_path = root / f"worker{worker}" / "full_test_worker_shard_complete.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("status") != "full_test_worker_shard_complete":
        raise RuntimeError(f"worker{worker} completion status mismatch")
    if marker.get("evidence_class") != "full_frozen_test_worker_shard":
        raise RuntimeError(f"worker{worker} evidence class mismatch")
    if marker.get("paper_level_eligible") is not False or marker.get("comparison_unit_eligible") is not False:
        raise RuntimeError(f"worker{worker} shard eligibility mismatch")
    coverage = marker.get("coverage", {})
    if coverage.get("expected_rows") != WORKER_ROWS or coverage.get("exported_rows") != WORKER_ROWS:
        raise RuntimeError(f"worker{worker} coverage mismatch")
    if marker.get("fixed_query_set", {}).get("indices_int64_sha256") != expected_query_sha:
        raise RuntimeError(f"worker{worker} query hash mismatch")
    backend = marker.get("sampling_backend", {})
    if backend.get("name") != "compile_tf32" or backend.get("matmul_tf32") is not True or backend.get("amp") is not False:
        raise RuntimeError(f"worker{worker} backend mismatch")
    if marker.get("validation_freeze", {}).get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise RuntimeError(f"worker{worker} checkpoint mismatch")
    data = marker.get("data", {})
    if data.get("reference_source") != "train_only_nearest_history_cosine":
        raise RuntimeError(f"worker{worker} reference source mismatch")
    if data.get("test_queries_retrieve_train_only") is not True:
        raise RuntimeError(f"worker{worker} retrieval boundary mismatch")
    return marker


def aggregate_full_test(root: Path, identities: dict, query_payloads: list[dict]) -> dict:
    expected_ids = np.arange(FULL_ROWS, dtype=np.int64)
    actual_ids = []
    part_paths = []
    worker_markers = []
    for worker in range(2):
        marker = validate_worker_marker(root, worker, query_payloads[worker]["indices_int64_sha256"])
        worker_markers.append(marker)
        paths = sorted((root / f"worker{worker}" / "sample_part_cache" / "test_sample_parts").glob("part_*.npz"))
        if len(paths) != 1294:
            raise RuntimeError(f"worker{worker} part count mismatch: {len(paths)}")
        for path in paths:
            with np.load(path, allow_pickle=False) as loaded:
                query_ids = loaded["query_indices"].astype(np.int64)
                if query_ids.ndim != 1:
                    raise RuntimeError(f"invalid query IDs in {path}")
                actual_ids.extend(query_ids.tolist())
            part_paths.append(str(path))
    actual = np.asarray(actual_ids, dtype=np.int64)
    if not np.array_equal(actual, expected_ids):
        raise RuntimeError("global test query order/coverage mismatch")
    cache = PartCache("test", part_paths)
    metrics = evaluate_scaled(cache, sum_scale=1.0, residual_scale=1.0, chunk_size=64)
    for key, value in metrics.items():
        if not np.isfinite(float(value)):
            raise RuntimeError(f"non-finite final metric {key}={value}")
    result = {
        "status": "frozen_test_complete",
        "ended_at": utc_now(),
        "baseline_label": "RATD_adapter_reproduction",
        "official_faithful_reproduction": False,
        "evidence_class": "full_frozen_test",
        "paper_level_eligible": True,
        "comparison_unit_eligible": True,
        "test_access": "authorized_by_user_after_validation_and_backend_freeze",
        "raw_to_raw": True,
        "post_hoc_calibration_used": False,
        "protocol": {"seq_len": 336, "pred_len": 192, "features": "M", "samples": 100, "diffusion_steps": 50, "seed": 2021},
        "sampling_backend": {"name": "compile_tf32", "worker_architecture": "two_independent_single_gpu_processes", "matmul_tf32": True, "amp": False, "batch_size_per_worker": 4, "sample_chunk_size": 50},
        "coverage": {"expected_rows": FULL_ROWS, "exported_rows": len(actual), "part_count": len(part_paths), "query_indices_int64_sha256": sha256_int64(actual)},
        "metrics_from_same_raw_ensemble": {
            "mse": metrics["sample_mean_mse"],
            "mae": metrics["sample_mean_mae"],
            "crps": metrics["crps_sample"],
            "crps_sum": metrics["crps_sum_quantile_d3u"],
            "picp90": metrics["picp90"],
            "sample_std_mean": metrics["sample_std_mean"],
        },
        "metric_detail": metrics,
        "identities": identities,
        "workers": [
            {"worker": worker, "query_sha256": query_payloads[worker]["indices_int64_sha256"], "marker_sha256": sha256_file(root / f"worker{worker}" / "full_test_worker_shard_complete.json")}
            for worker in range(2)
        ],
    }
    write_json(root / "test_metrics.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--validation-freeze", required=True)
    parser.add_argument("--backend-freeze", required=True)
    parser.add_argument("--max-hours", type=float, default=48.0)
    parser.add_argument("--max-bytes", type=int, default=24 * 1024**3)
    args = parser.parse_args()
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "frozen_test_status.json"
    completion_marker = root / "test_metrics.json"
    if completion_marker.exists():
        raise RuntimeError(f"full-test completion marker already exists: {completion_marker}")
    validation_path = Path(args.validation_freeze).resolve()
    backend_path = Path(args.backend_freeze).resolve()
    identities = validate_freezes(validation_path, backend_path)
    query_payloads = [query_payload(0), query_payload(1)]
    query_dir = root / "query_shards"
    query_paths = []
    for worker, payload in enumerate(query_payloads):
        path = query_dir / f"worker{worker}.json"
        ensure_query_file(path, payload)
        query_paths.append(path)
    prior_seconds = 0.0
    if status_path.exists():
        old_status = json.loads(status_path.read_text(encoding="utf-8"))
        prior_seconds = float(old_status.get("cumulative_elapsed_seconds", 0.0))
    started = time.monotonic()
    status = {
        "status": "running",
        "phase": "initializing",
        "started_at": utc_now(),
        "prior_elapsed_seconds": prior_seconds,
        "cumulative_elapsed_seconds": prior_seconds,
        "test_access": "authorized_by_user_after_freezes",
        "part": 0,
        "parts_total": 2588,
        "rows_done": 0,
        "rows_total": FULL_ROWS,
        "workers": [],
    }
    write_json(status_path, status)

    def enforce_limits() -> None:
        cumulative = prior_seconds + time.monotonic() - started
        if cumulative >= args.max_hours * 3600:
            raise TimeoutError("48-hour cumulative frozen-test limit reached")
        if tree_bytes(root) > args.max_bytes:
            raise RuntimeError("24-GiB frozen-test disk limit exceeded")

    processes = {}
    streams = []
    try:
        for worker in range(2):
            worker_root = root / f"worker{worker}"
            marker = worker_root / "full_test_worker_shard_complete.json"
            if marker.exists():
                validate_worker_marker(root, worker, query_payloads[worker]["indices_int64_sha256"])
                continue
            worker_root.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, "tools/run_ratd_matched_336_192.py", "frozen-test",
                "--dataset", "Weather", "--output-root", str(worker_root),
                "--validation-freeze", str(validation_path), "--batch-size", "4",
                "--sample-chunk-size", "50", "--device", f"cuda:{worker}",
                "--reference-mode", "nearest_train_history", "--adapter-reproduction",
                "--confirm-test-access", "--full-test-worker-shard",
                "--query-index-file", str(query_paths[worker]),
                "--sampling-backend", "compile_tf32", "--progress-interval", "1",
            ]
            stdout = (worker_root / "stdout.log").open("a", encoding="utf-8")
            stderr = (worker_root / "stderr.log").open("a", encoding="utf-8")
            streams.extend((stdout, stderr))
            env = os.environ.copy()
            env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "compile_cache" / f"worker{worker}")
            processes[worker] = subprocess.Popen(command, cwd=REPO_ROOT, stdout=stdout, stderr=stderr, env=env)
        while processes:
            enforce_limits()
            progress = [child_progress(root / f"worker{worker}" / "frozen_test_status.json") for worker in range(2)]
            codes = {worker: process.poll() for worker, process in processes.items()}
            status.update(
                phase="frozen_test_sampling",
                cumulative_elapsed_seconds=prior_seconds + time.monotonic() - started,
                disk_bytes=tree_bytes(root),
                workers=progress,
                part=sum(int(item.get("part") or 0) for item in progress),
                rows_done=sum(int(item.get("rows") or 0) for item in progress),
            )
            write_json(status_path, status)
            failed = {worker: code for worker, code in codes.items() if code not in (None, 0)}
            if failed:
                raise RuntimeError(f"frozen-test workers failed: {failed}")
            if all(code == 0 for code in codes.values()):
                break
            time.sleep(30)
        for worker in range(2):
            validate_worker_marker(root, worker, query_payloads[worker]["indices_int64_sha256"])
        enforce_limits()
        status.update(phase="scoring", part=2588, rows_done=FULL_ROWS)
        write_json(status_path, status)
        result = aggregate_full_test(root, identities, query_payloads)
        status.update(
            status="complete",
            phase="frozen_test_complete",
            ended_at=utc_now(),
            cumulative_elapsed_seconds=prior_seconds + time.monotonic() - started,
            disk_bytes=tree_bytes(root),
            part=2588,
            rows_done=FULL_ROWS,
            metrics=result["metrics_from_same_raw_ensemble"],
        )
        write_json(status_path, status)
        return 0
    except Exception as exc:
        status.update(
            status="failed",
            phase="frozen_test_failed",
            ended_at=utc_now(),
            cumulative_elapsed_seconds=prior_seconds + time.monotonic() - started,
            disk_bytes=tree_bytes(root),
            error=f"{type(exc).__name__}: {exc}",
        )
        write_json(status_path, status)
        raise
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        for process in processes.values():
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in streams:
            stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
