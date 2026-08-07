#!/usr/bin/env python3
"""Aggregate two independent single-GPU RATD validation acceleration workers."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from score_cached_r3ddiff_samples import PartCache, evaluate_scaled


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-root", required=True)
    parser.add_argument("--full-query-file", required=True)
    args = parser.parse_args()
    root = Path(args.variant_root).resolve()
    full_query_path = Path(args.full_query_file).resolve()
    full_query = json.loads(full_query_path.read_text(encoding="utf-8"))
    expected_ids = np.asarray(full_query["indices"], dtype=np.int64)
    actual_ids = []
    part_paths = []
    markers = []
    manifests = []
    for worker_index in range(2):
        worker_root = root / f"worker{worker_index}"
        marker_path = worker_root / "acceleration_gate_validation_complete.json"
        manifest_path = worker_root / "validation_audit_recovery_manifest.json"
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if marker.get("status") != "acceleration_gate_validation_complete":
            raise RuntimeError(f"worker{worker_index} incomplete")
        if marker.get("test_access_before_freeze") is not False:
            raise RuntimeError(f"worker{worker_index} test boundary mismatch")
        markers.append(marker)
        manifests.append(manifest)
        paths = sorted((worker_root / "sample_part_cache" / "val_sample_parts").glob("part_*.npz"))
        if not paths:
            raise RuntimeError(f"worker{worker_index} has no parts")
        for path in paths:
            with np.load(path, allow_pickle=False) as loaded:
                samples = loaded["samples"]
                target = loaded["target"]
                query_ids = loaded["query_indices"].astype(np.int64)
                if samples.shape != (len(query_ids), 100, 192, 21):
                    raise RuntimeError(f"unexpected sample shape in {path}")
                if target.shape != (len(query_ids), 192, 21):
                    raise RuntimeError(f"unexpected target shape in {path}")
                if not np.isfinite(samples).all() or not np.isfinite(target).all():
                    raise RuntimeError(f"non-finite worker part {path}")
                actual_ids.extend(query_ids.tolist())
            part_paths.append(str(path))
    actual_array = np.asarray(actual_ids, dtype=np.int64)
    if not np.array_equal(actual_array, expected_ids):
        raise RuntimeError("combined worker query order does not match frozen q64")
    actual_sha = hashlib.sha256(actual_array.tobytes(order="C")).hexdigest()
    if actual_sha != full_query["indices_int64_sha256"]:
        raise RuntimeError("combined worker query SHA mismatch")
    cache = PartCache("val", part_paths)
    metrics = evaluate_scaled(cache, sum_scale=1.0, residual_scale=1.0, chunk_size=64)
    base = markers[0]
    backend = base["recovery"]["sampling_backend"]
    if markers[1]["recovery"]["sampling_backend"] != backend:
        raise RuntimeError("worker backend mismatch")
    checkpoint_hashes = {marker["selection"]["checkpoint_sha256"] for marker in markers}
    if len(checkpoint_hashes) != 1:
        raise RuntimeError("worker checkpoint mismatch")
    sampling_seconds = max(float(marker["recovery"]["sampling_wall_seconds"]) for marker in markers)
    warmup_seconds = max(float(marker["recovery"].get("compile_warmup_seconds", 0.0)) for marker in markers)
    result = {
        "status": "acceleration_gate_validation_complete",
        "ended_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": base["protocol"],
        "baseline_label": "RATD_adapter_reproduction",
        "official_faithful_reproduction": False,
        "evidence_class": "validation_acceleration_gate",
        "paper_level_eligible": False,
        "comparison_unit_eligible": False,
        "test_access_before_freeze": False,
        "test_authorized_by_this_result": False,
        "post_hoc_calibration_used": False,
        "fixed_query_set": {
            "path": str(full_query_path),
            "count": len(expected_ids),
            "full_query_count": full_query["full_query_count"],
            "indices_int64_sha256": actual_sha,
            "selection_method": full_query["selection_method"],
        },
        "worker_architecture": "two_independent_single_gpu_processes",
        "workers": [
            {
                "worker": index,
                "device": manifests[index]["audit"]["device"],
                "coverage": marker["recovery"]["coverage"],
                "query_sha256": marker["fixed_query_set"]["indices_int64_sha256"],
                "sampling_wall_seconds": marker["recovery"]["sampling_wall_seconds"],
                "compile_warmup_seconds": marker["recovery"].get("compile_warmup_seconds", 0.0),
            }
            for index, marker in enumerate(markers)
        ],
        "selection": {
            "selected_epoch": base["selection"]["selected_epoch"],
            "selection_metric": base["selection"]["selection_metric"],
            "checkpoint_path": base["selection"]["checkpoint_path"],
            "checkpoint_sha256": next(iter(checkpoint_hashes)),
            "raw_validation_metrics": metrics,
        },
        "recovery": {
            "coverage": len(expected_ids),
            "part_count": len(part_paths),
            "sampling_backend": backend,
            "sampling_wall_seconds": sampling_seconds,
            "compile_warmup_seconds": warmup_seconds,
            "batch_size_per_worker": 4,
            "sample_chunk_size": 50,
            "worker_count": 2,
        },
    }
    output = root / "acceleration_gate_validation_complete.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "backend": backend, "coverage": len(expected_ids)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
