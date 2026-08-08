#!/usr/bin/env python3
"""Independently verify the completed Weather compile-TF32 full test."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


TOOLS_ROOT = Path(__file__).resolve().parent
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))
from score_cached_r3ddiff_samples import PartCache, evaluate_scaled


FULL_ROWS = 10348
ROWS_PER_WORKER = 5174
PARTS_PER_WORKER = 1294
EXPECTED_CHECKPOINT = "f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b"
EXPECTED_DATA = "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63"
EXPECTED_MEAN = "7796a7bad42925747c2c2fe7d6d7fb92f820da719c5655d41b8e44f3804b9160"
EXPECTED_STD = "0c07fbdc2b0d1cd44e4139a70afc46484ffdab7b7a2a30447631c0cab7a7494f"
EXPECTED_QUERY_SHA = "0b8cf42d5ff303bcc6ec7760377fc4b5794304d7279b87b7968b8bcfe44757cc"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar(loaded, name):
    value = loaded[name]
    if value.shape != ():
        raise RuntimeError(f"{name} is not scalar")
    return value.item()


def assert_equal(actual, expected, message):
    if actual != expected:
        raise RuntimeError(f"{message}: {actual!r} != {expected!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.run_root).resolve()
    official = json.loads((root / "test_metrics.json").read_text(encoding="utf-8"))
    all_paths = []
    all_ids = []
    worker_details = []
    for worker in range(2):
        worker_root = root / f"worker{worker}"
        marker_path = worker_root / "full_test_worker_shard_complete.json"
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        assert_equal(marker["status"], "full_test_worker_shard_complete", "worker status")
        assert_equal(marker["coverage"]["exported_rows"], ROWS_PER_WORKER, "worker rows")
        assert_equal(marker["coverage"]["part_count"], PARTS_PER_WORKER, "worker marker parts")
        assert_equal(marker["validation_freeze"]["checkpoint_sha256"], EXPECTED_CHECKPOINT, "checkpoint")
        assert_equal(marker["sampling_backend"]["name"], "compile_tf32", "backend")
        assert_equal(marker["sampling_backend"]["matmul_tf32"], True, "TF32")
        assert_equal(marker["sampling_backend"]["amp"], False, "AMP")
        data = marker["data"]
        assert_equal(data["sha256"], EXPECTED_DATA, "dataset")
        assert_equal(data["scaler"]["fit_source"], "train_subset_only", "scaler source")
        assert_equal(data["scaler"]["mean_sha256"], EXPECTED_MEAN, "scaler mean")
        assert_equal(data["scaler"]["std_sha256"], EXPECTED_STD, "scaler std")
        assert_equal(data["reference_source"], "train_only_nearest_history_cosine", "reference source")
        assert_equal(data["test_queries_retrieve_train_only"], True, "retrieval boundary")
        assert_equal(data["reference_cache"]["test_queries_retrieve_train_only"], True, "cache boundary")

        paths = sorted((worker_root / "sample_part_cache/test_sample_parts").glob("part_*.npz"))
        assert_equal(len(paths), PARTS_PER_WORKER, "physical part count")
        worker_ids = []
        rows = 0
        for part_index, path in enumerate(paths):
            assert_equal(path.name, f"part_{part_index:05d}.npz", "part sequence")
            with np.load(path, allow_pickle=False) as loaded:
                required = {
                    "samples", "target", "mu", "prior_y", "split_name", "query_indices",
                    "test_access", "raw_protocol", "baseline_label", "evidence_class",
                    "cuda_rng_state_after",
                }
                if not required.issubset(loaded.files):
                    raise RuntimeError(f"missing required keys in {path}")
                samples = loaded["samples"]
                target = loaded["target"]
                query_ids = loaded["query_indices"]
                expected_rows = 2 if part_index == PARTS_PER_WORKER - 1 else 4
                assert_equal(samples.shape, (expected_rows, 100, 192, 21), "sample shape")
                assert_equal(target.shape, (expected_rows, 192, 21), "target shape")
                assert_equal(query_ids.shape, (expected_rows,), "query shape")
                assert_equal(samples.dtype, np.dtype("float32"), "sample dtype")
                assert_equal(target.dtype, np.dtype("float32"), "target dtype")
                if not np.isfinite(samples).all() or not np.isfinite(target).all():
                    raise RuntimeError(f"non-finite arrays in {path}")
                rng = loaded["cuda_rng_state_after"]
                if rng.dtype != np.uint8 or rng.ndim != 1 or rng.size == 0:
                    raise RuntimeError(f"invalid CUDA RNG state in {path}")
                assert_equal(scalar(loaded, "split_name"), "test", "split")
                assert_equal(scalar(loaded, "raw_protocol"), "raw_to_raw", "raw protocol")
                assert_equal(scalar(loaded, "baseline_label"), "RATD_adapter_reproduction", "label")
                assert_equal(scalar(loaded, "evidence_class"), "full_frozen_test_worker_shard", "evidence")
                worker_ids.extend(query_ids.astype(np.int64).tolist())
                rows += expected_rows
        expected = np.arange(worker * ROWS_PER_WORKER, (worker + 1) * ROWS_PER_WORKER, dtype=np.int64)
        actual = np.asarray(worker_ids, dtype=np.int64)
        if not np.array_equal(actual, expected):
            raise RuntimeError(f"worker{worker} query coverage/order mismatch")
        assert_equal(sha256_bytes(actual.tobytes(order="C")), marker["fixed_query_set"]["indices_int64_sha256"], "worker query SHA")
        all_ids.extend(worker_ids)
        all_paths.extend(str(path) for path in paths)
        worker_details.append({
            "worker": worker, "parts": len(paths), "rows": rows,
            "query_sha256": sha256_bytes(actual.tobytes(order="C")),
            "marker_sha256": sha256_file(marker_path),
        })

    global_ids = np.asarray(all_ids, dtype=np.int64)
    if not np.array_equal(global_ids, np.arange(FULL_ROWS, dtype=np.int64)):
        raise RuntimeError("global query coverage/order mismatch")
    assert_equal(sha256_bytes(global_ids.tobytes(order="C")), EXPECTED_QUERY_SHA, "global query SHA")
    recomputed = evaluate_scaled(PartCache("test", all_paths), 1.0, 1.0, 64)
    metric_map = {
        "mse": "sample_mean_mse", "mae": "sample_mean_mae", "crps": "crps_sample",
        "crps_sum": "crps_sum_quantile_d3u", "picp90": "picp90",
        "sample_std_mean": "sample_std_mean",
    }
    metric_deltas = {}
    for public_name, internal_name in metric_map.items():
        expected = float(official["metrics_from_same_raw_ensemble"][public_name])
        actual = float(recomputed[internal_name])
        metric_deltas[public_name] = actual - expected
        if not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
            raise RuntimeError(f"metric mismatch for {public_name}: {actual} != {expected}")

    status = json.loads((root / "frozen_test_status.json").read_text(encoding="utf-8"))
    result = {
        "status": "independent_verification_complete",
        "verified_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_root": str(root),
        "coverage": {"parts": len(all_paths), "rows": len(global_ids), "query_sha256": EXPECTED_QUERY_SHA},
        "workers": worker_details,
        "all_parts_finite": True,
        "all_parts_have_cuda_rng_state": True,
        "identities_verified": True,
        "recomputed_metrics": recomputed,
        "metric_deltas_vs_completion_marker": metric_deltas,
        "cumulative_elapsed_seconds": status["cumulative_elapsed_seconds"],
        "disk_bytes": status["disk_bytes"],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
