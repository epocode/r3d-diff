import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.run_nsdiff_matched_336_192 import (  # noqa: E402
    FROZEN,
    build_train_val_only_loaders,
    hash_array,
    sha256_file,
    split_ranges,
    write_json,
)
from tools import score_cached_r3ddiff_samples as scorer  # noqa: E402


class StandardizedPartCache:
    def __init__(self, part_dir, mean, std):
        self.split = "test"
        self.paths = sorted(
            str(path)
            for path in Path(part_dir).glob("part_*.npz")
            if not path.name.endswith(".tmp.npz")
        )
        if not self.paths:
            raise FileNotFoundError(f"no part_*.npz files in {part_dir}")
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 1, -1)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 1, -1)
        self.target_mean = self.mean.reshape(1, 1, -1)
        self.target_std = self.std.reshape(1, 1, -1)
        self.meta = {}
        self.num_rows = None
        self.num_samples = 0
        self._inspect_first_part()

    def _inspect_first_part(self):
        with np.load(self.paths[0], allow_pickle=False) as loaded:
            self.num_samples = int(loaded["samples"].shape[1])
            for key in loaded.files:
                if key in ("samples", "target", "mu", "prior_y"):
                    continue
                value = loaded[key]
                self.meta[key] = value.item() if value.shape == () else value

    def get(self, key, default=None):
        return self.meta.get(key, default)


def _standardize_samples(samples, mean, std):
    return ((samples.astype(np.float32, copy=False) - mean) / std).astype(np.float32, copy=False)


def _standardize_target(array, mean, std):
    return ((array.astype(np.float32, copy=False) - mean) / std).astype(np.float32, copy=False)


def iter_standardized_chunks(cache, chunk_size):
    rows = 0
    total_parts = len(cache.paths)
    for part_index, path in enumerate(cache.paths):
        with np.load(path, allow_pickle=False) as loaded:
            samples = loaded["samples"]
            target = loaded["target"]
            mu = loaded["mu"]
            prior_y = loaded["prior_y"]
            n = int(samples.shape[0])
            rows += n
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                fraction = (part_index + end / float(n)) / total_parts
                yield (
                    _standardize_samples(samples[start:end], cache.mean, cache.std),
                    _standardize_target(target[start:end], cache.target_mean, cache.target_std),
                    _standardize_target(mu[start:end], cache.target_mean, cache.target_std),
                    _standardize_target(prior_y[start:end], cache.target_mean, cache.target_std),
                ), fraction
    cache.num_rows = rows


def count_part_rows(part_dir):
    rows = 0
    part_count = 0
    for path in sorted(Path(part_dir).glob("part_*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path, allow_pickle=False) as loaded:
            rows += int(loaded["samples"].shape[0])
            part_count += 1
    return rows, part_count


def main():
    parser = argparse.ArgumentParser(
        description="Rescore inverse-transformed NsDiff frozen-test parts in train-standardized space."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--data-root", default="/root/coding/dataset")
    parser.add_argument("--seq-len", type=int, default=336)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--pred-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-worker", type=int, default=0)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--score-chunk-size", type=int, default=64)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--source-metrics", default="test_metrics.json")
    parser.add_argument("--output", default="test_metrics_standardized.json")
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    part_dir = output_root / "sample_part_cache" / "test_sample_parts"
    source_metrics_path = output_root / args.source_metrics
    output_path = output_root / args.output
    if not source_metrics_path.exists():
        raise FileNotFoundError(source_metrics_path)

    built = build_train_val_only_loaders(
        args.dataset,
        args.data_root,
        window=args.seq_len,
        horizon=args.horizon,
        steps=args.pred_len,
        batch_size=args.batch_size,
        num_workers=args.num_worker,
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
    )
    dataset = built["dataset"]
    scaler = built["scaler"]
    expected_rows = args.expected_rows
    if expected_rows is None:
        ranges = split_ranges(
            args.dataset,
            len(dataset),
            args.seq_len,
            args.horizon,
            args.pred_len,
            args.train_ratio,
            args.test_ratio,
        )
        expected_rows = ranges["test_boundary_only"][1] - ranges["test_boundary_only"][0] - args.seq_len - args.pred_len + 1
    exported_rows, part_count = count_part_rows(part_dir)
    if exported_rows != expected_rows:
        raise RuntimeError(f"coverage mismatch: exported_rows={exported_rows}, expected_rows={expected_rows}")

    cache = StandardizedPartCache(part_dir, scaler.mean, scaler.std)
    original_iter = scorer.iter_cache_chunks_with_progress
    try:
        scorer.iter_cache_chunks_with_progress = iter_standardized_chunks
        metrics = scorer.evaluate_scaled(cache, 1.0, 1.0, chunk_size=args.score_chunk_size)
    finally:
        scorer.iter_cache_chunks_with_progress = original_iter
    for key, value in metrics.items():
        if not np.isfinite(float(value)):
            raise RuntimeError(f"non-finite metric {key}={value}")

    with open(source_metrics_path, "r", encoding="utf-8") as handle:
        source_metrics = json.load(handle)
    result = {
        "status": "frozen_test_standardized_rescore_complete",
        "test_access": source_metrics.get("test_access", "authorized_by_user_current_task"),
        "raw_to_raw": True,
        "scale_space": "train_standardized",
        "dataset": args.dataset,
        "frozen_protocol": FROZEN,
        "coverage": {
            "expected_rows": expected_rows,
            "exported_rows": exported_rows,
            "part_count": part_count,
            "source_part_dir": str(part_dir),
        },
        "metrics_from_same_raw_ensemble": {
            "mse": metrics["sample_mean_mse"],
            "mae": metrics["sample_mean_mae"],
            "crps": metrics["crps_sample"],
            "crps_sum": metrics["crps_sum_quantile_d3u"],
            "picp90": metrics["picp90"],
            "sample_std_mean": metrics["sample_std_mean"],
        },
        "metric_detail": metrics,
        "source_original_scale_metrics": str(source_metrics_path),
        "loader_identity": {
            "test_access": "not_instantiated_by_rescore",
            "test_dataset_instantiated": False,
            "test_loader_instantiated": False,
            "data_path": dataset.file_path,
            "data_sha256": sha256_file(dataset.file_path),
            "num_rows": dataset.length,
            "num_features": dataset.num_features,
            "freq": dataset.freq,
            "split_ranges": built["ranges"],
            "scaler": {
                "fit_source": "train_subset_only",
                "mean_shape": list(np.asarray(scaler.mean).shape),
                "std_shape": list(np.asarray(scaler.std).shape),
                "mean_sha256": hash_array(scaler.mean),
                "std_sha256": hash_array(scaler.std),
            },
        },
    }
    write_json(output_path, result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
