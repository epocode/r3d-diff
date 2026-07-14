import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.score_cached_r3ddiff_samples import cache_num_rows, cache_num_samples, evaluate_scaled, load_cache_from_parts


def load_npz_cache(cache_dir, split):
    path = os.path.join(cache_dir, "{}_samples.npz".format(split))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    loaded = np.load(path, allow_pickle=False)
    return {name: (loaded[name].item() if loaded[name].shape == () else loaded[name]) for name in loaded.files}


def load_cache(cache_dir, split, prefer_parts=False):
    if prefer_parts:
        try:
            return load_cache_from_parts(cache_dir, split)
        except FileNotFoundError:
            pass
    return load_npz_cache(cache_dir, split)


def cache_meta(cache, key, default):
    if hasattr(cache, "get"):
        return cache.get(key, default)
    return default


def prefixed(metrics, prefix):
    return {"{}_{}".format(prefix, key): value for key, value in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description="Score one sum_decomp scale for cached R3D-Diff samples.")
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sum_scale", type=float, required=True)
    parser.add_argument("--residual_scale", type=float, default=0.5)
    parser.add_argument("--chunk_size", type=int, default=8)
    parser.add_argument("--prefer_parts", action="store_true")
    parser.add_argument("--test_only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    val = None if args.test_only else load_cache(args.cache_dir, "val", args.prefer_parts)
    test = load_cache(args.cache_dir, "test", args.prefer_parts)
    val_metrics = None if val is None else evaluate_scaled(val, args.sum_scale, args.residual_scale, args.chunk_size)
    test_metrics = evaluate_scaled(test, args.sum_scale, args.residual_scale, args.chunk_size)
    summary = {
        "checkpoint": "",
        "device": "cached",
        "max_queries": cache_num_rows(test),
        "num_samples": cache_num_samples(test),
        "sample_steps": None,
        "center_samples": "cached",
        "calibration_center": "sample_mean",
        "calibration_mode": "sum_decomp",
        "select_metric": "fixed",
        "scale": None,
        "sum_scale": float(args.sum_scale),
        "residual_scale": float(args.residual_scale),
        "gen_scale": None,
        "retrieval_scale": 0.0,
        "prior_mode": cache_meta(test, "prior_mode", ""),
        "top_k": int(cache_meta(test, "top_k", 0)),
        "shrink_alpha": float(cache_meta(test, "shrink_alpha", 0.0)),
        "prior_shrink_mode": cache_meta(test, "prior_shrink_mode", ""),
        "prior_shrink_tau": float(cache_meta(test, "prior_shrink_tau", 0.0)),
        "softmax_temperature": float(cache_meta(test, "softmax_temperature", 0.0)),
        "retrieval_bank_scale": float(cache_meta(test, "retrieval_bank_scale", 0.0)),
        "test_only": bool(args.test_only),
        "prefer_parts": bool(args.prefer_parts),
    }
    if val_metrics is not None:
        summary.update(prefixed(val_metrics, "val"))
    summary.update(prefixed(test_metrics, "test"))

    json_path = os.path.join(args.output_dir, "calibration_metrics.json")
    txt_path = os.path.join(args.output_dir, "calibration_metrics.txt")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(txt_path, "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write("{}: {}\n".format(key, value))
    print(json.dumps({
        "path": args.output_dir,
        "test_crps": summary["test_crps_sample"],
        "test_crps_sum": summary["test_crps_sum_quantile_d3u"],
    }), flush=True)


if __name__ == "__main__":
    main()
