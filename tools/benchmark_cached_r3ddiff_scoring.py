"""Small CPU benchmark for legacy-style versus optimized cached calibration."""

import argparse
import os
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.score_cached_r3ddiff_samples import (
    cache_identity,
    evaluate_scaled,
    evaluate_selection_sweep,
    load_cache,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=96)
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--chunk_size", type=int, default=8)
    args = parser.parse_args()

    rng = np.random.default_rng(2026)
    shape = (args.rows, args.samples, args.horizon, args.channels)
    samples = rng.normal(size=shape).astype(np.float32)
    target = rng.normal(size=(args.rows, args.horizon, args.channels)).astype(np.float32)
    mu = rng.normal(size=target.shape).astype(np.float32)
    configurations = [(s, r) for s in (0.5, 1.0, 1.5) for r in (0.5, 1.0, 1.5)]

    with tempfile.TemporaryDirectory() as root:
        np.savez_compressed(
            os.path.join(root, "val_samples.npz"), samples=samples, target=target, mu=mu, prior_y=mu
        )
        cache = load_cache(root, "val")
        started = time.perf_counter()
        for sum_scale, residual_scale in configurations:
            # This reproduces the old architecture: reload all chunks and compute
            # every metric for every calibration combination.
            evaluate_scaled(cache, sum_scale, residual_scale, args.chunk_size)
        legacy_seconds = time.perf_counter() - started

        started = time.perf_counter()
        evaluate_selection_sweep(
            cache,
            configurations,
            args.chunk_size,
            os.path.join(root, "optimized_state.jsonl"),
            cache_identity(cache, root, "val"),
            progress_interval=99999,
        )
        optimized_seconds = time.perf_counter() - started

    print("fixture: rows={} samples={} horizon={} channels={} grid={}".format(*shape, len(configurations)))
    print("legacy_full_metric_per_combo_seconds: {:.6f}".format(legacy_seconds))
    print("optimized_selection_only_seconds: {:.6f}".format(optimized_seconds))
    print("speedup: {:.2f}x".format(legacy_seconds / optimized_seconds))


if __name__ == "__main__":
    main()
