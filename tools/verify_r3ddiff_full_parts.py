import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


QUANTILES = np.arange(0.05, 1.0, 0.05, dtype=np.float64)
PART_RE = re.compile(r"part_(\d+)\.npz$")
STATE_VERSION = 1


def array_sha256(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(value.view(np.uint8)).hexdigest()


def authoritative_target(memory, source):
    memory_mu = memory["mu"].astype(np.float32, copy=False)
    if source == "y":
        return memory["y"].astype(np.float32, copy=False), memory_mu
    if source != "mu_plus_residual":
        raise ValueError("unknown memory target source {}".format(source))
    if "residual" not in memory.files:
        raise ValueError("memory lacks residual for mu_plus_residual target source")
    memory_residual = memory["residual"].astype(np.float32, copy=False)
    if memory_residual.shape != memory_mu.shape:
        raise ValueError(
            "memory residual shape mismatch: residual={} mu={}".format(
                memory_residual.shape, memory_mu.shape
            )
        )
    return (memory_mu + memory_residual).astype(np.float32, copy=False), memory_mu


def quantiles_from_sorted(sorted_values, quantiles):
    positions = np.asarray(quantiles, dtype=np.float64) * (sorted_values.shape[1] - 1)
    lower = np.floor(positions).astype(np.int64)
    upper = np.ceil(positions).astype(np.int64)
    weight = positions - lower
    shape = (len(positions),) + (1,) * (sorted_values.ndim - 1)
    low_values = np.take(sorted_values, lower, axis=1).swapaxes(0, 1)
    high_values = np.take(sorted_values, upper, axis=1).swapaxes(0, 1)
    return low_values * (1.0 - weight.reshape(shape)) + high_values * weight.reshape(shape)


def pinball_sum(target, forecasts, quantiles):
    q_shape = (len(quantiles),) + (1,) * target.ndim
    q = np.asarray(quantiles, dtype=np.float64).reshape(q_shape)
    target = target[None]
    return float(2.0 * np.abs((forecasts - target) * ((target <= forecasts) - q)).sum(dtype=np.float64))


def process_part(path, part_index, start_row, expected_target_hash, expected_mu_hash, sum_scale, residual_scale):
    with np.load(path, allow_pickle=False) as loaded:
        required = {"samples", "target", "mu"}
        if not required.issubset(loaded.files):
            raise ValueError("{} missing {}".format(path, sorted(required - set(loaded.files))))
        samples = loaded["samples"].astype(np.float32, copy=True)
        target = loaded["target"].astype(np.float32, copy=False)
        mu = loaded["mu"].astype(np.float32, copy=False)

    if samples.ndim != 4 or target.shape != samples.shape[:1] + samples.shape[2:] or mu.shape != target.shape:
        raise ValueError("invalid shapes in {}: samples={} target={} mu={}".format(path, samples.shape, target.shape, mu.shape))

    target_hash = array_sha256(target)
    mu_hash = array_sha256(mu)
    samples_hash = array_sha256(samples)
    if target_hash != expected_target_hash or mu_hash != expected_mu_hash:
        raise ValueError("memory order/content mismatch at part {} rows {}:{}".format(part_index, start_row, start_row + len(target)))

    center = samples.mean(axis=1)
    samples -= center[:, None]
    common = samples.mean(axis=-1, keepdims=True)
    samples -= common
    samples *= np.float32(residual_scale)
    samples += np.float32(sum_scale) * common
    samples += center[:, None]
    scaled = samples

    mean_pred = scaled.mean(axis=1)
    pred_count = int(target.size)
    base_diff = mu - target
    pred_diff = mean_pred - target
    term1 = float(np.abs(scaled - target[:, None]).sum(dtype=np.float64))

    sorted_scaled = np.sort(scaled, axis=1)
    sample_count = scaled.shape[1]
    coefficients = (2.0 * np.arange(1, sample_count + 1, dtype=np.float64) - sample_count - 1.0).reshape(
        1, sample_count, 1, 1
    )
    term2 = float((coefficients * sorted_scaled).sum(dtype=np.float64) / (sample_count * sample_count))
    interval = quantiles_from_sorted(sorted_scaled, (0.05, 0.95))
    cover_count = int(((target >= interval[0]) & (target <= interval[1])).sum())

    scaled_sum = scaled.sum(axis=-1, dtype=np.float32)
    target_sum = target.sum(axis=-1, dtype=np.float32)
    sorted_sum = np.sort(scaled_sum, axis=1)
    sum_quantiles = quantiles_from_sorted(sorted_sum, QUANTILES)
    quantile_sum_score = pinball_sum(target_sum, sum_quantiles, QUANTILES)

    return {
        "state_version": STATE_VERSION,
        "part_index": int(part_index),
        "path": str(path),
        "file_size": int(os.path.getsize(path)),
        "start_row": int(start_row),
        "rows": int(target.shape[0]),
        "sample_shape": list(samples.shape),
        "target_hash": target_hash,
        "mu_hash": mu_hash,
        "samples_hash": samples_hash,
        "sum_scale": float(sum_scale),
        "residual_scale": float(residual_scale),
        "pred_count": pred_count,
        "sample_count_total": int(pred_count * sample_count),
        "base_se_sum": float(np.square(base_diff).sum(dtype=np.float64)),
        "base_ae_sum": float(np.abs(base_diff).sum(dtype=np.float64)),
        "se_sum": float(np.square(pred_diff).sum(dtype=np.float64)),
        "ae_sum": float(np.abs(pred_diff).sum(dtype=np.float64)),
        "crps_term1": term1,
        "crps_term2": term2,
        "denom_sum_raw": float(np.abs(target_sum).sum(dtype=np.float64)),
        "quantile_sum_score": quantile_sum_score,
        "cover_count": cover_count,
    }


def aggregate(rows):
    rows = sorted(rows, key=lambda row: row["part_index"])
    pred_count = sum(row["pred_count"] for row in rows)
    return {
        "num_parts": len(rows),
        "num_rows": sum(row["rows"] for row in rows),
        "base_mse": sum(row["base_se_sum"] for row in rows) / pred_count,
        "base_mae": sum(row["base_ae_sum"] for row in rows) / pred_count,
        "sample_mean_mse": sum(row["se_sum"] for row in rows) / pred_count,
        "sample_mean_mae": sum(row["ae_sum"] for row in rows) / pred_count,
        "sample_crps": sum(row["crps_term1"] for row in rows) / sum(row["sample_count_total"] for row in rows)
        - sum(row["crps_term2"] for row in rows) / pred_count,
        "crps_sum_quantile_d3u": sum(row["quantile_sum_score"] for row in rows)
        / max(sum(row["denom_sum_raw"] for row in rows), 1e-8)
        / len(QUANTILES),
        "picp90": sum(row["cover_count"] for row in rows) / pred_count,
    }


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = handle.name
    os.replace(temporary, path)


def load_primary_metrics(path):
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    return {
        "base_mse": value["test_base_mse"],
        "base_mae": value["test_base_mae"],
        "sample_mean_mse": value["test_sample_mean_mse"],
        "sample_mean_mae": value["test_sample_mean_mae"],
        "sample_crps": value["test_crps_sample"],
        "crps_sum_quantile_d3u": value["test_crps_sum_quantile_d3u"],
        "picp90": value["test_picp90"],
    }


def main():
    parser = argparse.ArgumentParser(description="Independently verify durable R3D-Diff full-test parts.")
    parser.add_argument("--part_dir", required=True)
    parser.add_argument("--memory", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--primary_metrics",
        default="",
        help="Optional primary score to compare against. Omit for a standalone identity-audited score.",
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--expected_checkpoint_sha256", default="")
    parser.add_argument(
        "--memory_target_source",
        choices=("y", "mu_plus_residual"),
        default="y",
        help="Exact target representation used by the sample parts.",
    )
    parser.add_argument("--expected_rows", type=int, required=True)
    parser.add_argument("--rows_per_part", type=int, default=16)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=192)
    parser.add_argument("--channels", type=int, required=True)
    parser.add_argument("--sum_scale", type=float, required=True)
    parser.add_argument("--residual_scale", type=float, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=2e-6)
    args = parser.parse_args()
    checkpoint_sha256 = ""
    if args.checkpoint or args.expected_checkpoint_sha256:
        if not args.checkpoint or not args.expected_checkpoint_sha256:
            raise SystemExit("--checkpoint and --expected_checkpoint_sha256 must be supplied together")
        digest = hashlib.sha256()
        with open(args.checkpoint, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        checkpoint_sha256 = digest.hexdigest()
        if checkpoint_sha256 != args.expected_checkpoint_sha256:
            raise SystemExit("checkpoint SHA256 mismatch")

    part_dir = Path(args.part_dir)
    parts = sorted(part_dir.glob("part_*.npz"))
    expected_parts = math.ceil(args.expected_rows / args.rows_per_part)
    indices = [int(PART_RE.search(path.name).group(1)) for path in parts if PART_RE.search(path.name)]
    if len(parts) != expected_parts or indices != list(range(expected_parts)):
        raise SystemExit("non-contiguous part coverage: found {} expected {}".format(len(parts), expected_parts))

    print("loading authoritative memory target/mu for exact order hashes", flush=True)
    with np.load(args.memory, allow_pickle=False) as memory:
        try:
            memory_target, memory_mu = authoritative_target(memory, args.memory_target_source)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        expected_shape = (args.expected_rows, args.horizon, args.channels)
        if memory_target.shape != expected_shape or memory_mu.shape != expected_shape:
            raise SystemExit("memory shape mismatch: y={} mu={} expected={}".format(memory_target.shape, memory_mu.shape, expected_shape))
        expected_hashes = []
        for index in range(expected_parts):
            start = index * args.rows_per_part
            end = min(start + args.rows_per_part, args.expected_rows)
            expected_hashes.append((array_sha256(memory_target[start:end]), array_sha256(memory_mu[start:end])))
    del memory_target, memory_mu

    state_dir = Path(args.output_dir) / "part_metrics"
    state_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    pending = []
    for index, path in enumerate(parts):
        state_path = state_dir / "part_{:05d}.json".format(index)
        if state_path.exists():
            with state_path.open("r", encoding="utf-8") as handle:
                row = json.load(handle)
            compatible = (
                row.get("state_version") == STATE_VERSION
                and row.get("part_index") == index
                and row.get("file_size") == path.stat().st_size
                and row.get("target_hash") == expected_hashes[index][0]
                and row.get("mu_hash") == expected_hashes[index][1]
                and row.get("samples_hash")
                and row.get("sum_scale") == args.sum_scale
                and row.get("residual_scale") == args.residual_scale
            )
            if compatible:
                results[index] = row
                continue
        pending.append(index)

    print("verified cached summaries: {}; pending parts: {}".format(len(results), len(pending)), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for index in pending:
            start = index * args.rows_per_part
            futures[
                executor.submit(
                    process_part,
                    str(parts[index]),
                    index,
                    start,
                    expected_hashes[index][0],
                    expected_hashes[index][1],
                    args.sum_scale,
                    args.residual_scale,
                )
            ] = index
        for future in as_completed(futures):
            index = futures[future]
            row = future.result()
            expected_rows = min(args.rows_per_part, args.expected_rows - index * args.rows_per_part)
            expected_sample_shape = [expected_rows, args.num_samples, args.horizon, args.channels]
            if row["rows"] != expected_rows or row["sample_shape"] != expected_sample_shape:
                raise SystemExit("part {} shape/row mismatch: {}".format(index, row["sample_shape"]))
            atomic_json(state_dir / "part_{:05d}.json".format(index), row)
            results[index] = row
            if len(results) % 10 == 0 or len(results) == expected_parts:
                print("verified parts: {}/{}".format(len(results), expected_parts), flush=True)

    ordered = [results[index] for index in range(expected_parts)]
    metrics = aggregate(ordered)
    comparison = {}
    max_delta = None
    matches_primary = None
    if args.primary_metrics:
        primary = load_primary_metrics(args.primary_metrics)
        comparison = {
            key: {"independent": metrics[key], "primary": primary[key], "abs_delta": abs(metrics[key] - primary[key])}
            for key in primary
        }
        max_delta = max(row["abs_delta"] for row in comparison.values())
        matches_primary = max_delta <= args.tolerance
    summary = {
        "state_version": STATE_VERSION,
        "part_dir": str(part_dir),
        "memory": args.memory,
        "memory_target_source": args.memory_target_source,
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "sum_scale": args.sum_scale,
        "residual_scale": args.residual_scale,
        "expected_sample_shape": ["B", args.num_samples, args.horizon, args.channels],
        "query_order_exact": True,
        "metrics": metrics,
        "primary_comparison": comparison,
        "tolerance": args.tolerance,
        "max_abs_delta": max_delta,
        "matches_primary": matches_primary,
        "point_non_regression_1pct": metrics["sample_mean_mse"] <= 1.01 * metrics["base_mse"]
        and metrics["sample_mean_mae"] <= 1.01 * metrics["base_mae"],
    }
    atomic_json(Path(args.output_dir) / "independent_verification.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if args.primary_metrics and not summary["matches_primary"]:
        raise SystemExit("independent metrics differ from primary beyond tolerance")
    if not summary["point_non_regression_1pct"]:
        raise SystemExit("point non-regression gate failed")


if __name__ == "__main__":
    main()
