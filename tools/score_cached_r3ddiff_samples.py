import argparse
import hashlib
import json
import os
import sys
import time
import zipfile

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

QUANTILES = np.arange(0.05, 1.0, 0.05, dtype=np.float64)
SWEEP_STATE_VERSION = 1
SELECTION_STATE_VERSION = 1


class PartCache:
    def __init__(self, split, paths):
        self.split = split
        self.paths = paths
        self.meta = {}
        self.num_rows = None
        self.num_samples = 0
        self._inspect_first_part()

    def _inspect_first_part(self):
        # Reading a compressed npz member decompresses it. Inspecting every part here
        # used to add a complete cache pass before scoring; one part is sufficient for
        # sample count and the scalar metadata carried by part caches.
        path = self.paths[0]
        with np.load(path, allow_pickle=False) as loaded:
            if "samples" not in loaded.files:
                raise KeyError("{} does not contain samples".format(path))
            self.num_samples = int(loaded["samples"].shape[1])
            for key in loaded.files:
                if key in ("samples", "target", "mu", "prior_y"):
                    continue
                value = loaded[key]
                self.meta[key] = value.item() if value.shape == () else value

    def get(self, key, default=None):
        return self.meta.get(key, default)


def cache_num_rows(cache):
    if isinstance(cache, PartCache):
        if cache.num_rows is None:
            raise RuntimeError("part-cache row count is unknown until it has been streamed")
        return cache.num_rows
    return int(cache["samples"].shape[0])


def cache_num_samples(cache):
    if isinstance(cache, PartCache):
        return cache.num_samples
    return int(cache["samples"].shape[1])


def load_cache(cache_dir, split, force_parts=False):
    if force_parts:
        return load_cache_from_parts(cache_dir, split)
    path = os.path.join(cache_dir, "{}_samples.npz".format(split))
    if os.path.exists(path):
        try:
            with np.load(path, allow_pickle=False) as loaded:
                return {name: (loaded[name].item() if loaded[name].shape == () else loaded[name]) for name in loaded.files}
        except (zipfile.BadZipFile, EOFError, ValueError) as exc:
            print("ignoring invalid {} cache {}: {}".format(split, path, exc), flush=True)
    return load_cache_from_parts(cache_dir, split)


def load_cache_from_parts(cache_dir, split):
    part_dir = os.path.join(cache_dir, "sample_part_cache", "{}_sample_parts".format(split))
    if not os.path.isdir(part_dir):
        raise FileNotFoundError(part_dir)
    paths = []
    for name in os.listdir(part_dir):
        if name.startswith("part_") and name.endswith(".npz") and not name.endswith(".tmp.npz"):
            paths.append(os.path.join(part_dir, name))
    if not paths:
        raise FileNotFoundError(part_dir)
    paths.sort()
    print("streaming {} cache from {} part files".format(split, len(paths)), flush=True)
    return PartCache(split, paths)


def cache_identity(cache, cache_dir, split):
    digest = hashlib.sha256()
    digest.update(os.path.abspath(cache_dir).encode("utf-8"))
    digest.update(split.encode("ascii"))
    if isinstance(cache, PartCache):
        digest.update(b"parts")
        paths = cache.paths
    else:
        digest.update(b"merged")
        paths = [os.path.join(cache_dir, "{}_samples.npz".format(split))]
    for path in paths:
        stat = os.stat(path)
        digest.update(os.path.basename(path).encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def parse_scales(text):
    values = [float(part) for part in text.replace(",", " ").split() if part]
    if not values:
        raise ValueError("scale list cannot be empty")
    return values


def calibration_center(cache, mode):
    if isinstance(cache, PartCache):
        raise TypeError("calibration_center is only valid for array caches")
    if mode == "sample_mean":
        return cache["samples"].mean(axis=1)
    if mode == "mu":
        return cache["mu"]
    if mode == "prior":
        return cache["prior_y"]
    raise ValueError("unknown calibration_center {}".format(mode))


def quantile_loss_sum(target, forecast, q):
    return 2.0 * np.sum(np.abs((forecast - target) * ((target <= forecast).astype(np.float32) - q)))


def vectorized_quantile_loss_sum(target, forecasts, quantiles=QUANTILES):
    """Sum D3U pinball loss for forecasts shaped (Q, ...), in one operation."""
    q_shape = (len(quantiles),) + (1,) * target.ndim
    q = quantiles.reshape(q_shape)
    expanded_target = target[None]
    return 2.0 * np.sum(
        np.abs((forecasts - expanded_target) * ((expanded_target <= forecasts).astype(np.float32) - q))
    )


def accumulate_sample_crps(samples, target, stats):
    samples = samples.astype(np.float32, copy=False)
    target = target.astype(np.float32, copy=False)
    n = samples.shape[1]
    stats["term1"] += float(np.abs(samples - target[:, None]).sum())
    sorted_samples = np.sort(samples, axis=1)
    coef = (2 * np.arange(1, n + 1, dtype=np.float32) - n - 1).reshape(1, n, 1, 1)
    stats["term2"] += float((coef * sorted_samples).sum() / (n * n))
    stats["count"] += int(target.size)
    stats["sample_count"] += int(target.size * n)


def finalize_sample_crps(stats):
    return stats["term1"] / stats["sample_count"] - stats["term2"] / stats["count"]


def iter_cache_chunks_with_progress(cache, chunk_size):
    if isinstance(cache, PartCache):
        rows = 0
        total_parts = len(cache.paths)
        for part_index, path in enumerate(cache.paths):
            with np.load(path, allow_pickle=False) as loaded:
                arrays = tuple(loaded[key].astype(np.float32, copy=False) for key in ("samples", "target", "mu", "prior_y"))
                n = arrays[0].shape[0]
                rows += n
                for start in range(0, n, chunk_size):
                    end = min(start + chunk_size, n)
                    fraction = (part_index + end / float(n)) / total_parts
                    yield tuple(array[start:end] for array in arrays), fraction
        cache.num_rows = rows
        return

    arrays = tuple(cache[key] for key in ("samples", "target", "mu", "prior_y"))
    n = arrays[0].shape[0]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        yield tuple(array[start:end].astype(np.float32, copy=False) for array in arrays), end / float(n)


def iter_cache_chunks(cache, chunk_size):
    for arrays, _fraction in iter_cache_chunks_with_progress(cache, chunk_size):
        yield arrays


def scaled_samples(raw, sum_scale, residual_scale):
    center = raw.mean(axis=1)
    deviation = raw - center[:, None]
    common = deviation.mean(axis=-1, keepdims=True)
    residual = deviation - common
    return center[:, None] + float(sum_scale) * common + float(residual_scale) * residual


def evaluate_scaled(cache, sum_scale, residual_scale, chunk_size):
    """Compute the complete metric set. Used only for final selected test scales."""
    crps_stats = {"term1": 0.0, "term2": 0.0, "count": 0, "sample_count": 0}
    crps_sum_stats = {"term1": 0.0, "term2": 0.0, "count": 0, "sample_count": 0}
    quantile_score = 0.0
    quantile_sum_score = 0.0
    denom_raw = 0.0
    denom_sum_raw = 0.0
    se_sum = ae_sum = base_se_sum = base_ae_sum = 0.0
    pred_count = cover_count = 0
    std_sum = 0.0
    std_count = 0

    for (raw, y, mu, _prior_y), _fraction in iter_cache_chunks_with_progress(cache, chunk_size):
        denom_raw += float(np.sum(np.abs(y)))
        target_sum = y.sum(axis=-1)
        denom_sum_raw += float(np.sum(np.abs(target_sum)))
        base_se_sum += float(((mu - y) ** 2).sum())
        base_ae_sum += float(np.abs(mu - y).sum())

        scaled = scaled_samples(raw, sum_scale, residual_scale)
        mean_pred = scaled.mean(axis=1)
        se_sum += float(((mean_pred - y) ** 2).sum())
        ae_sum += float(np.abs(mean_pred - y).sum())
        pred_count += int(y.size)
        std_sum += float(scaled.std(axis=1).sum())
        std_count += int(y.size)

        accumulate_sample_crps(scaled, y, crps_stats)
        scaled_sum = scaled.sum(axis=-1)
        accumulate_sample_crps(scaled_sum[..., None], target_sum[..., None], crps_sum_stats)

        # One vectorized quantile call per tensor replaces 19 separate calls.
        quantile_pred = np.quantile(scaled, QUANTILES, axis=1)
        quantile_sum_pred = np.quantile(scaled_sum, QUANTILES, axis=1)
        quantile_score += float(vectorized_quantile_loss_sum(y, quantile_pred))
        quantile_sum_score += float(vectorized_quantile_loss_sum(target_sum, quantile_sum_pred))
        cover_count += int(((y >= quantile_pred[0]) & (y <= quantile_pred[-1])).sum())

    denom = max(denom_raw, 1e-8)
    denom_sum = max(denom_sum_raw, 1e-8)
    return {
        "base_mse": base_se_sum / pred_count,
        "base_mae": base_ae_sum / pred_count,
        "sample_mean_mse": se_sum / pred_count,
        "sample_mean_mae": ae_sum / pred_count,
        "sample_mean_rmse": float((se_sum / pred_count) ** 0.5),
        "crps_sample": finalize_sample_crps(crps_stats),
        "crps_sum_sample": finalize_sample_crps(crps_sum_stats),
        "crps_quantile_d3u": float(quantile_score / denom / len(QUANTILES)),
        "crps_sum_quantile_d3u": float(quantile_sum_score / denom_sum / len(QUANTILES)),
        "picp90": cover_count / pred_count,
        "sample_std_mean": std_sum / std_count,
    }


def scale_key(sum_scale, residual_scale):
    return (float(sum_scale), float(residual_scale))


def load_sweep_state(path, identity):
    completed = {}
    if not os.path.exists(path):
        return completed
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print("ignoring incomplete sweep state line {} in {}".format(line_number, path), flush=True)
                continue
            if row.get("state_version") != SWEEP_STATE_VERSION or row.get("cache_identity") != identity:
                continue
            if row.get("status") != "complete":
                continue
            completed[scale_key(row["sum_scale"], row["residual_scale"])] = row
    return completed


def append_sweep_state(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def format_duration(seconds):
    if seconds is None or not np.isfinite(seconds):
        return "unknown"
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return "{}h{:02d}m{:02d}s".format(hours, minutes, seconds)
    return "{}m{:02d}s".format(minutes, seconds)


def evaluate_selection_sweep(
    cache,
    configurations,
    chunk_size,
    state_path,
    identity,
    progress_interval=30.0,
    clock=time.monotonic,
):
    """Stream validation once and compute only sample CRPS and D3U CRPS_SUM."""
    configurations = [scale_key(*config) for config in configurations]
    completed = load_sweep_state(state_path, identity)
    completed = {key: row for key, row in completed.items() if key in configurations}
    total = len(configurations)
    if completed:
        print("resuming calibration sweep: [{}/{}] combinations already complete".format(len(completed), total), flush=True)
    pending = [key for key in configurations if key not in completed]
    if not pending:
        print("calibration sweep already complete: [{}/{}]".format(total, total), flush=True)
        return [completed[key] for key in configurations]

    crps_by_key = {
        key: {"term1": 0.0, "term2": 0.0, "count": 0, "sample_count": 0} for key in pending
    }
    unique_sum_scales = sorted(set(key[0] for key in pending))
    sum_scores = {sum_scale: 0.0 for sum_scale in unique_sum_scales}
    denom_sum_raw = 0.0
    row_count = 0
    start_time = clock()
    last_progress = start_time

    for (raw, y, _mu, _prior_y), fraction in iter_cache_chunks_with_progress(cache, chunk_size):
        row_count += int(y.shape[0])
        target_sum = y.sum(axis=-1)
        denom_sum_raw += float(np.sum(np.abs(target_sum)))
        center = raw.mean(axis=1)
        deviation = raw - center[:, None]
        common = deviation.mean(axis=-1, keepdims=True)
        residual = deviation - common

        # CRPS depends on both scales, but no other per-channel metric is needed.
        for key in pending:
            sum_scale, residual_scale = key
            scaled = center[:, None] + sum_scale * common + residual_scale * residual
            accumulate_sample_crps(scaled, y, crps_by_key[key])

        # Channel-sum forecasts are independent of residual_scale, so compute their
        # 19 quantiles once per distinct sum_scale and reuse them across the grid.
        center_sum = center.sum(axis=-1)[:, None]
        common_sum = common[..., 0] * raw.shape[-1]
        for sum_scale in unique_sum_scales:
            scaled_sum = center_sum + sum_scale * common_sum
            quantile_sum_pred = np.quantile(scaled_sum, QUANTILES, axis=1)
            sum_scores[sum_scale] += float(vectorized_quantile_loss_sum(target_sum, quantile_sum_pred))

        now = clock()
        if progress_interval == 0 or now - last_progress >= progress_interval or fraction >= 1.0:
            elapsed = now - start_time
            eta = elapsed * (1.0 - fraction) / max(fraction, 1e-12)
            print(
                "[{}/{}] validation rows={} source={:.1%} elapsed={} ETA={}".format(
                    len(completed), total, row_count, fraction, format_duration(elapsed), format_duration(eta)
                ),
                flush=True,
            )
            last_progress = now

    denom_sum = max(denom_sum_raw, 1e-8)
    write_start = clock()
    initially_completed = len(completed)
    for key in pending:
        row = {
            "state_version": SWEEP_STATE_VERSION,
            "cache_identity": identity,
            "status": "complete",
            "scale": None,
            "sum_scale": key[0],
            "residual_scale": key[1],
            "gen_scale": None,
            "retrieval_scale": 0.0,
            "num_rows": row_count,
            "val_crps_sample": finalize_sample_crps(crps_by_key[key]),
            "val_crps_sum_quantile_d3u": float(sum_scores[key[0]] / denom_sum / len(QUANTILES)),
        }
        append_sweep_state(state_path, row)
        completed[key] = row
        elapsed = clock() - start_time
        done = len(completed)
        written = done - initially_completed
        write_elapsed = clock() - write_start
        eta = write_elapsed * (total - done) / max(written, 1)
        print("[{}/{}] saved {} elapsed={} ETA={}".format(done, total, os.path.basename(state_path), format_duration(elapsed), format_duration(eta)), flush=True)

    return [completed[key] for key in configurations]


def prefix_metrics(metrics, prefix):
    return {"{}_{}".format(prefix, key): value for key, value in metrics.items()}


def build_selection_artifact(sweep, select_metrics, identity, validation_cache_dir, val):
    selected = []
    for select_metric in select_metrics:
        metric_key = "val_crps_sample" if select_metric == "crps" else "val_crps_sum_quantile_d3u"
        best = min(sweep, key=lambda row: row[metric_key])
        selected.append(
            {
                "metric": select_metric,
                "metric_key": metric_key,
                "best_sum_scale": float(best["sum_scale"]),
                "best_residual_scale": float(best["residual_scale"]),
                "validation_value": float(best[metric_key]),
            }
        )
    return {
        "state_version": SELECTION_STATE_VERSION,
        "cache_identity": identity,
        "validation_cache_dir": os.path.abspath(validation_cache_dir),
        "validation_num_rows": int(sweep[0]["num_rows"]),
        "num_samples": cache_num_samples(val),
        "selected": selected,
    }


def write_json_immutable(path, value):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != value:
            raise RuntimeError("immutable validation selection differs from current sweep: {}".format(path))
        print("validated immutable selection: {}".format(path), flush=True)
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    if os.path.exists(temporary):
        raise RuntimeError("refusing to overwrite incomplete selection artifact: {}".format(temporary))
    with open(temporary, "x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    print("froze validation selection: {}".format(path), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Resumable streaming scoring for cached R3D-Diff samples.")
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument(
        "--validation_cache_dir",
        default="",
        help="Optional validation cache root; defaults to --cache_dir.",
    )
    parser.add_argument(
        "--test_cache_dir",
        default="",
        help="Optional test cache root; defaults to --cache_dir.",
    )
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--sum_scales", default="1.0 1.5")
    parser.add_argument("--residual_scales", default="0.5")
    parser.add_argument("--select_metrics", default="crps crps_sum")
    parser.add_argument("--chunk_size", type=int, default=64)
    parser.add_argument("--force_parts", action="store_true", help="Require and stream part caches even when merged caches exist.")
    parser.add_argument("--state_file", default="", help="JSONL calibration state (default: OUTPUT_DIR/calibration_sweep_state.jsonl).")
    parser.add_argument(
        "--selection_only",
        action="store_true",
        help="Freeze validation-selected scales and exit without loading a test cache.",
    )
    parser.add_argument(
        "--selection_file",
        default="",
        help="Immutable validation-selection JSON (default: OUTPUT_DIR/validation_selection.json).",
    )
    parser.add_argument("--progress_interval", type=float, default=30.0)
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk_size must be positive")
    if args.progress_interval < 0:
        parser.error("--progress_interval cannot be negative")

    output_dir = args.output_dir or args.cache_dir
    validation_cache_dir = args.validation_cache_dir or args.cache_dir
    test_cache_dir = args.test_cache_dir or args.cache_dir
    os.makedirs(output_dir, exist_ok=True)
    val = load_cache(validation_cache_dir, "val", force_parts=args.force_parts)
    sum_scales = parse_scales(args.sum_scales)
    residual_scales = parse_scales(args.residual_scales)
    select_metrics = [item for item in args.select_metrics.replace(",", " ").split() if item]
    unknown_metrics = sorted(set(select_metrics) - {"crps", "crps_sum"})
    if unknown_metrics:
        parser.error("unsupported selection metrics: {}".format(", ".join(unknown_metrics)))
    configurations = [(sum_scale, residual_scale) for sum_scale in sum_scales for residual_scale in residual_scales]
    state_path = args.state_file or os.path.join(output_dir, "calibration_sweep_state.jsonl")
    identity = cache_identity(val, validation_cache_dir, "val")
    sweep = evaluate_selection_sweep(
        val,
        configurations,
        args.chunk_size,
        state_path,
        identity,
        progress_interval=args.progress_interval,
    )
    selection = build_selection_artifact(sweep, select_metrics, identity, validation_cache_dir, val)
    selection_path = args.selection_file or os.path.join(output_dir, "validation_selection.json")
    write_json_immutable(selection_path, selection)
    if args.selection_only:
        print(json.dumps(selection, indent=2, sort_keys=True), flush=True)
        return

    test = load_cache(test_cache_dir, "test", force_parts=args.force_parts)
    index = []
    test_metrics_by_scale = {}
    for select_metric in select_metrics:
        metric_key = "val_crps_sample" if select_metric == "crps" else "val_crps_sum_quantile_d3u"
        best = min(sweep, key=lambda row: row[metric_key])
        key = scale_key(best["sum_scale"], best["residual_scale"])
        if key not in test_metrics_by_scale:
            print("scoring complete test metrics for validation-selected scale {}".format(key), flush=True)
            test_metrics_by_scale[key] = prefix_metrics(evaluate_scaled(test, key[0], key[1], args.chunk_size), "test")
        test_metrics = test_metrics_by_scale[key]
        summary = {
            "checkpoint": "",
            "device": "cached",
            "max_queries": cache_num_rows(test),
            "validation_num_rows": int(best["num_rows"]),
            "test_num_rows": cache_num_rows(test),
            "num_samples": cache_num_samples(val),
            "sample_steps": None,
            "center_samples": "cached",
            "calibration_center": "sample_mean",
            "calibration_mode": "sum_decomp",
            "select_metric": select_metric,
            "best_scale": None,
            "best_sum_scale": best["sum_scale"],
            "best_residual_scale": best["residual_scale"],
            "best_gen_scale": None,
            "best_retrieval_scale": 0.0,
            "prior_mode": str(val.get("prior_mode", "")),
            "top_k": int(val.get("top_k", 0)),
            "shrink_alpha": float(val.get("shrink_alpha", 0.0)),
            "prior_shrink_mode": str(val.get("prior_shrink_mode", "")),
            "prior_shrink_tau": float(val.get("prior_shrink_tau", 0.0)),
            "softmax_temperature": float(val.get("softmax_temperature", 0.0)),
            "retrieval_bank_scale": float(val.get("retrieval_bank_scale", 0.0)),
            "force_parts": bool(args.force_parts),
            "validation_cache_dir": validation_cache_dir,
            "test_cache_dir": test_cache_dir,
            "sweep_state_file": state_path,
            "val_sweep": sweep,
        }
        summary.update(best)
        summary.update(test_metrics)

        subdir = os.path.join(output_dir, "sum_decomp_{}".format(select_metric))
        os.makedirs(subdir, exist_ok=True)
        with open(os.path.join(subdir, "calibration_metrics.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        with open(os.path.join(subdir, "calibration_metrics.txt"), "w", encoding="utf-8") as handle:
            for key_name, value in summary.items():
                if key_name != "val_sweep":
                    handle.write("{}: {}\n".format(key_name, value))
        item = {
            "mode": "sum_decomp",
            "metric": select_metric,
            "path": subdir,
            "test_crps": summary["test_crps_sample"],
            "test_crps_sum": summary["test_crps_sum_quantile_d3u"],
        }
        index.append(item)
        print(json.dumps(item), flush=True)

    with open(os.path.join(output_dir, "calibration_index.json"), "w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2)


if __name__ == "__main__":
    main()
