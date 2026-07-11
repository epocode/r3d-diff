import argparse
import json
import os
import sys
import zipfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

class PartCache:
    def __init__(self, split, paths):
        self.split = split
        self.paths = paths
        self.meta = {}
        self.num_rows = 0
        self.num_samples = 0
        self._inspect()

    def _inspect(self):
        for path in self.paths:
            with np.load(path, allow_pickle=False) as loaded:
                if "samples" not in loaded.files:
                    raise KeyError("{} does not contain samples".format(path))
                samples = loaded["samples"]
                self.num_rows += int(samples.shape[0])
                if self.num_samples == 0:
                    self.num_samples = int(samples.shape[1])
                for key in loaded.files:
                    if key in ("samples", "target", "mu", "prior_y"):
                        continue
                    if key not in self.meta:
                        value = loaded[key]
                        self.meta[key] = value.item() if value.shape == () else value

    def get(self, key, default=None):
        return self.meta.get(key, default)


def cache_num_rows(cache):
    if isinstance(cache, PartCache):
        return cache.num_rows
    return int(cache["samples"].shape[0])


def cache_num_samples(cache):
    if isinstance(cache, PartCache):
        return cache.num_samples
    return int(cache["samples"].shape[1])


def load_cache(cache_dir, split):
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
        raise FileNotFoundError(os.path.join(cache_dir, "{}_samples.npz".format(split)))
    paths = []
    for name in os.listdir(part_dir):
        if name.startswith("part_") and name.endswith(".npz") and not name.endswith(".tmp.npz"):
            paths.append(os.path.join(part_dir, name))
    if not paths:
        raise FileNotFoundError(part_dir)
    paths.sort()
    print("streaming {} cache from {} part files".format(split, len(paths)), flush=True)
    return PartCache(split, paths)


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


def iter_cache_chunks(cache, chunk_size):
    if isinstance(cache, PartCache):
        for path in cache.paths:
            with np.load(path, allow_pickle=False) as loaded:
                samples = loaded["samples"].astype(np.float32, copy=False)
                target = loaded["target"].astype(np.float32, copy=False)
                mu = loaded["mu"].astype(np.float32, copy=False)
                prior_y = loaded["prior_y"].astype(np.float32, copy=False)
                n = samples.shape[0]
                for start in range(0, n, chunk_size):
                    end = min(start + chunk_size, n)
                    yield samples[start:end], target[start:end], mu[start:end], prior_y[start:end]
        return

    samples = cache["samples"]
    target = cache["target"]
    mu = cache["mu"]
    prior_y = cache["prior_y"]
    n = samples.shape[0]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        yield (
            samples[start:end].astype(np.float32, copy=False),
            target[start:end].astype(np.float32, copy=False),
            mu[start:end].astype(np.float32, copy=False),
            prior_y[start:end].astype(np.float32, copy=False),
        )


def evaluate_scaled(cache, sum_scale, residual_scale, chunk_size):
    crps_stats = {"term1": 0.0, "term2": 0.0, "count": 0, "sample_count": 0}
    crps_sum_stats = {"term1": 0.0, "term2": 0.0, "count": 0, "sample_count": 0}
    quantile_score = 0.0
    quantile_sum_score = 0.0
    denom_raw = 0.0
    denom_sum_raw = 0.0

    se_sum = 0.0
    ae_sum = 0.0
    base_se_sum = 0.0
    base_ae_sum = 0.0
    pred_count = 0
    cover_count = 0
    std_sum = 0.0
    std_count = 0

    for raw, y, mu, _prior_y in iter_cache_chunks(cache, chunk_size):
        c = raw.mean(axis=1)
        denom_raw += float(np.sum(np.abs(y)))
        denom_sum_raw += float(np.sum(np.abs(y.sum(axis=-1))))
        base_se_sum += float(((mu - y) ** 2).sum())
        base_ae_sum += float(np.abs(mu - y).sum())

        deviation = raw - c[:, None]
        common = deviation.mean(axis=-1, keepdims=True)
        residual = deviation - common
        scaled = c[:, None] + float(sum_scale) * common + float(residual_scale) * residual

        mean_pred = scaled.mean(axis=1)
        se_sum += float(((mean_pred - y) ** 2).sum())
        ae_sum += float(np.abs(mean_pred - y).sum())
        pred_count += int(y.size)
        q_low = np.quantile(scaled, 0.05, axis=1)
        q_high = np.quantile(scaled, 0.95, axis=1)
        cover_count += int(((y >= q_low) & (y <= q_high)).sum())
        std_sum += float(scaled.std(axis=1).sum())
        std_count += int(y.size)

        accumulate_sample_crps(scaled, y, crps_stats)
        accumulate_sample_crps(scaled.sum(axis=-1, keepdims=True), y.sum(axis=-1, keepdims=True), crps_sum_stats)

        for q in np.arange(0.05, 1.0, 0.05):
            q_pred = np.quantile(scaled, q, axis=1)
            quantile_score += quantile_loss_sum(y, q_pred, q)
            q_sum_pred = np.quantile(scaled.sum(axis=-1), q, axis=1)
            quantile_sum_score += quantile_loss_sum(y.sum(axis=-1), q_sum_pred, q)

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
        "crps_quantile_d3u": float(quantile_score / denom / 19.0),
        "crps_sum_quantile_d3u": float(quantile_sum_score / denom_sum / 19.0),
        "picp90": cover_count / pred_count,
        "sample_std_mean": std_sum / std_count,
    }


def prefix_metrics(metrics, prefix):
    return {"{}_{}".format(prefix, key): value for key, value in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description="Chunked scoring for cached R3D-Diff sample files.")
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--sum_scales", default="1.0 1.5")
    parser.add_argument("--residual_scales", default="0.5")
    parser.add_argument("--select_metrics", default="crps crps_sum")
    parser.add_argument("--chunk_size", type=int, default=64)
    args = parser.parse_args()

    output_dir = args.output_dir or args.cache_dir
    os.makedirs(output_dir, exist_ok=True)
    val = load_cache(args.cache_dir, "val")
    test = load_cache(args.cache_dir, "test")
    sum_scales = parse_scales(args.sum_scales)
    residual_scales = parse_scales(args.residual_scales)
    select_metrics = [item for item in args.select_metrics.replace(",", " ").split() if item]

    sweep = []
    for sum_scale in sum_scales:
        for residual_scale in residual_scales:
            row = {
                "scale": None,
                "sum_scale": sum_scale,
                "residual_scale": residual_scale,
                "gen_scale": None,
                "retrieval_scale": 0.0,
            }
            row.update(prefix_metrics(evaluate_scaled(val, sum_scale, residual_scale, args.chunk_size), "val"))
            sweep.append(row)

    index = []
    test_metrics_by_scale = {}
    for select_metric in select_metrics:
        metric_key = "val_crps_sample" if select_metric == "crps" else "val_crps_sum_quantile_d3u"
        best = min(sweep, key=lambda row: row[metric_key])
        scale_key = (float(best["sum_scale"]), float(best["residual_scale"]))
        if scale_key not in test_metrics_by_scale:
            test_metrics_by_scale[scale_key] = prefix_metrics(
                evaluate_scaled(test, best["sum_scale"], best["residual_scale"], args.chunk_size), "test"
            )
        test_metrics = test_metrics_by_scale[scale_key]
        summary = {
            "checkpoint": "",
            "device": "cached",
            "max_queries": cache_num_rows(val),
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
            "val_sweep": sweep,
        }
        summary.update(best)
        summary.update(test_metrics)

        subdir = os.path.join(output_dir, "sum_decomp_{}".format(select_metric))
        os.makedirs(subdir, exist_ok=True)
        with open(os.path.join(subdir, "calibration_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        with open(os.path.join(subdir, "calibration_metrics.txt"), "w", encoding="utf-8") as f:
            for key, value in summary.items():
                if key != "val_sweep":
                    f.write("{}: {}\n".format(key, value))
        item = {
            "mode": "sum_decomp",
            "metric": select_metric,
            "path": subdir,
            "test_crps": summary["test_crps_sample"],
            "test_crps_sum": summary["test_crps_sum_quantile_d3u"],
        }
        index.append(item)
        print(json.dumps(item), flush=True)

    with open(os.path.join(output_dir, "calibration_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)


if __name__ == "__main__":
    main()
