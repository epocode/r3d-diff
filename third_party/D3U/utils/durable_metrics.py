import hashlib
import json
import os
from pathlib import Path

import numpy as np


QUANTILES = np.arange(0.05, 1.0, 0.05, dtype=np.float64)
CACHE_VERSION = 1


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def vectorized_quantile_loss_sum(target, forecasts, quantiles=QUANTILES):
    q_shape = (len(quantiles),) + (1,) * target.ndim
    q = quantiles.reshape(q_shape)
    expanded_target = target[None]
    return 2.0 * np.sum(
        np.abs(
            (forecasts - expanded_target)
            * ((expanded_target <= forecasts).astype(np.float32) - q)
        )
    )


def batch_metric_state(samples, target):
    """Return mergeable metric totals for samples shaped (B, S, H, C)."""
    samples = samples.astype(np.float32, copy=False)
    target = target.astype(np.float32, copy=False)
    if samples.ndim != 4 or target.ndim != 3:
        raise ValueError("expected samples (B,S,H,C) and target (B,H,C)")
    if samples.shape[0] != target.shape[0] or samples.shape[2:] != target.shape[1:]:
        raise ValueError("sample and target shapes are incompatible")

    num_samples = int(samples.shape[1])
    sample_mean = samples.mean(axis=1)
    sorted_samples = np.sort(samples, axis=1)
    coefficient = (
        2 * np.arange(1, num_samples + 1, dtype=np.float32) - num_samples - 1
    ).reshape(1, num_samples, 1, 1)

    quantile_pred = np.quantile(samples, QUANTILES, axis=1)
    target_sum = target.sum(axis=-1)
    sample_sum = samples.sum(axis=-1)
    quantile_sum_pred = np.quantile(sample_sum, QUANTILES, axis=1)

    return {
        "rows": int(target.shape[0]),
        "num_samples": num_samples,
        "pred_count": int(target.size),
        "mse_sum": float(np.square(sample_mean - target).sum()),
        "mae_sum": float(np.abs(sample_mean - target).sum()),
        "crps_term1": float(np.abs(samples - target[:, None]).sum()),
        "crps_term2": float((coefficient * sorted_samples).sum() / (num_samples * num_samples)),
        "crps_count": int(target.size),
        "crps_sample_count": int(target.size * num_samples),
        "quantile_score": float(vectorized_quantile_loss_sum(target, quantile_pred)),
        "quantile_sum_score": float(vectorized_quantile_loss_sum(target_sum, quantile_sum_pred)),
        "denom_raw": float(np.abs(target).sum()),
        "denom_sum_raw": float(np.abs(target_sum).sum()),
        "picp90_count": int(((target >= quantile_pred[0]) & (target <= quantile_pred[-1])).sum()),
        "sample_std_sum": float(samples.std(axis=1).sum()),
        "sample_std_count": int(target.size),
    }


def merge_metric_states(states):
    states = list(states)
    if not states:
        raise ValueError("no metric states to merge")
    sample_counts = {int(state["num_samples"]) for state in states}
    if len(sample_counts) != 1:
        raise ValueError("inconsistent sample counts: {}".format(sorted(sample_counts)))
    total = {key: 0.0 for key in states[0] if key != "num_samples"}
    for state in states:
        for key in total:
            total[key] += float(state[key])

    pred_count = total["pred_count"]
    crps_count = total["crps_count"]
    return {
        "rows": int(total["rows"]),
        "num_samples": sample_counts.pop(),
        "mse": total["mse_sum"] / pred_count,
        "mae": total["mae_sum"] / pred_count,
        "crps_sample": total["crps_term1"] / total["crps_sample_count"]
        - total["crps_term2"] / crps_count,
        "crps_quantile_d3u": total["quantile_score"]
        / max(total["denom_raw"], 1e-8)
        / len(QUANTILES),
        "crps_sum_quantile_d3u": total["quantile_sum_score"]
        / max(total["denom_sum_raw"], 1e-8)
        / len(QUANTILES),
        "picp90": total["picp90_count"] / pred_count,
        "sample_std_mean": total["sample_std_sum"] / total["sample_std_count"],
    }


class DurableMetricCache:
    def __init__(self, root, manifest):
        self.root = Path(root)
        self.parts_dir = self.root / "metric_parts"
        self.manifest_path = self.root / "manifest.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        manifest = dict(manifest)
        manifest["cache_version"] = CACHE_VERSION
        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as handle:
                existing = json.load(handle)
            if existing != manifest:
                raise RuntimeError("durable evaluation manifest mismatch")
        else:
            self._atomic_json(self.manifest_path, manifest)
        self.manifest = manifest

    @staticmethod
    def _atomic_json(path, value):
        tmp_path = Path(str(path) + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_path, path)

    def part_path(self, index):
        return self.parts_dir / "part_{:05d}.npz".format(index)

    def has_part(self, index):
        path = self.part_path(index)
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as loaded:
                return all(key in loaded.files for key in ("rows", "num_samples", "crps_term1"))
        except (OSError, ValueError):
            return False

    def write_part(self, index, state):
        path = self.part_path(index)
        tmp_path = Path(str(path) + ".tmp.npz")
        np.savez_compressed(tmp_path, **state)
        os.replace(tmp_path, path)

    def completed_parts(self):
        return sum(self.has_part(index) for index in range(int(self.manifest["expected_parts"])))

    def finalize(self):
        expected_parts = int(self.manifest["expected_parts"])
        missing = [index for index in range(expected_parts) if not self.has_part(index)]
        if missing:
            raise RuntimeError("missing {} metric parts; first missing {}".format(len(missing), missing[0]))
        states = []
        for index in range(expected_parts):
            with np.load(self.part_path(index), allow_pickle=False) as loaded:
                states.append({key: loaded[key].item() for key in loaded.files})
        metrics = merge_metric_states(states)
        self._atomic_json(self.root / "metrics.json", metrics)
        text_path = self.root / "metrics.txt"
        tmp_path = Path(str(text_path) + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            for key, value in metrics.items():
                handle.write("{}: {}\n".format(key, value))
        os.replace(tmp_path, text_path)
        return metrics
