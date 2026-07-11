import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.score_cached_r3ddiff_samples import accumulate_sample_crps, finalize_sample_crps, quantile_loss_sum


def iter_part_files(parts_dir):
    names = [name for name in os.listdir(parts_dir) if name.startswith("part_") and name.endswith(".npz")]
    if not names:
        raise FileNotFoundError(parts_dir)
    for name in sorted(names):
        yield os.path.join(parts_dir, name)


def evaluate_parts(parts_dir):
    crps_stats = {"term1": 0.0, "term2": 0.0, "count": 0, "sample_count": 0}
    crps_sum_stats = {"term1": 0.0, "term2": 0.0, "count": 0, "sample_count": 0}
    quantile_score = 0.0
    quantile_sum_score = 0.0
    denom_raw = 0.0
    denom_sum_raw = 0.0
    se_sum = 0.0
    ae_sum = 0.0
    mean_se_sum = 0.0
    mean_ae_sum = 0.0
    pred_count = 0
    sample_std_sum = 0.0
    sample_std_count = 0
    rows = 0
    samples_per_row = 0

    for path in iter_part_files(parts_dir):
        with np.load(path, allow_pickle=False) as loaded:
            samples = loaded["samples"].astype(np.float32, copy=False)
            target = loaded["target"].astype(np.float32, copy=False)
            deterministic = loaded.get("deterministic")
            if deterministic is None:
                deterministic = samples.mean(axis=1)
            else:
                deterministic = deterministic.astype(np.float32, copy=False)

        rows += int(target.shape[0])
        samples_per_row = int(samples.shape[1])
        pred_count += int(target.size)
        denom_raw += float(np.sum(np.abs(target)))
        denom_sum_raw += float(np.sum(np.abs(target.sum(axis=-1))))

        sample_mean = samples.mean(axis=1)
        se_sum += float(((deterministic - target) ** 2).sum())
        ae_sum += float(np.abs(deterministic - target).sum())
        mean_se_sum += float(((sample_mean - target) ** 2).sum())
        mean_ae_sum += float(np.abs(sample_mean - target).sum())
        sample_std_sum += float(samples.std(axis=1).sum())
        sample_std_count += int(target.size)

        accumulate_sample_crps(samples, target, crps_stats)
        accumulate_sample_crps(samples.sum(axis=-1, keepdims=True), target.sum(axis=-1, keepdims=True), crps_sum_stats)

        for q in np.arange(0.05, 1.0, 0.05):
            q_pred = np.quantile(samples, q, axis=1)
            quantile_score += quantile_loss_sum(target, q_pred, q)
            q_sum_pred = np.quantile(samples.sum(axis=-1), q, axis=1)
            quantile_sum_score += quantile_loss_sum(target.sum(axis=-1), q_sum_pred, q)

    return {
        "rows": rows,
        "num_samples": samples_per_row,
        "deterministic_mse": se_sum / pred_count,
        "deterministic_mae": ae_sum / pred_count,
        "sample_mean_mse": mean_se_sum / pred_count,
        "sample_mean_mae": mean_ae_sum / pred_count,
        "crps_sample": finalize_sample_crps(crps_stats),
        "crps_sum_sample": finalize_sample_crps(crps_sum_stats),
        "crps_quantile_d3u": float(quantile_score / max(denom_raw, 1e-8) / 19.0),
        "crps_sum_quantile_d3u": float(quantile_sum_score / max(denom_sum_raw, 1e-8) / 19.0),
        "sample_std_mean": sample_std_sum / sample_std_count,
    }


def main():
    parser = argparse.ArgumentParser(description="Score MMPD exported sample part files with D3U-style metrics.")
    parser.add_argument("--parts_dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    metrics = evaluate_parts(args.parts_dir)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    txt_path = os.path.splitext(args.output)[0] + ".txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        for key, value in metrics.items():
            f.write("{}: {}\n".format(key, value))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
