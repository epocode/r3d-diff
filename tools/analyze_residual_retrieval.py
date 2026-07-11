import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

from utils.metrics import metric


def load_split(memory_dir, split):
    path = os.path.join(memory_dir, "{}.npz".format(split))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return np.load(path)


def flatten_standardize(train_values, query_values, eps=1e-6):
    train_flat = train_values.reshape(train_values.shape[0], -1).astype(np.float32)
    query_flat = query_values.reshape(query_values.shape[0], -1).astype(np.float32)
    mean = train_flat.mean(axis=0, keepdims=True)
    std = train_flat.std(axis=0, keepdims=True)
    train_flat = (train_flat - mean) / (std + eps)
    query_flat = (query_flat - mean) / (std + eps)
    return train_flat, query_flat


def l2_normalize(values, eps=1e-12):
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, eps)


def compute_topk(train_feat, query_feat, top_k, chunk_size):
    n_query = query_feat.shape[0]
    top_indices = np.empty((n_query, top_k), dtype=np.int64)
    top_scores = np.empty((n_query, top_k), dtype=np.float32)

    for start in range(0, n_query, chunk_size):
        end = min(start + chunk_size, n_query)
        sims = query_feat[start:end] @ train_feat.T
        if top_k >= sims.shape[1]:
            idx = np.argsort(-sims, axis=1)[:, :top_k]
        else:
            idx_part = np.argpartition(-sims, kth=top_k - 1, axis=1)[:, :top_k]
            score_part = np.take_along_axis(sims, idx_part, axis=1)
            order = np.argsort(-score_part, axis=1)
            idx = np.take_along_axis(idx_part, order, axis=1)
        scores = np.take_along_axis(sims, idx, axis=1)
        top_indices[start:end] = idx
        top_scores[start:end] = scores
        print("retrieval {}/{}".format(end, n_query), flush=True)

    return top_indices, top_scores


def safe_corr(x, y):
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    pearson = pearsonr(x, y).statistic
    spearman = spearmanr(x, y).statistic
    return float(pearson), float(spearman)


def make_plots(output_dir, history_sim, residual_dist, bin_edges, bin_means, bin_counts):
    rng = np.random.default_rng(2021)
    n = len(history_sim)
    sample_n = min(n, 20000)
    sample_idx = rng.choice(n, size=sample_n, replace=False) if n > sample_n else np.arange(n)

    plt.figure(figsize=(7, 5))
    plt.scatter(history_sim[sample_idx], residual_dist[sample_idx], s=4, alpha=0.25)
    plt.xlabel("History cosine similarity")
    plt.ylabel("Residual L1 distance")
    plt.title("History Similarity vs Residual Inconsistency")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "history_vs_residual_scatter.png"), dpi=180)
    plt.close()

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    plt.figure(figsize=(7, 5))
    plt.plot(centers, bin_means, marker="o")
    for x, y, c in zip(centers, bin_means, bin_counts):
        if np.isfinite(y):
            plt.text(x, y, str(int(c)), fontsize=8, ha="center", va="bottom")
    plt.xlabel("History cosine similarity bin")
    plt.ylabel("Mean residual L1 distance")
    plt.title("Residual Inconsistency by History Similarity Bin")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "residual_distance_by_similarity_bin.png"), dpi=180)
    plt.close()


def analyze(args):
    os.makedirs(args.output_dir, exist_ok=True)

    train = load_split(args.memory_dir, "train")
    query = load_split(args.memory_dir, args.query_split)

    rng = np.random.default_rng(args.seed)
    n_available = query["x"].shape[0]
    if args.max_queries and args.max_queries < n_available:
        query_indices = np.sort(rng.choice(n_available, size=args.max_queries, replace=False))
    else:
        query_indices = np.arange(n_available)

    train_x = train["x"]
    query_x = query["x"][query_indices]
    train_residual = train["residual"].astype(np.float32)
    query_residual = query["residual"][query_indices].astype(np.float32)
    query_y = query["y"][query_indices].astype(np.float32)
    query_mu = query["mu"][query_indices].astype(np.float32)

    train_feat, query_feat = flatten_standardize(train_x, query_x)
    train_feat = l2_normalize(train_feat)
    query_feat = l2_normalize(query_feat)

    top_indices, top_scores = compute_topk(train_feat, query_feat, args.top_k, args.chunk_size)

    gathered_residual = train_residual[top_indices]
    residual_abs_diff = np.abs(gathered_residual - query_residual[:, None, :, :])
    residual_l1 = residual_abs_diff.mean(axis=(2, 3))

    history_sim_flat = top_scores.reshape(-1)
    residual_l1_flat = residual_l1.reshape(-1)
    residual_consistency_flat = -residual_l1_flat
    pearson, spearman = safe_corr(history_sim_flat, residual_consistency_flat)

    sim_high_threshold = np.quantile(history_sim_flat, args.high_sim_quantile)
    resid_bad_threshold = np.quantile(residual_l1_flat, args.bad_residual_quantile)
    hard_pair_mask = (history_sim_flat >= sim_high_threshold) & (residual_l1_flat >= resid_bad_threshold)
    hard_pair_ratio = float(hard_pair_mask.mean())

    top1_sim = top_scores[:, 0]
    top1_resid_l1 = residual_l1[:, 0]
    top1_sim_threshold = np.quantile(top1_sim, args.high_sim_quantile)
    top1_bad_threshold = np.quantile(top1_resid_l1, args.bad_residual_quantile)
    hard_query_mask = (top1_sim >= top1_sim_threshold) & (top1_resid_l1 >= top1_bad_threshold)
    hard_query_ratio = float(hard_query_mask.mean())

    naive_residual_mean = gathered_residual.mean(axis=1)
    naive_pred = query_mu + naive_residual_mean
    base_mae, base_mse, base_rmse, base_mape, base_mspe = metric(query_mu, query_y)
    naive_mae, naive_mse, naive_rmse, naive_mape, naive_mspe = metric(naive_pred, query_y)

    oracle_best = residual_l1.argmin(axis=1)
    oracle_residual = gathered_residual[np.arange(gathered_residual.shape[0]), oracle_best]
    oracle_pred = query_mu + oracle_residual
    oracle_mae, oracle_mse, _, _, _ = metric(oracle_pred, query_y)

    bins = np.linspace(float(history_sim_flat.min()), float(history_sim_flat.max()), args.num_bins + 1)
    bin_ids = np.digitize(history_sim_flat, bins[1:-1], right=False)
    bin_means = np.full(args.num_bins, np.nan, dtype=np.float64)
    bin_counts = np.zeros(args.num_bins, dtype=np.int64)
    for i in range(args.num_bins):
        mask = bin_ids == i
        bin_counts[i] = int(mask.sum())
        if mask.any():
            bin_means[i] = float(residual_l1_flat[mask].mean())

    summary = {
        "memory_dir": args.memory_dir,
        "query_split": args.query_split,
        "num_train": int(train_x.shape[0]),
        "num_queries": int(query_x.shape[0]),
        "top_k": int(args.top_k),
        "history_similarity_mean": float(history_sim_flat.mean()),
        "history_similarity_std": float(history_sim_flat.std()),
        "residual_l1_mean": float(residual_l1_flat.mean()),
        "residual_l1_std": float(residual_l1_flat.std()),
        "residual_l1_top1_mean": float(top1_resid_l1.mean()),
        "pearson_history_sim_vs_negative_residual_l1": pearson,
        "spearman_history_sim_vs_negative_residual_l1": spearman,
        "high_sim_quantile": float(args.high_sim_quantile),
        "bad_residual_quantile": float(args.bad_residual_quantile),
        "high_sim_threshold": float(sim_high_threshold),
        "bad_residual_threshold": float(resid_bad_threshold),
        "hard_pair_ratio": hard_pair_ratio,
        "hard_query_ratio_top1": hard_query_ratio,
        "base_mse": float(base_mse),
        "base_mae": float(base_mae),
        "naive_retrieved_mse": float(naive_mse),
        "naive_retrieved_mae": float(naive_mae),
        "naive_mse_delta": float(naive_mse - base_mse),
        "naive_mae_delta": float(naive_mae - base_mae),
        "oracle_best_retrieved_mse": float(oracle_mse),
        "oracle_best_retrieved_mae": float(oracle_mae),
        "bin_edges": bins.tolist(),
        "bin_residual_l1_means": bin_means.tolist(),
        "bin_counts": bin_counts.tolist(),
    }

    np.savez_compressed(
        os.path.join(args.output_dir, "retrieval_pairs.npz"),
        query_indices=query_indices,
        top_indices=top_indices,
        top_scores=top_scores,
        residual_l1=residual_l1,
        hard_query_mask=hard_query_mask,
        naive_pred=naive_pred,
    )
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "summary.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            if isinstance(value, list):
                continue
            f.write("{}: {}\n".format(key, value))

    make_plots(args.output_dir, history_sim_flat, residual_l1_flat, bins, bin_means, bin_counts)
    print(json.dumps(summary, indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze history similarity vs residual consistency.")
    parser.add_argument("--memory_dir", type=str, required=True)
    parser.add_argument("--query_split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--max_queries", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--high_sim_quantile", type=float, default=0.75)
    parser.add_argument("--bad_residual_quantile", type=float, default=0.75)
    parser.add_argument("--num_bins", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
