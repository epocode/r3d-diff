import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from scipy.stats import spearmanr

from utils.metrics import metric


def load_split(memory_dir, split):
    path = os.path.join(memory_dir, "{}.npz".format(split))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return np.load(path)


def choose_indices(n, max_items, seed):
    if max_items <= 0 or max_items >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_items, replace=False))


def l2_normalize(values, eps=1e-12):
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, eps)


def compute_topk(train_feat, query_feat, top_k, chunk_size, query_indices=None):
    extra = 1 if query_indices is not None else 0
    k_search = min(top_k + extra, train_feat.shape[0])
    top_indices = np.empty((query_feat.shape[0], top_k), dtype=np.int64)
    top_scores = np.empty((query_feat.shape[0], top_k), dtype=np.float32)

    for start in range(0, query_feat.shape[0], chunk_size):
        end = min(start + chunk_size, query_feat.shape[0])
        sims = query_feat[start:end] @ train_feat.T
        if k_search >= sims.shape[1]:
            idx_sorted = np.argsort(-sims, axis=1)[:, :k_search]
        else:
            idx_part = np.argpartition(-sims, kth=k_search - 1, axis=1)[:, :k_search]
            score_part = np.take_along_axis(sims, idx_part, axis=1)
            order = np.argsort(-score_part, axis=1)
            idx_sorted = np.take_along_axis(idx_part, order, axis=1)
        score_sorted = np.take_along_axis(sims, idx_sorted, axis=1)

        for row in range(idx_sorted.shape[0]):
            idx_row = idx_sorted[row]
            score_row = score_sorted[row]
            if query_indices is not None:
                keep = idx_row != query_indices[start + row]
                idx_row = idx_row[keep]
                score_row = score_row[keep]
            top_indices[start + row] = idx_row[:top_k]
            top_scores[start + row] = score_row[:top_k]
    return top_indices, top_scores


def parse_candidate(text):
    if "=" not in text:
        name = os.path.basename(os.path.normpath(text))
        return name, text
    name, path = text.split("=", 1)
    return name.strip(), path.strip()


def residual_stats(split):
    residual = split["residual"].astype(np.float32)
    out = {
        "num_windows": int(residual.shape[0]),
        "pred_len": int(residual.shape[1]),
        "channels": int(residual.shape[2]),
        "residual_mean": float(residual.mean()),
        "residual_abs_mean": float(np.abs(residual).mean()),
        "residual_std": float(residual.std()),
        "residual_q05": float(np.quantile(residual, 0.05)),
        "residual_q50": float(np.quantile(residual, 0.50)),
        "residual_q95": float(np.quantile(residual, 0.95)),
    }
    if "metrics" in split.files:
        metrics = split["metrics"]
        out["mae"] = float(metrics[0])
        out["mse"] = float(metrics[1])
    return out


def flatten_features(train_x, query_x):
    train_flat = train_x.reshape(train_x.shape[0], -1).astype(np.float32)
    query_flat = query_x.reshape(query_x.shape[0], -1).astype(np.float32)
    mean = train_flat.mean(axis=0, keepdims=True)
    std = np.maximum(train_flat.std(axis=0, keepdims=True), 1e-6)
    return l2_normalize((train_flat - mean) / std), l2_normalize((query_flat - mean) / std)


def softmax_np(values, temperature):
    scaled = values / max(float(temperature), 1e-6)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def point_metrics(name, pred, true, base_mse, base_mae):
    mae, mse, rmse, mape, mspe = metric(pred, true)
    return {
        "{}_mse".format(name): float(mse),
        "{}_mae".format(name): float(mae),
        "{}_rmse".format(name): float(rmse),
        "{}_mse_delta_vs_base".format(name): float(mse - base_mse),
        "{}_mae_delta_vs_base".format(name): float(mae - base_mae),
        "{}_crps_s1_proxy".format(name): float(mae),
    }


def safe_spearman(x, y):
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def retrieval_audit(candidate_name, train_split, query_split, query_split_name, args):
    query_indices = choose_indices(query_split["x"].shape[0], args.max_queries, args.seed)
    train_x = train_split["x"].astype(np.float32)
    query_x = query_split["x"][query_indices].astype(np.float32)
    query_y = query_split["y"][query_indices].astype(np.float32)
    query_mu = query_split["mu"][query_indices].astype(np.float32)
    query_residual = query_split["residual"][query_indices].astype(np.float32)
    train_residual = train_split["residual"].astype(np.float32)

    train_feat, query_feat = flatten_features(train_x, query_x)
    top_indices, top_scores = compute_topk(
        train_feat,
        query_feat,
        args.top_k,
        args.chunk_size,
        query_indices=query_indices if args.self_exclude and query_split_name == "train" else None,
    )

    retrieved_residual = train_residual[top_indices]
    residual_l1 = np.abs(retrieved_residual - query_residual[:, None]).mean(axis=(2, 3))
    history_sim = top_scores.reshape(-1)
    residual_consistency = -residual_l1.reshape(-1)

    base_mae, base_mse, base_rmse, _, _ = metric(query_mu, query_y)
    out = {
        "candidate": candidate_name,
        "query_split": query_split_name,
        "num_train": int(train_x.shape[0]),
        "num_queries": int(query_x.shape[0]),
        "top_k": int(args.top_k),
        "history_similarity_mean": float(top_scores.mean()),
        "history_similarity_std": float(top_scores.std()),
        "residual_l1_mean": float(residual_l1.mean()),
        "residual_l1_top1_mean": float(residual_l1[:, 0].mean()),
        "spearman_history_sim_vs_negative_residual_l1": safe_spearman(history_sim, residual_consistency),
        "base_mse": float(base_mse),
        "base_mae": float(base_mae),
        "base_rmse": float(base_rmse),
    }

    naive_residual = retrieved_residual.mean(axis=1)
    out.update(point_metrics("naive_mean_retrieval", query_mu + naive_residual, query_y, base_mse, base_mae))

    sim_weights = softmax_np(top_scores.astype(np.float32), args.softmax_temperature)
    sim_prior = np.einsum("bk,bkhc->bhc", sim_weights, retrieved_residual).astype(np.float32)
    out.update(point_metrics("similarity_prior", query_mu + sim_prior, query_y, base_mse, base_mae))

    for alpha in args.shrink_alphas:
        pred = query_mu + float(alpha) * sim_prior
        key = "shrink_alpha_{}".format(str(alpha).replace(".", "p"))
        out.update(point_metrics(key, pred, query_y, base_mse, base_mae))

    oracle_best = residual_l1.argmin(axis=1)
    oracle_residual = retrieved_residual[np.arange(retrieved_residual.shape[0]), oracle_best]
    out.update(point_metrics("oracle_best_retrieval", query_mu + oracle_residual, query_y, base_mse, base_mae))

    oracle_weights = softmax_np(-residual_l1.astype(np.float32), args.softmax_temperature)
    oracle_prior = np.einsum("bk,bkhc->bhc", oracle_weights, retrieved_residual).astype(np.float32)
    out.update(point_metrics("oracle_softmax_retrieval", query_mu + oracle_prior, query_y, base_mse, base_mae))

    high_sim = np.quantile(top_scores[:, 0], args.high_sim_quantile)
    bad_resid = np.quantile(residual_l1[:, 0], args.bad_residual_quantile)
    hard_mask = (top_scores[:, 0] >= high_sim) & (residual_l1[:, 0] >= bad_resid)
    out["hard_top1_query_ratio"] = float(hard_mask.mean())
    out["high_sim_threshold_top1"] = float(high_sim)
    out["bad_residual_threshold_top1"] = float(bad_resid)
    return out


def write_markdown(path, summary):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Residual Bank Risk Audit\n\n")
        f.write("This is a lightweight audit. It does not train a new backbone or diffusion model.\n\n")
        f.write("## Split Residual Stats\n\n")
        f.write("| Candidate | Split | MSE | MAE | Residual abs mean | Residual std |\n")
        f.write("| --- | --- | ---: | ---: | ---: | ---: |\n")
        for candidate in summary["candidates"]:
            for split_name, stats in candidate["split_stats"].items():
                f.write(
                    "| {} | {} | {} | {} | {:.6f} | {:.6f} |\n".format(
                        candidate["name"],
                        split_name,
                        "{:.6f}".format(stats["mse"]) if "mse" in stats else "",
                        "{:.6f}".format(stats["mae"]) if "mae" in stats else "",
                        stats["residual_abs_mean"],
                        stats["residual_std"],
                    )
                )
        f.write("\n## Retrieval Audit\n\n")
        f.write(
            "| Candidate | Query | Base MSE | Naive MSE | Similarity MSE | Oracle Best MSE | Spearman |\n"
        )
        f.write("| --- | --- | ---: | ---: | ---: | ---: | ---: |\n")
        for row in summary["retrieval_audits"]:
            f.write(
                "| {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |\n".format(
                    row["candidate"],
                    row["query_split"],
                    row["base_mse"],
                    row["naive_mean_retrieval_mse"],
                    row["similarity_prior_mse"],
                    row["oracle_best_retrieval_mse"],
                    row["spearman_history_sim_vs_negative_residual_l1"],
                )
            )


def main():
    parser = argparse.ArgumentParser(description="Audit in-sample vs OOF residual bank risk.")
    parser.add_argument("--candidate", action="append", required=True, help="name=memory_dir; may be repeated")
    parser.add_argument("--query_memory_dir", default="", help="Use this memory dir for val/test queries.")
    parser.add_argument("--query_splits", default="val,test")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_md", default="")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--max_queries", type=int, default=512)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--softmax_temperature", type=float, default=0.15)
    parser.add_argument("--shrink_alphas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--high_sim_quantile", type=float, default=0.75)
    parser.add_argument("--bad_residual_quantile", type=float, default=0.75)
    parser.add_argument("--self_exclude", action="store_true")
    args = parser.parse_args()

    candidates = [parse_candidate(item) for item in args.candidate]
    query_memory_dir = args.query_memory_dir or candidates[0][1]
    query_splits = [item.strip() for item in args.query_splits.split(",") if item.strip()]

    summary = {
        "query_memory_dir": query_memory_dir,
        "top_k": int(args.top_k),
        "max_queries": int(args.max_queries),
        "softmax_temperature": float(args.softmax_temperature),
        "shrink_alphas": [float(x) for x in args.shrink_alphas],
        "candidates": [],
        "retrieval_audits": [],
    }

    query_cache = {split_name: load_split(query_memory_dir, split_name) for split_name in query_splits}
    for name, memory_dir in candidates:
        train_split = load_split(memory_dir, "train")
        split_stats = {"train": residual_stats(train_split)}
        for split_name in query_splits:
            split_stats[split_name] = residual_stats(query_cache[split_name])
        summary["candidates"].append({"name": name, "memory_dir": memory_dir, "split_stats": split_stats})
        for split_name in query_splits:
            summary["retrieval_audits"].append(
                retrieval_audit(name, train_split, query_cache[split_name], split_name, args)
            )

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if args.output_md:
        write_markdown(args.output_md, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
