import argparse
import json
import os
import sys
from argparse import Namespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from tools.train_reliability_gate import load_split, prepare_pairs, set_seed
from utils.metrics import metric


def parse_list(text, cast):
    return [cast(item) for item in text.replace(",", " ").split() if item]


def softmax(x, temperature):
    x = x.astype(np.float32) / max(float(temperature), 1e-6)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def oracle_alpha(true_residual, prior):
    numerator = (true_residual * prior).sum(axis=(1, 2))
    denominator = (prior * prior).sum(axis=(1, 2)) + 1e-8
    return np.clip(numerator / denominator, 0.0, 1.0).astype(np.float32)


def evaluate_prior(pairs, temperature, shrink_alpha):
    weights = softmax(pairs["top_scores"], temperature)
    raw_prior = np.einsum("bk,bkhc->bhc", weights, pairs["retrieved_residual"].astype(np.float32))
    pred = pairs["query_mu"] + float(shrink_alpha) * raw_prior
    true_residual = (pairs["query_y"] - pairs["query_mu"]).astype(np.float32)
    base_mae, base_mse, *_ = metric(pairs["query_mu"], pairs["query_y"])
    pred_mae, pred_mse, *_ = metric(pred, pairs["query_y"])
    prior_l1 = float(np.abs(raw_prior - true_residual).mean())
    raw_alpha = oracle_alpha(true_residual, raw_prior)
    oracle_pred = pairs["query_mu"] + raw_alpha[:, None, None] * raw_prior
    oracle_mae, oracle_mse, *_ = metric(oracle_pred, pairs["query_y"])
    return {
        "temperature": float(temperature),
        "shrink_alpha": float(shrink_alpha),
        "base_mse": float(base_mse),
        "base_mae": float(base_mae),
        "prior_mse": float(pred_mse),
        "prior_mae": float(pred_mae),
        "mse_delta": float(pred_mse - base_mse),
        "mae_delta": float(pred_mae - base_mae),
        "raw_prior_l1": prior_l1,
        "oracle_alpha_mean": float(raw_alpha.mean()),
        "oracle_alpha_std": float(raw_alpha.std()),
        "oracle_shrunk_mse": float(oracle_mse),
        "oracle_shrunk_mae": float(oracle_mae),
        "oracle_mse_delta": float(oracle_mse - base_mse),
    }


def build_pairs_for_topk(memory_dir, top_k, max_val_queries, max_test_queries, chunk_size, seed, tau_future, tau_residual):
    train = load_split(memory_dir, "train")
    val = load_split(memory_dir, "val")
    test = load_split(memory_dir, "test")
    pair_args = Namespace(
        top_k=top_k,
        chunk_size=chunk_size,
        tau_future=tau_future,
        tau_residual=tau_residual,
    )
    val_pairs = prepare_pairs(pair_args, train, val, "val", max_val_queries, seed + 1)
    test_pairs = prepare_pairs(pair_args, train, test, "test", max_test_queries, seed + 2)
    return val_pairs, test_pairs


def main():
    parser = argparse.ArgumentParser(description="Sweep retrieved residual prior strength without training diffusion.")
    parser.add_argument("--memory_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--top_ks", default="5")
    parser.add_argument("--temperatures", default="0.05 0.1 0.15 0.3 0.5")
    parser.add_argument("--shrink_alphas", default="0 0.02 0.05 0.08 0.12 0.2")
    parser.add_argument("--max_val_queries", type=int, default=1024)
    parser.add_argument("--max_test_queries", type=int, default=1024)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--tau_future", type=float, default=0.75)
    parser.add_argument("--tau_residual", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2021)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    top_ks = parse_list(args.top_ks, int)
    temperatures = parse_list(args.temperatures, float)
    shrink_alphas = parse_list(args.shrink_alphas, float)

    rows = []
    for top_k in top_ks:
        val_pairs, test_pairs = build_pairs_for_topk(
            args.memory_dir,
            top_k,
            args.max_val_queries,
            args.max_test_queries,
            args.chunk_size,
            args.seed,
            args.tau_future,
            args.tau_residual,
        )
        for temperature in temperatures:
            for shrink_alpha in shrink_alphas:
                row = {
                    "top_k": int(top_k),
                    "temperature": float(temperature),
                    "shrink_alpha": float(shrink_alpha),
                }
                for split_name, pairs in [("val", val_pairs), ("test", test_pairs)]:
                    metrics = evaluate_prior(pairs, temperature, shrink_alpha)
                    row.update({f"{split_name}_{key}": value for key, value in metrics.items()})
                rows.append(row)

    best_val_mse = min(rows, key=lambda item: item["val_prior_mse"])
    best_val_mae = min(rows, key=lambda item: item["val_prior_mae"])
    best_val_delta = min(rows, key=lambda item: item["val_mse_delta"])
    summary = {
        "memory_dir": args.memory_dir,
        "max_val_queries": args.max_val_queries,
        "max_test_queries": args.max_test_queries,
        "top_ks": top_ks,
        "temperatures": temperatures,
        "shrink_alphas": shrink_alphas,
        "best_val_mse": best_val_mse,
        "best_val_mae": best_val_mae,
        "best_val_mse_delta": best_val_delta,
        "rows": rows,
    }

    with open(os.path.join(args.output_dir, "retrieval_prior_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "retrieval_prior_sweep.md"), "w", encoding="utf-8") as f:
        f.write("# Retrieval Prior Sweep\n\n")
        f.write(f"Memory: `{args.memory_dir}`\n\n")
        f.write("## Best Validation MSE\n\n")
        f.write("```json\n")
        f.write(json.dumps(best_val_mse, indent=2))
        f.write("\n```\n\n")
        f.write("## Top Rows By Validation MSE\n\n")
        f.write("| rank | top_k | temp | shrink | val_mse | val_delta | test_mse | test_delta | oracle_alpha |\n")
        f.write("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for rank, row in enumerate(sorted(rows, key=lambda item: item["val_prior_mse"])[:20], start=1):
            f.write(
                "| {} | {} | {:.4g} | {:.4g} | {:.6f} | {:+.6f} | {:.6f} | {:+.6f} | {:.4f} |\n".format(
                    rank,
                    row["top_k"],
                    row["temperature"],
                    row["shrink_alpha"],
                    row["val_prior_mse"],
                    row["val_mse_delta"],
                    row["test_prior_mse"],
                    row["test_mse_delta"],
                    row["val_oracle_alpha_mean"],
                )
            )

    print(json.dumps({k: summary[k] for k in ["memory_dir", "best_val_mse", "best_val_mae"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
