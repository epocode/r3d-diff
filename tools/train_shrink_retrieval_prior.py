import argparse
import json
import os
import random
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

from tools.train_reliability_gate import load_split, prepare_pairs, set_seed
from utils.metrics import metric


class ShrinkPriorNet(nn.Module):
    def __init__(self, feature_dim, hidden=128):
        super().__init__()
        self.pair_net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.score_head = nn.Linear(hidden, 1)
        self.alpha_head = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, features):
        h = self.pair_net(features)
        scores = self.score_head(h).squeeze(-1)
        pooled = torch.cat(
            [
                h.mean(dim=1),
                h.max(dim=1).values,
                h.min(dim=1).values,
                h.std(dim=1, unbiased=False),
            ],
            dim=-1,
        )
        alpha = self.alpha_head(pooled).squeeze(-1)
        return scores, alpha


def standardize(train_features, *others):
    flat = train_features.reshape(-1, train_features.shape[-1])
    mean = flat.mean(axis=0, keepdims=True)
    std = np.maximum(flat.std(axis=0, keepdims=True), 1e-6)

    def transform(x):
        return ((x - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)).astype(np.float32)

    return (transform(train_features),) + tuple(transform(x) for x in others), mean, std


def oracle_alpha(residual_true, residual_prior):
    numerator = (residual_true * residual_prior).sum(axis=(1, 2))
    denominator = (residual_prior * residual_prior).sum(axis=(1, 2)) + 1e-8
    return np.clip(numerator / denominator, 0.0, 1.0).astype(np.float32)


def oracle_alpha_torch(residual_true, residual_prior):
    numerator = (residual_true * residual_prior).sum(dim=(1, 2))
    denominator = (residual_prior * residual_prior).sum(dim=(1, 2)) + 1e-8
    return torch.clamp(numerator / denominator, 0.0, 1.0)


def make_dataset(pairs, features):
    return TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(pairs["retrieved_residual"].astype(np.float32)),
        torch.from_numpy((pairs["query_y"] - pairs["query_mu"]).astype(np.float32)),
        torch.from_numpy(pairs["q_residual"].astype(np.float32)),
    )


def train_model(train_pairs, val_pairs, args, device):
    (train_x, val_x), feat_mean, feat_std = standardize(train_pairs["features"], val_pairs["features"])
    train_loader = DataLoader(make_dataset(train_pairs, train_x), batch_size=args.batch_size, shuffle=True)

    model = ShrinkPriorNet(train_x.shape[-1], args.hidden).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    mse = nn.MSELoss()
    best = {"loss": float("inf"), "state": None}

    val_features = torch.from_numpy(val_x).to(device)
    val_retrieved = torch.from_numpy(val_pairs["retrieved_residual"].astype(np.float32)).to(device)
    val_true_residual = torch.from_numpy((val_pairs["query_y"] - val_pairs["query_mu"]).astype(np.float32)).to(device)
    val_q = torch.from_numpy(val_pairs["q_residual"].astype(np.float32)).to(device)

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        count = 0
        for xb, retrieved, true_residual, q_residual in train_loader:
            xb = xb.to(device)
            retrieved = retrieved.to(device)
            true_residual = true_residual.to(device)
            q_residual = q_residual.to(device)

            scores, alpha = model(xb)
            weights = torch.softmax(scores, dim=1)
            prior = (weights[:, :, None, None] * retrieved).sum(dim=1)
            shrunk_prior = alpha[:, None, None] * prior
            point_loss = mse(shrunk_prior, true_residual)
            alpha_label = oracle_alpha_torch(true_residual, prior.detach())
            alpha_loss = mse(alpha, alpha_label)

            # Keep scores aligned with residual reliability, while alpha gets direct shrink supervision.
            score_prob = torch.softmax(scores, dim=1)
            target_prob = q_residual / (q_residual.sum(dim=1, keepdim=True) + 1e-8)
            rank_loss = -(target_prob * torch.log(score_prob + 1e-8)).sum(dim=1).mean()
            loss = point_loss + args.rank_weight * rank_loss + args.alpha_weight * alpha_loss

            optim.zero_grad()
            loss.backward()
            optim.step()
            total += float(loss.item()) * xb.shape[0]
            count += xb.shape[0]

        model.eval()
        with torch.no_grad():
            scores, alpha = model(val_features)
            weights = torch.softmax(scores, dim=1)
            prior = (weights[:, :, None, None] * val_retrieved).sum(dim=1)
            val_point = mse(alpha[:, None, None] * prior, val_true_residual)
            val_alpha_label = oracle_alpha_torch(val_true_residual, prior.detach())
            val_alpha = mse(alpha, val_alpha_label)
            val_loss = float((val_point + args.alpha_weight * val_alpha).item())
        if val_loss < best["loss"]:
            best["loss"] = val_loss
            best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print("epoch {} train_loss {:.6f} val_loss {:.6f}".format(epoch + 1, total / count, val_loss), flush=True)

    model.load_state_dict(best["state"])
    return model, feat_mean, feat_std, best["loss"]


def predict(model, pairs, feat_mean, feat_std, device):
    features = ((pairs["features"] - feat_mean.reshape(1, 1, -1)) / feat_std.reshape(1, 1, -1)).astype(np.float32)
    model.eval()
    all_scores = []
    all_alpha = []
    with torch.no_grad():
        tensor = torch.from_numpy(features).to(device)
        for start in range(0, tensor.shape[0], 2048):
            scores, alpha = model(tensor[start:start + 2048])
            all_scores.append(scores.cpu().numpy())
            all_alpha.append(alpha.cpu().numpy())
    scores = np.concatenate(all_scores, axis=0)
    alpha = np.concatenate(all_alpha, axis=0)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights = weights / weights.sum(axis=1, keepdims=True)
    prior = (weights[:, :, None, None] * pairs["retrieved_residual"]).sum(axis=1)
    return prior, alpha, weights


def evaluate(name, pairs, prior, alpha, weights):
    y = pairs["query_y"]
    mu = pairs["query_mu"]
    true_residual = y - mu
    naive_prior = pairs["retrieved_residual"].mean(axis=1)
    sim_prior = pairs["retrieved_residual"][:, 0]
    shrunk = alpha[:, None, None] * prior
    oracle_a = oracle_alpha(true_residual, prior)
    oracle_shrunk = oracle_a[:, None, None] * prior

    base_mae, base_mse, *_ = metric(mu, y)
    naive_mae, naive_mse, *_ = metric(mu + naive_prior, y)
    weighted_mae, weighted_mse, *_ = metric(mu + prior, y)
    shrink_mae, shrink_mse, *_ = metric(mu + shrunk, y)
    oracle_mae, oracle_mse, *_ = metric(mu + oracle_shrunk, y)
    sim_mae, sim_mse, *_ = metric(mu + sim_prior, y)

    flat_weight = weights.reshape(-1)
    flat_q = pairs["q_residual"].reshape(-1)
    return {
        f"{name}_base_mse": float(base_mse),
        f"{name}_base_mae": float(base_mae),
        f"{name}_top1_residual_mse": float(sim_mse),
        f"{name}_top1_residual_mae": float(sim_mae),
        f"{name}_naive_residual_mse": float(naive_mse),
        f"{name}_naive_residual_mae": float(naive_mae),
        f"{name}_weighted_residual_mse": float(weighted_mse),
        f"{name}_weighted_residual_mae": float(weighted_mae),
        f"{name}_shrunk_residual_mse": float(shrink_mse),
        f"{name}_shrunk_residual_mae": float(shrink_mae),
        f"{name}_oracle_shrunk_residual_mse": float(oracle_mse),
        f"{name}_oracle_shrunk_residual_mae": float(oracle_mae),
        f"{name}_alpha_mean": float(alpha.mean()),
        f"{name}_alpha_std": float(alpha.std()),
        f"{name}_oracle_alpha_mean": float(oracle_a.mean()),
        f"{name}_alpha_mae_vs_oracle": float(np.abs(alpha - oracle_a).mean()),
        f"{name}_alpha_spearman_vs_oracle": float(spearmanr(alpha, oracle_a).statistic),
        f"{name}_weight_vs_q_residual_spearman": float(spearmanr(flat_weight, flat_q).statistic),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train shrink/reject retrieved residual prior.")
    parser.add_argument("--memory_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--max_train_queries", type=int, default=8192)
    parser.add_argument("--max_val_queries", type=int, default=2048)
    parser.add_argument("--max_test_queries", type=int, default=2048)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--tau_future", type=float, default=0.75)
    parser.add_argument("--tau_residual", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--rank_weight", type=float, default=0.01)
    parser.add_argument("--alpha_weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    train = load_split(args.memory_dir, "train")
    val = load_split(args.memory_dir, "val")
    test = load_split(args.memory_dir, "test")

    train_pairs = prepare_pairs(args, train, train, "train", args.max_train_queries, args.seed)
    val_pairs = prepare_pairs(args, train, val, "val", args.max_val_queries, args.seed + 1)
    test_pairs = prepare_pairs(args, train, test, "test", args.max_test_queries, args.seed + 2)

    model, feat_mean, feat_std, best_val_loss = train_model(train_pairs, val_pairs, args, device)
    val_prior, val_alpha, val_weights = predict(model, val_pairs, feat_mean, feat_std, device)
    test_prior, test_alpha, test_weights = predict(model, test_pairs, feat_mean, feat_std, device)

    summary = {
        "version": "shrink_reject_prior_v2_supervised_alpha",
        "memory_dir": args.memory_dir,
        "device": str(device),
        "top_k": args.top_k,
        "feature_dim": int(train_pairs["features"].shape[-1]),
        "alpha_weight": args.alpha_weight,
        "best_val_loss": best_val_loss,
    }
    summary.update(evaluate("val", val_pairs, val_prior, val_alpha, val_weights))
    summary.update(evaluate("test", test_pairs, test_prior, test_alpha, test_weights))

    torch.save(
        {
            "model": model.state_dict(),
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "args": vars(args),
        },
        os.path.join(args.output_dir, "shrink_prior.pt"),
    )
    with open(os.path.join(args.output_dir, "shrink_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "shrink_metrics.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write("{}: {}\n".format(key, value))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
