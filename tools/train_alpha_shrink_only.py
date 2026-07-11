import argparse
import json
import os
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
from tools.train_shrink_retrieval_prior import oracle_alpha
from utils.metrics import metric


class AlphaNet(nn.Module):
    def __init__(self, feature_dim, hidden=128):
        super().__init__()
        self.pair_net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.alpha_head = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, features):
        h = self.pair_net(features)
        pooled = torch.cat(
            [
                h.mean(dim=1),
                h.max(dim=1).values,
                h.min(dim=1).values,
                h.std(dim=1, unbiased=False),
            ],
            dim=-1,
        )
        return self.alpha_head(pooled).squeeze(-1)


def standardize(train_features, *others):
    flat = train_features.reshape(-1, train_features.shape[-1])
    mean = flat.mean(axis=0, keepdims=True)
    std = np.maximum(flat.std(axis=0, keepdims=True), 1e-6)

    def transform(x):
        return ((x - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)).astype(np.float32)

    return (transform(train_features),) + tuple(transform(x) for x in others), mean, std


def fixed_prior(pairs, mode):
    if mode == "mean":
        return pairs["retrieved_residual"].mean(axis=1).astype(np.float32)
    if mode == "top1":
        return pairs["retrieved_residual"][:, 0].astype(np.float32)
    raise ValueError("unknown prior mode {}".format(mode))


def make_alpha_data(pairs, features, mode):
    prior = fixed_prior(pairs, mode)
    true_residual = (pairs["query_y"] - pairs["query_mu"]).astype(np.float32)
    alpha = oracle_alpha(true_residual, prior)
    return TensorDataset(torch.from_numpy(features), torch.from_numpy(alpha))


def train_model(train_pairs, val_pairs, args, device):
    (train_x, val_x), feat_mean, feat_std = standardize(train_pairs["features"], val_pairs["features"])
    train_loader = DataLoader(
        make_alpha_data(train_pairs, train_x, args.prior_mode),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_prior = fixed_prior(val_pairs, args.prior_mode)
    val_alpha_label = oracle_alpha((val_pairs["query_y"] - val_pairs["query_mu"]).astype(np.float32), val_prior)
    val_x_t = torch.from_numpy(val_x).to(device)
    val_alpha_t = torch.from_numpy(val_alpha_label).to(device)

    model = AlphaNet(train_x.shape[-1], args.hidden).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    best = {"loss": float("inf"), "state": None}

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        count = 0
        for xb, alpha in train_loader:
            xb = xb.to(device)
            alpha = alpha.to(device)
            pred = model(xb)
            loss = loss_fn(pred, alpha)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += float(loss.item()) * xb.shape[0]
            count += xb.shape[0]

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x_t), val_alpha_t).item())
        if val_loss < best["loss"]:
            best["loss"] = val_loss
            best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print("epoch {} train_alpha_mse {:.6f} val_alpha_mse {:.6f}".format(epoch + 1, total / count, val_loss), flush=True)

    model.load_state_dict(best["state"])
    return model, feat_mean, feat_std, best["loss"]


def predict_alpha(model, pairs, feat_mean, feat_std, device):
    features = ((pairs["features"] - feat_mean.reshape(1, 1, -1)) / feat_std.reshape(1, 1, -1)).astype(np.float32)
    preds = []
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(features).to(device)
        for start in range(0, tensor.shape[0], 2048):
            preds.append(model(tensor[start:start + 2048]).cpu().numpy())
    return np.concatenate(preds, axis=0)


def evaluate(name, pairs, alpha, prior_mode):
    prior = fixed_prior(pairs, prior_mode)
    y = pairs["query_y"]
    mu = pairs["query_mu"]
    true_residual = (y - mu).astype(np.float32)
    alpha_label = oracle_alpha(true_residual, prior)
    shrunk = alpha[:, None, None] * prior
    oracle = alpha_label[:, None, None] * prior

    base_mae, base_mse, *_ = metric(mu, y)
    prior_mae, prior_mse, *_ = metric(mu + prior, y)
    shrink_mae, shrink_mse, *_ = metric(mu + shrunk, y)
    oracle_mae, oracle_mse, *_ = metric(mu + oracle, y)
    return {
        f"{name}_base_mse": float(base_mse),
        f"{name}_base_mae": float(base_mae),
        f"{name}_prior_mse": float(prior_mse),
        f"{name}_prior_mae": float(prior_mae),
        f"{name}_shrunk_mse": float(shrink_mse),
        f"{name}_shrunk_mae": float(shrink_mae),
        f"{name}_oracle_shrunk_mse": float(oracle_mse),
        f"{name}_oracle_shrunk_mae": float(oracle_mae),
        f"{name}_alpha_mean": float(alpha.mean()),
        f"{name}_alpha_std": float(alpha.std()),
        f"{name}_oracle_alpha_mean": float(alpha_label.mean()),
        f"{name}_alpha_mae_vs_oracle": float(np.abs(alpha - alpha_label).mean()),
        f"{name}_alpha_spearman_vs_oracle": float(spearmanr(alpha, alpha_label).statistic),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train alpha-only shrink model on a fixed retrieved residual prior.")
    parser.add_argument("--memory_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prior_mode", choices=["mean", "top1"], default="mean")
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
    val_alpha = predict_alpha(model, val_pairs, feat_mean, feat_std, device)
    test_alpha = predict_alpha(model, test_pairs, feat_mean, feat_std, device)

    summary = {
        "version": "alpha_shrink_only_v1",
        "memory_dir": args.memory_dir,
        "device": str(device),
        "prior_mode": args.prior_mode,
        "top_k": args.top_k,
        "feature_dim": int(train_pairs["features"].shape[-1]),
        "best_val_alpha_mse": best_val_loss,
    }
    summary.update(evaluate("val", val_pairs, val_alpha, args.prior_mode))
    summary.update(evaluate("test", test_pairs, test_alpha, args.prior_mode))

    torch.save(
        {
            "model": model.state_dict(),
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "args": vars(args),
        },
        os.path.join(args.output_dir, "alpha_shrink.pt"),
    )
    with open(os.path.join(args.output_dir, "alpha_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "alpha_metrics.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write("{}: {}\n".format(key, value))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
