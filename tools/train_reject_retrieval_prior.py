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

from tools.train_alpha_shrink_only import fixed_prior, standardize
from tools.train_reliability_gate import load_split, prepare_pairs, set_seed
from tools.train_shrink_retrieval_prior import oracle_alpha
from utils.metrics import metric


class RejectNet(nn.Module):
    def __init__(self, feature_dim, hidden=128):
        super().__init__()
        self.pair_net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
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
        return self.head(pooled).squeeze(-1)


def sample_mse(a, b):
    return ((a - b) ** 2).mean(axis=(1, 2))


def build_labels(pairs, prior_mode, min_improvement, min_alpha):
    y = pairs["query_y"].astype(np.float32)
    mu = pairs["query_mu"].astype(np.float32)
    true_residual = y - mu
    prior = fixed_prior(pairs, prior_mode)
    alpha = oracle_alpha(true_residual, prior)
    base_err = sample_mse(mu, y)
    oracle_err = sample_mse(mu + alpha[:, None, None] * prior, y)
    improvement = base_err - oracle_err
    labels = ((improvement > min_improvement) & (alpha > min_alpha)).astype(np.float32)
    return labels, alpha, improvement, prior


def make_dataset(pairs, features, args):
    labels, _, _, _ = build_labels(pairs, args.prior_mode, args.min_improvement, args.min_alpha)
    return TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))


def train_model(train_pairs, val_pairs, args, device):
    (train_x, val_x), feat_mean, feat_std = standardize(train_pairs["features"], val_pairs["features"])
    train_labels, _, _, _ = build_labels(train_pairs, args.prior_mode, args.min_improvement, args.min_alpha)
    pos = float(train_labels.mean())
    pos_weight = torch.tensor([(1.0 - pos) / max(pos, 1e-6)], device=device)
    train_loader = DataLoader(make_dataset(train_pairs, train_x, args), batch_size=args.batch_size, shuffle=True)

    val_labels, _, _, _ = build_labels(val_pairs, args.prior_mode, args.min_improvement, args.min_alpha)
    val_x_t = torch.from_numpy(val_x).to(device)
    val_y_t = torch.from_numpy(val_labels).to(device)

    model = RejectNet(train_x.shape[-1], args.hidden).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best = {"loss": float("inf"), "state": None}

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += float(loss.item()) * xb.shape[0]
            count += xb.shape[0]

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_x_t), val_y_t).item())
        if val_loss < best["loss"]:
            best["loss"] = val_loss
            best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            "epoch {} train_bce {:.6f} val_bce {:.6f} pos_rate {:.4f}".format(
                epoch + 1, total / count, val_loss, pos
            ),
            flush=True,
        )

    model.load_state_dict(best["state"])
    return model, feat_mean, feat_std, best["loss"], pos


def predict_prob(model, pairs, feat_mean, feat_std, device):
    features = ((pairs["features"] - feat_mean.reshape(1, 1, -1)) / feat_std.reshape(1, 1, -1)).astype(np.float32)
    probs = []
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(features).to(device)
        for start in range(0, tensor.shape[0], 2048):
            probs.append(torch.sigmoid(model(tensor[start:start + 2048])).cpu().numpy())
    return np.concatenate(probs, axis=0)


def evaluate_with_alpha(pairs, prior, alpha):
    y = pairs["query_y"]
    mu = pairs["query_mu"]
    mae, mse, *_ = metric(mu + alpha[:, None, None] * prior, y)
    return float(mse), float(mae)


def tune_threshold(val_pairs, val_prob, prior_mode):
    prior = fixed_prior(val_pairs, prior_mode)
    best = {"threshold": 1.0, "mse": None, "mae": None}
    for threshold in np.linspace(0.0, 1.0, 101):
        alpha = (val_prob >= threshold).astype(np.float32)
        mse, mae = evaluate_with_alpha(val_pairs, prior, alpha)
        if best["mse"] is None or mse < best["mse"]:
            best = {"threshold": float(threshold), "mse": mse, "mae": mae}
    return best


def tune_constant_alpha(val_pairs, prior_mode):
    prior = fixed_prior(val_pairs, prior_mode)
    best = {"alpha": 0.0, "mse": None, "mae": None}
    for alpha_value in np.linspace(0.0, 1.0, 101):
        alpha = np.full(prior.shape[0], alpha_value, dtype=np.float32)
        mse, mae = evaluate_with_alpha(val_pairs, prior, alpha)
        if best["mse"] is None or mse < best["mse"]:
            best = {"alpha": float(alpha_value), "mse": mse, "mae": mae}
    return best


def evaluate(name, pairs, prob, threshold, constant_alpha, args):
    y = pairs["query_y"]
    mu = pairs["query_mu"]
    prior = fixed_prior(pairs, args.prior_mode)
    labels, oracle_a, improvement, _ = build_labels(pairs, args.prior_mode, args.min_improvement, args.min_alpha)

    base_mae, base_mse, *_ = metric(mu, y)
    prior_mae, prior_mse, *_ = metric(mu + prior, y)
    prob_mse, prob_mae = evaluate_with_alpha(pairs, prior, prob.astype(np.float32))
    hard_alpha = (prob >= threshold).astype(np.float32)
    hard_mse, hard_mae = evaluate_with_alpha(pairs, prior, hard_alpha)
    const_alpha = np.full(prior.shape[0], constant_alpha, dtype=np.float32)
    const_mse, const_mae = evaluate_with_alpha(pairs, prior, const_alpha)
    oracle_mse, oracle_mae = evaluate_with_alpha(pairs, prior, oracle_a)

    pred = (prob >= threshold).astype(np.float32)
    tp = float(((pred == 1) & (labels == 1)).sum())
    fp = float(((pred == 1) & (labels == 0)).sum())
    fn = float(((pred == 0) & (labels == 1)).sum())
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)

    return {
        f"{name}_base_mse": float(base_mse),
        f"{name}_base_mae": float(base_mae),
        f"{name}_prior_mse": float(prior_mse),
        f"{name}_prior_mae": float(prior_mae),
        f"{name}_prob_shrink_mse": prob_mse,
        f"{name}_prob_shrink_mae": prob_mae,
        f"{name}_hard_reject_mse": hard_mse,
        f"{name}_hard_reject_mae": hard_mae,
        f"{name}_constant_alpha_mse": const_mse,
        f"{name}_constant_alpha_mae": const_mae,
        f"{name}_oracle_shrink_mse": oracle_mse,
        f"{name}_oracle_shrink_mae": oracle_mae,
        f"{name}_label_rate": float(labels.mean()),
        f"{name}_prob_mean": float(prob.mean()),
        f"{name}_prob_std": float(prob.std()),
        f"{name}_precision": precision,
        f"{name}_recall": recall,
        f"{name}_prob_spearman_vs_label": float(spearmanr(prob, labels).statistic),
        f"{name}_prob_spearman_vs_oracle_alpha": float(spearmanr(prob, oracle_a).statistic),
        f"{name}_mean_oracle_improvement": float(improvement.mean()),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train binary reject classifier for retrieved residual prior.")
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
    parser.add_argument("--min_improvement", type=float, default=1e-4)
    parser.add_argument("--min_alpha", type=float, default=0.05)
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

    model, feat_mean, feat_std, best_val_loss, train_pos_rate = train_model(train_pairs, val_pairs, args, device)
    val_prob = predict_prob(model, val_pairs, feat_mean, feat_std, device)
    test_prob = predict_prob(model, test_pairs, feat_mean, feat_std, device)
    threshold_info = tune_threshold(val_pairs, val_prob, args.prior_mode)
    const_info = tune_constant_alpha(val_pairs, args.prior_mode)

    summary = {
        "version": "reject_classifier_v1",
        "memory_dir": args.memory_dir,
        "device": str(device),
        "prior_mode": args.prior_mode,
        "top_k": args.top_k,
        "feature_dim": int(train_pairs["features"].shape[-1]),
        "best_val_bce": best_val_loss,
        "train_pos_rate": train_pos_rate,
        "tuned_threshold": threshold_info["threshold"],
        "tuned_val_hard_mse": threshold_info["mse"],
        "tuned_constant_alpha": const_info["alpha"],
        "tuned_val_constant_mse": const_info["mse"],
    }
    summary.update(evaluate("val", val_pairs, val_prob, threshold_info["threshold"], const_info["alpha"], args))
    summary.update(evaluate("test", test_pairs, test_prob, threshold_info["threshold"], const_info["alpha"], args))

    torch.save(
        {
            "model": model.state_dict(),
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "args": vars(args),
            "threshold": threshold_info["threshold"],
            "constant_alpha": const_info["alpha"],
        },
        os.path.join(args.output_dir, "reject_classifier.pt"),
    )
    with open(os.path.join(args.output_dir, "reject_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "reject_metrics.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write("{}: {}\n".format(key, value))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
