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

from utils.metrics import metric


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(memory_dir, split):
    return np.load(os.path.join(memory_dir, "{}.npz".format(split)))


def flatten_standardize(train_values, query_values, eps=1e-6):
    train_flat = train_values.reshape(train_values.shape[0], -1).astype(np.float32)
    query_flat = query_values.reshape(query_values.shape[0], -1).astype(np.float32)
    mean = train_flat.mean(axis=0, keepdims=True)
    std = train_flat.std(axis=0, keepdims=True)
    return (train_flat - mean) / (std + eps), (query_flat - mean) / (std + eps)


def l2_normalize(values, eps=1e-12):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), eps)


def choose_indices(n, max_items, seed):
    if max_items <= 0 or max_items >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_items, replace=False))


def compute_topk(train_feat, query_feat, top_k, chunk_size, query_indices=None):
    extra = 1 if query_indices is not None else 0
    k_search = top_k + extra
    all_indices = np.empty((query_feat.shape[0], top_k), dtype=np.int64)
    all_scores = np.empty((query_feat.shape[0], top_k), dtype=np.float32)

    for start in range(0, query_feat.shape[0], chunk_size):
        end = min(start + chunk_size, query_feat.shape[0])
        sims = query_feat[start:end] @ train_feat.T
        k = min(k_search, sims.shape[1])
        idx_part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        score_part = np.take_along_axis(sims, idx_part, axis=1)
        order = np.argsort(-score_part, axis=1)
        idx_sorted = np.take_along_axis(idx_part, order, axis=1)
        score_sorted = np.take_along_axis(score_part, order, axis=1)

        for row in range(idx_sorted.shape[0]):
            idx_row = idx_sorted[row]
            score_row = score_sorted[row]
            if query_indices is not None:
                keep = idx_row != query_indices[start + row]
                idx_row = idx_row[keep]
                score_row = score_row[keep]
            all_indices[start + row] = idx_row[:top_k]
            all_scores[start + row] = score_row[:top_k]
        print("retrieval {}/{}".format(end, query_feat.shape[0]), flush=True)

    return all_indices, all_scores


def select_corr_channels(channels, max_corr_channels):
    max_corr_channels = int(max_corr_channels or 0)
    if max_corr_channels <= 0 or channels <= max_corr_channels:
        return slice(None)
    return np.linspace(0, channels - 1, num=max_corr_channels, dtype=np.int64)


def build_pairs(train, query, query_indices, top_indices, top_scores, tau_future, tau_residual, max_corr_channels=0):
    qx = query["x"][query_indices].astype(np.float32)
    qy = query["y"][query_indices].astype(np.float32)
    qmu = query["mu"][query_indices].astype(np.float32)
    qr = query["residual"][query_indices].astype(np.float32)

    tx = train["x"][top_indices].astype(np.float32)
    ty = train["y"][top_indices].astype(np.float32)
    tmu = train["mu"][top_indices].astype(np.float32)
    tr = train["residual"][top_indices].astype(np.float32)

    x_l1 = np.abs(tx - qx[:, None]).mean(axis=(2, 3))
    recent_l1 = np.abs(tx[:, :, -24:, :] - qx[:, None, -24:, :]).mean(axis=(2, 3))
    mu_l1 = np.abs(tmu - qmu[:, None]).mean(axis=(2, 3))
    future_l1 = np.abs(ty - qy[:, None]).mean(axis=(2, 3))
    residual_l1 = np.abs(tr - qr[:, None]).mean(axis=(2, 3))

    x_mean_l1 = np.abs(tx.mean(axis=2) - qx[:, None].mean(axis=2)).mean(axis=2)
    x_std_l1 = np.abs(tx.std(axis=2) - qx[:, None].std(axis=2)).mean(axis=2)
    q_slope = qx[:, -1, :] - qx[:, 0, :]
    t_slope = tx[:, :, -1, :] - tx[:, :, 0, :]
    slope_l1 = np.abs(t_slope - q_slope[:, None]).mean(axis=2)

    q_fft = np.abs(np.fft.rfft(qx, axis=1))[:, 1:16, :]
    t_fft = np.abs(np.fft.rfft(tx, axis=2))[:, :, 1:16, :]
    fft_l1 = np.abs(t_fft - q_fft[:, None]).mean(axis=(2, 3)).astype(np.float32)

    corr_channels = select_corr_channels(qx.shape[-1], max_corr_channels)
    qx_corr = qx[:, :, corr_channels]
    tx_corr = tx[:, :, :, corr_channels]
    q_center = qx_corr - qx_corr.mean(axis=1, keepdims=True)
    t_center = tx_corr - tx_corr.mean(axis=2, keepdims=True)
    q_cov = np.einsum("nlc,nld->ncd", q_center, q_center) / max(qx.shape[1] - 1, 1)
    t_cov = np.einsum("nklc,nkld->nkcd", t_center, t_center) / max(tx.shape[2] - 1, 1)
    q_std = np.sqrt(np.maximum(np.diagonal(q_cov, axis1=1, axis2=2), 1e-6))
    t_std = np.sqrt(np.maximum(np.diagonal(t_cov, axis1=2, axis2=3), 1e-6))
    q_corr = q_cov / np.maximum(q_std[:, :, None] * q_std[:, None, :], 1e-6)
    t_corr = t_cov / np.maximum(t_std[:, :, :, None] * t_std[:, :, None, :], 1e-6)
    corr_l1 = np.abs(t_corr - q_corr[:, None]).mean(axis=(2, 3)).astype(np.float32)

    mu_mean_l1 = np.abs(tmu.mean(axis=2) - qmu[:, None].mean(axis=2)).mean(axis=2)
    mu_std_l1 = np.abs(tmu.std(axis=2) - qmu[:, None].std(axis=2)).mean(axis=2)
    residual_center = tr.mean(axis=1, keepdims=True)
    residual_disagreement = np.abs(tr - residual_center).mean(axis=(2, 3))

    ranks = np.arange(top_indices.shape[1], dtype=np.float32)[None, :]
    rank_norm = ranks / max(top_indices.shape[1] - 1, 1)
    rank_norm = np.repeat(rank_norm, top_indices.shape[0], axis=0)

    features = np.stack(
        [
            top_scores,
            rank_norm,
            x_l1,
            recent_l1,
            x_mean_l1,
            x_std_l1,
            slope_l1,
            fft_l1,
            corr_l1,
            mu_l1,
            mu_mean_l1,
            mu_std_l1,
            residual_disagreement,
        ],
        axis=-1,
    ).astype(np.float32)
    q_future = np.exp(-future_l1 / tau_future).astype(np.float32)
    q_residual = np.exp(-residual_l1 / tau_residual).astype(np.float32)

    return {
        "features": features,
        "q_future": q_future,
        "q_residual": q_residual,
        "future_l1": future_l1.astype(np.float32),
        "residual_l1": residual_l1.astype(np.float32),
        "retrieved_y": ty,
        "retrieved_residual": tr,
        "query_y": qy,
        "query_mu": qmu,
        "top_scores": top_scores,
    }


class ReliabilityGate(nn.Module):
    def __init__(self, in_dim=4, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def standardize_features(train_features, *others):
    mean = train_features.reshape(-1, train_features.shape[-1]).mean(axis=0, keepdims=True)
    std = train_features.reshape(-1, train_features.shape[-1]).std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-6)

    def transform(x):
        return ((x - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)).astype(np.float32)

    return (transform(train_features),) + tuple(transform(x) for x in others), mean, std




def pairwise_ranking_loss(pred, target, min_delta=0.02):
    pred_diff = pred[:, :, None, :] - pred[:, None, :, :]
    target_diff = target[:, :, None, :] - target[:, None, :, :]
    sign = torch.sign(target_diff)
    mask = torch.abs(target_diff) > min_delta
    loss = torch.nn.functional.softplus(-sign * pred_diff)
    return loss[mask].mean() if mask.any() else pred.new_tensor(0.0)

def train_model(train_pairs, val_pairs, args, device):
    (train_x, val_x), feat_mean, feat_std = standardize_features(
        train_pairs["features"], val_pairs["features"]
    )
    train_y = np.stack([train_pairs["q_future"], train_pairs["q_residual"]], axis=-1).astype(np.float32)
    val_y = np.stack([val_pairs["q_future"], val_pairs["q_residual"]], axis=-1).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    model = ReliabilityGate(in_dim=train_x.shape[-1], hidden=args.hidden).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    best = {"loss": float("inf"), "state": None}
    val_tensor_x = torch.from_numpy(val_x).to(device)
    val_tensor_y = torch.from_numpy(val_y).to(device)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            mse_loss = loss_fn(pred, yb)
            rank_loss = pairwise_ranking_loss(pred, yb, args.rank_min_delta)
            loss = mse_loss + args.rank_weight * rank_loss
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += float(loss.item()) * xb.shape[0]
            count += xb.shape[0]

        model.eval()
        with torch.no_grad():
            val_pred = model(val_tensor_x)
            val_mse = loss_fn(val_pred, val_tensor_y)
            val_rank = pairwise_ranking_loss(val_pred, val_tensor_y, args.rank_min_delta)
            val_loss = float((val_mse + args.rank_weight * val_rank).item())
        if val_loss < best["loss"]:
            best["loss"] = val_loss
            best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print("epoch {} train_loss {:.6f} val_loss {:.6f}".format(epoch + 1, total / count, val_loss), flush=True)

    model.load_state_dict(best["state"])
    return model, feat_mean, feat_std, best["loss"]


def predict(model, pairs, feat_mean, feat_std, device):
    features = ((pairs["features"] - feat_mean.reshape(1, 1, -1)) / feat_std.reshape(1, 1, -1)).astype(np.float32)
    model.eval()
    preds = []
    with torch.no_grad():
        flat = torch.from_numpy(features.reshape(-1, features.shape[-1])).to(device)
        for start in range(0, flat.shape[0], 65536):
            preds.append(model(flat[start:start + 65536]).cpu().numpy())
    pred = np.concatenate(preds, axis=0).reshape(features.shape[0], features.shape[1], 2)
    return pred


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def evaluate_split(name, pairs, pred_rel):
    flat_pred_future = pred_rel[:, :, 0].reshape(-1)
    flat_pred_residual = pred_rel[:, :, 1].reshape(-1)
    flat_q_future = pairs["q_future"].reshape(-1)
    flat_q_residual = pairs["q_residual"].reshape(-1)
    flat_sim = pairs["top_scores"].reshape(-1)

    future_spear = float(spearmanr(flat_pred_future, flat_q_future).statistic)
    residual_spear = float(spearmanr(flat_pred_residual, flat_q_residual).statistic)
    sim_future_spear = float(spearmanr(flat_sim, flat_q_future).statistic)
    sim_residual_spear = float(spearmanr(flat_sim, flat_q_residual).statistic)

    naive_residual = pairs["retrieved_residual"].mean(axis=1)
    residual_weights = softmax(pred_rel[:, :, 1])
    weighted_residual = (residual_weights[:, :, None, None] * pairs["retrieved_residual"]).sum(axis=1)
    base_mae, base_mse, *_ = metric(pairs["query_mu"], pairs["query_y"])
    naive_mae, naive_mse, *_ = metric(pairs["query_mu"] + naive_residual, pairs["query_y"])
    weighted_mae, weighted_mse, *_ = metric(pairs["query_mu"] + weighted_residual, pairs["query_y"])

    naive_future = pairs["retrieved_y"].mean(axis=1)
    future_weights = softmax(pred_rel[:, :, 0])
    weighted_future = (future_weights[:, :, None, None] * pairs["retrieved_y"]).sum(axis=1)
    naive_future_mae, naive_future_mse, *_ = metric(naive_future, pairs["query_y"])
    weighted_future_mae, weighted_future_mse, *_ = metric(weighted_future, pairs["query_y"])

    sim_top = np.zeros(len(pairs["query_y"]), dtype=np.int64)
    pred_future_top = pred_rel[:, :, 0].argmax(axis=1)
    pred_residual_top = pred_rel[:, :, 1].argmax(axis=1)

    return {
        "{}_future_spearman_pred_vs_label".format(name): future_spear,
        "{}_future_spearman_sim_vs_label".format(name): sim_future_spear,
        "{}_residual_spearman_pred_vs_label".format(name): residual_spear,
        "{}_residual_spearman_sim_vs_label".format(name): sim_residual_spear,
        "{}_base_mse".format(name): float(base_mse),
        "{}_base_mae".format(name): float(base_mae),
        "{}_naive_residual_mse".format(name): float(naive_mse),
        "{}_naive_residual_mae".format(name): float(naive_mae),
        "{}_weighted_residual_mse".format(name): float(weighted_mse),
        "{}_weighted_residual_mae".format(name): float(weighted_mae),
        "{}_naive_future_template_mse".format(name): float(naive_future_mse),
        "{}_naive_future_template_mae".format(name): float(naive_future_mae),
        "{}_weighted_future_template_mse".format(name): float(weighted_future_mse),
        "{}_weighted_future_template_mae".format(name): float(weighted_future_mae),
        "{}_top1_future_l1_by_similarity".format(name): float(pairs["future_l1"][np.arange(len(sim_top)), sim_top].mean()),
        "{}_top1_future_l1_by_gate".format(name): float(pairs["future_l1"][np.arange(len(sim_top)), pred_future_top].mean()),
        "{}_top1_residual_l1_by_similarity".format(name): float(pairs["residual_l1"][np.arange(len(sim_top)), sim_top].mean()),
        "{}_top1_residual_l1_by_gate".format(name): float(pairs["residual_l1"][np.arange(len(sim_top)), pred_residual_top].mean()),
    }


def prepare_pairs(args, train, split, split_name, max_queries, seed):
    train_feat, split_feat = flatten_standardize(train["x"], split["x"])
    train_feat = l2_normalize(train_feat)
    split_feat = l2_normalize(split_feat)

    query_indices = choose_indices(split["x"].shape[0], max_queries, seed)
    top_indices, top_scores = compute_topk(
        train_feat,
        split_feat[query_indices],
        args.top_k,
        args.chunk_size,
        query_indices=query_indices if split_name == "train" else None,
    )
    return build_pairs(
        train,
        split,
        query_indices,
        top_indices,
        top_scores,
        args.tau_future,
        args.tau_residual,
        getattr(args, "pair_corr_channels", 0),
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train R3D-Diff reliability gate.")
    parser.add_argument("--memory_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--max_train_queries", type=int, default=4096)
    parser.add_argument("--max_val_queries", type=int, default=2048)
    parser.add_argument("--max_test_queries", type=int, default=2048)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--tau_future", type=float, default=0.75)
    parser.add_argument("--tau_residual", type=float, default=0.5)
    parser.add_argument("--pair_corr_channels", type=int, default=0, help="use at most N channels for corr_l1 feature")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--rank_weight", type=float, default=0.1)
    parser.add_argument("--rank_min_delta", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", type=str, default="cpu")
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
    val_pred = predict(model, val_pairs, feat_mean, feat_std, device)
    test_pred = predict(model, test_pairs, feat_mean, feat_std, device)

    summary = {
        "version": "gate_v2_structural_features_rank_loss",
        "memory_dir": args.memory_dir,
        "top_k": args.top_k,
        "device": str(device),
        "feature_dim": int(train_pairs["features"].shape[-1]),
        "rank_weight": args.rank_weight,
        "rank_min_delta": args.rank_min_delta,
        "pair_corr_channels": args.pair_corr_channels,
        "best_val_loss": best_val_loss,
    }
    summary.update(evaluate_split("val", val_pairs, val_pred))
    summary.update(evaluate_split("test", test_pairs, test_pred))

    torch.save(
        {
            "model": model.state_dict(),
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "args": vars(args),
        },
        os.path.join(args.output_dir, "gate.pt"),
    )
    with open(os.path.join(args.output_dir, "gate_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "gate_metrics.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write("{}: {}\n".format(key, value))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
