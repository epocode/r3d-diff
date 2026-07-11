import argparse
import json
import os
import sys
from argparse import Namespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.sweep_r3ddiff_sampling import load_model
from tools.train_reliability_gate import load_split, prepare_pairs, set_seed
from tools.train_r3ddiff_v0 import (
    build_retrieval_condition,
    make_tensor_dataset,
    metric,
    sample_crps,
    crps_sum,
    d3u_quantile_crps,
    d3u_quantile_crps_sum,
)


def farthest_first_modes(samples, k):
    # samples: [N, D]. Return centers [k, D] and labels [N].
    n = samples.shape[0]
    first = samples.mean(axis=0, keepdims=True)
    distances = ((samples - first) ** 2).mean(axis=1)
    centers = [samples[int(distances.argmin())]]
    for _ in range(1, k):
        dist_to_centers = np.stack([((samples - c) ** 2).mean(axis=1) for c in centers], axis=1)
        min_dist = dist_to_centers.min(axis=1)
        centers.append(samples[int(min_dist.argmax())])
    centers = np.stack(centers, axis=0)
    for _ in range(8):
        dist = np.stack([((samples - c) ** 2).mean(axis=1) for c in centers], axis=1)
        labels = dist.argmin(axis=1)
        new_centers = []
        for i in range(k):
            mask = labels == i
            if mask.any():
                new_centers.append(samples[mask].mean(axis=0))
            else:
                new_centers.append(centers[i])
        new_centers = np.stack(new_centers, axis=0)
        if np.allclose(new_centers, centers):
            centers = new_centers
            break
        centers = new_centers
    dist = np.stack([((samples - c) ** 2).mean(axis=1) for c in centers], axis=1)
    labels = dist.argmin(axis=1)
    return centers, labels


def extract_modes(batch_samples, k):
    # batch_samples: [B, N, H, C]
    bsz, num_samples, horizon, channels = batch_samples.shape
    modes = np.empty((bsz, k, horizon, channels), dtype=np.float32)
    probs = np.empty((bsz, k), dtype=np.float32)
    flat = batch_samples.reshape(bsz, num_samples, -1)
    for b in range(bsz):
        centers, labels = farthest_first_modes(flat[b], k)
        counts = np.bincount(labels, minlength=k).astype(np.float32)
        order = np.argsort(-counts)
        modes[b] = centers[order].reshape(k, horizon, channels)
        probs[b] = counts[order] / max(float(num_samples), 1.0)
    return modes, probs


def evaluate_modes(samples, modes, probs, target, mu):
    sample_mean = samples.mean(axis=1)
    mode_mean = (probs[:, :, None, None] * modes).sum(axis=1)
    sample_mae, sample_mse, *_ = metric(sample_mean, target)
    mode_mae, mode_mse, *_ = metric(mode_mean, target)
    base_mae, base_mse, *_ = metric(mu, target)

    mode_se = ((modes - target[:, None]) ** 2).mean(axis=(2, 3))
    mode_ae = np.abs(modes - target[:, None]).mean(axis=(2, 3))
    top3_mse = float(mode_se.min(axis=1).mean())
    top3_mae = float(mode_ae.min(axis=1).mean())
    top1_mse = float(mode_se[:, 0].mean())
    top1_mae = float(mode_ae[:, 0].mean())

    return {
        "base_mse": float(base_mse),
        "base_mae": float(base_mae),
        "sample_mean_mse": float(sample_mse),
        "sample_mean_mae": float(sample_mae),
        "mode_mean_mse": float(mode_mse),
        "mode_mean_mae": float(mode_mae),
        "mode_top1_mse": top1_mse,
        "mode_top1_mae": top1_mae,
        "mode_top3_mse": top3_mse,
        "mode_top3_mae": top3_mae,
        "sample_crps": sample_crps(samples, target),
        "sample_crps_sum": crps_sum(samples, target),
        "sample_crps_quantile_d3u": d3u_quantile_crps(samples, target),
        "sample_crps_sum_quantile_d3u": d3u_quantile_crps_sum(samples, target),
        "mode_prob_entropy": float((-(probs * np.log(np.maximum(probs, 1e-8))).sum(axis=1)).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate R3D-Diff samples with Top-K mode extraction.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--max_queries", type=int, default=2048)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--mode_k", type=int, default=3)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--init_mode", choices=["prior", "noise"], default="prior")
    parser.add_argument("--start_t", type=int, default=30)
    parser.add_argument("--x0_clip", type=float, default=3.0)
    parser.add_argument("--base_noise_scale", type=float, default=1.0)
    parser.add_argument("--uncert_noise_scale", type=float, default=3.0)
    parser.add_argument("--common_noise_sample", type=float, default=0.0)
    parser.add_argument("--joint_uncert_weight", type=float, default=None)
    parser.add_argument("--center_samples", choices=["none", "prior", "zero"], default="prior")
    parser.add_argument("--prior_mode", default="")
    parser.add_argument("--shrink_alpha", type=float, default=None)
    parser.add_argument("--softmax_temperature", type=float, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--chunk_samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model, saved, residual_mean, residual_std = load_model(args.checkpoint, device)
    saved.top_k = args.top_k

    train = load_split(saved.memory_dir, "train")
    split = load_split(saved.memory_dir, args.split)
    pairs = prepare_pairs(saved, train, split, args.split, args.max_queries, args.seed + 2)
    prior_mode = args.prior_mode or saved.prior_mode
    shrink_alpha = saved.shrink_alpha if args.shrink_alpha is None else args.shrink_alpha
    temperature = saved.softmax_temperature if args.softmax_temperature is None else args.softmax_temperature
    prior, uncert, _ = build_retrieval_condition(pairs, prior_mode, temperature, shrink_alpha)

    joint_uncert_weight = (
        getattr(saved, "joint_uncert_weight", 0.0) if args.joint_uncert_weight is None else args.joint_uncert_weight
    )
    ds = make_tensor_dataset(pairs, prior, uncert, residual_mean, residual_std, joint_uncert_weight)
    loader = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False)
    eval_args = Namespace(
        sample_steps=args.sample_steps,
        eta=args.eta,
        init_mode=args.init_mode,
        start_t=args.start_t,
        x0_clip=args.x0_clip,
        base_noise_scale=args.base_noise_scale,
        uncert_noise_scale=args.uncert_noise_scale,
        common_noise_sample=args.common_noise_sample,
        center_samples=args.center_samples,
    )
    mean_t = torch.from_numpy(residual_mean.reshape(1, 1, -1)).to(device)
    std_t = torch.from_numpy(residual_std.reshape(1, 1, -1)).to(device)

    all_samples = []
    all_modes = []
    all_probs = []
    all_target = []
    all_mu = []
    model.eval()
    with torch.no_grad():
        for y, mu, residual, rprior, u in loader:
            y = y.to(device)
            mu = mu.to(device)
            rprior = rprior.to(device)
            u = u.to(device)
            residual_samples = []
            for start in range(0, args.num_samples, args.chunk_samples):
                current = min(args.chunk_samples, args.num_samples - start)
                for _ in range(current):
                    r_norm = model.sample(
                        residual.shape,
                        mu,
                        rprior,
                        u,
                        eval_args.sample_steps,
                        eval_args.eta,
                        init_mode=eval_args.init_mode,
                        start_t=eval_args.start_t,
                        x0_clip=eval_args.x0_clip,
                        base_noise_scale=eval_args.base_noise_scale,
                        uncert_noise_scale=eval_args.uncert_noise_scale,
                        common_noise_sample=eval_args.common_noise_sample,
                    )
                    residual_samples.append(r_norm * std_t + mean_t)
            residual_samples = torch.stack(residual_samples, dim=1)
            if args.center_samples == "prior":
                prior_center = rprior * std_t + mean_t
                residual_samples = residual_samples - residual_samples.mean(dim=1, keepdim=True) + prior_center[:, None]
            elif args.center_samples == "zero":
                zero_center = mean_t.expand_as(residual_samples[:, 0])
                residual_samples = residual_samples - residual_samples.mean(dim=1, keepdim=True) + zero_center[:, None]
            batch_samples = (mu[:, None] + residual_samples).cpu().numpy()
            modes, probs = extract_modes(batch_samples, args.mode_k)
            all_samples.append(batch_samples)
            all_modes.append(modes)
            all_probs.append(probs)
            all_target.append(y.cpu().numpy())
            all_mu.append(mu.cpu().numpy())

    samples = np.concatenate(all_samples, axis=0)
    modes = np.concatenate(all_modes, axis=0)
    probs = np.concatenate(all_probs, axis=0)
    target = np.concatenate(all_target, axis=0)
    mu = np.concatenate(all_mu, axis=0)
    summary = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "num_queries": int(target.shape[0]),
        "num_samples": args.num_samples,
        "mode_k": args.mode_k,
        "prior_mode": prior_mode,
        "shrink_alpha": float(shrink_alpha),
        "softmax_temperature": float(temperature),
        "start_t": args.start_t,
        "base_noise_scale": args.base_noise_scale,
        "uncert_noise_scale": args.uncert_noise_scale,
        "common_noise_sample": args.common_noise_sample,
        "joint_uncert_weight": float(joint_uncert_weight),
        "center_samples": args.center_samples,
    }
    summary.update(evaluate_modes(samples, modes, probs, target, mu))
    with open(os.path.join(args.output_dir, "mode_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "mode_metrics.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write("{}: {}\n".format(key, value))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
