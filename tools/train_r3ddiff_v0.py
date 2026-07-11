import argparse
import hashlib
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from tools.train_reliability_gate import build_pairs, choose_indices, compute_topk, load_split, l2_normalize, prepare_pairs, set_seed
from utils.metrics import metric


def slice_split_channels(split, max_channels=0):
    max_channels = int(max_channels or 0)
    if max_channels <= 0 or split["y"].shape[-1] <= max_channels:
        return split
    keep = slice(0, max_channels)
    out = {}
    for key in split.files:
        value = split[key]
        if key in {"x", "y", "mu", "residual"} and value.ndim == 3:
            out[key] = value[:, :, keep]
        else:
            out[key] = value
    return out


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-5, 0.999).float()


def extract(values, t, x):
    out = values.to(x.device)[t].float()
    return out.reshape(t.shape[0], *((1,) * (x.ndim - 1)))


def channel_mixed_noise_like(x, common_ratio=0.0):
    common_ratio = float(max(0.0, min(common_ratio, 1.0)))
    iid = torch.randn_like(x)
    if common_ratio <= 0:
        return iid
    common = torch.randn(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype).expand_as(x)
    return ((1.0 - common_ratio) ** 0.5) * iid + (common_ratio ** 0.5) * common


def softmax_np(x, temperature):
    x = x / max(temperature, 1e-6)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def build_retrieval_condition(
    pairs,
    prior_mode,
    softmax_temperature,
    shrink_alpha,
    prior_shrink_mode="global",
    prior_shrink_tau=0.5,
):
    residuals = pairs["retrieved_residual"].astype(np.float32)
    if prior_mode == "zero":
        weights = np.zeros(residuals.shape[:2], dtype=np.float32)
        prior = np.zeros_like(residuals[:, 0], dtype=np.float32)
        uncertainty = np.zeros_like(prior, dtype=np.float32)
        return prior, uncertainty, weights
    if prior_mode == "mean":
        weights = np.ones(residuals.shape[:2], dtype=np.float32) / residuals.shape[1]
    elif prior_mode == "similarity":
        weights = softmax_np(pairs["top_scores"].astype(np.float32), softmax_temperature).astype(np.float32)
    elif prior_mode == "oracle_gate":
        weights = softmax_np(-pairs["residual_l1"].astype(np.float32), softmax_temperature).astype(np.float32)
    else:
        raise ValueError("unknown prior_mode {}".format(prior_mode))

    raw_prior = np.einsum("bk,bkhc->bhc", weights, residuals).astype(np.float32)
    uncertainty = np.einsum("bk,bkhc->bhc", weights, np.abs(residuals - raw_prior[:, None])).astype(np.float32)
    if prior_shrink_mode == "global":
        reliability = np.ones((raw_prior.shape[0],), dtype=np.float32)
    elif prior_shrink_mode in {"uncertainty", "residual_consistency"}:
        query_uncertainty = uncertainty.mean(axis=(1, 2))
        reliability = np.exp(-query_uncertainty / max(float(prior_shrink_tau), 1e-6)).astype(np.float32)
    elif prior_shrink_mode == "element_uncertainty":
        reliability = np.exp(-uncertainty / max(float(prior_shrink_tau), 1e-6)).astype(np.float32)
    elif prior_shrink_mode == "similarity_entropy":
        entropy = -(weights * np.log(np.maximum(weights, 1e-12))).sum(axis=1)
        concentration = 1.0 - entropy / max(np.log(weights.shape[1]), 1e-6)
        reliability = np.clip(concentration, 0.0, 1.0).astype(np.float32)
    elif prior_shrink_mode == "adaptive":
        query_uncertainty = uncertainty.mean(axis=(1, 2))
        residual_reliability = np.exp(-query_uncertainty / max(float(prior_shrink_tau), 1e-6))
        entropy = -(weights * np.log(np.maximum(weights, 1e-12))).sum(axis=1)
        concentration = 1.0 - entropy / max(np.log(weights.shape[1]), 1e-6)
        concentration = np.clip(concentration, 0.0, 1.0)
        reliability = (residual_reliability * (0.25 + 0.75 * concentration)).astype(np.float32)
    elif prior_shrink_mode == "element_adaptive":
        element_reliability = np.exp(-uncertainty / max(float(prior_shrink_tau), 1e-6))
        entropy = -(weights * np.log(np.maximum(weights, 1e-12))).sum(axis=1)
        concentration = 1.0 - entropy / max(np.log(weights.shape[1]), 1e-6)
        concentration = np.clip(concentration, 0.0, 1.0)
        reliability = (element_reliability * (0.25 + 0.75 * concentration[:, None, None])).astype(np.float32)
    else:
        raise ValueError("unknown prior_shrink_mode {}".format(prior_shrink_mode))
    if reliability.ndim == 1:
        reliability = reliability[:, None, None]
    prior = (float(shrink_alpha) * reliability * raw_prior).astype(np.float32)
    return prior, uncertainty, weights


def pair_cache_key(args, split_name, max_queries, seed):
    payload = {
        "memory_dir": os.path.abspath(args.memory_dir),
        "split_name": split_name,
        "max_queries": int(max_queries),
        "seed": int(seed),
        "top_k": int(args.top_k),
        "chunk_size": int(args.chunk_size),
        "tau_future": float(args.tau_future),
        "tau_residual": float(args.tau_residual),
        "max_channels": int(args.max_channels or 0),
        "pair_corr_channels": int(args.pair_corr_channels or 0),
    }
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def build_train_feature_stats(train):
    train_flat = train["x"].reshape(train["x"].shape[0], -1).astype(np.float32)
    mean = train_flat.mean(axis=0, keepdims=True)
    std = np.maximum(train_flat.std(axis=0, keepdims=True), 1e-6)
    train_feat = l2_normalize((train_flat - mean) / std)
    return train_feat.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def transform_split_feature(split, mean, std):
    split_flat = split["x"].reshape(split["x"].shape[0], -1).astype(np.float32)
    return l2_normalize((split_flat - mean) / std).astype(np.float32)


def prepare_zero_pairs(args, split, max_queries, seed):
    query_indices = choose_indices(split["x"].shape[0], max_queries, seed)
    qy = split["y"][query_indices].astype(np.float32)
    qmu = split["mu"][query_indices].astype(np.float32)
    n_queries, pred_len, channels = qy.shape
    top_k = max(1, int(getattr(args, "top_k", 1)))
    return {
        "features": np.zeros((n_queries, top_k, 13), dtype=np.float32),
        "q_future": np.zeros((n_queries, top_k), dtype=np.float32),
        "q_residual": np.zeros((n_queries, top_k), dtype=np.float32),
        "future_l1": np.zeros((n_queries, top_k), dtype=np.float32),
        "residual_l1": np.zeros((n_queries, top_k), dtype=np.float32),
        "retrieved_y": np.zeros((n_queries, top_k, pred_len, channels), dtype=np.float32),
        "retrieved_residual": np.zeros((n_queries, top_k, pred_len, channels), dtype=np.float32),
        "query_y": qy,
        "query_mu": qmu,
        "top_scores": np.zeros((n_queries, top_k), dtype=np.float32),
    }


def prepare_pairs_from_features(args, train, split, split_name, max_queries, seed, train_feat, split_feat):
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


def prepare_pairs_cached(args, train, split, split_name, max_queries, seed, train_feat=None, split_feat=None):
    if getattr(args, "prior_mode", "") == "zero":
        return prepare_zero_pairs(args, split, max_queries, seed)

    cache_dir = getattr(args, "pair_cache_dir", "")
    if not cache_dir:
        if train_feat is None or split_feat is None:
            return prepare_pairs(args, train, split, split_name, max_queries, seed)
        return prepare_pairs_from_features(args, train, split, split_name, max_queries, seed, train_feat, split_feat)

    os.makedirs(cache_dir, exist_ok=True)
    key = pair_cache_key(args, split_name, max_queries, seed)
    path = os.path.join(cache_dir, "{}_{}.npz".format(split_name, key))
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as cached:
            pairs = {name: cached[name] for name in cached.files}
        print("loaded pair cache {}: {}".format(split_name, path), flush=True)
        return pairs

    if train_feat is None or split_feat is None:
        pairs = prepare_pairs(args, train, split, split_name, max_queries, seed)
    else:
        pairs = prepare_pairs_from_features(args, train, split, split_name, max_queries, seed, train_feat, split_feat)
    np.savez(path, **pairs)
    print("saved pair cache {}: {}".format(split_name, path), flush=True)
    return pairs


class TimestepEmbedder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -np.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.mlp(emb)


class R3DResidualDenoiser(nn.Module):
    def __init__(self, pred_len, channels, hidden=128, layers=3, heads=4, dropout=0.1, common_head_scale=0.0):
        super().__init__()
        self.pred_len = pred_len
        self.channels = channels
        self.common_head_scale = float(common_head_scale)
        self.input_proj = nn.Linear(channels * 4, hidden)
        self.time_embed = TimestepEmbedder(hidden)
        self.pos = nn.Parameter(torch.zeros(1, pred_len, hidden))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, channels))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        if self.common_head_scale > 0:
            self.common_out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
            nn.init.zeros_(self.common_out[-1].weight)
            nn.init.zeros_(self.common_out[-1].bias)
        else:
            self.common_out = None

    def forward(self, noisy_residual, t, mu, residual_prior, uncertainty):
        x = torch.cat([noisy_residual, mu, residual_prior, uncertainty], dim=-1)
        h = self.input_proj(x) + self.pos[:, : x.shape[1]] + self.time_embed(t)[:, None, :]
        h = self.blocks(h)
        out = self.out(h)
        if self.common_out is not None:
            out = out + self.common_head_scale * self.common_out(h).expand(-1, -1, self.channels)
        return out


class ResidualDiffusion(nn.Module):
    def __init__(
        self,
        denoiser,
        timesteps,
        diffusion_mode="ddpm",
        bridge_noise_scale=1.0,
        bridge_objective="delta",
    ):
        super().__init__()
        self.denoiser = denoiser
        self.timesteps = timesteps
        self.diffusion_mode = diffusion_mode
        self.bridge_noise_scale = bridge_noise_scale
        self.bridge_objective = bridge_objective
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1))
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance.clamp(min=1e-20))

    def q_sample(self, x0, t, noise):
        return extract(self.sqrt_alphas_cumprod, t, x0) * x0 + extract(
            self.sqrt_one_minus_alphas_cumprod, t, x0
        ) * noise

    def predict_start_from_noise(self, xt, t, noise):
        return extract(self.sqrt_recip_alphas_cumprod, t, xt) * xt - extract(
            self.sqrt_recipm1_alphas_cumprod, t, xt
        ) * noise

    def bridge_alpha(self, t, x):
        return (1.0 - extract(self.sqrt_alphas_cumprod, t, x)).clamp(0.0, 1.0)

    def bridge_sigma(self, t, x):
        return self.bridge_noise_scale * extract(self.sqrt_one_minus_alphas_cumprod, t, x)

    def q_bridge_sample(self, x0, prior, t, noise):
        alpha_t = self.bridge_alpha(t, x0)
        sigma_t = self.bridge_sigma(t, x0)
        return (1.0 - alpha_t) * x0 + alpha_t * prior + sigma_t * noise

    def predict_bridge_start_from_noise(self, xt, prior, t, noise):
        alpha_t = self.bridge_alpha(t, xt)
        sigma_t = self.bridge_sigma(t, xt)
        return (xt - alpha_t * prior - sigma_t * noise) / (1.0 - alpha_t).clamp(min=1e-3)

    def loss(self, residual, mu, residual_prior, uncertainty):
        bsz = residual.shape[0]
        t = torch.randint(0, self.timesteps, (bsz,), device=residual.device).long()
        noise = torch.randn_like(residual)
        if self.diffusion_mode == "bridge":
            noisy = self.q_bridge_sample(residual, residual_prior, t, noise)
            pred = self.denoiser(noisy, t, mu, residual_prior, uncertainty)
            if self.bridge_objective == "noise":
                return F.mse_loss(pred, noise)
            pred_residual = residual_prior + pred
            return F.mse_loss(pred_residual, residual)
        noisy = self.q_sample(residual, t, noise)
        pred_noise = self.denoiser(noisy, t, mu, residual_prior, uncertainty)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(
        self,
        shape,
        mu,
        residual_prior,
        uncertainty,
        sample_steps,
        eta,
        init_mode="prior",
        start_t=None,
        x0_clip=3.0,
        base_noise_scale=1.0,
        uncert_noise_scale=0.0,
        uncert_noise_power=1.0,
        common_noise_sample=0.0,
    ):
        device = mu.device
        bsz = shape[0]
        if start_t is None:
            start_t = self.timesteps - 1
        start_t = int(max(0, min(start_t, self.timesteps - 1)))
        uncertainty_scale = uncertainty.clamp(min=0.0)
        if float(uncert_noise_power) != 1.0:
            uncertainty_scale = uncertainty_scale.pow(float(uncert_noise_power))
        noise_scale = (base_noise_scale + uncert_noise_scale * uncertainty_scale).clamp(min=0.01, max=10.0)
        if init_mode == "prior":
            t0 = torch.full((bsz,), start_t, device=device, dtype=torch.long)
            init_noise = channel_mixed_noise_like(residual_prior, common_noise_sample) * noise_scale
            if self.diffusion_mode == "bridge":
                x = residual_prior + self.bridge_sigma(t0, residual_prior) * init_noise
            else:
                x = self.q_sample(residual_prior, t0, init_noise)
        elif init_mode == "noise":
            x = channel_mixed_noise_like(mu, common_noise_sample) * noise_scale
        else:
            raise ValueError("unknown init_mode {}".format(init_mode))
        times = torch.linspace(-1, start_t, steps=sample_steps + 1, device=device).long()
        pairs = list(zip(reversed(times[1:].tolist()), reversed(times[:-1].tolist())))
        for time, time_next in pairs:
            t = torch.full((bsz,), int(time), device=device, dtype=torch.long)
            pred = self.denoiser(x, t, mu, residual_prior, uncertainty)
            if self.diffusion_mode == "bridge":
                if self.bridge_objective == "noise":
                    x0 = self.predict_bridge_start_from_noise(x, residual_prior, t, pred).clamp(-x0_clip, x0_clip)
                else:
                    x0 = (residual_prior + pred).clamp(-x0_clip, x0_clip)
            else:
                pred_noise = pred
                x0 = self.predict_start_from_noise(x, t, pred_noise).clamp(-x0_clip, x0_clip)
            if time_next < 0:
                x = x0
                continue
            if self.diffusion_mode == "bridge":
                next_t = torch.full((bsz,), int(time_next), device=device, dtype=torch.long)
                alpha_next_b = self.bridge_alpha(next_t, x)
                sigma_next_b = self.bridge_sigma(next_t, x)
                x = (
                    (1.0 - alpha_next_b) * x0
                    + alpha_next_b * residual_prior
                    + eta * sigma_next_b * channel_mixed_noise_like(x, common_noise_sample) * noise_scale
                )
                continue
            alpha = self.alphas_cumprod[int(time)]
            alpha_next = self.alphas_cumprod[int(time_next)]
            sigma = eta * torch.sqrt((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha))
            c = torch.sqrt((1 - alpha_next - sigma ** 2).clamp(min=0.0))
            x = torch.sqrt(alpha_next) * x0 + c * pred_noise + sigma * channel_mixed_noise_like(x, common_noise_sample) * noise_scale
        return x


def sample_crps(samples, target):
    samples = samples.astype(np.float32)
    target = target.astype(np.float32)
    term1 = np.abs(samples - target[:, None]).mean()
    sorted_samples = np.sort(samples, axis=1)
    n = samples.shape[1]
    coef = (2 * np.arange(1, n + 1, dtype=np.float32) - n - 1).reshape(1, n, 1, 1)
    term2 = (coef * sorted_samples).sum(axis=1).mean() / (n * n)
    return float(term1 - term2)


def crps_sum(samples, target):
    return sample_crps(samples.sum(axis=-1, keepdims=True), target.sum(axis=-1, keepdims=True))


def quantile_loss(target, forecast, q):
    return 2.0 * np.sum(np.abs((forecast - target) * ((target <= forecast).astype(np.float32) - q)))


def d3u_quantile_crps(samples, target):
    samples = samples.astype(np.float32)
    target = target.astype(np.float32)
    denom = max(float(np.sum(np.abs(target))), 1e-8)
    score = 0.0
    for q in np.arange(0.05, 1.0, 0.05):
        q_pred = np.quantile(samples, q, axis=1)
        score += quantile_loss(target, q_pred, q) / denom
    return float(score / 19.0)


def d3u_quantile_crps_sum(samples, target):
    samples = samples.astype(np.float32).sum(axis=-1)
    target = target.astype(np.float32).sum(axis=-1)
    denom = max(float(np.sum(np.abs(target))), 1e-8)
    score = 0.0
    for q in np.arange(0.05, 1.0, 0.05):
        q_pred = np.quantile(samples, q, axis=1)
        score += quantile_loss(target, q_pred, q) / denom
    return float(score / 19.0)


def normalize_residual_values(values, mean, std):
    return ((values - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)).astype(np.float32)


def normalize_uncertainty(values, std):
    return (values / std.reshape(1, 1, -1)).astype(np.float32)


def enrich_uncertainty(uncertainty, joint_uncert_weight=0.0):
    if joint_uncert_weight <= 0:
        return uncertainty
    joint = uncertainty.mean(axis=-1, keepdims=True)
    return (uncertainty + joint_uncert_weight * joint).astype(np.float32)


def build_consistency_condition(pairs, residual_mean, residual_std, tau, temperature):
    residuals = pairs["retrieved_residual"].astype(np.float32)
    residual_l1 = pairs["residual_l1"].astype(np.float32)
    weights = softmax_np(-residual_l1, temperature).astype(np.float32)
    target = np.einsum("bk,bkhc->bhc", weights, residuals).astype(np.float32)
    reliability = np.exp(-residual_l1.min(axis=1) / max(tau, 1e-6)).astype(np.float32)
    return (
        normalize_residual_values(target, residual_mean, residual_std),
        reliability.reshape(-1, 1, 1).astype(np.float32),
    )


def make_tensor_dataset(pairs, prior, uncertainty, residual_mean, residual_std, joint_uncert_weight=0.0):
    residual = (pairs["query_y"] - pairs["query_mu"]).astype(np.float32)
    uncertainty = enrich_uncertainty(uncertainty, joint_uncert_weight)
    return TensorDataset(
        torch.from_numpy(pairs["query_y"].astype(np.float32)),
        torch.from_numpy(pairs["query_mu"].astype(np.float32)),
        torch.from_numpy(normalize_residual_values(residual, residual_mean, residual_std)),
        torch.from_numpy(normalize_residual_values(prior, residual_mean, residual_std)),
        torch.from_numpy(normalize_uncertainty(uncertainty, residual_std)),
    )


def make_train_tensor_dataset(pairs, prior, uncertainty, residual_mean, residual_std, args):
    base = make_tensor_dataset(
        pairs, prior, uncertainty, residual_mean, residual_std, args.joint_uncert_weight
    ).tensors
    consistency_target, consistency_weight = build_consistency_condition(
        pairs,
        residual_mean,
        residual_std,
        args.consistency_tau,
        args.consistency_temperature,
    )
    return TensorDataset(
        *base,
        torch.from_numpy(consistency_target),
        torch.from_numpy(consistency_weight),
    )


def diffusion_step_loss(model, residual, mu, rprior, uncert, args, t=None):
    bsz = residual.shape[0]
    if t is None:
        t = torch.randint(0, model.timesteps, (bsz,), device=residual.device).long()
    noise = channel_mixed_noise_like(residual, args.common_noise_train)

    if model.diffusion_mode == "bridge":
        noisy = model.q_bridge_sample(residual, rprior, t, noise)
        pred = model.denoiser(noisy, t, mu, rprior, uncert)
        if model.bridge_objective == "noise":
            diffusion_loss = F.mse_loss(pred, noise)
            pred_residual = model.predict_bridge_start_from_noise(noisy, rprior, t, pred)
        else:
            pred_residual = rprior + pred
            diffusion_loss = F.mse_loss(pred_residual, residual)
    else:
        noisy = model.q_sample(residual, t, noise)
        pred = model.denoiser(noisy, t, mu, rprior, uncert)
        diffusion_loss = F.mse_loss(pred, noise)
        pred_residual = model.predict_start_from_noise(noisy, t, pred)
    return diffusion_loss, pred_residual


def diffusion_training_loss(model, residual, mu, rprior, uncert, consistency_target, consistency_weight, args):
    bsz = residual.shape[0]
    diffusion_loss, pred_residual = diffusion_step_loss(model, residual, mu, rprior, uncert, args)
    regularizer = residual.new_tensor(0.0)

    if args.x0_loss_weight > 0:
        regularizer = regularizer + args.x0_loss_weight * F.smooth_l1_loss(pred_residual, residual)

    if args.low_t_loss_weight > 0:
        low_t_max = min(max(int(args.low_t_max), 1), model.timesteps)
        low_t = torch.randint(0, low_t_max, (bsz,), device=residual.device).long()
        low_diffusion_loss, low_pred_residual = diffusion_step_loss(
            model, residual, mu, rprior, uncert, args, t=low_t
        )
        regularizer = regularizer + args.low_t_loss_weight * low_diffusion_loss
        if args.low_t_x0_weight > 0:
            regularizer = regularizer + args.low_t_x0_weight * F.smooth_l1_loss(low_pred_residual, residual)

    if args.consistency_weight <= 0:
        loss = diffusion_loss + regularizer
        return loss, diffusion_loss.detach(), regularizer.detach()

    weight = consistency_weight.clamp(min=args.consistency_min_weight, max=1.0)
    consistency = F.smooth_l1_loss(pred_residual, consistency_target, reduction="none").mean(dim=(1, 2))
    consistency = (consistency * weight.reshape(-1)).mean()
    regularizer = regularizer + args.consistency_weight * consistency
    loss = diffusion_loss + regularizer
    return loss, diffusion_loss.detach(), regularizer.detach()


def evaluate(model, pairs, prior, uncertainty, residual_mean, residual_std, args, device, name):
    ds = make_tensor_dataset(
        pairs,
        prior,
        uncertainty,
        residual_mean,
        residual_std,
        getattr(args, "joint_uncert_weight", 0.0),
    )
    loader = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False)
    all_samples = []
    all_y = []
    all_mu = []
    model.eval()
    with torch.no_grad():
        for y, mu, residual, rprior, uncert in loader:
            y = y.to(device)
            mu = mu.to(device)
            rprior = rprior.to(device)
            uncert = uncert.to(device)
            residual_samples = []
            mean_t = torch.from_numpy(residual_mean.reshape(1, 1, -1)).to(device)
            std_t = torch.from_numpy(residual_std.reshape(1, 1, -1)).to(device)
            for _ in range(args.num_samples):
                r_norm = model.sample(
                    residual.shape,
                    mu,
                    rprior,
                    uncert,
                    args.sample_steps,
                    args.eta,
                    init_mode=args.init_mode,
                    start_t=args.start_t,
                    x0_clip=args.x0_clip,
                    base_noise_scale=args.base_noise_scale,
                    uncert_noise_scale=args.uncert_noise_scale,
                    uncert_noise_power=getattr(args, "uncert_noise_power", 1.0),
                    common_noise_sample=args.common_noise_sample,
                )
                residual_samples.append(r_norm * std_t + mean_t)
            residual_samples = torch.stack(residual_samples, dim=1)
            if getattr(args, "center_samples", "none") == "prior":
                prior_center = rprior * std_t + mean_t
                residual_samples = residual_samples - residual_samples.mean(dim=1, keepdim=True) + prior_center[:, None]
            elif getattr(args, "center_samples", "none") == "zero":
                zero_center = mean_t.expand_as(residual_samples[:, 0])
                residual_samples = residual_samples - residual_samples.mean(dim=1, keepdim=True) + zero_center[:, None]
            batch_samples = mu[:, None] + residual_samples
            all_samples.append(batch_samples.cpu().numpy())
            all_y.append(y.cpu().numpy())
            all_mu.append(mu.cpu().numpy())
    samples = np.concatenate(all_samples, axis=0)
    y = np.concatenate(all_y, axis=0)
    mu = np.concatenate(all_mu, axis=0)
    mean_pred = samples.mean(axis=1)
    mae, mse, rmse, mape, mspe = metric(mean_pred, y)
    sample_se = ((samples - y[:, None]) ** 2).mean(axis=(2, 3))
    sample_ae = np.abs(samples - y[:, None]).mean(axis=(2, 3))
    top_k = min(3, samples.shape[1])
    topk_idx = np.argpartition(sample_se, kth=top_k - 1, axis=1)[:, :top_k]
    top3_mse = float(np.take_along_axis(sample_se, topk_idx, axis=1).min(axis=1).mean())
    top3_mae = float(np.take_along_axis(sample_ae, topk_idx, axis=1).min(axis=1).mean())
    base_mae, base_mse, *_ = metric(mu, y)
    q_low = np.quantile(samples, 0.05, axis=1)
    q_high = np.quantile(samples, 0.95, axis=1)
    picp = float(((y >= q_low) & (y <= q_high)).mean())
    return {
        "{}_base_mse".format(name): float(base_mse),
        "{}_base_mae".format(name): float(base_mae),
        "{}_sample_mean_mse".format(name): float(mse),
        "{}_sample_mean_mae".format(name): float(mae),
        "{}_sample_mean_rmse".format(name): float(rmse),
        "{}_top3_mse".format(name): top3_mse,
        "{}_top3_mae".format(name): top3_mae,
        "{}_crps_sample".format(name): sample_crps(samples, y),
        "{}_crps_sum_sample".format(name): crps_sum(samples, y),
        "{}_crps_quantile_d3u".format(name): d3u_quantile_crps(samples, y),
        "{}_crps_sum_quantile_d3u".format(name): d3u_quantile_crps_sum(samples, y),
        "{}_picp90".format(name): picp,
        "{}_sample_std_mean".format(name): float(samples.std(axis=1).mean()),
    }


def train(args):
    set_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no available NVIDIA GPU was detected; refusing CPU fallback.")
    device = torch.device(args.device)

    train_split = slice_split_channels(load_split(args.memory_dir, "train"), args.max_channels)
    val_split = slice_split_channels(load_split(args.memory_dir, "val"), args.max_channels)
    test_split = slice_split_channels(load_split(args.memory_dir, "test"), args.max_channels)
    if args.prior_mode == "zero":
        train_pairs = prepare_pairs_cached(args, train_split, train_split, "train", args.max_train_queries, args.seed)
        val_pairs = prepare_pairs_cached(args, train_split, val_split, "val", args.max_val_queries, args.seed + 1)
        test_pairs = prepare_pairs_cached(args, train_split, test_split, "test", args.max_test_queries, args.seed + 2)
    else:
        train_feat, feat_mean, feat_std = build_train_feature_stats(train_split)
        val_feat = transform_split_feature(val_split, feat_mean, feat_std)
        test_feat = transform_split_feature(test_split, feat_mean, feat_std)
        train_pairs = prepare_pairs_cached(
            args, train_split, train_split, "train", args.max_train_queries, args.seed, train_feat, train_feat
        )
        val_pairs = prepare_pairs_cached(
            args, train_split, val_split, "val", args.max_val_queries, args.seed + 1, train_feat, val_feat
        )
        test_pairs = prepare_pairs_cached(
            args, train_split, test_split, "test", args.max_test_queries, args.seed + 2, train_feat, test_feat
        )

    train_prior, train_uncert, _ = build_retrieval_condition(
        train_pairs,
        args.prior_mode,
        args.softmax_temperature,
        args.shrink_alpha,
        args.prior_shrink_mode,
        args.prior_shrink_tau,
    )
    val_prior, val_uncert, _ = build_retrieval_condition(
        val_pairs,
        args.prior_mode,
        args.softmax_temperature,
        args.shrink_alpha,
        args.prior_shrink_mode,
        args.prior_shrink_tau,
    )
    test_prior, test_uncert, _ = build_retrieval_condition(
        test_pairs,
        args.prior_mode,
        args.softmax_temperature,
        args.shrink_alpha,
        args.prior_shrink_mode,
        args.prior_shrink_tau,
    )
    train_residual = (train_pairs["query_y"] - train_pairs["query_mu"]).astype(np.float32)
    residual_mean = train_residual.mean(axis=(0, 1)).astype(np.float32)
    residual_std = np.maximum(train_residual.std(axis=(0, 1)).astype(np.float32), 1e-4)

    pred_len = train_pairs["query_y"].shape[1]
    channels = train_pairs["query_y"].shape[2]
    denoiser = R3DResidualDenoiser(
        pred_len=pred_len,
        channels=channels,
        hidden=args.hidden,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        common_head_scale=args.common_head_scale,
    )
    model = ResidualDiffusion(
        denoiser,
        args.diffusion_steps,
        diffusion_mode=args.diffusion_mode,
        bridge_noise_scale=args.bridge_noise_scale,
        bridge_objective=args.bridge_objective,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_loader = DataLoader(
        make_train_tensor_dataset(train_pairs, train_prior, train_uncert, residual_mean, residual_std, args),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        make_train_tensor_dataset(val_pairs, val_prior, val_uncert, residual_mean, residual_std, args),
        batch_size=args.batch_size,
        shuffle=False,
    )
    best = {"val": float("inf"), "state": None, "epoch": 0}
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        total_diff = 0.0
        total_cons = 0.0
        count = 0
        for _, mu, residual, rprior, uncert, consistency_target, consistency_weight in train_loader:
            mu = mu.to(device)
            residual = residual.to(device)
            rprior = rprior.to(device)
            uncert = uncert.to(device)
            consistency_target = consistency_target.to(device)
            consistency_weight = consistency_weight.to(device)
            loss, diff_loss, cons_loss = diffusion_training_loss(
                model, residual, mu, rprior, uncert, consistency_target, consistency_weight, args
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total += float(loss.item()) * residual.shape[0]
            total_diff += float(diff_loss.item()) * residual.shape[0]
            total_cons += float(cons_loss.item()) * residual.shape[0]
            count += residual.shape[0]

        model.eval()
        val_total = 0.0
        val_diff_total = 0.0
        val_cons_total = 0.0
        val_count = 0
        with torch.no_grad():
            for _, mu, residual, rprior, uncert, consistency_target, consistency_weight in val_loader:
                mu = mu.to(device)
                residual = residual.to(device)
                rprior = rprior.to(device)
                uncert = uncert.to(device)
                consistency_target = consistency_target.to(device)
                consistency_weight = consistency_weight.to(device)
                loss, diff_loss, cons_loss = diffusion_training_loss(
                    model, residual, mu, rprior, uncert, consistency_target, consistency_weight, args
                )
                val_total += float(loss.item()) * residual.shape[0]
                val_diff_total += float(diff_loss.item()) * residual.shape[0]
                val_cons_total += float(cons_loss.item()) * residual.shape[0]
                val_count += residual.shape[0]
        train_loss = total / max(count, 1)
        val_loss = val_total / max(val_count, 1)
        if val_loss < best["val"]:
            best = {
                "val": val_loss,
                "epoch": epoch + 1,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
        print(
            "epoch {} train_loss {:.6f} diff {:.6f} cons {:.6f} val_loss {:.6f} val_diff {:.6f} val_cons {:.6f}".format(
                epoch + 1,
                train_loss,
                total_diff / max(count, 1),
                total_cons / max(count, 1),
                val_loss,
                val_diff_total / max(val_count, 1),
                val_cons_total / max(val_count, 1),
            ),
            flush=True,
        )

    model.load_state_dict(best["state"])
    summary = {
        "version": "r3ddiff_v0_residual_ddpm_retrieval_condition",
        "memory_dir": args.memory_dir,
        "device": str(device),
        "prior_mode": args.prior_mode,
        "shrink_alpha": args.shrink_alpha,
        "prior_shrink_mode": args.prior_shrink_mode,
        "prior_shrink_tau": args.prior_shrink_tau,
        "softmax_temperature": args.softmax_temperature,
        "top_k": args.top_k,
        "max_channels": args.max_channels,
        "pair_corr_channels": args.pair_corr_channels,
        "diffusion_steps": args.diffusion_steps,
        "diffusion_mode": args.diffusion_mode,
        "bridge_noise_scale": args.bridge_noise_scale,
        "bridge_objective": args.bridge_objective,
        "sample_steps": args.sample_steps,
        "num_samples": args.num_samples,
        "eta": args.eta,
        "init_mode": args.init_mode,
        "start_t": args.start_t,
        "x0_clip": args.x0_clip,
        "base_noise_scale": args.base_noise_scale,
        "uncert_noise_scale": args.uncert_noise_scale,
        "uncert_noise_power": args.uncert_noise_power,
        "common_noise_train": args.common_noise_train,
        "common_noise_sample": args.common_noise_sample,
        "joint_uncert_weight": args.joint_uncert_weight,
        "common_head_scale": args.common_head_scale,
        "center_samples": args.center_samples,
        "consistency_weight": args.consistency_weight,
        "consistency_tau": args.consistency_tau,
        "consistency_temperature": args.consistency_temperature,
        "consistency_min_weight": args.consistency_min_weight,
        "x0_loss_weight": args.x0_loss_weight,
        "low_t_loss_weight": args.low_t_loss_weight,
        "low_t_x0_weight": args.low_t_x0_weight,
        "low_t_max": args.low_t_max,
        "best_epoch": best["epoch"],
        "best_val_loss": best["val"],
        "residual_mean_abs": float(np.abs(residual_mean).mean()),
        "residual_std_mean": float(residual_std.mean()),
    }
    summary.update(evaluate(model, val_pairs, val_prior, val_uncert, residual_mean, residual_std, args, device, "val"))
    summary.update(evaluate(model, test_pairs, test_prior, test_uncert, residual_mean, residual_std, args, device, "test"))

    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "summary": summary,
            "residual_mean": residual_mean,
            "residual_std": residual_std,
        },
        os.path.join(args.output_dir, "r3ddiff_v0.pt"),
    )
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write("{}: {}\n".format(key, value))
    print(json.dumps(summary, indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train R3D-Diff v0 with residual diffusion and retrieval condition.")
    parser.add_argument("--memory_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--prior_mode", choices=["zero", "mean", "similarity", "oracle_gate"], default="similarity")
    parser.add_argument("--softmax_temperature", type=float, default=0.15)
    parser.add_argument("--shrink_alpha", type=float, default=0.1)
    parser.add_argument(
        "--prior_shrink_mode",
        choices=[
            "global",
            "uncertainty",
            "residual_consistency",
            "element_uncertainty",
            "similarity_entropy",
            "adaptive",
            "element_adaptive",
        ],
        default="global",
    )
    parser.add_argument("--prior_shrink_tau", type=float, default=0.5)
    parser.add_argument("--max_train_queries", type=int, default=8192)
    parser.add_argument("--max_val_queries", type=int, default=2048)
    parser.add_argument("--max_test_queries", type=int, default=2048)
    parser.add_argument("--max_channels", type=int, default=0, help="diagnostic: use only the first N channels")
    parser.add_argument("--pair_corr_channels", type=int, default=0, help="use at most N channels for retrieval corr_l1")
    parser.add_argument("--pair_cache_dir", default="", help="optional directory for cached retrieval pairs")
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--tau_future", type=float, default=0.75)
    parser.add_argument("--tau_residual", type=float, default=0.5)
    parser.add_argument("--diffusion_steps", type=int, default=50)
    parser.add_argument("--diffusion_mode", choices=["ddpm", "bridge"], default="ddpm")
    parser.add_argument("--bridge_noise_scale", type=float, default=1.0)
    parser.add_argument("--bridge_objective", choices=["delta", "noise"], default="delta")
    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--init_mode", choices=["prior", "noise"], default="prior")
    parser.add_argument("--start_t", type=int, default=49)
    parser.add_argument("--x0_clip", type=float, default=3.0)
    parser.add_argument("--base_noise_scale", type=float, default=1.0)
    parser.add_argument("--uncert_noise_scale", type=float, default=0.0)
    parser.add_argument("--uncert_noise_power", type=float, default=1.0)
    parser.add_argument("--common_noise_train", type=float, default=0.0)
    parser.add_argument("--common_noise_sample", type=float, default=0.0)
    parser.add_argument("--joint_uncert_weight", type=float, default=0.0)
    parser.add_argument("--common_head_scale", type=float, default=0.0)
    parser.add_argument("--center_samples", choices=["none", "prior", "zero"], default="none")
    parser.add_argument("--consistency_weight", type=float, default=0.0)
    parser.add_argument("--consistency_tau", type=float, default=0.5)
    parser.add_argument("--consistency_temperature", type=float, default=0.1)
    parser.add_argument("--consistency_min_weight", type=float, default=0.0)
    parser.add_argument("--x0_loss_weight", type=float, default=0.0)
    parser.add_argument("--low_t_loss_weight", type=float, default=0.0)
    parser.add_argument("--low_t_x0_weight", type=float, default=0.0)
    parser.add_argument("--low_t_max", type=int, default=10)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
