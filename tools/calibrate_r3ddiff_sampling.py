import argparse
import hashlib
import json
import os
import sys
import zipfile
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
    crps_sum,
    d3u_quantile_crps,
    d3u_quantile_crps_sum,
    make_tensor_dataset,
    metric,
    prepare_zero_pairs,
    sample_crps,
    slice_split_channels,
)


def retrieval_residual_bank(pairs, weights, bank_scale, num_samples, seed):
    rng = np.random.default_rng(seed)
    retrieved = (bank_scale * pairs["retrieved_residual"].astype(np.float32))
    if np.all(weights == 0):
        return np.zeros((retrieved.shape[0], num_samples, retrieved.shape[2], retrieved.shape[3]), dtype=np.float32)
    prior = np.einsum("bk,bkhc->bhc", weights.astype(np.float32), retrieved).astype(np.float32)
    probs = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    indices = np.empty((retrieved.shape[0], num_samples), dtype=np.int64)
    for row in range(retrieved.shape[0]):
        indices[row] = rng.choice(retrieved.shape[1], size=num_samples, replace=True, p=probs[row])
    sampled = retrieved[np.arange(retrieved.shape[0])[:, None], indices]
    return (sampled - prior[:, None]).astype(np.float32)


def sample_part_dir(args, split_name):
    root = getattr(args, "sample_part_cache_dir", "")
    if not root:
        return ""
    return os.path.join(root, "{}_sample_parts".format(split_name))


def sample_cache_root(args):
    return getattr(args, "sample_part_cache_dir", "")


def pair_cache_path(args, saved, split_name, seed):
    root = sample_cache_root(args)
    if not root:
        return ""
    top_k = int(getattr(saved, "top_k", getattr(args, "top_k", 0)))
    max_channels = int(getattr(saved, "max_channels", 0) or 0)
    name = "{}_pairs_mq{}_seed{}_topk{}_mc{}.npz".format(
        split_name,
        int(args.max_queries),
        int(seed),
        top_k,
        max_channels,
    )
    return os.path.join(root, name)


PAIR_CACHE_IDENTITY_VERSION = 1


def archive_directory_identity(path):
    stat = os.stat(path)
    with zipfile.ZipFile(path) as archive:
        entries = [
            (item.filename, int(item.CRC), int(item.file_size), int(item.compress_size))
            for item in archive.infolist()
        ]
    value = {"entries": entries, "size": int(stat.st_size)}
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pair_cache_identity(args, saved, split_name, seed):
    memory_dir = os.path.realpath(saved.memory_dir)
    setting_path = os.path.join(memory_dir, "setting.txt")
    if not os.path.isfile(setting_path):
        raise RuntimeError("memory setting file is missing: {}".format(setting_path))
    archive_identities = {}
    for archive_split in sorted({"train", split_name}):
        archive_path = os.path.join(memory_dir, "{}.npz".format(archive_split))
        archive_identities[archive_split] = archive_directory_identity(archive_path)
    value = {
        "identity_version": PAIR_CACHE_IDENTITY_VERSION,
        "memory_dir": memory_dir,
        "memory_setting_sha256": file_sha256(setting_path),
        "archive_identities": archive_identities,
        "split_name": split_name,
        "seed": int(seed),
        "max_queries": int(args.max_queries),
        "top_k": int(getattr(saved, "top_k", getattr(args, "top_k", 0))),
        "max_channels": int(getattr(saved, "max_channels", 0) or 0),
        "pair_corr_channels": int(getattr(saved, "pair_corr_channels", 0) or 0),
        "prior_mode": str(getattr(args, "prior_mode", "") or getattr(saved, "prior_mode", "")),
        "tau_future": float(getattr(saved, "tau_future", 0.75)),
        "tau_residual": float(getattr(saved, "tau_residual", 0.5)),
    }
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def validate_pair_cache_identity(pairs, expected_identity, path):
    required = {"pair_cache_identity_version", "pair_cache_identity"}
    missing = required - set(pairs)
    if missing:
        raise RuntimeError("existing pair cache {} is missing {}".format(path, sorted(missing)))
    version = int(scalar_value(pairs, "pair_cache_identity_version", -1))
    identity = str(scalar_value(pairs, "pair_cache_identity", ""))
    if version != PAIR_CACHE_IDENTITY_VERSION or identity != expected_identity:
        raise RuntimeError("existing pair cache identity mismatch: {}".format(path))


def load_pair_cache(path):
    with np.load(path, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in loaded.files}


def save_pair_cache(path, pairs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_npz_atomic(path, **pairs)
    print("saved pair cache: {}".format(path), flush=True)


def load_sample_part(path):
    with np.load(path, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in loaded.files}


def save_npz_atomic(path, **arrays):
    tmp_path = path + ".tmp.npz"
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, path)


def append_sample_part(part, all_samples, all_target, all_mu, all_prior_y):
    all_samples.append(part["samples"].astype(np.float32))
    all_target.append(part["target"].astype(np.float32))
    all_mu.append(part["mu"].astype(np.float32))
    all_prior_y.append(part["prior_y"].astype(np.float32))


def part_sample_chunk_size(part):
    if "sample_chunk_size" not in part:
        return 1
    value = part["sample_chunk_size"]
    return int(value.item() if getattr(value, "shape", ()) == () else value)


def sample_chunk_path(part_path, sample_offset):
    return "{}.chunks/sample_{:05d}.npz".format(part_path, sample_offset)


def load_sample_chunk(path):
    with np.load(path, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in loaded.files}


INDEXED_SEED_MODE = "indexed_sha256_v1"
STREAM_SEED_MODE = "stream_v0"


def indexed_chunk_seed(base_seed, split_name, part_index, sample_offset, sample_chunk_size):
    payload = "{}:{}:{}:{}:{}".format(
        int(base_seed),
        split_name,
        int(part_index),
        int(sample_offset),
        int(sample_chunk_size),
    ).encode("ascii")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return value & ((1 << 63) - 1)


def scalar_value(values, key, default=None):
    if key not in values:
        return default
    value = values[key]
    return value.item() if getattr(value, "shape", ()) == () else value


def valid_sample_chunk(
    chunk_part,
    expected_shape,
    sample_offset,
    sample_chunk_size,
    expected_seed_mode=None,
    expected_rng_seed=None,
):
    if "residual_samples" not in chunk_part:
        return False
    if tuple(chunk_part["residual_samples"].shape) != expected_shape:
        return False
    saved_offset = int(scalar_value(chunk_part, "sample_offset", -1))
    saved_chunk_size = int(scalar_value(chunk_part, "sample_chunk_size", 1))
    if saved_offset != sample_offset or saved_chunk_size != sample_chunk_size:
        return False
    if expected_seed_mode is not None and str(scalar_value(chunk_part, "rng_seed_mode", "")) != expected_seed_mode:
        return False
    if expected_rng_seed is not None and int(scalar_value(chunk_part, "rng_seed", -1)) != expected_rng_seed:
        return False
    return True


def validate_existing_sample_part(
    path,
    expected_shape,
    expected_target,
    expected_mu,
    sample_chunk_size,
    split_name,
    part_index,
    seed_mode,
):
    try:
        part = load_sample_part(path)
    except Exception as exc:
        raise RuntimeError("invalid existing sample part {}: {}".format(path, exc)) from exc
    required = {"samples", "target", "mu", "prior_y", "sample_chunk_size", "split_name", "part_index", "rng_seed_mode"}
    missing = required - set(part)
    if missing:
        raise RuntimeError("existing sample part {} is missing {}".format(path, sorted(missing)))
    if tuple(part["samples"].shape) != expected_shape:
        raise RuntimeError(
            "existing sample part {} shape {} does not match {}".format(path, tuple(part["samples"].shape), expected_shape)
        )
    target_shape = expected_shape[:1] + expected_shape[2:]
    if tuple(part["target"].shape) != target_shape or tuple(part["mu"].shape) != target_shape:
        raise RuntimeError("existing sample part {} target/mu shape mismatch".format(path))
    if not np.array_equal(part["target"], expected_target) or not np.array_equal(part["mu"], expected_mu):
        raise RuntimeError("existing sample part {} target/mu order mismatch".format(path))
    if part_sample_chunk_size(part) != sample_chunk_size:
        raise RuntimeError("existing sample part {} sample chunk size mismatch".format(path))
    if str(scalar_value(part, "split_name", "")) != split_name:
        raise RuntimeError("existing sample part {} split mismatch".format(path))
    if int(scalar_value(part, "part_index", -1)) != part_index:
        raise RuntimeError("existing sample part {} index mismatch".format(path))
    if str(scalar_value(part, "rng_seed_mode", "")) != seed_mode:
        raise RuntimeError("existing sample part {} RNG seed mode mismatch".format(path))
    return part


def generate_samples(model, saved, residual_mean, residual_std, split_name, args, device):
    pair_seed = args.seed + (1 if split_name == "val" else 2)
    prior_mode = args.prior_mode or saved.prior_mode
    pair_path = pair_cache_path(args, saved, split_name, pair_seed)
    strict_part_cache = bool(getattr(args, "strict_part_cache", False))
    expected_pair_identity = (
        pair_cache_identity(args, saved, split_name, pair_seed) if strict_part_cache and pair_path else ""
    )
    if pair_path and os.path.exists(pair_path):
        try:
            pairs = load_pair_cache(pair_path)
        except Exception as exc:
            if strict_part_cache:
                raise RuntimeError("invalid existing pair cache {}: {}".format(pair_path, exc)) from exc
            raise
        if strict_part_cache:
            validate_pair_cache_identity(pairs, expected_pair_identity, pair_path)
        print("loaded pair cache: {}".format(pair_path), flush=True)
    else:
        train = slice_split_channels(load_split(saved.memory_dir, "train"), getattr(saved, "max_channels", 0))
        split = slice_split_channels(load_split(saved.memory_dir, split_name), getattr(saved, "max_channels", 0))
        if prior_mode == "zero":
            pairs = prepare_zero_pairs(saved, split, args.max_queries, pair_seed)
        else:
            pairs = prepare_pairs(saved, train, split, split_name, args.max_queries, pair_seed)
        if pair_path:
            if strict_part_cache:
                pairs = dict(pairs)
                pairs["pair_cache_identity_version"] = np.array(PAIR_CACHE_IDENTITY_VERSION, dtype=np.int64)
                pairs["pair_cache_identity"] = np.array(expected_pair_identity)
            save_pair_cache(pair_path, pairs)

    shrink_alpha = saved.shrink_alpha if args.shrink_alpha is None else args.shrink_alpha
    temperature = saved.softmax_temperature if args.softmax_temperature is None else args.softmax_temperature
    prior_shrink_mode = (
        getattr(saved, "prior_shrink_mode", "global") if args.prior_shrink_mode is None else args.prior_shrink_mode
    )
    prior_shrink_tau = (
        getattr(saved, "prior_shrink_tau", 0.5) if args.prior_shrink_tau is None else args.prior_shrink_tau
    )
    prior, uncert, weights = build_retrieval_condition(
        pairs,
        prior_mode,
        temperature,
        shrink_alpha,
        prior_shrink_mode,
        prior_shrink_tau,
    )
    retrieval_bank_scale = shrink_alpha if args.retrieval_bank_scale is None else args.retrieval_bank_scale
    parts_only = bool(getattr(args, "parts_only", False))
    # retrieval_bank is used only by in-memory retrieval-blend calibration.  A
    # full ECL split would require roughly 125 GB for this array, while the
    # parts-only generation path exits before calibration and never reads it.
    retrieval_bank = None
    if not parts_only:
        retrieval_bank = retrieval_residual_bank(
            pairs,
            weights,
            retrieval_bank_scale,
            args.num_samples,
            args.seed + (101 if split_name == "val" else 202),
        )

    joint_uncert_weight = (
        getattr(saved, "joint_uncert_weight", 0.0) if args.joint_uncert_weight is None else args.joint_uncert_weight
    )
    ds = make_tensor_dataset(pairs, prior, uncert, residual_mean, residual_std, joint_uncert_weight)
    loader = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False)
    sample_chunk_size = max(1, int(getattr(args, "sample_chunk_size", 1)))
    indexed_part_seeds = bool(getattr(args, "indexed_part_seeds", False))
    seed_mode = INDEXED_SEED_MODE if indexed_part_seeds else STREAM_SEED_MODE
    query_chunk_size = int(getattr(args, "query_chunk_size", 0) or args.eval_batch_size)
    query_chunk_size = max(1, query_chunk_size)
    part_dir = sample_part_dir(args, split_name)
    if part_dir:
        os.makedirs(part_dir, exist_ok=True)
    eval_args = Namespace(
        sample_steps=args.sample_steps,
        eta=args.eta,
        init_mode=args.init_mode,
        start_t=args.start_t,
        x0_clip=args.x0_clip,
        base_noise_scale=args.base_noise_scale,
        uncert_noise_scale=args.uncert_noise_scale,
        uncert_noise_power=args.uncert_noise_power,
        common_noise_sample=args.common_noise_sample,
        center_samples=args.center_samples,
    )
    mean_t = torch.from_numpy(residual_mean.reshape(1, 1, -1)).to(device)
    std_t = torch.from_numpy(residual_std.reshape(1, 1, -1)).to(device)

    all_samples = []
    all_target = []
    all_mu = []
    all_prior_y = []
    defer_part_load = bool(part_dir)
    model.eval()
    with torch.no_grad():
        part_idx = 0
        for batch_y, batch_mu, batch_residual, batch_rprior, batch_u in loader:
            batch_size = batch_y.shape[0]
            for query_start in range(0, batch_size, query_chunk_size):
                query_end = min(query_start + query_chunk_size, batch_size)
                y = batch_y[query_start:query_end]
                mu = batch_mu[query_start:query_end]
                residual = batch_residual[query_start:query_end]
                rprior = batch_rprior[query_start:query_end]
                u = batch_u[query_start:query_end]
                current_part_index = part_idx
                part_path = (
                    os.path.join(part_dir, "part_{:05d}.npz".format(current_part_index)) if part_dir else ""
                )
                part_idx += 1
                expected_shape = (y.shape[0], args.num_samples) + tuple(y.shape[1:])

                if defer_part_load and part_path and os.path.exists(part_path):
                    if strict_part_cache:
                        validate_existing_sample_part(
                            part_path,
                            expected_shape,
                            y.numpy(),
                            mu.numpy(),
                            sample_chunk_size,
                            split_name,
                            current_part_index,
                            seed_mode,
                        )
                    if current_part_index % 50 == 0:
                        print("found {} sample part: {}".format(split_name, part_path), flush=True)
                    continue
                y = y.to(device)
                mu = mu.to(device)
                rprior = rprior.to(device)
                u = u.to(device)
                residual_samples = []
                sample_offset = 0
                while sample_offset < args.num_samples:
                    chunk = min(sample_chunk_size, args.num_samples - sample_offset)
                    chunk_path = sample_chunk_path(part_path, sample_offset) if part_path else ""
                    expected_chunk_shape = (y.shape[0], chunk, residual.shape[1], residual.shape[2])
                    rng_seed = (
                        indexed_chunk_seed(args.seed, split_name, current_part_index, sample_offset, sample_chunk_size)
                        if indexed_part_seeds
                        else None
                    )
                    if chunk_path:
                        os.makedirs(os.path.dirname(chunk_path), exist_ok=True)
                    r_sample = None
                    if chunk_path and os.path.exists(chunk_path):
                        try:
                            chunk_part = load_sample_chunk(chunk_path)
                        except Exception as exc:
                            if strict_part_cache:
                                raise RuntimeError("invalid existing sample chunk {}: {}".format(chunk_path, exc)) from exc
                            print("ignoring unreadable {} sample chunk: {}".format(split_name, chunk_path), flush=True)
                        else:
                            compatible = valid_sample_chunk(
                                chunk_part,
                                expected_chunk_shape,
                                sample_offset,
                                sample_chunk_size,
                                expected_seed_mode=seed_mode if strict_part_cache else None,
                                expected_rng_seed=rng_seed if strict_part_cache else None,
                            )
                            if compatible:
                                r_sample = torch.from_numpy(chunk_part["residual_samples"]).to(device)
                                print("loaded {} sample chunk: {}".format(split_name, chunk_path), flush=True)
                            elif strict_part_cache:
                                raise RuntimeError("incompatible existing sample chunk: {}".format(chunk_path))
                            else:
                                print("ignoring mismatched {} sample chunk: {}".format(split_name, chunk_path), flush=True)
                    if r_sample is None:
                        if indexed_part_seeds:
                            torch.manual_seed(rng_seed)
                            if device.type == "cuda":
                                torch.cuda.manual_seed_all(rng_seed)
                        mu_chunk = mu.repeat_interleave(chunk, dim=0)
                        rprior_chunk = rprior.repeat_interleave(chunk, dim=0)
                        u_chunk = u.repeat_interleave(chunk, dim=0)
                        sample_shape = (mu_chunk.shape[0], residual.shape[1], residual.shape[2])
                        r_norm = model.sample(
                            sample_shape,
                            mu_chunk,
                            rprior_chunk,
                            u_chunk,
                            eval_args.sample_steps,
                            eval_args.eta,
                            init_mode=eval_args.init_mode,
                            start_t=eval_args.start_t,
                            x0_clip=eval_args.x0_clip,
                            base_noise_scale=eval_args.base_noise_scale,
                            uncert_noise_scale=eval_args.uncert_noise_scale,
                            uncert_noise_power=eval_args.uncert_noise_power,
                            common_noise_sample=eval_args.common_noise_sample,
                        )
                        r_sample = (r_norm * std_t + mean_t).reshape(
                            y.shape[0], chunk, residual.shape[1], residual.shape[2]
                        )
                        if chunk_path:
                            save_npz_atomic(
                                chunk_path,
                                residual_samples=r_sample.cpu().numpy().astype(np.float32),
                                sample_offset=np.array(sample_offset, dtype=np.int64),
                                sample_chunk_size=np.array(sample_chunk_size, dtype=np.int64),
                                rng_seed_mode=np.array(seed_mode),
                                rng_seed=np.array(rng_seed if rng_seed is not None else -1, dtype=np.int64),
                            )
                            print("saved {} sample chunk: {}".format(split_name, chunk_path), flush=True)
                    residual_samples.append(r_sample)
                    sample_offset += chunk
                residual_samples = torch.cat(residual_samples, dim=1)
                prior_residual = rprior * std_t + mean_t
                if args.center_samples == "prior":
                    residual_samples = residual_samples - residual_samples.mean(dim=1, keepdim=True) + prior_residual[:, None]
                elif args.center_samples == "zero":
                    zero_center = mean_t.expand_as(residual_samples[:, 0])
                    residual_samples = residual_samples - residual_samples.mean(dim=1, keepdim=True) + zero_center[:, None]
                part = {
                    "samples": (mu[:, None] + residual_samples).cpu().numpy().astype(np.float32),
                    "target": y.cpu().numpy().astype(np.float32),
                    "mu": mu.cpu().numpy().astype(np.float32),
                    "prior_y": (mu + prior_residual).cpu().numpy().astype(np.float32),
                    "sample_chunk_size": np.array(sample_chunk_size, dtype=np.int64),
                    "split_name": np.array(split_name),
                    "part_index": np.array(current_part_index, dtype=np.int64),
                    "rng_seed_mode": np.array(seed_mode),
                }
                if part_path:
                    save_npz_atomic(part_path, **part)
                    print("saved {} sample part: {}".format(split_name, part_path), flush=True)
                if not defer_part_load:
                    append_sample_part(part, all_samples, all_target, all_mu, all_prior_y)

    if defer_part_load and parts_only:
        print(
            "completed {} sample part cache without assembling an in-memory split cache: {} parts".format(
                split_name, part_idx
            ),
            flush=True,
        )
        return {
            "parts_only": True,
            "split": split_name,
            "num_parts": int(part_idx),
            "part_dir": part_dir,
        }

    if defer_part_load:
        all_samples = []
        all_target = []
        all_mu = []
        all_prior_y = []
        for idx in range(part_idx):
            part_path = os.path.join(part_dir, "part_{:05d}.npz".format(idx))
            if not os.path.exists(part_path):
                raise RuntimeError("missing sample part after generation: {}".format(part_path))
            part = load_sample_part(part_path)
            append_sample_part(part, all_samples, all_target, all_mu, all_prior_y)

    return {
        "samples": np.concatenate(all_samples, axis=0).astype(np.float32),
        "target": np.concatenate(all_target, axis=0).astype(np.float32),
        "mu": np.concatenate(all_mu, axis=0).astype(np.float32),
        "prior_y": np.concatenate(all_prior_y, axis=0).astype(np.float32),
        "retrieval_deviation": retrieval_bank.astype(np.float32),
        "prior_mode": prior_mode,
        "top_k": int(getattr(saved, "top_k", args.top_k)),
        "shrink_alpha": float(shrink_alpha),
        "prior_shrink_mode": prior_shrink_mode,
        "prior_shrink_tau": float(prior_shrink_tau),
        "softmax_temperature": float(temperature),
        "retrieval_bank_scale": float(retrieval_bank_scale),
        "joint_uncert_weight": float(joint_uncert_weight),
        "uncert_noise_power": float(args.uncert_noise_power),
        "common_head_scale": float(getattr(saved, "common_head_scale", 0.0)),
        "max_channels": int(getattr(saved, "max_channels", 0) or 0),
        "pair_corr_channels": int(getattr(saved, "pair_corr_channels", 0) or 0),
        "sample_chunk_size": int(sample_chunk_size),
    }


def calibration_center(samples, mu, prior_y, mode):
    if mode == "sample_mean":
        return samples.mean(axis=1)
    if mode == "mu":
        return mu
    if mode == "prior":
        return prior_y
    raise ValueError("unknown calibration_center {}".format(mode))


def apply_scale(samples, center, scale):
    return center[:, None] + scale * (samples - center[:, None])


def apply_sum_decomp_scale(samples, center, sum_scale, residual_scale):
    deviation = samples - center[:, None]
    common = deviation.mean(axis=-1, keepdims=True)
    residual = deviation - common
    return center[:, None] + sum_scale * common + residual_scale * residual


def apply_retrieval_blend(samples, center, retrieval_deviation, gen_scale, retrieval_scale):
    gen_deviation = samples - center[:, None]
    return center[:, None] + gen_scale * gen_deviation + retrieval_scale * retrieval_deviation


def evaluate_samples(samples, target, mu, prefix):
    mean_pred = samples.mean(axis=1)
    mae, mse, rmse, *_ = metric(mean_pred, target)
    base_mae, base_mse, *_ = metric(mu, target)
    q_low = np.quantile(samples, 0.05, axis=1)
    q_high = np.quantile(samples, 0.95, axis=1)
    return {
        prefix + "_base_mse": float(base_mse),
        prefix + "_base_mae": float(base_mae),
        prefix + "_sample_mean_mse": float(mse),
        prefix + "_sample_mean_mae": float(mae),
        prefix + "_sample_mean_rmse": float(rmse),
        prefix + "_crps_sample": sample_crps(samples, target),
        prefix + "_crps_sum_sample": crps_sum(samples, target),
        prefix + "_crps_quantile_d3u": d3u_quantile_crps(samples, target),
        prefix + "_crps_sum_quantile_d3u": d3u_quantile_crps_sum(samples, target),
        prefix + "_picp90": float(((target >= q_low) & (target <= q_high)).mean()),
        prefix + "_sample_std_mean": float(samples.std(axis=1).mean()),
    }


def parse_scales(text):
    values = []
    for part in text.replace(",", " ").split():
        values.append(float(part))
    if not values:
        raise ValueError("--scales cannot be empty")
    return values


def main():
    parser = argparse.ArgumentParser(description="Validation-calibrated R3D-Diff sample scaling.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_queries", type=int, default=2048)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--init_mode", choices=["prior", "noise"], default="prior")
    parser.add_argument("--start_t", type=int, default=30)
    parser.add_argument("--x0_clip", type=float, default=3.0)
    parser.add_argument("--base_noise_scale", type=float, default=1.0)
    parser.add_argument("--uncert_noise_scale", type=float, default=3.0)
    parser.add_argument("--uncert_noise_power", type=float, default=1.0)
    parser.add_argument("--common_noise_sample", type=float, default=0.0)
    parser.add_argument("--joint_uncert_weight", type=float, default=None)
    parser.add_argument("--center_samples", choices=["none", "prior", "zero"], default="prior")
    parser.add_argument("--calibration_center", choices=["sample_mean", "mu", "prior"], default="sample_mean")
    parser.add_argument("--calibration_mode", choices=["joint", "sum_decomp", "retrieval_blend"], default="joint")
    parser.add_argument("--scales", default="0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.4 1.6")
    parser.add_argument("--sum_scales", default="")
    parser.add_argument("--residual_scales", default="")
    parser.add_argument("--gen_scales", default="")
    parser.add_argument("--retrieval_scales", default="")
    parser.add_argument("--select_metric", choices=["crps", "crps_sum"], default="crps")
    parser.add_argument("--prior_mode", default="")
    parser.add_argument("--shrink_alpha", type=float, default=None)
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
        default=None,
    )
    parser.add_argument("--prior_shrink_tau", type=float, default=None)
    parser.add_argument("--softmax_temperature", type=float, default=None)
    parser.add_argument("--retrieval_bank_scale", type=float, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument(
        "--sample_chunk_size",
        type=int,
        default=1,
        help="Number of Monte Carlo samples to generate per denoising call; 1 preserves the original serial loop.",
    )
    parser.add_argument(
        "--query_chunk_size",
        type=int,
        default=0,
        help="Optional query sub-batch size inside eval batches for finer-grained resumable cache parts.",
    )
    parser.add_argument(
        "--sample_part_cache_dir",
        default="",
        help="Optional directory for resumable per-batch sample parts before final split caches are assembled.",
    )
    parser.add_argument(
        "--strict_part_cache",
        action="store_true",
        help="Validate existing parts/chunks and abort on incompatibility instead of overwriting or blindly skipping.",
    )
    parser.add_argument(
        "--indexed_part_seeds",
        action="store_true",
        help="Derive each sample chunk RNG seed from seed/split/part/offset for interruption-stable resume.",
    )
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.strict_part_cache and not args.sample_part_cache_dir:
        parser.error("--strict_part_cache requires --sample_part_cache_dir")

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false; refusing CPU fallback.")
    device = torch.device(args.device)
    model, saved, residual_mean, residual_std = load_model(args.checkpoint, device)
    saved.top_k = args.top_k

    scales = parse_scales(args.scales)
    sum_scales = parse_scales(args.sum_scales) if args.sum_scales else scales
    residual_scales = parse_scales(args.residual_scales) if args.residual_scales else scales
    gen_scales = parse_scales(args.gen_scales) if args.gen_scales else scales
    retrieval_scales = parse_scales(args.retrieval_scales) if args.retrieval_scales else [0.0]
    val = generate_samples(model, saved, residual_mean, residual_std, "val", args, device)
    test = generate_samples(model, saved, residual_mean, residual_std, "test", args, device)

    val_center = calibration_center(val["samples"], val["mu"], val["prior_y"], args.calibration_center)
    test_center = calibration_center(test["samples"], test["mu"], test["prior_y"], args.calibration_center)
    sweep = []
    metric_key = "val_crps_sample" if args.select_metric == "crps" else "val_crps_sum_quantile_d3u"
    if args.calibration_mode == "joint":
        for scale in scales:
            scaled_val = apply_scale(val["samples"], val_center, scale)
            row = {
                "scale": scale,
                "sum_scale": scale,
                "residual_scale": scale,
                "gen_scale": scale,
                "retrieval_scale": 0.0,
            }
            row.update(evaluate_samples(scaled_val, val["target"], val["mu"], "val"))
            sweep.append(row)
    elif args.calibration_mode == "sum_decomp":
        for sum_scale in sum_scales:
            for residual_scale in residual_scales:
                scaled_val = apply_sum_decomp_scale(val["samples"], val_center, sum_scale, residual_scale)
                row = {
                    "scale": None,
                    "sum_scale": sum_scale,
                    "residual_scale": residual_scale,
                    "gen_scale": None,
                    "retrieval_scale": 0.0,
                }
                row.update(evaluate_samples(scaled_val, val["target"], val["mu"], "val"))
                sweep.append(row)
    else:
        for gen_scale in gen_scales:
            for retrieval_scale in retrieval_scales:
                scaled_val = apply_retrieval_blend(
                    val["samples"], val_center, val["retrieval_deviation"], gen_scale, retrieval_scale
                )
                row = {
                    "scale": None,
                    "sum_scale": None,
                    "residual_scale": None,
                    "gen_scale": gen_scale,
                    "retrieval_scale": retrieval_scale,
                }
                row.update(evaluate_samples(scaled_val, val["target"], val["mu"], "val"))
                sweep.append(row)
    best = min(sweep, key=lambda row: row[metric_key])
    if args.calibration_mode == "joint":
        scaled_test = apply_scale(test["samples"], test_center, best["scale"])
    elif args.calibration_mode == "sum_decomp":
        scaled_test = apply_sum_decomp_scale(test["samples"], test_center, best["sum_scale"], best["residual_scale"])
    else:
        scaled_test = apply_retrieval_blend(
            test["samples"], test_center, test["retrieval_deviation"], best["gen_scale"], best["retrieval_scale"]
        )

    summary = {
        "checkpoint": args.checkpoint,
        "device": str(device),
        "max_queries": args.max_queries,
        "num_samples": args.num_samples,
        "sample_steps": args.sample_steps,
        "sample_chunk_size": val.get("sample_chunk_size", args.sample_chunk_size),
        "query_chunk_size": args.query_chunk_size,
        "start_t": args.start_t,
        "base_noise_scale": args.base_noise_scale,
        "uncert_noise_scale": args.uncert_noise_scale,
        "common_noise_sample": args.common_noise_sample,
        "joint_uncert_weight": val.get("joint_uncert_weight", None),
        "common_head_scale": val.get("common_head_scale", None),
        "center_samples": args.center_samples,
        "calibration_center": args.calibration_center,
        "calibration_mode": args.calibration_mode,
        "select_metric": args.select_metric,
        "best_scale": best["scale"],
        "best_sum_scale": best["sum_scale"],
        "best_residual_scale": best["residual_scale"],
        "best_gen_scale": best["gen_scale"],
        "best_retrieval_scale": best["retrieval_scale"],
        "prior_mode": val["prior_mode"],
        "top_k": val["top_k"],
        "shrink_alpha": val["shrink_alpha"],
        "prior_shrink_mode": val["prior_shrink_mode"],
        "prior_shrink_tau": val["prior_shrink_tau"],
        "softmax_temperature": val["softmax_temperature"],
        "retrieval_bank_scale": val["retrieval_bank_scale"],
        "val_sweep": sweep,
    }
    summary.update(best)
    summary.update(evaluate_samples(scaled_test, test["target"], test["mu"], "test"))

    with open(os.path.join(args.output_dir, "calibration_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "calibration_metrics.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            if key != "val_sweep":
                f.write("{}: {}\n".format(key, value))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
