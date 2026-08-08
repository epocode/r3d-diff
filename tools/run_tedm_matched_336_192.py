#!/usr/bin/env python3
"""Bounded, no-test TEDM compatibility and resource preflight."""

import argparse
import csv
import hashlib
import json
import os
import random
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "r3ddiff_analysis" / "simdiff_matched_336_192_data_manifest_v1.json"
PROTOCOL_PATH = REPO_ROOT / "r3ddiff_analysis" / "tedm_matched_336_192_preflight_protocol_v1.json"
FORMAL_PROTOCOL_PATH = REPO_ROOT / "r3ddiff_analysis" / "tedm_matched_336_192_protocol_v1.json"

FROZEN = {
    "seq_len": 336,
    "pred_len": 192,
    "samples": 100,
    "seed": 2021,
    "past_k": 0,
    "padding": 1,
}

NUMERICAL_GUARD = "tedm_exact_zero_neutral_scale_v1"

DATASET_MODEL = {
    "ETTm1": "models.networks.LinearNet",
    "Weather": "models.networks.UNet",
    "ECL": "models.networks.UNet",
    "Traffic": "models.networks.UNet",
}

METHOD_CONFIG = {
    "ETTm1": {
        "config_source": "config/ettm1.yaml",
        "past_k": 8,
        "effective_batch": 256,
        "micro_batch": 128,
        "gradient_accumulation": 2,
        "max_steps": 1560,
        "validation_interval": 100,
        "ema_decay": 0.9970658030994561,
        "ema_update_interval": 10,
        "optimizer": {
            "lr": 0.0018432413914746938,
            "betas": [0.8089369119522346, 0.9800010788929501],
            "weight_decay": 0.003097878410230462,
        },
    },
    "Weather": {
        "config_source": "config/weather.yaml",
        "past_k": 8,
        "effective_batch": 768,
        "micro_batch": 256,
        "gradient_accumulation": 3,
        "max_steps": 4000,
        "validation_interval": 250,
        "ema_decay": 0.9987464054287827,
        "ema_update_interval": 10,
        "optimizer": {
            "lr": 2.5450983118699e-05,
            "betas": [0.8000840660079692, 0.9160572867929465],
            "weight_decay": 6.6341912753608e-07,
        },
    },
    "ECL": {
        "config_source": "config/custom.yaml",
        "past_k": 0,
        "effective_batch": 128,
        "micro_batch": 128,
        "gradient_accumulation": 1,
        "max_steps": 1000,
        "validation_interval": 100,
        "ema_decay": 0.995,
        "ema_update_interval": 10,
        "optimizer": {"lr": 0.001, "betas": [0.9, 0.96], "weight_decay": 0.0},
    },
    "Traffic": {
        "config_source": "config/custom.yaml",
        "past_k": 0,
        "effective_batch": 128,
        "micro_batch": 128,
        "gradient_accumulation": 1,
        "max_steps": 1000,
        "validation_interval": 100,
        "ema_decay": 0.995,
        "ema_update_interval": 10,
        "optimizer": {"lr": 0.001, "betas": [0.9, 0.96], "weight_decay": 0.0},
    },
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(np, value):
    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def git_value(root, *args):
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(root),
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_identity(root):
    root = Path(root).resolve()
    return {
        "path": str(root),
        "commit": git_value(root, "rev-parse", "HEAD"),
        "branch": git_value(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "status_short": git_value(root, "status", "--short"),
        "remote": git_value(root, "remote", "get-url", "origin"),
    }


def csv_shape(path):
    rows = 0
    header = None
    with open(path, "r", newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.reader(handle)
        for row_number, row in enumerate(reader):
            if row_number == 0:
                header = row
            else:
                rows += 1
    if not header:
        raise RuntimeError(f"empty CSV: {path}")
    features = len(header) - 1 if header[0].lower() == "date" else len(header)
    return rows, features


def dataset_file(data_root, spec):
    return Path(data_root).resolve() / spec["relative_path"]


def check_dataset(data_root, name, spec):
    path = dataset_file(data_root, spec)
    result = {"dataset": name, "path": str(path), "errors": []}
    if not path.is_file():
        result["errors"].append("missing CSV")
        result["status"] = "fail"
        return result
    rows, features = csv_shape(path)
    result.update({"sha256": sha256_file(path), "rows": rows, "features": features})
    if result["sha256"] != spec["expected_sha256"]:
        result["errors"].append("SHA256 mismatch")
    if rows != spec["expected_rows"]:
        result["errors"].append("row-count mismatch")
    if features != spec["expected_features"]:
        result["errors"].append("feature-count mismatch")
    result["status"] = "pass" if not result["errors"] else "fail"
    return result


def build_preflight(args, dataset_names=None):
    protocol = load_json(PROTOCOL_PATH)
    manifest = load_json(MANIFEST_PATH)
    source = git_identity(args.tedm_root)
    if dataset_names is None:
        dataset_names = protocol.get("dataset_smokes", DATASET_MODEL).keys()
    datasets = {
        name: check_dataset(args.data_root, name, manifest["datasets"][name])
        for name in dataset_names
    }
    errors = []
    expected = protocol["source"]
    if source["commit"] != expected["expected_commit"]:
        errors.append("TEDM source commit mismatch")
    if source["status_short"]:
        errors.append("TEDM source is dirty")
    if source["remote"] != expected["repository"]:
        errors.append("TEDM source remote mismatch")
    for result in datasets.values():
        errors.extend(f"{result['dataset']}: {error}" for error in result["errors"])
    payload = {
        "status": "pass" if not errors else "fail",
        "checked_at_unix": time.time(),
        "protocol": protocol["protocol_version"],
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "tedm_source": source,
        "datasets": datasets,
        "errors": errors,
        "test_accessed": False,
        "execution_authorized": False,
    }
    if getattr(args, "output", None):
        atomic_json(args.output, payload)
    return payload


def require_preflight(args):
    payload = build_preflight(args, dataset_names=DATASET_MODEL)
    if payload["status"] != "pass":
        raise RuntimeError("preflight failed: " + "; ".join(payload["errors"]))
    return payload


def import_runtime(tedm_root):
    try:
        import numpy as np
        import pandas as pd
        import torch
        from omegaconf import OmegaConf
        from sklearn.preprocessing import StandardScaler
        from ema_pytorch import EMA
    except ImportError as exc:
        raise RuntimeError("TEDM preflight dependencies are missing") from exc

    tedm_root = str(Path(tedm_root).resolve())
    while tedm_root in sys.path:
        sys.path.remove(tedm_root)
    sys.path.insert(0, tedm_root)
    # Official models/ and training/ are namespace packages. A regular local
    # package with either name otherwise wins even when TEDM is earlier.
    original_path = list(sys.path)
    sys.path[:] = [
        entry for entry in sys.path
        if entry and Path(entry).resolve() != REPO_ROOT.resolve()
    ]
    try:
        from models.loss import Model
        from training.sampler import TEDM
        import utils as tedm_utils
    finally:
        sys.path[:] = original_path

    return SimpleNamespace(
        np=np,
        pd=pd,
        torch=torch,
        OmegaConf=OmegaConf,
        StandardScaler=StandardScaler,
        EMA=EMA,
        Model=Model,
        Sampler=TEDM,
        instantiate_from_config=tedm_utils.instantiate_from_config,
    )


def set_seed(runtime, seed):
    random.seed(seed)
    runtime.np.random.seed(seed)
    runtime.torch.manual_seed(seed)
    runtime.torch.cuda.manual_seed_all(seed)
    runtime.torch.backends.cudnn.deterministic = True
    runtime.torch.backends.cudnn.benchmark = False


def load_train_val_data(runtime, args, dataset):
    manifest = load_json(MANIFEST_PATH)
    spec = manifest["datasets"][dataset]
    path = dataset_file(args.data_root, spec)
    val_end = spec["split_ranges"]["val"][1]
    frame = runtime.pd.read_csv(path, nrows=val_end)
    if frame.columns[0].lower() != "date":
        raise RuntimeError(f"first CSV column must be date: {path}")
    values = frame.iloc[:, 1:].to_numpy(dtype="float64", copy=True)
    train_start, train_end = spec["split_ranges"]["train"]
    scaler = runtime.StandardScaler().fit(values[train_start:train_end])
    scaler_hashes = {
        "mean_sha256": array_sha256(runtime.np, scaler.mean_),
        "std_sha256": array_sha256(runtime.np, scaler.scale_),
    }
    expected_hashes = load_json(FORMAL_PROTOCOL_PATH)["datasets"][dataset][
        "sklearn_train_only_scaler_hashes"
    ]
    if scaler_hashes != expected_hashes:
        raise RuntimeError(f"{dataset} train-only scaler identity mismatch")
    normalized = scaler.transform(values).astype("float32", copy=False)
    return normalized, spec, scaler_hashes


def padded_context(runtime, context, past_k):
    prefix_count = int(past_k) + FROZEN["padding"]
    prefix = runtime.np.repeat(context[:1], prefix_count, axis=0)
    return runtime.np.concatenate([prefix, context], axis=0)


def context_target(runtime, normalized, split_range, index, past_k=0):
    start, end = split_range
    offset = start + int(index)
    required = FROZEN["seq_len"] + FROZEN["pred_len"]
    if offset < start or offset + required > end:
        raise IndexError(index)
    context = normalized[offset:offset + FROZEN["seq_len"]]
    target = normalized[offset + FROZEN["seq_len"]:offset + required]
    padded = padded_context(runtime, context, past_k)
    return (
        runtime.torch.from_numpy(padded[None]),
        runtime.torch.from_numpy(target[None]),
    )


def training_window(runtime, normalized, index, past_k=0):
    start = int(index)
    context = normalized[start:start + FROZEN["seq_len"]]
    if len(context) != FROZEN["seq_len"]:
        raise IndexError(index)
    padded = padded_context(runtime, context, past_k)
    return runtime.torch.from_numpy(padded[None])


def model_config(runtime, dataset, channels):
    denoiser_params = {
        "feat_size": int(channels),
        "seq_len": FROZEN["seq_len"],
        "sigma_from_t": False,
    }
    if DATASET_MODEL[dataset] == "models.networks.UNet":
        denoiser_params.update({
            "model_channels": 32,
            "num_blocks": 2,
            "dropout": 0.1,
            "rope_attn": True,
            "alias_free": True,
            "kaiser_size": 64,
            "kaiser_beta": 14.77,
        })
    return runtime.OmegaConf.create({
        "gpu_id": "0",
        "dataloader": {
            "params": {
                "window": FROZEN["seq_len"],
                "past_k": METHOD_CONFIG[dataset]["past_k"],
                "padding": FROZEN["padding"],
            }
        },
        "model": {
            "denoiser": {
                "target": DATASET_MODEL[dataset],
                "params": denoiser_params,
            },
            "preconditioning": {"target": "models.precond.TEDM"},
            "noise_schedule": {
                "target": "models.noise.TEDM",
                "params": {
                    "sigma_data": 1.0,
                    "var_min": 0.001,
                    "var_max": 5.0,
                    "scale_min": 1.0,
                    "scale_max": 8.0,
                    "scale_from_data": True,
                    "stats": "cumulative",
                    "sliding_window": 60,
                    "ema_beta": 0.99,
                },
            },
        },
    })


def build_model(runtime, dataset, channels):
    config = model_config(runtime, dataset, channels)
    return runtime.Model(config)


def one_train_step(runtime, model, batch, learning_rate=1e-3):
    model.train()
    optimizer = runtime.torch.optim.Adam(model.base.parameters(), lr=learning_rate)
    runtime.torch.cuda.reset_peak_memory_stats(model.device)
    started = time.perf_counter()
    batch = batch.to(model.device)
    optimizer.zero_grad(set_to_none=True)
    loss = model(batch)
    if not runtime.torch.isfinite(loss):
        raise RuntimeError("non-finite TEDM training loss")
    loss.backward()
    optimizer.step()
    runtime.torch.cuda.synchronize(model.device)
    return {
        "loss": float(loss.detach().cpu()),
        "seconds": time.perf_counter() - started,
        "peak_vram_mib": runtime.torch.cuda.max_memory_allocated(model.device) / 2**20,
    }


def sample_track_chunks(runtime, model, padded_context, track_chunk, samples=100, horizon=192):
    if samples != FROZEN["samples"] or horizon != FROZEN["pred_len"]:
        raise RuntimeError("preflight sampling must use frozen 100 tracks and H=192")
    if track_chunk < 1 or track_chunk > samples:
        raise ValueError("invalid track chunk")
    model.eval()
    outputs = []
    chunk_times = []
    runtime.torch.cuda.reset_peak_memory_stats(model.device)
    padded_context = padded_context.to(model.device)
    started = time.perf_counter()
    completed = 0
    while completed < samples:
        count = min(track_chunk, samples - completed)
        eval_noise_schedule = model.noise_sch.eval()
        install_exact_zero_scale_guard(eval_noise_schedule)
        sampler = runtime.Sampler(
            model.base,
            eval_noise_schedule,
            horizon=horizon,
            seq_len=FROZEN["seq_len"],
            past_k=model.config.dataloader.params.past_k,
            padding=FROZEN["padding"],
            backward=True,
            deterministic=False,
            clamp=True,
            n_tracks=count,
            batch_size=1,
        )
        chunk_started = time.perf_counter()
        output = sampler.rollout(padded_context)
        runtime.torch.cuda.synchronize(model.device)
        chunk_times.append(time.perf_counter() - chunk_started)
        # Official rollout returns the final seq_len window. Its last H values
        # are exactly the H autoregressively generated forecast steps.
        output = output[:, -horizon:, :, :].permute(0, 3, 1, 2).contiguous()
        outputs.append(output.cpu())
        completed += count
    result = runtime.torch.cat(outputs, dim=1)
    if tuple(result.shape[1:]) != (samples, horizon, padded_context.shape[-1]):
        raise RuntimeError(f"unexpected sampled shape: {tuple(result.shape)}")
    if not runtime.torch.isfinite(result).all():
        raise RuntimeError("non-finite TEDM samples")
    return result, {
        "seconds": time.perf_counter() - started,
        "chunk_seconds": chunk_times,
        "track_chunk": track_chunk,
        "peak_vram_mib": runtime.torch.cuda.max_memory_allocated(model.device) / 2**20,
    }


def install_exact_zero_scale_guard(noise_schedule):
    if getattr(noise_schedule, "_r3ddiff_numerical_guard", None) == NUMERICAL_GUARD:
        return noise_schedule
    scale_keywords = getattr(noise_schedule.scale, "keywords", {}) or {}
    if not bool(scale_keywords.get("from_data", False)):
        raise RuntimeError("exact-zero scale guard requires data-dependent TEDM scale")

    def guarded_scale(y):
        mean = noise_schedule._mean(y)
        denominator = mean[..., :1]
        exact_zero = denominator == 0
        safe_denominator = denominator.where(~exact_zero, 1.0)
        ratio = mean / safe_denominator
        ratio = ratio.where(~exact_zero, 1.0)
        return ratio.clamp(min=noise_schedule.scale_min, max=noise_schedule.scale_max)

    noise_schedule.scale = guarded_scale
    noise_schedule._r3ddiff_numerical_guard = NUMERICAL_GUARD
    return noise_schedule


def score_ensemble(np, samples, target):
    samples = samples.astype("float32", copy=False)
    target = target.astype("float32", copy=False)
    mean = samples.mean(axis=1)
    sorted_samples = np.sort(samples, axis=1)
    count = samples.shape[1]
    coefficients = (2 * np.arange(1, count + 1, dtype="float32") - count - 1).reshape(1, count, 1, 1)
    crps_term1 = float(np.abs(samples - target[:, None]).mean(dtype="float64"))
    crps_term2 = float((coefficients * sorted_samples).sum(dtype="float64") / (count * count * target.size))

    sample_sum = samples.sum(axis=-1, dtype="float32")
    target_sum = target.sum(axis=-1, dtype="float32")
    quantile_score = 0.0
    for q in np.arange(0.05, 1.0, 0.05):
        forecast = np.quantile(sample_sum, q, axis=1)
        quantile_score += float(2.0 * np.abs((forecast - target_sum) * ((target_sum <= forecast) - q)).sum(dtype="float64"))
    denominator = max(float(np.abs(target_sum).sum(dtype="float64")), 1e-8)
    return {
        "mse": float(np.square(mean - target).mean(dtype="float64")),
        "mae": float(np.abs(mean - target).mean(dtype="float64")),
        "sample_crps": crps_term1 - crps_term2,
        "crps_sum_quantile_d3u": quantile_score / denominator / 19.0,
    }


def write_part(path, runtime, samples, target, query_index, checkpoint_sha256=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with runtime.np.load(path, allow_pickle=False) as loaded:
            existing_shape = tuple(loaded["samples"].shape)
            existing_target_shape = tuple(loaded["target"].shape)
            existing_indices = loaded["query_indices"].tolist()
        if existing_shape != tuple(samples.shape) or existing_target_shape != tuple(target.shape):
            raise RuntimeError(f"existing part shape mismatch: {path}")
        if existing_indices != [query_index]:
            raise RuntimeError(f"existing part query identity mismatch: {path}")
        if checkpoint_sha256 is not None:
            with runtime.np.load(path, allow_pickle=False) as loaded:
                existing_checkpoint = (
                    str(loaded["checkpoint_sha256"].item())
                    if "checkpoint_sha256" in loaded.files else None
                )
            if existing_checkpoint != checkpoint_sha256:
                raise RuntimeError(f"existing part checkpoint identity mismatch: {path}")
        return {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "reused": True,
        }
    temporary = path.with_suffix(".tmp.npz")
    arrays = {
        "samples": samples,
        "target": target,
        "query_indices": runtime.np.asarray([query_index], dtype="int64"),
    }
    if checkpoint_sha256 is not None:
        arrays["checkpoint_sha256"] = runtime.np.asarray(checkpoint_sha256)
    runtime.np.savez(temporary, **arrays)
    os.replace(temporary, path)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "reused": False,
    }


def load_reusable_part(path, runtime, target, query_index, checkpoint_sha256=None):
    path = Path(path)
    if not path.exists():
        return None
    with runtime.np.load(path, allow_pickle=False) as loaded:
        samples = loaded["samples"].astype("float32", copy=True)
        existing_target = loaded["target"].astype("float32", copy=False)
        indices = loaded["query_indices"].tolist()
        existing_checkpoint = (
            str(loaded["checkpoint_sha256"].item())
            if "checkpoint_sha256" in loaded.files else None
        )
    expected_shape = (1, FROZEN["samples"], FROZEN["pred_len"], target.shape[-1])
    if tuple(samples.shape) != expected_shape:
        raise RuntimeError(f"existing part sample shape mismatch: {path}")
    if tuple(existing_target.shape) != tuple(target.shape) or not runtime.np.array_equal(existing_target, target):
        raise RuntimeError(f"existing part target identity mismatch: {path}")
    if indices != [query_index]:
        raise RuntimeError(f"existing part query identity mismatch: {path}")
    if checkpoint_sha256 is not None and existing_checkpoint != checkpoint_sha256:
        raise RuntimeError(f"existing part checkpoint identity mismatch: {path}")
    return samples


def smoke(args):
    if not args.confirm_bounded_preflight:
        raise RuntimeError("smoke requires --confirm-bounded-preflight")
    if args.split not in ("train", "val"):
        raise RuntimeError("TEDM preflight permits only train/val")
    require_preflight(args)
    runtime = import_runtime(args.tedm_root)
    if not runtime.torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is forbidden")
    set_seed(runtime, FROZEN["seed"])
    normalized, spec, scaler_hashes = load_train_val_data(runtime, args, args.dataset)
    channels = spec["expected_features"]
    model = build_model(runtime, args.dataset, channels)
    past_k = METHOD_CONFIG[args.dataset]["past_k"]
    train_batch = training_window(runtime, normalized, 0, past_k=past_k)
    train_stats = one_train_step(runtime, model, train_batch)
    split_range = spec["split_ranges"][args.split]
    padded_context, target = context_target(
        runtime, normalized, split_range, args.query_index, past_k=past_k
    )
    target_np = target.numpy()
    output_dir = Path(args.run_dir)
    part_path = output_dir / "parts" / "part_00000.npz"
    sample_np = load_reusable_part(part_path, runtime, target_np, args.query_index)
    if sample_np is None:
        samples, sample_stats = sample_track_chunks(
            runtime,
            model,
            padded_context,
            track_chunk=args.track_chunk,
        )
        sample_np = samples.numpy()
    else:
        sample_stats = {
            "seconds": 0.0,
            "chunk_seconds": [],
            "track_chunk": args.track_chunk,
            "peak_vram_mib": 0.0,
            "reused": True,
        }
    part = write_part(part_path, runtime, sample_np, target_np, args.query_index)
    metrics = score_ensemble(runtime.np, sample_np, target_np)
    payload = {
        "status": "bounded_preflight_complete",
        "dataset": args.dataset,
        "split": args.split,
        "query_index": args.query_index,
        "shape": list(sample_np.shape),
        "target_shape": list(target_np.shape),
        "seed": FROZEN["seed"],
        "source_commit": git_identity(args.tedm_root)["commit"],
        "torch": runtime.torch.__version__,
        "cuda": runtime.torch.version.cuda,
        "gpu": runtime.torch.cuda.get_device_name(0),
        "architecture": DATASET_MODEL[args.dataset],
        "architecture_status": (
            "official_dataset_architecture" if args.dataset == "ETTm1"
            else "official_custom_template_resource_smoke_only"
        ),
        "train_step": train_stats,
        "train_only_scaler_hashes": scaler_hashes,
        "sampling": sample_stats,
        "metrics": metrics,
        "part": part,
        "rss_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "test_accessed": False,
        "paper_level_eligible": False,
    }
    atomic_json(output_dir / "result.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return payload


def atomic_torch_save(runtime, path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    runtime.torch.save(payload, temporary)
    os.replace(temporary, path)


def enforce_runtime_limits(run_dir, min_free_gib):
    deadline = os.environ.get("R3DDIFF_CAMPAIGN_DEADLINE_UNIX")
    if deadline and time.time() >= float(deadline):
        raise RuntimeError("campaign deadline reached")
    disk_path = Path(run_dir).resolve()
    while not disk_path.exists():
        if disk_path == disk_path.parent:
            raise RuntimeError(f"no existing parent for run directory: {run_dir}")
        disk_path = disk_path.parent
    free = shutil.disk_usage(disk_path).free
    minimum = int(float(min_free_gib) * 2**30)
    if free < minimum:
        raise RuntimeError(
            f"disk reserve breached: free={free} required={minimum}"
        )


class DeterministicBatcher:
    def __init__(self, size, batch_size, seed, epoch=0, cursor=0):
        if size < batch_size:
            raise RuntimeError("training split is smaller than the micro batch")
        self.size = int(size)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.cursor = int(cursor)

    def next_indices(self, np):
        if self.cursor + self.batch_size > self.size:
            self.epoch += 1
            self.cursor = 0
        permutation = np.random.default_rng(self.seed + self.epoch).permutation(self.size)
        indices = permutation[self.cursor:self.cursor + self.batch_size]
        self.cursor += self.batch_size
        return indices

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor}


def batch_contexts(runtime, normalized, split_range, indices, past_k):
    start, end = split_range
    contexts = []
    for index in indices:
        offset = start + int(index)
        context = normalized[offset:offset + FROZEN["seq_len"]]
        if len(context) != FROZEN["seq_len"] or offset + FROZEN["seq_len"] > end:
            raise IndexError(int(index))
        contexts.append(padded_context(runtime, context, past_k))
    return runtime.torch.from_numpy(runtime.np.stack(contexts).astype("float32", copy=False))


def split_window_count(spec, split):
    key = "test_boundary_only" if split == "test" else split
    start, end = spec["split_ranges"][key]
    count = end - start - FROZEN["seq_len"] - FROZEN["pred_len"] + 1
    expected_key = "test" if split == "test" else split
    if count != spec["window_counts"][expected_key]:
        raise RuntimeError(f"{split} window count mismatch")
    return count


def proxy_loss_batch(runtime, model, denoiser, batch):
    x_cond, target = model.data_from_window(batch.transpose(2, 1))
    target, sigma, weight = model.noise_sch(target)
    noisy = target + sigma * runtime.torch.randn_like(target)
    denoised = denoiser(noisy, x_cond, sigma)
    return (weight * ((denoised - target) ** 2)).mean()


def validation_proxy(runtime, model, denoiser, normalized, spec, dataset, batch_size, max_rows=None):
    count = split_window_count(spec, "val")
    if max_rows is not None:
        count = min(count, int(max_rows))
    split_range = spec["split_ranges"]["val"]
    past_k = METHOD_CONFIG[dataset]["past_k"]
    cpu_state = runtime.torch.random.get_rng_state()
    cuda_states = runtime.torch.cuda.get_rng_state_all()
    runtime.torch.manual_seed(FROZEN["seed"] + 1701)
    runtime.torch.cuda.manual_seed_all(FROZEN["seed"] + 1701)
    denoiser.eval()
    weighted_loss = 0.0
    rows = 0
    started = time.perf_counter()
    try:
        with runtime.torch.no_grad():
            for start in range(0, count, batch_size):
                indices = range(start, min(start + batch_size, count))
                batch = batch_contexts(runtime, normalized, split_range, indices, past_k).to(model.device)
                loss = proxy_loss_batch(runtime, model, denoiser, batch)
                if not runtime.torch.isfinite(loss):
                    raise RuntimeError("non-finite validation proxy loss")
                weighted_loss += float(loss.cpu()) * len(batch)
                rows += len(batch)
    finally:
        runtime.torch.random.set_rng_state(cpu_state)
        runtime.torch.cuda.set_rng_state_all(cuda_states)
    return {
        "loss": weighted_loss / rows,
        "rows": rows,
        "batches": (rows + batch_size - 1) // batch_size,
        "seconds": time.perf_counter() - started,
    }


def formal_base_config(runtime, args, dataset, channels):
    method = METHOD_CONFIG[dataset]
    source_path = Path(args.tedm_root) / method["config_source"]
    config = runtime.OmegaConf.load(source_path)
    runtime.OmegaConf.update(config, "gpu_id", "0", force_add=True)
    runtime.OmegaConf.update(config, "dataloader.params.window", FROZEN["seq_len"])
    runtime.OmegaConf.update(config, "dataloader.params.past_k", method["past_k"])
    runtime.OmegaConf.update(config, "dataloader.params.padding", FROZEN["padding"])
    runtime.OmegaConf.update(config, "model.denoiser.params.seq_len", FROZEN["seq_len"])
    runtime.OmegaConf.update(config, "model.denoiser.params.feat_size", int(channels), force_add=True)
    runtime.OmegaConf.update(config, "sampler.params.horizon", FROZEN["pred_len"])
    runtime.OmegaConf.update(config, "sampler.params.deterministic", False)
    runtime.OmegaConf.update(config, "sampler.params.n_tracks", FROZEN["samples"])
    return config


def build_formal_model(runtime, args, dataset, channels):
    config = formal_base_config(runtime, args, dataset, channels)
    return runtime.Model(config), config


def scheduler_from_config(runtime, config, optimizer):
    return runtime.instantiate_from_config(config.trainer.scheduler, optimizer)


def checkpoint_payload(runtime, model, ema, optimizer, scheduler, step, batcher, dataset, config):
    return {
        "version": 1,
        "dataset": dataset,
        "step": int(step),
        "batcher": batcher.state_dict(),
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng_state": runtime.torch.random.get_rng_state(),
        "cuda_rng_states": runtime.torch.cuda.get_rng_state_all(),
        "protocol_sha256": sha256_file(FORMAL_PROTOCOL_PATH),
        "source_commit": git_identity(config.tedm_root)["commit"],
        "numerical_guard": NUMERICAL_GUARD,
    }


def append_jsonl(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def optimizer_to(runtime, optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if runtime.torch.is_tensor(value):
                state[key] = value.to(device)


def train_val(args):
    if not args.confirm_long_run:
        raise RuntimeError("train-val requires --confirm-long-run")
    require_preflight(args)
    runtime = import_runtime(args.tedm_root)
    if not runtime.torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is forbidden")
    set_seed(runtime, FROZEN["seed"])
    normalized, spec, scaler_hashes = load_train_val_data(runtime, args, args.dataset)
    method = METHOD_CONFIG[args.dataset]
    protocol_smoke = bool(getattr(args, "protocol_smoke", False))
    max_steps = int(args.smoke_steps) if protocol_smoke else method["max_steps"]
    validation_interval = 1 if protocol_smoke else method["validation_interval"]
    max_val_rows = int(args.smoke_val_rows) if protocol_smoke else None
    model, config = build_formal_model(runtime, args, args.dataset, spec["expected_features"])
    config.tedm_root = str(Path(args.tedm_root).resolve())
    optimizer = runtime.torch.optim.Adam(model.base.parameters(), **method["optimizer"])
    scheduler = scheduler_from_config(runtime, config, optimizer)
    ema = runtime.EMA(
        model.base,
        beta=method["ema_decay"],
        update_every=method["ema_update_interval"],
    ).to(model.device)
    install_exact_zero_scale_guard(model.noise_sch)
    install_exact_zero_scale_guard(ema.ema_model.noise_sch)
    run_dir = Path(args.run_dir)
    latest_path = run_dir / "checkpoints" / "latest.pt"
    best_path = run_dir / "checkpoints" / "best.pt"
    history_path = run_dir / "validation_history.jsonl"
    train_count = split_window_count(spec, "train")
    batcher = DeterministicBatcher(train_count, method["micro_batch"], FROZEN["seed"])
    step = 0
    best_loss = float("inf")
    best_step = None
    validations = 0
    if latest_path.exists():
        state = runtime.torch.load(latest_path, map_location="cpu", weights_only=False)
        if state.get("dataset") != args.dataset or state.get("protocol_sha256") != sha256_file(FORMAL_PROTOCOL_PATH):
            raise RuntimeError("latest checkpoint identity mismatch")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        optimizer_to(runtime, optimizer, model.device)
        scheduler.load_state_dict(state["scheduler"])
        runtime.torch.random.set_rng_state(state["torch_rng_state"])
        runtime.torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        step = int(state["step"])
        batcher = DeterministicBatcher(
            train_count,
            method["micro_batch"],
            FROZEN["seed"],
            **state["batcher"],
        )
        if history_path.exists():
            rows = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
            if rows:
                selected = min(rows, key=lambda row: row["val_proxy_loss"])
                best_loss = float(selected["val_proxy_loss"])
                best_step = int(selected["step"])
                validations = len(rows)
    status_path = run_dir / "train_val_status.json"
    started = time.time()
    split_range = spec["split_ranges"]["train"]
    while step < max_steps:
        enforce_runtime_limits(run_dir, args.min_free_gib)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for micro in range(method["gradient_accumulation"]):
            indices = batcher.next_indices(runtime.np)
            batch = batch_contexts(runtime, normalized, split_range, indices, method["past_k"]).to(model.device)
            loss = model(batch) / method["gradient_accumulation"]
            if not runtime.torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            total_loss += float(loss.detach().cpu())
            atomic_json(status_path, {
                "status": "running",
                "phase": "train",
                "dataset": args.dataset,
                "step": step,
                "total_steps": max_steps,
                "micro_batch": micro + 1,
                "micro_batches_total": method["gradient_accumulation"],
                "latest_train_loss": total_loss,
                "best_val_proxy_loss": None if best_step is None else best_loss,
                "best_step": best_step,
                "validation_checks": validations,
                "early_stopping_enabled": False,
                "early_stopping_counter": 0,
                "test_accessed": False,
            })
        runtime.torch.nn.utils.clip_grad_norm_(model.base.parameters(), 1.0)
        optimizer.step()
        scheduler.step(total_loss)
        ema.update()
        step += 1
        should_validate = step % validation_interval == 0 or step == max_steps
        if should_validate:
            atomic_json(status_path, {
                "status": "running",
                "phase": "validation_proxy",
                "dataset": args.dataset,
                "step": step,
                "total_steps": max_steps,
                "latest_train_loss": total_loss,
                "best_val_proxy_loss": None if best_step is None else best_loss,
                "best_step": best_step,
                "validation_checks": validations,
                "early_stopping_enabled": False,
                "early_stopping_counter": 0,
                "test_accessed": False,
            })
            proxy = validation_proxy(
                runtime,
                model,
                ema.ema_model,
                normalized,
                spec,
                args.dataset,
                method["micro_batch"],
                max_rows=max_val_rows,
            )
            validations += 1
            row = {
                "step": step,
                "train_loss": total_loss,
                "val_proxy_loss": proxy["loss"],
                "val_rows": proxy["rows"],
                "val_batches": proxy["batches"],
                "val_seconds": proxy["seconds"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            append_jsonl(history_path, row)
            payload = checkpoint_payload(
                runtime, model, ema, optimizer, scheduler, step, batcher, args.dataset, config
            )
            atomic_torch_save(runtime, latest_path, payload)
            if proxy["loss"] < best_loss:
                best_loss = proxy["loss"]
                best_step = step
                atomic_torch_save(runtime, best_path, payload)
    if best_step is None or not best_path.exists():
        raise RuntimeError("training completed without a selected validation checkpoint")
    freeze = {
        "status": (
            "protocol_smoke_validation_freeze_complete"
            if protocol_smoke else "validation_freeze_complete"
        ),
        "dataset": args.dataset,
        "selector": "full_validation_denoising_loss_fixed_noise",
        "best_step": best_step,
        "best_val_proxy_loss": best_loss,
        "validation_checks": validations,
        "checkpoint": str(best_path),
        "checkpoint_sha256": sha256_file(best_path),
        "scaler_hashes": scaler_hashes,
        "source_commit": git_identity(args.tedm_root)["commit"],
        "protocol_sha256": sha256_file(FORMAL_PROTOCOL_PATH),
        "elapsed_seconds": time.time() - started,
        "test_accessed": False,
        "raw_validation_audit_complete": False,
        "protocol_smoke": protocol_smoke,
        "paper_level_eligible": False if protocol_smoke else None,
        "numerical_guard": NUMERICAL_GUARD,
    }
    atomic_json(run_dir / "validation_freeze.json", freeze)
    atomic_json(status_path, {**freeze, "phase": "validation_freeze", "step": max_steps})
    print(json.dumps(freeze, indent=2, sort_keys=True), flush=True)
    return freeze


def load_period_data(runtime, args, dataset, split):
    if split == "val":
        return load_train_val_data(runtime, args, dataset)
    if split != "test":
        raise RuntimeError("sampling split must be val or test")
    manifest = load_json(MANIFEST_PATH)
    spec = manifest["datasets"][dataset]
    path = dataset_file(args.data_root, spec)
    frame = runtime.pd.read_csv(path)
    if frame.columns[0].lower() != "date":
        raise RuntimeError(f"first CSV column must be date: {path}")
    values = frame.iloc[:, 1:].to_numpy(dtype="float64", copy=True)
    train_start, train_end = spec["split_ranges"]["train"]
    scaler = runtime.StandardScaler().fit(values[train_start:train_end])
    hashes = {
        "mean_sha256": array_sha256(runtime.np, scaler.mean_),
        "std_sha256": array_sha256(runtime.np, scaler.scale_),
    }
    expected = load_json(FORMAL_PROTOCOL_PATH)["datasets"][dataset]["sklearn_train_only_scaler_hashes"]
    if hashes != expected:
        raise RuntimeError(f"{dataset} train-only scaler identity mismatch")
    return scaler.transform(values).astype("float32", copy=False), spec, hashes


def rescore_parts(parts_dir, output):
    command = [
        sys.executable,
        str(REPO_ROOT / "tools" / "score_mmpd_sample_parts.py"),
        "--parts_dir", str(parts_dir),
        "--output", str(output),
    ]
    subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return load_json(output)


def sample_split(args):
    if not args.confirm_long_run:
        raise RuntimeError("sample-split requires --confirm-long-run")
    if args.split == "test" and not (args.confirm_test_access and args.confirm_frozen_config):
        raise RuntimeError("test sampling requires --confirm-test-access and --confirm-frozen-config")
    protocol_smoke = bool(getattr(args, "protocol_smoke", False))
    if protocol_smoke and args.split != "val":
        raise RuntimeError("protocol-smoke sampling permits validation only")
    require_preflight(args)
    runtime = import_runtime(args.tedm_root)
    if not runtime.torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is forbidden")
    run_dir = Path(args.run_dir)
    freeze_path = run_dir / "validation_freeze.json"
    if not freeze_path.exists():
        raise RuntimeError("validation freeze is missing")
    freeze = load_json(freeze_path)
    if freeze.get("protocol_smoke") and not protocol_smoke:
        raise RuntimeError("protocol-smoke checkpoint cannot be sampled formally")
    if protocol_smoke and not freeze.get("protocol_smoke"):
        raise RuntimeError("protocol-smoke sampling requires a smoke checkpoint")
    checkpoint = Path(freeze["checkpoint"])
    if sha256_file(checkpoint) != freeze["checkpoint_sha256"]:
        raise RuntimeError("frozen checkpoint hash mismatch")
    if args.split == "test" and not freeze.get("raw_validation_audit_complete"):
        raise RuntimeError("raw validation audit must complete before test access")
    normalized, spec, scaler_hashes = load_period_data(runtime, args, args.dataset, args.split)
    model, config = build_formal_model(runtime, args, args.dataset, spec["expected_features"])
    method = METHOD_CONFIG[args.dataset]
    ema = runtime.EMA(
        model.base,
        beta=method["ema_decay"],
        update_every=method["ema_update_interval"],
    ).to(model.device)
    state = runtime.torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("dataset") != args.dataset or state.get("protocol_sha256") != sha256_file(FORMAL_PROTOCOL_PATH):
        raise RuntimeError("frozen checkpoint protocol identity mismatch")
    model.load_state_dict(state["model"])
    ema.load_state_dict(state["ema"])
    install_exact_zero_scale_guard(ema.ema_model.noise_sch)
    model.base = ema.ema_model
    set_seed(runtime, FROZEN["seed"] + (3100 if args.split == "val" else 4100))
    split_key = "test_boundary_only" if args.split == "test" else "val"
    split_range = spec["split_ranges"][split_key]
    count = split_window_count(spec, args.split)
    if protocol_smoke:
        count = min(count, int(args.smoke_queries))
    prefix = "protocol_smoke_" if protocol_smoke else ""
    configured_parts_dir = getattr(args, "parts_dir", None)
    parts_dir = (
        Path(configured_parts_dir).resolve()
        if configured_parts_dir
        else run_dir / f"{prefix}raw_{args.split}_parts"
    )
    status_path = run_dir / f"{prefix}{args.split}_sampling_status.json"
    started = time.time()
    for index in range(count):
        enforce_runtime_limits(parts_dir, args.min_free_gib)
        context, target = context_target(
            runtime, normalized, split_range, index, past_k=method["past_k"]
        )
        target_np = target.numpy()
        part_path = parts_dir / f"part_{index:05d}.npz"
        samples_np = load_reusable_part(
            part_path, runtime, target_np, index, checkpoint_sha256=freeze["checkpoint_sha256"]
        )
        if samples_np is None:
            query_seed = FROZEN["seed"] + (3100 if args.split == "val" else 4100) + index
            set_seed(runtime, query_seed)
            samples, _ = sample_track_chunks(
                runtime, model, context, track_chunk=args.track_chunk
            )
            samples_np = samples.numpy()
            write_part(
                part_path,
                runtime,
                samples_np,
                target_np,
                index,
                checkpoint_sha256=freeze["checkpoint_sha256"],
            )
        atomic_json(status_path, {
            "status": "running",
            "phase": f"{args.split}_sampling",
            "dataset": args.dataset,
            "completed_parts": index + 1,
            "total_parts": count,
            "completed_queries": index + 1,
            "total_queries": count,
            "samples_per_query": FROZEN["samples"],
            "coverage": (index + 1) / count,
            "latest_part": str(part_path),
            "parts_dir": str(parts_dir),
            "elapsed_seconds": time.time() - started,
            "test_accessed": args.split == "test",
            "numerical_guard": NUMERICAL_GUARD,
        })
    metrics_path = run_dir / f"{prefix}raw_{args.split}_metrics.json"
    metrics = rescore_parts(parts_dir, metrics_path)
    result = {
        "status": (
            f"protocol_smoke_raw_{args.split}_complete"
            if protocol_smoke else f"raw_{args.split}_complete"
        ),
        "dataset": args.dataset,
        "split": args.split,
        "queries": count,
        "samples": FROZEN["samples"],
        "metrics": metrics,
        "checkpoint_sha256": freeze["checkpoint_sha256"],
        "scaler_hashes": scaler_hashes,
        "elapsed_seconds": time.time() - started,
        "test_accessed": args.split == "test",
        "protocol_smoke": protocol_smoke,
        "paper_level_eligible": False if protocol_smoke else None,
        "numerical_guard": NUMERICAL_GUARD,
        "parts_dir": str(parts_dir),
    }
    result_path = run_dir / f"{prefix}raw_{args.split}_result.json"
    atomic_json(result_path, result)
    atomic_json(status_path, {**result, "phase": f"{args.split}_complete"})
    if args.split == "val" and not protocol_smoke:
        freeze["raw_validation_audit_complete"] = True
        freeze["raw_validation_metrics"] = str(metrics_path)
        freeze["raw_validation_result"] = str(run_dir / "raw_val_result.json")
        freeze["raw_validation_checkpoint_sha256"] = freeze["checkpoint_sha256"]
        freeze["numerical_guard"] = NUMERICAL_GUARD
        atomic_json(freeze_path, freeze)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tedm-root", default="/home/epoc/coding/TEDM")
    parser.add_argument("--data-root", default="/home/epoc/coding/dataset")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--output")

    smoke_parser = subparsers.add_parser("smoke")
    smoke_parser.add_argument("--dataset", required=True, choices=sorted(DATASET_MODEL))
    smoke_parser.add_argument("--split", default="val", choices=["train", "val"])
    smoke_parser.add_argument("--query-index", type=int, default=0)
    smoke_parser.add_argument("--track-chunk", type=int, default=10)
    smoke_parser.add_argument("--run-dir", required=True)
    smoke_parser.add_argument("--confirm-bounded-preflight", action="store_true")

    train_parser = subparsers.add_parser("train-val")
    train_parser.add_argument("--dataset", required=True, choices=sorted(DATASET_MODEL))
    train_parser.add_argument("--run-dir", required=True)
    train_parser.add_argument("--confirm-long-run", action="store_true")
    train_parser.add_argument("--min-free-gib", type=float, default=250.0)
    train_parser.add_argument("--protocol-smoke", action="store_true")
    train_parser.add_argument("--smoke-steps", type=int, default=2)
    train_parser.add_argument("--smoke-val-rows", type=int, default=4)

    sample_parser = subparsers.add_parser("sample-split")
    sample_parser.add_argument("--dataset", required=True, choices=sorted(DATASET_MODEL))
    sample_parser.add_argument("--split", required=True, choices=["val", "test"])
    sample_parser.add_argument("--run-dir", required=True)
    sample_parser.add_argument(
        "--parts-dir",
        help="Optional physical part directory; status and result files remain under run-dir.",
    )
    sample_parser.add_argument("--track-chunk", type=int, default=100)
    sample_parser.add_argument("--confirm-long-run", action="store_true")
    sample_parser.add_argument("--confirm-test-access", action="store_true")
    sample_parser.add_argument("--confirm-frozen-config", action="store_true")
    sample_parser.add_argument("--min-free-gib", type=float, default=250.0)
    sample_parser.add_argument("--protocol-smoke", action="store_true")
    sample_parser.add_argument("--smoke-queries", type=int, default=1)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "preflight":
        payload = build_preflight(args)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["status"] == "pass" else 1
    if args.command == "smoke":
        smoke(args)
        return 0
    if args.command == "train-val":
        train_val(args)
        return 0
    if args.command == "sample-split":
        sample_split(args)
        return 0
    parser.error(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
