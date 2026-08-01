#!/usr/bin/env python3
"""Bounded, no-test TEDM compatibility and resource preflight."""

import argparse
import csv
import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "r3ddiff_analysis" / "simdiff_matched_336_192_data_manifest_v1.json"
PROTOCOL_PATH = REPO_ROOT / "r3ddiff_analysis" / "tedm_matched_336_192_preflight_protocol_v1.json"

FROZEN = {
    "seq_len": 336,
    "pred_len": 192,
    "samples": 100,
    "seed": 2021,
    "past_k": 0,
    "padding": 1,
}

DATASET_MODEL = {
    "ETTm1": "models.networks.LinearNet",
    "Traffic": "models.networks.UNet",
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


def build_preflight(args):
    protocol = load_json(PROTOCOL_PATH)
    manifest = load_json(MANIFEST_PATH)
    source = git_identity(args.tedm_root)
    datasets = {
        name: check_dataset(args.data_root, name, manifest["datasets"][name])
        for name in DATASET_MODEL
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
    payload = build_preflight(args)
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
    finally:
        sys.path[:] = original_path

    return SimpleNamespace(
        np=np,
        pd=pd,
        torch=torch,
        OmegaConf=OmegaConf,
        StandardScaler=StandardScaler,
        Model=Model,
        Sampler=TEDM,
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
    expected_hashes = load_json(PROTOCOL_PATH)["dataset_smokes"][dataset][
        "sklearn_train_only_scaler_hashes"
    ]
    if scaler_hashes != expected_hashes:
        raise RuntimeError(f"{dataset} train-only scaler identity mismatch")
    normalized = scaler.transform(values).astype("float32", copy=False)
    return normalized, spec, scaler_hashes


def context_target(runtime, normalized, split_range, index):
    start, end = split_range
    offset = start + int(index)
    required = FROZEN["seq_len"] + FROZEN["pred_len"]
    if offset < start or offset + required > end:
        raise IndexError(index)
    context = normalized[offset:offset + FROZEN["seq_len"]]
    target = normalized[offset + FROZEN["seq_len"]:offset + required]
    padded = runtime.np.concatenate([context[:1], context], axis=0)
    return (
        runtime.torch.from_numpy(padded[None]),
        runtime.torch.from_numpy(target[None]),
    )


def training_window(runtime, normalized, index):
    start = int(index)
    context = normalized[start:start + FROZEN["seq_len"]]
    if len(context) != FROZEN["seq_len"]:
        raise IndexError(index)
    padded = runtime.np.concatenate([context[:1], context], axis=0)
    return runtime.torch.from_numpy(padded[None])


def model_config(runtime, dataset, channels):
    denoiser_params = {
        "feat_size": int(channels),
        "seq_len": FROZEN["seq_len"],
        "sigma_from_t": False,
    }
    if dataset == "Traffic":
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
                "past_k": FROZEN["past_k"],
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
        sampler = runtime.Sampler(
            model.base,
            model.noise_sch.eval(),
            horizon=horizon,
            seq_len=FROZEN["seq_len"],
            past_k=FROZEN["past_k"],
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


def write_part(path, runtime, samples, target, query_index):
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
        return {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "reused": True,
        }
    temporary = path.with_suffix(".tmp.npz")
    runtime.np.savez(
        temporary,
        samples=samples,
        target=target,
        query_indices=runtime.np.asarray([query_index], dtype="int64"),
    )
    os.replace(temporary, path)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "reused": False,
    }


def load_reusable_part(path, runtime, target, query_index):
    path = Path(path)
    if not path.exists():
        return None
    with runtime.np.load(path, allow_pickle=False) as loaded:
        samples = loaded["samples"].astype("float32", copy=True)
        existing_target = loaded["target"].astype("float32", copy=False)
        indices = loaded["query_indices"].tolist()
    expected_shape = (1, FROZEN["samples"], FROZEN["pred_len"], target.shape[-1])
    if tuple(samples.shape) != expected_shape:
        raise RuntimeError(f"existing part sample shape mismatch: {path}")
    if tuple(existing_target.shape) != tuple(target.shape) or not runtime.np.array_equal(existing_target, target):
        raise RuntimeError(f"existing part target identity mismatch: {path}")
    if indices != [query_index]:
        raise RuntimeError(f"existing part query identity mismatch: {path}")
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
    train_batch = training_window(runtime, normalized, 0)
    train_stats = one_train_step(runtime, model, train_batch)
    split_range = spec["split_ranges"][args.split]
    padded_context, target = context_target(runtime, normalized, split_range, args.query_index)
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
    parser.error(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
