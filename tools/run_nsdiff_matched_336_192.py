#!/usr/bin/env python3
"""No-test adapter scaffold for protocol-matched NsDiff audits.

This tool is deliberately conservative. Its preflight and synthetic smoke
paths do not import NsDiff, install dependencies, train, sample a real model,
or open a test split. Formal NsDiff execution must be implemented only after a
separate authorization that covers dependencies, data exposure, and resources.
"""

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.score_cached_r3ddiff_samples import evaluate_scaled, load_cache_from_parts


FROZEN = {
    "seq_len": 336,
    "pred_len": 192,
    "features": "M",
    "samples": 100,
    "diffusion_steps": 20,
}

DATASET_FILES = {
    "ETTm1": Path("ETT-small/ETTm1.csv"),
    "Weather": Path("weather/weather.csv"),
    "ECL": Path("electricity/electricity.csv"),
    "Traffic": Path("traffic/traffic.csv"),
}

DATASET_SPECS = {
    "ETTm1": {"name": "ETTm1", "num_features": 7, "freq": "yt", "length": 69680},
    "Weather": {"name": "weather", "num_features": 21, "freq": "h", "length": 52696},
    "ECL": {"name": "electricity", "num_features": 321, "freq": "yt", "length": 26304},
    "Traffic": {"name": "traffic", "num_features": 862, "freq": "h", "length": 17544},
}

NSDIFF_DATASET_NAMES = {
    "ETTm1": "ETTm1",
    "Weather": "Weather",
    "ECL": "Electricity",
    "Traffic": "Traffic",
}


def parse_cuda_device_ids(device):
    text = str(device)
    if not text.startswith("cuda"):
        return []
    if text == "cuda":
        return [0]
    spec = text.split(":", 1)[1] if ":" in text else "0"
    ids = []
    for item in spec.split(","):
        item = item.strip()
        if item.startswith("cuda:"):
            item = item.split(":", 1)[1]
        if item:
            ids.append(int(item))
    return ids or [0]


def primary_cuda_device(device):
    ids = parse_cuda_device_ids(device)
    return f"cuda:{ids[0]}" if ids else str(device)


def canonical_device_request(device):
    ids = parse_cuda_device_ids(device)
    return "cuda:" + ",".join(str(idx) for idx in ids) if ids else str(device)


def shard_ranges(total, num_shards):
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    ranges = []
    for shard_idx in range(num_shards):
        start = (total * shard_idx) // num_shards
        end = (total * (shard_idx + 1)) // num_shards
        if start < end:
            ranges.append((start, end))
    return ranges


class LocalTimeSeriesDataset:
    def __init__(self, dataset_name, csv_path):
        if dataset_name not in DATASET_SPECS:
            raise ValueError(f"unsupported dataset: {dataset_name}")
        spec = DATASET_SPECS[dataset_name]
        self.r3d_dataset_name = dataset_name
        self.name = spec["name"]
        self.num_features = int(spec["num_features"])
        self.freq = spec["freq"]
        self.expected_length = int(spec["length"])
        self.file_path = str(Path(csv_path).resolve())
        self.df = pd.read_csv(self.file_path, parse_dates=["date"])
        self.dates = pd.DataFrame({"date": self.df["date"]})
        self.data = self.df.drop("date", axis=1).to_numpy(dtype=np.float32)
        self.length = int(self.data.shape[0])
        if self.data.shape[1] != self.num_features:
            raise RuntimeError(
                f"{dataset_name} feature mismatch: expected {self.num_features}, got {self.data.shape[1]}"
            )
        if self.length != self.expected_length:
            raise RuntimeError(f"{dataset_name} length mismatch: expected {self.expected_length}, got {self.length}")

    def __len__(self):
        return self.length


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_git(args, cwd):
    result = subprocess.run(["git"] + args, cwd=str(cwd), check=True, text=True, stdout=subprocess.PIPE)
    return result.stdout.strip()


def nsdiff_identity(nsdiff_root):
    root = Path(nsdiff_root).resolve()
    if not (root / ".git").is_dir():
        raise RuntimeError(f"NsDiff root is not a git repository: {root}")
    return {
        "path": str(root),
        "commit": run_git(["rev-parse", "HEAD"], root),
        "branch": run_git(["rev-parse", "--abbrev-ref", "HEAD"], root),
        "status_short": run_git(["status", "--short"], root),
        "requirements_sha256": sha256_file(root / "requirements.txt") if (root / "requirements.txt").exists() else None,
        "nsdiff_py_sha256": sha256_file(root / "src/experiments/NsDiff.py"),
        "prob_forecast_py_sha256": sha256_file(root / "src/experiments/prob_forecast.py"),
        "config_sha256": sha256_file(root / "configs/nsdiff.yml"),
    }


class TestCallVisitor(ast.NodeVisitor):
    def __init__(self):
        self.calls = []
        self.current_function = None

    def visit_FunctionDef(self, node):
        previous = self.current_function
        self.current_function = node.name
        self.generic_visit(node)
        self.current_function = previous

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "_test":
            self.calls.append({"function": self.current_function, "line": node.lineno})
        self.generic_visit(node)


def audit_stock_test_calls(nsdiff_root):
    path = Path(nsdiff_root).resolve() / "src/experiments/NsDiff.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    visitor = TestCallVisitor()
    visitor.visit(tree)
    return visitor.calls


def local_dataset_manifest(data_root):
    root = Path(data_root).resolve()
    rows = {}
    missing = []
    for dataset, rel_path in DATASET_FILES.items():
        path = root / rel_path
        if not path.exists():
            missing.append({"dataset": dataset, "path": str(path)})
            continue
        rows[dataset] = {
            "r3d_dataset": dataset,
            "nsdiff_dataset_type": NSDIFF_DATASET_NAMES[dataset],
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return {"root": str(root), "datasets": rows, "missing": missing}


def dataset_csv_path(dataset_name, data_root):
    rel_path = DATASET_FILES[dataset_name]
    return Path(data_root).resolve() / rel_path


def load_local_dataset(dataset_name, data_root):
    path = dataset_csv_path(dataset_name, data_root)
    if not path.exists():
        raise FileNotFoundError(path)
    return LocalTimeSeriesDataset(dataset_name, path)


def split_ranges(dataset_name, length, window, horizon, steps, train_ratio=0.7, test_ratio=0.2, uniform_eval=True):
    if dataset_name == "ETTm1":
        train_start, train_end = 0, 12 * 30 * 24 * 4
        val_start = 12 * 30 * 24 * 4 - window - horizon + 1
        val_end = 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4
        test_start = 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - window - horizon + 1
        test_end = 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4
        if test_end > length:
            raise RuntimeError(f"ETTm1 split exceeds length: test_end={test_end}, length={length}")
        return {
            "train": [train_start, train_end],
            "val": [val_start, val_end],
            "test_boundary_only": [test_start, test_end],
        }

    train_size = int(train_ratio * length)
    test_size = int(test_ratio * length)
    val_size = length - train_size - test_size
    if uniform_eval:
        val_start = train_size - window - horizon + 1
        val_end = val_size + train_size
        test_start = length - test_size - window - horizon + 1
        test_end = length
    else:
        val_start = train_size
        val_end = val_size + train_size
        test_start = length - test_size
        test_end = length
    if min(val_start, test_start) < 0:
        raise RuntimeError(f"{dataset_name} split start is negative")
    return {
        "train": [0, train_size],
        "val": [val_start, val_end],
        "test_boundary_only": [test_start, test_end],
    }


def build_train_val_only_loaders(
    dataset_name,
    data_root,
    window=336,
    horizon=1,
    steps=192,
    batch_size=32,
    num_workers=0,
    train_ratio=0.7,
    test_ratio=0.2,
):
    from torch.utils.data import DataLoader
    from torch_timeseries.core import TimeseriesSubset
    from torch_timeseries.dataloader.wrapper import MultiStepTimeFeatureSet
    from torch_timeseries.scaler import StandardScaler

    dataset = load_local_dataset(dataset_name, data_root)
    ranges = split_ranges(dataset_name, len(dataset), window, horizon, steps, train_ratio, test_ratio)
    train_subset = TimeseriesSubset(dataset, range(ranges["train"][0], ranges["train"][1]))
    val_subset = TimeseriesSubset(dataset, range(ranges["val"][0], ranges["val"][1]))

    scaler = StandardScaler()
    scaler.fit(train_subset.data)
    train_dataset = MultiStepTimeFeatureSet(
        train_subset,
        scaler=scaler,
        time_enc=3,
        window=window,
        horizon=horizon,
        steps=steps,
        freq=dataset.freq,
        single_variate=False,
        scaler_fit=False,
    )
    val_dataset = MultiStepTimeFeatureSet(
        val_subset,
        scaler=scaler,
        time_enc=3,
        window=window,
        horizon=horizon,
        steps=steps,
        freq=dataset.freq,
        single_variate=False,
        scaler_fit=False,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return {
        "dataset": dataset,
        "ranges": ranges,
        "scaler": scaler,
        "train_subset": train_subset,
        "val_subset": val_subset,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
    }


def build_test_loader_with_train_scaler(
    dataset_name,
    data_root,
    window=336,
    horizon=1,
    steps=192,
    batch_size=32,
    num_workers=0,
    train_ratio=0.7,
    test_ratio=0.2,
):
    from torch.utils.data import DataLoader
    from torch_timeseries.core import TimeseriesSubset
    from torch_timeseries.dataloader.wrapper import MultiStepTimeFeatureSet
    from torch_timeseries.scaler import StandardScaler

    dataset = load_local_dataset(dataset_name, data_root)
    ranges = split_ranges(dataset_name, len(dataset), window, horizon, steps, train_ratio, test_ratio)
    train_subset = TimeseriesSubset(dataset, range(ranges["train"][0], ranges["train"][1]))
    test_subset = TimeseriesSubset(dataset, range(ranges["test_boundary_only"][0], ranges["test_boundary_only"][1]))

    scaler = StandardScaler()
    scaler.fit(train_subset.data)
    test_dataset = MultiStepTimeFeatureSet(
        test_subset,
        scaler=scaler,
        time_enc=3,
        window=window,
        horizon=horizon,
        steps=steps,
        freq=dataset.freq,
        single_variate=False,
        scaler_fit=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return {
        "dataset": dataset,
        "ranges": ranges,
        "scaler": scaler,
        "train_subset": train_subset,
        "test_subset": test_subset,
        "test_dataset": test_dataset,
        "test_loader": test_loader,
    }


def hash_array(array):
    arr = np.ascontiguousarray(array)
    return hashlib.sha256(arr.view(np.uint8)).hexdigest()


@contextmanager
def temporary_cwd(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def ensure_frozen_args(args):
    mismatches = {}
    for key in ("seq_len", "pred_len", "features", "samples", "diffusion_steps"):
        if getattr(args, key) != FROZEN[key]:
            mismatches[key] = {"expected": FROZEN[key], "actual": getattr(args, key)}
    if mismatches:
        raise RuntimeError(f"Frozen protocol mismatch: {mismatches}")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def preflight(args):
    ensure_frozen_args(args)
    identity = nsdiff_identity(args.nsdiff_root)
    test_calls = audit_stock_test_calls(args.nsdiff_root)
    data = local_dataset_manifest(args.data_root)
    payload = {
        "status": "no_test_preflight_complete",
        "test_access": "forbidden",
        "formal_execution_authorized": False,
        "dependency_install_authorized": False,
        "download_authorized": False,
        "large_artifact_mutation_authorized": False,
        "frozen_protocol": FROZEN,
        "nsdiff": identity,
        "stock_runner_test_calls": test_calls,
        "stock_runner_test_access_risk": bool(test_calls),
        "data": data,
        "runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "argv": sys.argv,
        },
    }
    if args.output:
        write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return 0 if not data["missing"] else 2


def nsdiff_to_r3d_samples(pred_bhcs):
    """Convert NsDiff inference output `(B,H,C,S)` to `(B,S,H,C)`."""
    arr = np.asarray(pred_bhcs, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"expected 4D NsDiff predictions, got {arr.shape}")
    return np.transpose(arr, (0, 3, 1, 2)).astype(np.float32, copy=False)


def validate_raw_ensemble(samples, target, expected_samples=100, expected_horizon=192):
    samples = np.asarray(samples)
    target = np.asarray(target)
    if samples.ndim != 4:
        raise ValueError(f"samples must be `(B,S,H,C)`, got {samples.shape}")
    if target.ndim != 3:
        raise ValueError(f"target must be `(B,H,C)`, got {target.shape}")
    if samples.shape[0] != target.shape[0] or samples.shape[2:] != target.shape[1:]:
        raise ValueError(f"samples/target shape mismatch: {samples.shape} vs {target.shape}")
    if samples.shape[1] != expected_samples:
        raise ValueError(f"sample count mismatch: expected {expected_samples}, got {samples.shape[1]}")
    if samples.shape[2] != expected_horizon:
        raise ValueError(f"horizon mismatch: expected {expected_horizon}, got {samples.shape[2]}")


def export_synthetic_validation(args):
    ensure_frozen_args(args)
    rng = np.random.default_rng(args.seed)
    channels = int(args.channels)
    rows = int(args.rows)
    target = rng.normal(size=(rows, args.pred_len, channels)).astype(np.float32)
    pred_bhcs = target[..., None] + rng.normal(scale=0.25, size=(rows, args.pred_len, channels, args.samples)).astype(np.float32)
    samples = nsdiff_to_r3d_samples(pred_bhcs)
    validate_raw_ensemble(samples, target, args.samples, args.pred_len)
    mu = samples.mean(axis=1).astype(np.float32)
    prior_y = mu.copy()
    out_root = Path(args.output_root)
    part_dir = out_root / "sample_part_cache" / "val_sample_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    part_path = part_dir / "part_00000.npz"
    tmp_path = part_dir / "part_00000.npz.tmp"
    with open(tmp_path, "wb") as handle:
        np.savez(
            handle,
            samples=samples,
            target=target,
            mu=mu,
            prior_y=prior_y,
            split_name=np.array("val"),
            test_access=np.array("forbidden"),
            synthetic=np.array(1, dtype=np.int8),
            query_indices=np.arange(rows, dtype=np.int64),
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, part_path)
    metrics = evaluate_scaled(load_cache_from_parts(str(out_root), "val"), 1.0, 1.0, chunk_size=max(1, rows))
    manifest = {
        "status": "synthetic_validation_export_complete",
        "test_access": "forbidden",
        "synthetic": True,
        "formal_baseline_result": False,
        "shape": {
            "nsdiff_pred_bhcs": list(pred_bhcs.shape),
            "r3d_samples_bshc": list(samples.shape),
            "target_bhc": list(target.shape),
        },
        "part": {
            "path": str(part_path),
            "sha256": sha256_file(part_path),
            "rows": rows,
        },
        "metrics_from_same_raw_ensemble": {
            "sample_mean_mse": metrics["sample_mean_mse"],
            "sample_mean_mae": metrics["sample_mean_mae"],
            "crps_sample": metrics["crps_sample"],
            "crps_sum_quantile_d3u": metrics["crps_sum_quantile_d3u"],
            "picp90": metrics["picp90"],
        },
    }
    write_json(out_root / "validation_smoke_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return 0


def write_sample_part(part_path, *, samples, target, mu, prior_y, split_name, query_indices, metadata=None):
    part_path = Path(part_path)
    part_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = part_path.with_name(part_path.name + ".tmp")
    payload = {
        "samples": samples.astype(np.float32, copy=False),
        "target": target.astype(np.float32, copy=False),
        "mu": mu.astype(np.float32, copy=False),
        "prior_y": prior_y.astype(np.float32, copy=False),
        "split_name": np.array(split_name),
        "query_indices": np.asarray(query_indices, dtype=np.int64),
    }
    if metadata:
        for key, value in metadata.items():
            payload[key] = np.array(value)
    with open(tmp_path, "wb") as handle:
        np.savez_compressed(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, part_path)


def existing_part_rows(part_path, expected_samples, expected_horizon, expected_channels):
    part_path = Path(part_path)
    if not part_path.exists():
        return None
    try:
        with np.load(part_path, allow_pickle=False) as loaded:
            samples = loaded["samples"]
            target = loaded["target"]
            if samples.ndim != 4 or target.ndim != 3:
                return None
            if samples.shape[1:] != (expected_samples, expected_horizon, expected_channels):
                return None
            if target.shape != (samples.shape[0], expected_horizon, expected_channels):
                return None
            return int(samples.shape[0])
    except Exception:
        return None


def tensor_shape(value):
    return [int(dim) for dim in value.shape]


def loader_smoke(args):
    ensure_frozen_args(args)
    datasets = list(DATASET_FILES) if args.dataset == "all" else [args.dataset]
    results = {}
    for dataset_name in datasets:
        built = build_train_val_only_loaders(
            dataset_name,
            args.data_root,
            window=args.seq_len,
            horizon=args.horizon,
            steps=args.pred_len,
            batch_size=args.batch_size,
            num_workers=0,
            train_ratio=args.train_ratio,
            test_ratio=args.test_ratio,
        )
        train_batch = next(iter(built["train_loader"]))
        val_batch = next(iter(built["val_loader"]))
        scaler = built["scaler"]
        dataset = built["dataset"]
        results[dataset_name] = {
            "status": "loader_smoke_complete",
            "test_access": "forbidden",
            "test_dataset_instantiated": False,
            "test_loader_instantiated": False,
            "data_path": dataset.file_path,
            "data_sha256": sha256_file(dataset.file_path),
            "num_rows": dataset.length,
            "num_features": dataset.num_features,
            "freq": dataset.freq,
            "split_ranges": built["ranges"],
            "subset_lengths": {
                "train": len(built["train_subset"]),
                "val": len(built["val_subset"]),
                "test_boundary_only": built["ranges"]["test_boundary_only"][1] - built["ranges"]["test_boundary_only"][0],
            },
            "window_counts": {
                "train": len(built["train_dataset"]),
                "val": len(built["val_dataset"]),
            },
            "train_batch_shapes": [tensor_shape(item) for item in train_batch],
            "val_batch_shapes": [tensor_shape(item) for item in val_batch],
            "scaler": {
                "fit_source": "train_subset_only",
                "mean_shape": tensor_shape(scaler.mean),
                "std_shape": tensor_shape(scaler.std),
                "mean_sha256": hash_array(scaler.mean),
                "std_sha256": hash_array(scaler.std),
            },
        }
    payload = {
        "status": "all_loader_smokes_complete",
        "test_access": "forbidden",
        "frozen_protocol": FROZEN,
        "datasets": results,
        "runner": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "argv": sys.argv,
        },
    }
    if args.output:
        write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return 0


def launch_protocol(args):
    ensure_frozen_args(args)
    identity = nsdiff_identity(args.nsdiff_root)
    data = local_dataset_manifest(args.data_root)
    run_id = args.run_id or "<RUN_ID>"
    device_request = canonical_device_request(args.device)
    device_ids = parse_cuda_device_ids(device_request)
    output_root = (
        Path("r3ddiff_analysis")
        / "nsdiff_matched_336_192"
        / args.dataset
        / f"seed_{args.seed}"
        / run_id
    )
    payload = {
        "status": "launch_protocol_requires_user_confirmation",
        "formal_execution_authorized": False,
        "test_access_authorized": False,
        "dataset": args.dataset,
        "frozen_protocol": FROZEN,
        "seed": args.seed,
        "training": {
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "horizon": args.horizon,
            "device": device_request,
            "primary_device": primary_cuda_device(device_request),
            "parallel_device_ids": device_ids,
            "parallel_mode": "torch.nn.DataParallel" if len(device_ids) > 1 else "single_device",
            "validation_sampling_mode": "primary_device_unwrapped" if len(device_ids) > 1 else "single_device",
            "validation_selection_metric": "raw validation sample CRPS",
            "stock_test_calls_disabled": True,
            "loader": "local-data no-download train/val-only",
        },
        "source_identity": identity,
        "data_identity": data["datasets"].get(args.dataset),
        "output_root": str(output_root),
        "commands": {
            "preflight": (
                ".venv/bin/python tools/run_nsdiff_matched_336_192.py preflight "
                f"--output {output_root}/preflight.json"
            ),
            "loader_smoke": (
                ".venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke "
                f"--dataset {args.dataset} --output {output_root}/loader_smoke.json"
            ),
            "train_val": (
                "PYTHONPATH=/root/coding/NsDiff .venv/bin/python "
                "tools/run_nsdiff_matched_336_192.py train-val "
                f"--dataset {args.dataset} --output-root {output_root} "
                f"--seed {args.seed} --epochs {args.epochs} --patience {args.patience} "
                f"--batch-size {args.batch_size} --num-worker 0 --device {device_request} --confirm-long-run"
            ),
        },
        "budget_estimate": {
            "gpu": "four RTX 2080 Ti via torch.nn.DataParallel for ETTm1 initial run",
            "wall_time": "4--14 h for ETTm1 train/validation package, subject to DataParallel overhead",
            "disk": "10--40 GiB before any full-test raw sample export",
            "test_export_extra": "requires separate confirmation; estimate 10--60 GiB for ETTm1",
        },
        "recovery_design": [
            "write immutable manifests before each phase",
            "save checkpoint and optimizer state after each epoch",
            "validation sample/export parts must be atomic and resumable",
            "same-root resume must verify source, data, config, checkpoint, and completed part hashes",
        ],
        "stop_conditions": [
            "any test dataset or loader instantiation before explicit test confirmation",
            "any auto-download attempt",
            "dataset hash or split/scaler mismatch",
            "stock NsDiff run loop reached",
            "CUDA/NVML failure; no CPU fallback",
            "resource envelope exceeded",
            "non-finite loss or metrics",
            "raw output shape not convertible to (B,S,H,C)",
        ],
        "separate_test_access_request": (
            "After validation freeze, present checkpoint/config/data hashes, validation metrics, "
            "full test budget, and stop conditions before any test loader/export/scoring."
        ),
    }
    if args.output:
        write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return 0


def build_no_test_nsdiff_forecast_class(nsdiff_root):
    nsdiff_root = Path(nsdiff_root).resolve()
    if str(nsdiff_root) not in sys.path:
        sys.path.insert(0, str(nsdiff_root))
    from src.experiments.NsDiff import NsDiffForecast
    import torch

    class AttributeForwardingDataParallel(torch.nn.DataParallel):
        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.module, name)

        def state_dict(self, *args, **kwargs):
            return self.module.state_dict(*args, **kwargs)

        def load_state_dict(self, state_dict, strict=True):
            return self.module.load_state_dict(state_dict, strict=strict)

    class MatchedNoTestNsDiffForecast(NsDiffForecast):
        def _init_model(self):
            super()._init_model()
            device_ids = list(getattr(self, "_matched_parallel_device_ids", []))
            if len(device_ids) <= 1:
                self._matched_parallel = {
                    "enabled": False,
                    "device_ids": device_ids,
                    "mode": "single_device",
                }
                return
            self.model = AttributeForwardingDataParallel(self.model, device_ids=device_ids)
            self.cond_pred_model = AttributeForwardingDataParallel(self.cond_pred_model, device_ids=device_ids)
            self.cond_pred_model_g = AttributeForwardingDataParallel(self.cond_pred_model_g, device_ids=device_ids)
            self._matched_parallel = {
                "enabled": True,
                "device_ids": device_ids,
                "mode": "torch.nn.DataParallel",
                "primary_device": self.device,
                "validation_sampling_mode": "primary_device_unwrapped",
            }

        @contextmanager
        def _validation_models_unwrapped(self):
            parallel = getattr(self, "_matched_parallel", {})
            if not parallel.get("enabled"):
                yield
                return
            wrapped = (self.model, self.cond_pred_model, self.cond_pred_model_g)
            try:
                self.model = self.model.module
                self.cond_pred_model = self.cond_pred_model.module
                self.cond_pred_model_g = self.cond_pred_model_g.module
                yield
            finally:
                self.model, self.cond_pred_model, self.cond_pred_model_g = wrapped

        def _init_data_loader(self, shuffle=True, fast_test=True, fast_val=True):
            built = build_train_val_only_loaders(
                self._matched_dataset_name,
                self._matched_data_root,
                window=self.windows,
                horizon=self.horizon,
                steps=self.pred_len,
                batch_size=self.batch_size,
                num_workers=self.num_worker,
                train_ratio=self.train_ratio,
                test_ratio=self.test_ratio,
            )
            self.dataset = built["dataset"]
            self.scaler = built["scaler"]
            self.train_loader = built["train_loader"]
            self.val_loader = built["val_loader"]
            self.train_steps = len(built["train_dataset"])
            self.val_steps = len(built["val_dataset"])
            self.test_steps = 0
            self._matched_loader_identity = {
                "test_access": "forbidden",
                "test_dataset_instantiated": False,
                "test_loader_instantiated": False,
                "data_path": self.dataset.file_path,
                "data_sha256": sha256_file(self.dataset.file_path),
                "num_rows": self.dataset.length,
                "num_features": self.dataset.num_features,
                "freq": self.dataset.freq,
                "split_ranges": built["ranges"],
                "window_counts": {
                    "train": self.train_steps,
                    "val": self.val_steps,
                },
                "scaler": {
                    "fit_source": "train_subset_only",
                    "mean_shape": tensor_shape(self.scaler.mean),
                    "std_shape": tensor_shape(self.scaler.std),
                    "mean_sha256": hash_array(self.scaler.mean),
                    "std_sha256": hash_array(self.scaler.std),
                },
            }
            print(f"train steps: {self.train_steps}")
            print(f"val steps: {self.val_steps}")
            print("test steps: forbidden")

        def _evaluate(self, dataloader):
            import torch

            with torch.no_grad():
                return super()._evaluate(dataloader)

        def _val(self):
            validation_ids = list(getattr(self, "_matched_validation_device_ids", []))
            if len(validation_ids) > 1:
                return self._distributed_val(validation_ids)
            with self._validation_models_unwrapped():
                return super()._val()

        def _distributed_val(self, validation_ids):
            import torch

            epoch_number = int(self.current_epoch) + 1
            shard_root = Path(self.run_save_dir) / "validation_shards" / f"epoch_{epoch_number:05d}"
            checkpoint_dir = shard_root / "checkpoint"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), checkpoint_dir / "model.pth")
            torch.save(self.cond_pred_model.state_dict(), checkpoint_dir / "cond_pred_model.pth")
            torch.save(self.cond_pred_model_g.state_dict(), checkpoint_dir / "cond_pred_model_g.pth")

            ranges = shard_ranges(len(self.val_loader.dataset), len(validation_ids))
            if len(ranges) != len(validation_ids):
                raise RuntimeError(f"validation shard range mismatch: ranges={ranges}, devices={validation_ids}")
            self._run_print(
                f"Distributed validating epoch {epoch_number}: "
                f"{len(self.val_loader.dataset)} validation windows across devices {validation_ids}"
            )

            env = os.environ.copy()
            nsdiff_root = str(Path(getattr(self, "_matched_nsdiff_root", "/root/coding/NsDiff")).resolve())
            env["PYTHONPATH"] = nsdiff_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            processes = []
            script = str(Path(__file__).resolve())
            for shard_idx, ((start, end), device_id) in enumerate(zip(ranges, validation_ids)):
                output_path = shard_root / f"shard_{shard_idx:02d}.json"
                stdout_path = shard_root / f"shard_{shard_idx:02d}.stdout.log"
                stderr_path = shard_root / f"shard_{shard_idx:02d}.stderr.log"
                cmd = [
                    sys.executable,
                    script,
                    "--seq-len",
                    str(self.windows),
                    "--pred-len",
                    str(self.pred_len),
                    "--features",
                    str(self.args.features),
                    "--samples",
                    str(self.diffusion_config.testing.n_z_samples),
                    "--diffusion-steps",
                    str(self.diffusion_steps),
                    "validation-shard",
                    "--dataset",
                    self._matched_dataset_name,
                    "--nsdiff-root",
                    nsdiff_root,
                    "--data-root",
                    self._matched_data_root,
                    "--checkpoint-dir",
                    str(checkpoint_dir),
                    "--output-root",
                    str(getattr(self, "_matched_output_root", Path(self.run_save_dir).parents[4])),
                    "--output",
                    str(output_path),
                    "--seed",
                    str(getattr(self, "_matched_seed", 2021)),
                    "--batch-size",
                    str(self.batch_size),
                    "--num-worker",
                    str(self.num_worker),
                    "--device",
                    f"cuda:{device_id}",
                    "--val-start",
                    str(start),
                    "--val-end",
                    str(end),
                    "--shard-index",
                    str(shard_idx),
                    "--train-ratio",
                    str(self.train_ratio),
                    "--test-ratio",
                    str(self.test_ratio),
                ]
                with open(stdout_path, "wb") as stdout_handle, open(stderr_path, "wb") as stderr_handle:
                    proc = subprocess.Popen(cmd, stdout=stdout_handle, stderr=stderr_handle, env=env, cwd=str(REPO_ROOT))
                processes.append(
                    {
                        "process": proc,
                        "cmd": cmd,
                        "output": output_path,
                        "stdout": stdout_path,
                        "stderr": stderr_path,
                        "range": [start, end],
                        "device": f"cuda:{device_id}",
                        "shard_index": shard_idx,
                    }
                )

            shard_rows = []
            for item in processes:
                rc = item["process"].wait()
                if rc != 0:
                    raise RuntimeError(
                        f"validation shard {item['shard_index']} failed rc={rc}; "
                        f"stdout={item['stdout']} stderr={item['stderr']}"
                    )
                with open(item["output"], encoding="utf-8") as handle:
                    payload = json.load(handle)
                if payload.get("status") != "validation_shard_complete":
                    raise RuntimeError(f"validation shard {item['shard_index']} incomplete: {payload.get('status')}")
                if payload.get("test_access") != "forbidden":
                    raise RuntimeError(f"validation shard {item['shard_index']} touched test access")
                shard_rows.append(payload)

            result = aggregate_validation_shards(shard_rows)
            summary = {
                "status": "distributed_validation_complete",
                "test_access": "forbidden",
                "epoch": epoch_number,
                "device_ids": validation_ids,
                "ranges": ranges,
                "metrics": result,
                "shards": shard_rows,
            }
            write_json(shard_root / "summary.json", summary)
            self._run_print(f"distributed_vali_results: {result}")
            return result

        def _test(self):
            raise RuntimeError("Matched NsDiff no-test runner forbids _test() before explicit test access.")

        def run_train_val_no_test(self, seed):
            import numpy as _np
            import torch
            from torch_timeseries.utils.model_stats import count_parameters
            from torch_timeseries.utils.reproduce import reproducible

            self._setup_run(seed)
            if self._check_run_exist(seed):
                self._resume_run(seed)

            self._run_print(f"no-test run : {self.current_run} in seed: {seed}")
            parameter_tables, model_parameters_num = count_parameters(self.model)
            self._run_print(f"parameter_tables: {parameter_tables}")
            self._run_print(f"model parameters: {model_parameters_num}")
            epoch_history = []

            while self.current_epoch < self.epochs:
                epoch_start_time = time.time()
                if self.early_stopper.early_stop is True:
                    self._run_print(
                        f"val crps no decreased for patience={self.patience} epochs, early stopping ...."
                    )
                    break

                reproducible(seed + self.current_epoch)
                train_losses = self._train()
                train_loss = float(_np.mean(train_losses))
                if not _np.isfinite(train_loss):
                    raise RuntimeError(f"non-finite train loss at epoch {self.current_epoch + 1}: {train_loss}")

                val_result = self._val()
                if "crps" not in val_result:
                    raise RuntimeError(f"validation result lacks crps: {val_result}")
                for key, value in val_result.items():
                    if not _np.isfinite(float(value)):
                        raise RuntimeError(f"non-finite validation metric {key}={value}")

                self.current_epoch = self.current_epoch + 1
                self.early_stopper(
                    val_result["crps"],
                    model={
                        "model": self.model,
                        "cond_pred_model": self.cond_pred_model,
                        "cond_pred_model_g": self.cond_pred_model_g,
                    },
                )
                self._save_run_check_point(seed)
                row = {
                    "epoch": self.current_epoch,
                    "seconds": time.time() - epoch_start_time,
                    "train_loss": train_loss,
                    "val": {key: float(value) for key, value in val_result.items()},
                    "selection_metric": "val.crps",
                    "test_access": "forbidden",
                }
                epoch_history.append(row)
                with open(os.path.join(self.run_save_dir, "validation_history.jsonl"), "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")

            self._load_best_model()
            freeze = {
                "status": "validation_freeze_complete",
                "test_access": "forbidden",
                "selection_metric": "val.crps",
                "best_val_crps": float(self.early_stopper.val_loss_min),
                "epochs_completed": int(self.current_epoch),
                "early_stop": bool(self.early_stopper.early_stop),
                "run_save_dir": self.run_save_dir,
                "best_checkpoints": {
                    "model": self.best_checkpoint_filepath,
                    "cond_pred_model": self.best_cond_checkpoint_filepath,
                    "cond_pred_model_g": self.best_cond_g_checkpoint_filepath,
                },
                "loader_identity": self._matched_loader_identity,
                "epoch_history": epoch_history,
            }
            return freeze

    return MatchedNoTestNsDiffForecast


def build_train_val_forecast(args):
    ForecastClass = build_no_test_nsdiff_forecast_class(args.nsdiff_root)
    device_ids = parse_cuda_device_ids(args.device)
    exp = ForecastClass(
        dataset_type=NSDIFF_DATASET_NAMES[args.dataset],
        data_path=str(Path(args.data_root).resolve()),
        windows=args.seq_len,
        pred_len=args.pred_len,
        horizon=args.horizon,
        batch_size=args.batch_size,
        num_worker=args.num_worker,
        save_dir=str(Path(args.output_root).resolve()),
        epochs=args.epochs,
        patience=args.patience,
        device=primary_cuda_device(args.device),
        diffusion_steps=args.diffusion_steps,
        num_samples=args.samples,
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
        invtrans_loss=False,
    )
    exp._matched_dataset_name = args.dataset
    exp._matched_data_root = str(Path(args.data_root).resolve())
    exp._matched_parallel_device_ids = device_ids
    validation_device = getattr(args, "validation_device", "")
    exp._matched_validation_device_ids = parse_cuda_device_ids(validation_device) if validation_device else []
    exp._matched_nsdiff_root = str(Path(args.nsdiff_root).resolve())
    exp._matched_output_root = str(Path(args.output_root).resolve())
    exp._matched_seed = int(args.seed)
    return exp


def assert_cuda_available_for_long_run(device):
    if not str(device).startswith("cuda"):
        raise RuntimeError(f"long NsDiff training requires CUDA device, got {device}; CPU fallback is forbidden")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; CPU fallback is forbidden")
    device_ids = parse_cuda_device_ids(device)
    count = torch.cuda.device_count()
    missing = [idx for idx in device_ids if idx < 0 or idx >= count]
    if missing:
        raise RuntimeError(f"requested CUDA device ids are unavailable: {missing}; visible CUDA device count={count}")


def run_train_val(args):
    ensure_frozen_args(args)
    assert_cuda_available_for_long_run(args.device)
    identity = nsdiff_identity(args.nsdiff_root)
    output_root = Path(args.output_root).resolve()
    args.output_root = str(output_root)
    args.device = canonical_device_request(args.device)
    device_ids = parse_cuda_device_ids(args.device)
    output_root.mkdir(parents=True, exist_ok=True)
    launch_manifest = {
        "status": "train_val_launch_started",
        "test_access": "forbidden",
        "dataset": args.dataset,
        "frozen_protocol": FROZEN,
        "source_identity": identity,
        "training_request": {
            "seed": args.seed,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "horizon": args.horizon,
            "num_worker": args.num_worker,
            "device": args.device,
            "primary_device": primary_cuda_device(args.device),
            "parallel_device_ids": device_ids,
            "parallel_mode": "torch.nn.DataParallel" if len(device_ids) > 1 else "single_device",
            "validation_sampling_mode": (
                "query_sharded_single_gpu_workers"
                if len(parse_cuda_device_ids(getattr(args, "validation_device", ""))) > 1
                else ("primary_device_unwrapped" if len(device_ids) > 1 else "single_device")
            ),
            "validation_device": getattr(args, "validation_device", ""),
            "selection_metric": "val.crps",
        },
        "stop_conditions": [
            "any _test() call",
            "any test dataset or loader instantiation before explicit test confirmation",
            "any auto-download attempt",
            "dataset hash or split/scaler mismatch",
            "CUDA/NVML failure; no CPU fallback",
            "resource envelope exceeded",
            "non-finite loss or metrics",
        ],
    }
    write_json(output_root / "train_val_launch_manifest.json", launch_manifest)
    with temporary_cwd(Path(args.nsdiff_root).resolve()):
        exp = build_train_val_forecast(args)
        freeze = exp.run_train_val_no_test(args.seed)
    write_json(output_root / "validation_freeze.json", freeze)
    if args.output:
        write_json(args.output, freeze)
    print(json.dumps(freeze, indent=2, sort_keys=True), flush=True)
    return 0


def aggregate_validation_shards(shards):
    if not shards:
        raise RuntimeError("no validation shards to aggregate")
    total_rows = sum(int(item["rows"]) for item in shards)
    if total_rows <= 0:
        raise RuntimeError("validation shards contain no rows")
    total_elements = sum(int(item["weights"]["element_count"]) for item in shards)
    total_sum_elements = sum(int(item["weights"]["sum_count"]) for item in shards)
    if total_elements <= 0 or total_sum_elements <= 0:
        raise RuntimeError("invalid validation shard weights")
    result = {}
    for key in ("crps", "mae", "mse", "picp", "qice"):
        weight_name = "element_count"
        denom = total_elements
        result[key] = sum(float(item["metrics"][key]) * int(item["weights"][weight_name]) for item in shards) / denom
    result["crps_sum"] = (
        sum(float(item["metrics"]["crps_sum"]) * int(item["weights"]["sum_count"]) for item in shards)
        / total_sum_elements
    )
    mse_for_rmse = sum((float(item["metrics"]["rmse"]) ** 2) * int(item["weights"]["element_count"]) for item in shards)
    result["rmse"] = float(np.sqrt(mse_for_rmse / total_elements))
    return {key: float(value) for key, value in result.items()}


def validation_shard(args):
    ensure_frozen_args(args)
    assert_cuda_available_for_long_run(args.device)
    if args.val_start < 0 or args.val_end <= args.val_start:
        raise RuntimeError(f"invalid validation shard range: [{args.val_start}, {args.val_end})")
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from torch.utils.data import DataLoader, Subset
    from torch_timeseries.utils.reproduce import reproducible

    reproducible(args.seed + int(args.shard_index))
    built = build_train_val_only_loaders(
        args.dataset,
        args.data_root,
        window=args.seq_len,
        horizon=args.horizon,
        steps=args.pred_len,
        batch_size=args.batch_size,
        num_workers=args.num_worker,
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
    )
    dataset = built["dataset"]
    val_dataset = built["val_dataset"]
    if args.val_end > len(val_dataset):
        raise RuntimeError(f"validation shard end exceeds val dataset length: {args.val_end} > {len(val_dataset)}")
    shard_dataset = Subset(val_dataset, range(args.val_start, args.val_end))
    shard_loader = DataLoader(shard_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_worker)

    with temporary_cwd(Path(args.nsdiff_root).resolve()):
        exp = build_train_val_forecast(args)
        exp._setup_run(args.seed)
        exp.val_loader = shard_loader
        exp.val_steps = len(shard_dataset)
        exp.test_steps = 0
        checkpoint_dir = Path(args.checkpoint_dir).resolve()
        exp.model.load_state_dict(torch.load(checkpoint_dir / "model.pth", map_location=exp.device))
        exp.cond_pred_model.load_state_dict(torch.load(checkpoint_dir / "cond_pred_model.pth", map_location=exp.device))
        exp.cond_pred_model_g.load_state_dict(torch.load(checkpoint_dir / "cond_pred_model_g.pth", map_location=exp.device))
        exp.model.eval()
        exp.cond_pred_model.eval()
        exp.cond_pred_model_g.eval()
        with torch.no_grad(), exp._validation_models_unwrapped():
            metrics = exp._evaluate(shard_loader)

    rows = len(shard_dataset)
    payload = {
        "status": "validation_shard_complete",
        "test_access": "forbidden",
        "test_dataset_instantiated": False,
        "test_loader_instantiated": False,
        "dataset": args.dataset,
        "shard_index": int(args.shard_index),
        "device": args.device,
        "range": [int(args.val_start), int(args.val_end)],
        "rows": int(rows),
        "frozen_protocol": FROZEN,
        "data_identity": {
            "path": dataset.file_path,
            "sha256": sha256_file(dataset.file_path),
            "num_rows": dataset.length,
            "num_features": dataset.num_features,
        },
        "split_ranges": built["ranges"],
        "scaler": {
            "fit_source": "train_subset_only",
            "mean_sha256": hash_array(built["scaler"].mean),
            "std_sha256": hash_array(built["scaler"].std),
        },
        "weights": {
            "element_count": int(rows * args.pred_len * dataset.num_features),
            "sum_count": int(rows * args.pred_len),
        },
        "metrics": {key: float(value) for key, value in metrics.items()},
    }
    write_json(output_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return 0


def load_validation_freeze(path):
    freeze_path = Path(path).resolve()
    if not freeze_path.exists():
        raise FileNotFoundError(freeze_path)
    with open(freeze_path, encoding="utf-8") as handle:
        freeze = json.load(handle)
    if freeze.get("status") != "validation_freeze_complete":
        raise RuntimeError(f"validation freeze is not complete: {freeze.get('status')}")
    if freeze.get("test_access") != "forbidden":
        raise RuntimeError(f"unexpected validation freeze test_access: {freeze.get('test_access')}")
    for key in ("model", "cond_pred_model", "cond_pred_model_g"):
        path_value = freeze.get("best_checkpoints", {}).get(key)
        if not path_value or not Path(path_value).exists():
            raise FileNotFoundError(f"missing frozen checkpoint {key}: {path_value}")
    return freeze


def test_protocol(args):
    ensure_frozen_args(args)
    freeze = load_validation_freeze(args.validation_freeze)
    identity = nsdiff_identity(args.nsdiff_root)
    data = local_dataset_manifest(args.data_root)
    output_root = Path(args.output_root).resolve()
    dataset_identity = data["datasets"].get(args.dataset)
    if dataset_identity is None:
        raise RuntimeError(f"missing dataset identity for {args.dataset}")
    protocol = {
        "status": "frozen_test_protocol_authorized" if args.confirm_test_access else "frozen_test_protocol_requires_confirmation",
        "test_access_authorized": bool(args.confirm_test_access),
        "dataset": args.dataset,
        "frozen_protocol": FROZEN,
        "source_identity": identity,
        "data_identity": dataset_identity,
        "validation_freeze": {
            "path": str(Path(args.validation_freeze).resolve()),
            "best_val_crps": freeze.get("best_val_crps"),
            "selection_metric": freeze.get("selection_metric"),
            "best_checkpoints": freeze.get("best_checkpoints"),
        },
        "test_export": {
            "output_root": str(output_root),
            "split": "test",
            "raw_samples_shape": "(B,S,H,C)",
            "nsdiff_raw_shape_before_conversion": "(B,H,C,S)",
            "part_rows": args.part_rows,
            "batch_size": args.batch_size,
            "device": args.device,
            "primary_device": primary_cuda_device(args.device),
            "num_worker": args.num_worker,
            "metrics_from_same_raw_ensemble": [
                "MSE",
                "MAE",
                "sample CRPS",
                "D3U-style CRPS_SUM",
                "PICP90",
            ],
        },
        "budget_estimate": {
            "gpu": "primary CUDA device for frozen test sampling",
            "wall_time": "45--90 minutes for ETTm1 sampling plus scoring on RTX 2080 Ti class GPU",
            "disk": "approximately 6--12 GiB raw compressed part cache for ETTm1",
        },
        "recovery": [
            "sample parts are written atomically under sample_part_cache/test_sample_parts",
            "existing complete parts are shape-checked and skipped on resume",
            "test_metrics.json is written only after full coverage scoring succeeds",
        ],
        "stop_conditions": [
            "source identity, dataset hash, frozen args, or checkpoint path mismatch",
            "auto-download attempt",
            "CUDA/NVML failure; no CPU fallback",
            "raw output shape not convertible to (B,S,H,C)",
            "non-finite samples, targets, or metrics",
            "coverage mismatch",
            "test-time calibration or parameter change",
        ],
    }
    if args.output:
        write_json(args.output, protocol)
    print(json.dumps(protocol, indent=2, sort_keys=True), flush=True)
    return 0


def run_frozen_test(args):
    ensure_frozen_args(args)
    if not args.confirm_test_access:
        return test_protocol(args)
    assert_cuda_available_for_long_run(args.device)
    freeze = load_validation_freeze(args.validation_freeze)
    identity = nsdiff_identity(args.nsdiff_root)
    output_root = Path(args.output_root).resolve()
    args.output_root = str(output_root)
    args.device = canonical_device_request(args.device)
    output_root.mkdir(parents=True, exist_ok=True)

    built = build_test_loader_with_train_scaler(
        args.dataset,
        args.data_root,
        window=args.seq_len,
        horizon=args.horizon,
        steps=args.pred_len,
        batch_size=args.batch_size,
        num_workers=args.num_worker,
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
    )
    dataset = built["dataset"]
    scaler = built["scaler"]
    loader_identity = {
        "test_access": "authorized_by_user_current_task",
        "test_dataset_instantiated": True,
        "test_loader_instantiated": True,
        "data_path": dataset.file_path,
        "data_sha256": sha256_file(dataset.file_path),
        "num_rows": dataset.length,
        "num_features": dataset.num_features,
        "freq": dataset.freq,
        "split_ranges": built["ranges"],
        "window_counts": {"test": len(built["test_dataset"])},
        "scaler": {
            "fit_source": "train_subset_only",
            "mean_shape": tensor_shape(scaler.mean),
            "std_shape": tensor_shape(scaler.std),
            "mean_sha256": hash_array(scaler.mean),
            "std_sha256": hash_array(scaler.std),
        },
    }
    manifest = {
        "status": "frozen_test_export_started",
        "test_access": "authorized_by_user_current_task",
        "dataset": args.dataset,
        "frozen_protocol": FROZEN,
        "source_identity": identity,
        "validation_freeze": {
            "path": str(Path(args.validation_freeze).resolve()),
            "best_val_crps": freeze.get("best_val_crps"),
            "selection_metric": freeze.get("selection_metric"),
            "best_checkpoints": freeze.get("best_checkpoints"),
        },
        "loader_identity": loader_identity,
        "export_request": {
            "seed": args.seed,
            "batch_size": args.batch_size,
            "part_rows": args.part_rows,
            "device": args.device,
            "primary_device": primary_cuda_device(args.device),
            "num_worker": args.num_worker,
        },
    }
    write_json(output_root / "frozen_test_manifest.json", manifest)

    import torch
    from torch_timeseries.utils.reproduce import reproducible

    reproducible(args.seed)
    with temporary_cwd(Path(args.nsdiff_root).resolve()):
        exp = build_train_val_forecast(args)
        exp._setup_run(args.seed)
        exp.scaler = scaler
        exp.dataset = dataset
        exp.test_loader = built["test_loader"]
        exp.test_steps = len(built["test_dataset"])
        exp.model.load_state_dict(torch.load(freeze["best_checkpoints"]["model"], map_location=exp.device))
        exp.cond_pred_model.load_state_dict(torch.load(freeze["best_checkpoints"]["cond_pred_model"], map_location=exp.device))
        exp.cond_pred_model_g.load_state_dict(torch.load(freeze["best_checkpoints"]["cond_pred_model_g"], map_location=exp.device))
        exp.model.eval()
        exp.cond_pred_model.eval()
        exp.cond_pred_model_g.eval()

        part_dir = output_root / "sample_part_cache" / "test_sample_parts"
        part_dir.mkdir(parents=True, exist_ok=True)
        buffered_samples = []
        buffered_target = []
        buffered_mu = []
        buffered_prior_y = []
        buffered_indices = []
        part_index = 0
        total_rows = 0
        skipped_rows = 0

        def flush_part(force=False):
            nonlocal buffered_samples, buffered_target, buffered_mu, buffered_prior_y, buffered_indices, part_index, total_rows, skipped_rows
            if not buffered_samples:
                return
            rows = sum(item.shape[0] for item in buffered_samples)
            if rows < args.part_rows and not force:
                return
            samples = np.concatenate(buffered_samples, axis=0)
            target = np.concatenate(buffered_target, axis=0)
            mu = np.concatenate(buffered_mu, axis=0)
            prior_y = np.concatenate(buffered_prior_y, axis=0)
            query_indices = np.concatenate(buffered_indices, axis=0)
            validate_raw_ensemble(samples, target, args.samples, args.pred_len)
            if not np.isfinite(samples).all() or not np.isfinite(target).all():
                raise RuntimeError(f"non-finite values before writing part {part_index}")
            part_path = part_dir / f"part_{part_index:05d}.npz"
            existing_rows = existing_part_rows(part_path, args.samples, args.pred_len, dataset.num_features)
            if existing_rows is None:
                write_sample_part(
                    part_path,
                    samples=samples,
                    target=target,
                    mu=mu,
                    prior_y=prior_y,
                    split_name="test",
                    query_indices=query_indices,
                    metadata={
                        "test_access": "authorized_by_user_current_task",
                        "raw_protocol": "raw_to_raw",
                    },
                )
            elif existing_rows != rows:
                raise RuntimeError(f"existing part row mismatch for {part_path}: {existing_rows} vs {rows}")
            else:
                skipped_rows += existing_rows
            total_rows += rows
            part_index += 1
            buffered_samples, buffered_target, buffered_mu, buffered_prior_y, buffered_indices = [], [], [], [], []

        row_offset = 0
        with torch.no_grad(), exp._validation_models_unwrapped():
            for batch in built["test_loader"]:
                batch_x, batch_y, _origin_x, origin_y, batch_x_date_enc, batch_y_date_enc = batch
                batch_x = batch_x.to(exp.device).float()
                batch_y = batch_y.to(exp.device).float()
                batch_x_date_enc = batch_x_date_enc.to(exp.device).float()
                batch_y_date_enc = batch_y_date_enc.to(exp.device).float()
                pred_bhcs, target_tensor = exp._process_val_batch(batch_x, batch_y, batch_x_date_enc, batch_y_date_enc)
                samples = nsdiff_to_r3d_samples(pred_bhcs.detach().cpu().numpy())
                target = target_tensor.detach().cpu().numpy().astype(np.float32)
                if args.inverse_transform:
                    samples_shape = samples.shape
                    flat_samples = samples.transpose(0, 2, 1, 3).reshape(-1, dataset.num_features)
                    flat_target = target.reshape(-1, dataset.num_features)
                    samples = scaler.inverse_transform(flat_samples).reshape(
                        samples_shape[0], samples_shape[2], samples_shape[1], samples_shape[3]
                    ).transpose(0, 2, 1, 3).astype(np.float32)
                    target = scaler.inverse_transform(flat_target).reshape(target.shape).astype(np.float32)
                validate_raw_ensemble(samples, target, args.samples, args.pred_len)
                mu = samples.mean(axis=1).astype(np.float32)
                prior_y = mu.copy()
                n = samples.shape[0]
                buffered_samples.append(samples)
                buffered_target.append(target)
                buffered_mu.append(mu)
                buffered_prior_y.append(prior_y)
                buffered_indices.append(np.arange(row_offset, row_offset + n, dtype=np.int64))
                row_offset += n
                flush_part(force=False)
            flush_part(force=True)

    expected_rows = len(built["test_dataset"])
    if total_rows != expected_rows:
        raise RuntimeError(f"coverage mismatch: wrote {total_rows}, expected {expected_rows}")
    cache = load_cache_from_parts(str(output_root), "test")
    metrics = evaluate_scaled(cache, 1.0, 1.0, chunk_size=args.score_chunk_size)
    for key, value in metrics.items():
        if not np.isfinite(float(value)):
            raise RuntimeError(f"non-finite metric {key}={value}")
    result = {
        "status": "frozen_test_complete",
        "test_access": "authorized_by_user_current_task",
        "raw_to_raw": True,
        "dataset": args.dataset,
        "frozen_protocol": FROZEN,
        "coverage": {
            "expected_rows": expected_rows,
            "exported_rows": total_rows,
            "skipped_existing_rows": skipped_rows,
            "part_count": part_index,
        },
        "metrics_from_same_raw_ensemble": {
            "mse": metrics["sample_mean_mse"],
            "mae": metrics["sample_mean_mae"],
            "crps": metrics["crps_sample"],
            "crps_sum": metrics["crps_sum_quantile_d3u"],
            "picp90": metrics["picp90"],
            "sample_std_mean": metrics["sample_std_mean"],
        },
        "metric_detail": metrics,
        "validation_freeze": manifest["validation_freeze"],
        "loader_identity": loader_identity,
        "part_dir": str(output_root / "sample_part_cache" / "test_sample_parts"),
    }
    write_json(output_root / "test_metrics.json", result)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


def train_val_guard(args):
    ensure_frozen_args(args)
    if args.confirm_long_run:
        return run_train_val(args)
    built = build_train_val_only_loaders(
        args.dataset,
        args.data_root,
        window=args.seq_len,
        horizon=args.horizon,
        steps=args.pred_len,
        batch_size=args.batch_size,
        num_workers=0,
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
    )
    dataset = built["dataset"]
    scaler = built["scaler"]
    output_root = Path(args.output_root)
    manifest = {
        "status": "train_val_guard_complete",
        "long_training_started": False,
        "formal_execution_authorized_by_flag": bool(args.confirm_long_run),
        "test_access": "forbidden",
        "test_dataset_instantiated": False,
        "test_loader_instantiated": False,
        "dataset": args.dataset,
        "frozen_protocol": FROZEN,
        "training_request": {
            "seed": args.seed,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "horizon": args.horizon,
            "device": canonical_device_request(args.device),
            "primary_device": primary_cuda_device(args.device),
            "parallel_device_ids": parse_cuda_device_ids(args.device),
            "parallel_mode": "torch.nn.DataParallel" if len(parse_cuda_device_ids(args.device)) > 1 else "single_device",
            "validation_sampling_mode": (
                "query_sharded_single_gpu_workers"
                if len(parse_cuda_device_ids(getattr(args, "validation_device", ""))) > 1
                else ("primary_device_unwrapped" if len(parse_cuda_device_ids(args.device)) > 1 else "single_device")
            ),
            "validation_device": getattr(args, "validation_device", ""),
        },
        "data_identity": {
            "path": dataset.file_path,
            "sha256": sha256_file(dataset.file_path),
            "num_rows": dataset.length,
            "num_features": dataset.num_features,
            "freq": dataset.freq,
        },
        "split_ranges": built["ranges"],
        "window_counts": {
            "train": len(built["train_dataset"]),
            "val": len(built["val_dataset"]),
        },
        "scaler": {
            "fit_source": "train_subset_only",
            "mean_shape": tensor_shape(scaler.mean),
            "std_shape": tensor_shape(scaler.std),
            "mean_sha256": hash_array(scaler.mean),
            "std_sha256": hash_array(scaler.std),
        },
        "output_root": str(output_root),
        "blocked_reason": (
            "Long NsDiff training was not started because --confirm-long-run was not provided. "
            "After explicit user confirmation of the protocol and resource envelope, rerun with "
            "--confirm-long-run to execute the no-test train/validation loop."
        ),
    }
    write_json(output_root / "train_val_guard.json", manifest)
    if args.output:
        write_json(args.output, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", dest="seq_len", type=int, default=336)
    parser.add_argument("--pred-len", dest="pred_len", type=int, default=192)
    parser.add_argument("--features", default="M")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--diffusion-steps", dest="diffusion_steps", type=int, default=20)
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--nsdiff-root", default="/root/coding/NsDiff")
    preflight_parser.add_argument("--data-root", default=str(REPO_ROOT / "dataset"))
    preflight_parser.add_argument("--output")
    preflight_parser.set_defaults(func=preflight)

    synth_parser = subparsers.add_parser("synthetic-validation-export")
    synth_parser.add_argument("--output-root", required=True)
    synth_parser.add_argument("--rows", type=int, default=2)
    synth_parser.add_argument("--channels", type=int, default=3)
    synth_parser.add_argument("--seed", type=int, default=2021)
    synth_parser.set_defaults(func=export_synthetic_validation)

    loader_parser = subparsers.add_parser("loader-smoke")
    loader_parser.add_argument("--dataset", choices=list(DATASET_FILES) + ["all"], default="ETTm1")
    loader_parser.add_argument("--data-root", default=str(REPO_ROOT / "dataset"))
    loader_parser.add_argument("--batch-size", type=int, default=2)
    loader_parser.add_argument("--horizon", type=int, default=1)
    loader_parser.add_argument("--train-ratio", type=float, default=0.7)
    loader_parser.add_argument("--test-ratio", type=float, default=0.2)
    loader_parser.add_argument("--output")
    loader_parser.set_defaults(func=loader_smoke)

    protocol_parser = subparsers.add_parser("launch-protocol")
    protocol_parser.add_argument("--dataset", choices=list(DATASET_FILES), default="ETTm1")
    protocol_parser.add_argument("--nsdiff-root", default="/root/coding/NsDiff")
    protocol_parser.add_argument("--data-root", default=str(REPO_ROOT / "dataset"))
    protocol_parser.add_argument("--seed", type=int, default=2021)
    protocol_parser.add_argument("--epochs", type=int, default=50)
    protocol_parser.add_argument("--patience", type=int, default=10)
    protocol_parser.add_argument("--batch-size", type=int, default=32)
    protocol_parser.add_argument("--horizon", type=int, default=1)
    protocol_parser.add_argument("--device", default="cuda:0,1,2,3")
    protocol_parser.add_argument("--run-id")
    protocol_parser.add_argument("--output")
    protocol_parser.set_defaults(func=launch_protocol)

    train_val_parser = subparsers.add_parser("train-val")
    train_val_parser.add_argument("--dataset", choices=list(DATASET_FILES), default="ETTm1")
    train_val_parser.add_argument("--nsdiff-root", default="/root/coding/NsDiff")
    train_val_parser.add_argument("--data-root", default=str(REPO_ROOT / "dataset"))
    train_val_parser.add_argument("--output-root", required=True)
    train_val_parser.add_argument("--output")
    train_val_parser.add_argument("--seed", type=int, default=2021)
    train_val_parser.add_argument("--epochs", type=int, default=50)
    train_val_parser.add_argument("--patience", type=int, default=10)
    train_val_parser.add_argument("--batch-size", type=int, default=32)
    train_val_parser.add_argument("--horizon", type=int, default=1)
    train_val_parser.add_argument("--num-worker", type=int, default=0)
    train_val_parser.add_argument("--device", default="cuda:0,1,2,3")
    train_val_parser.add_argument(
        "--validation-device",
        default="",
        help="Optional comma-separated CUDA validation devices, e.g. cuda:0,1,2,3, for query-sharded validation.",
    )
    train_val_parser.add_argument("--train-ratio", type=float, default=0.7)
    train_val_parser.add_argument("--test-ratio", type=float, default=0.2)
    train_val_parser.add_argument("--confirm-long-run", action="store_true")
    train_val_parser.set_defaults(func=train_val_guard)

    val_shard_parser = subparsers.add_parser("validation-shard")
    val_shard_parser.add_argument("--dataset", choices=list(DATASET_FILES), required=True)
    val_shard_parser.add_argument("--nsdiff-root", default="/root/coding/NsDiff")
    val_shard_parser.add_argument("--data-root", default=str(REPO_ROOT / "dataset"))
    val_shard_parser.add_argument("--checkpoint-dir", required=True)
    val_shard_parser.add_argument("--output-root", required=True)
    val_shard_parser.add_argument("--output", required=True)
    val_shard_parser.add_argument("--seed", type=int, default=2021)
    val_shard_parser.add_argument("--epochs", type=int, default=50)
    val_shard_parser.add_argument("--patience", type=int, default=10)
    val_shard_parser.add_argument("--batch-size", type=int, default=32)
    val_shard_parser.add_argument("--horizon", type=int, default=1)
    val_shard_parser.add_argument("--num-worker", type=int, default=0)
    val_shard_parser.add_argument("--device", default="cuda:0")
    val_shard_parser.add_argument("--val-start", type=int, required=True)
    val_shard_parser.add_argument("--val-end", type=int, required=True)
    val_shard_parser.add_argument("--shard-index", type=int, required=True)
    val_shard_parser.add_argument("--train-ratio", type=float, default=0.7)
    val_shard_parser.add_argument("--test-ratio", type=float, default=0.2)
    val_shard_parser.set_defaults(func=validation_shard)

    frozen_test_parser = subparsers.add_parser("frozen-test")
    frozen_test_parser.add_argument("--dataset", choices=list(DATASET_FILES), default="ETTm1")
    frozen_test_parser.add_argument("--nsdiff-root", default="/root/coding/NsDiff")
    frozen_test_parser.add_argument("--data-root", default=str(REPO_ROOT / "dataset"))
    frozen_test_parser.add_argument("--output-root", required=True)
    frozen_test_parser.add_argument("--validation-freeze", required=True)
    frozen_test_parser.add_argument("--output")
    frozen_test_parser.add_argument("--seed", type=int, default=2021)
    frozen_test_parser.add_argument("--epochs", type=int, default=50)
    frozen_test_parser.add_argument("--patience", type=int, default=10)
    frozen_test_parser.add_argument("--batch-size", type=int, default=32)
    frozen_test_parser.add_argument("--horizon", type=int, default=1)
    frozen_test_parser.add_argument("--num-worker", type=int, default=0)
    frozen_test_parser.add_argument("--device", default="cuda:0")
    frozen_test_parser.add_argument("--train-ratio", type=float, default=0.7)
    frozen_test_parser.add_argument("--test-ratio", type=float, default=0.2)
    frozen_test_parser.add_argument("--part-rows", type=int, default=128)
    frozen_test_parser.add_argument("--score-chunk-size", type=int, default=64)
    frozen_test_parser.add_argument("--inverse-transform", action=argparse.BooleanOptionalAction, default=True)
    frozen_test_parser.add_argument("--confirm-test-access", action="store_true")
    frozen_test_parser.set_defaults(func=run_frozen_test)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
