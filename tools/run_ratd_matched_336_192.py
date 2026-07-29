#!/usr/bin/env python3
"""Matched RATD adapter for the R3D-Diff 336->192 protocol.

This wrapper intentionally avoids RATD's stock exe_forecasting.py and
dataset_forecasting.get_dataloader() paths because those construct test data.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
RATD_ROOT = Path("/root/coding/RATD")
DATASETS = {
    "ETTm1": {
        "path": Path("/root/coding/dataset/ETT-small/ETTm1.csv"),
        "sha256": "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
        "rows": 69680,
        "channels": 7,
        "split_ranges": {
            "train": [0, 34560],
            "val": [34224, 46080],
            "test_boundary_only": [45744, 57600],
        },
        "window_counts": {"train": 34033, "val": 11329, "test": 11329},
        "scaler_mean_sha256": "efbb44e7d11445f1b25737c4fa7b4045edfd64e3b43a36eb4cf628f64470784c",
        "scaler_std_sha256": "8509f7eee3d52da66b07e2bf06e245577d9335f7e04d2cd0efe321a9a663efa0",
    },
}
SEQ_LEN = 336
PRED_LEN = 192
TOTAL_LEN = SEQ_LEN + PRED_LEN
SAMPLES = 100
SEED = 2021


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()


def run_git(args, cwd: Path) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=str(cwd), text=True).strip()
    except subprocess.CalledProcessError as exc:
        return exc.output.strip()


def source_identity() -> dict:
    files = ["exe_forecasting.py", "dataset_forecasting.py", "main_model.py", "utils.py", "diff_models.py"]
    return {
        "path": str(RATD_ROOT),
        "status_short_branch": run_git(["status", "--short", "--branch"], RATD_ROOT),
        "head": run_git(["rev-parse", "HEAD"], RATD_ROOT),
        "head_short": run_git(["rev-parse", "--short", "HEAD"], RATD_ROOT),
        "source_hashes": {name: sha256_file(RATD_ROOT / name) for name in files},
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_frame(dataset: str) -> tuple[pd.DataFrame, np.ndarray, StandardScaler, dict]:
    spec = DATASETS[dataset]
    actual_sha = sha256_file(spec["path"])
    if actual_sha != spec["sha256"]:
        raise RuntimeError(f"{dataset} SHA256 mismatch: {actual_sha} != {spec['sha256']}")
    frame = pd.read_csv(spec["path"])
    if "date" in frame.columns:
        values = frame.drop(columns=["date"]).to_numpy(dtype=np.float64)
    else:
        values = frame.to_numpy(dtype=np.float64)
    train_start, train_end = spec["split_ranges"]["train"]
    scaler = StandardScaler().fit(values[train_start:train_end])
    audit = {
        "path": str(spec["path"]),
        "sha256": actual_sha,
        "rows": int(values.shape[0]),
        "channels": int(values.shape[1]),
        "split_ranges": spec["split_ranges"],
        "window_counts": spec["window_counts"],
        "scaler": {
            "fit_source": "train_subset_only",
            "mean_sha256": sha256_array(scaler.mean_),
            "std_sha256": sha256_array(scaler.scale_),
            "mean_shape": list(scaler.mean_.shape),
            "std_shape": list(scaler.scale_.shape),
        },
    }
    if audit["scaler"]["mean_sha256"] != spec["scaler_mean_sha256"]:
        raise RuntimeError("train-only scaler mean hash mismatch")
    if audit["scaler"]["std_sha256"] != spec["scaler_std_sha256"]:
        raise RuntimeError("train-only scaler std hash mismatch")
    return frame, scaler.transform(values).astype(np.float32), scaler, audit


@dataclass
class RatdForecastDataset(Dataset):
    values: np.ndarray
    split: str
    split_start: int
    split_end: int
    train_window_count: int
    max_rows: int = 0

    def __post_init__(self) -> None:
        if self.split == "test":
            raise RuntimeError("test split construction is forbidden in no-test phase")
        self.channels = int(self.values.shape[1])
        self.window_count = self.split_end - self.split_start - TOTAL_LEN + 1
        if self.window_count <= 0:
            raise RuntimeError(f"{self.split} split has no windows")
        if self.max_rows:
            self.window_count = min(self.window_count, int(self.max_rows))

    def __len__(self) -> int:
        return self.window_count

    def _reference_indices(self, index: int) -> list[int]:
        if self.train_window_count < 4:
            return [0, 0, 0]
        if self.split == "train":
            candidates = [(index + offset) % self.train_window_count for offset in (1, 2, 3)]
        else:
            candidates = [0, self.train_window_count // 2, self.train_window_count - 1]
        return [int(item) for item in candidates]

    def __getitem__(self, index: int) -> dict:
        begin = self.split_start + int(index)
        end = begin + TOTAL_LEN
        observed = self.values[begin:end]
        observed_mask = np.ones_like(observed, dtype=np.float32)
        gt_mask = observed_mask.copy()
        gt_mask[-PRED_LEN:] = 0.0
        reference = np.zeros((3 * PRED_LEN, self.channels), dtype=np.float32)
        for slot, ref_index in enumerate(self._reference_indices(int(index))):
            ref_begin = ref_index + SEQ_LEN
            ref_end = ref_begin + PRED_LEN
            reference[slot * PRED_LEN : (slot + 1) * PRED_LEN] = self.values[ref_begin:ref_end]
        return {
            "observed_data": observed.astype(np.float32, copy=False),
            "observed_mask": observed_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(TOTAL_LEN, dtype=np.float32),
            "feature_id": np.arange(self.channels, dtype=np.float32),
            "reference": reference,
        }


def build_loaders(dataset: str, batch_size: int, max_rows: int) -> tuple[DataLoader, DataLoader, dict]:
    _frame, values, _scaler, audit = load_frame(dataset)
    train_start, train_end = DATASETS[dataset]["split_ranges"]["train"]
    val_start, val_end = DATASETS[dataset]["split_ranges"]["val"]
    train_windows = DATASETS[dataset]["window_counts"]["train"]
    train_set = RatdForecastDataset(values, "train", train_start, train_end, train_windows, max_rows=max_rows)
    val_set = RatdForecastDataset(values, "val", val_start, val_end, train_windows, max_rows=max_rows)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    first_train = next(iter(train_loader))
    first_val = next(iter(val_loader))
    audit.update(
        {
            "test_access": "forbidden",
            "test_dataset_instantiated": False,
            "test_loader_instantiated": False,
            "train_len": len(train_set),
            "val_len": len(val_set),
            "train_batch_shapes": {key: list(value.shape) for key, value in first_train.items()},
            "val_batch_shapes": {key: list(value.shape) for key, value in first_val.items()},
        }
    )
    return train_loader, val_loader, audit


def make_ratd_config(smoke_config: bool) -> dict:
    with (RATD_ROOT / "config" / "base_forecasting.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["diffusion"]["h_size"] = SEQ_LEN
    config["diffusion"]["ref_size"] = PRED_LEN
    config["model"]["is_unconditional"] = False
    config["model"]["target_strategy"] = "test"
    config["model"]["use_reference"] = True
    if smoke_config:
        config["diffusion"]["layers"] = 1
        config["diffusion"]["channels"] = 8
        config["diffusion"]["nheads"] = 1
        config["diffusion"]["diffusion_embedding_dim"] = 32
        config["diffusion"]["num_steps"] = 2
        config["model"]["timeemb"] = 16
        config["model"]["featureemb"] = 4
    return config


def import_ratd_model():
    if str(RATD_ROOT) not in sys.path:
        sys.path.insert(0, str(RATD_ROOT))
    from main_model import RATD_Forecasting  # noqa: WPS433

    return RATD_Forecasting


def score_raw_ensemble(samples: np.ndarray, target: np.ndarray) -> dict:
    from tools.score_cached_r3ddiff_samples import evaluate_scaled

    mu = samples.mean(axis=1).astype(np.float32)
    cache = {
        "samples": samples.astype(np.float32),
        "target": target.astype(np.float32),
        "mu": mu,
        "prior_y": mu,
    }
    return evaluate_scaled(cache, sum_scale=1.0, residual_scale=1.0, chunk_size=samples.shape[0])


def command_preflight(args) -> dict:
    _frame, _values, _scaler, data_audit = load_frame(args.dataset)
    payload = {
        "status": "preflight_complete",
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
        "ratd": source_identity(),
        "data": data_audit,
        "stock_test_access_risk": {
            "exe_forecasting_calls_get_dataloader": True,
            "stock_get_dataloader_constructs_test": True,
            "exe_forecasting_calls_evaluate_after_training": True,
            "matched_runner_uses_stock_entry": False,
        },
    }
    write_json(Path(args.output), payload)
    return payload


def command_loader_smoke(args) -> dict:
    _train_loader, _val_loader, audit = build_loaders(args.dataset, args.batch_size, args.max_rows)
    payload = {
        "status": "loader_smoke_complete",
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
        "ratd": source_identity(),
        "data": audit,
    }
    write_json(Path(args.output), payload)
    return payload


def command_forward_smoke(args) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_loader, val_loader, audit = build_loaders(args.dataset, args.batch_size, args.max_rows)
    batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))
    device = torch.device(args.device)
    config = make_ratd_config(smoke_config=args.smoke_config)
    try:
        model_cls = import_ratd_model()
    except Exception as exc:  # fail closed without installing dependencies
        payload = {
            "status": "dependency_no_go",
            "reason": "ratd_model_import_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
            "ratd": source_identity(),
            "data": audit,
            "test_access": "forbidden",
        }
        write_json(Path(args.output), payload)
        if args.fail_on_no_go:
            raise
        return payload
    model = model_cls(config, str(device), target_dim=DATASETS[args.dataset]["channels"]).to(device)
    model.train()
    loss = model(batch)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite RATD smoke loss: {loss}")
    model.eval()
    with torch.no_grad():
        observed_data, observed_mask, observed_tp, gt_mask, *_rest = model.process_data(val_batch)
        cond_mask = gt_mask
        side_info = model.get_side_info(observed_tp, cond_mask)
        raw_bsc_l = model.impute(observed_data, cond_mask, side_info, SAMPLES)
    raw_bslc = raw_bsc_l.permute(0, 1, 3, 2).detach().cpu().numpy()
    target_blc = observed_data.permute(0, 2, 1).detach().cpu().numpy()
    samples = raw_bslc[:, :, -PRED_LEN:, :]
    target = target_blc[:, -PRED_LEN:, :]
    if samples.shape != (samples.shape[0], SAMPLES, PRED_LEN, DATASETS[args.dataset]["channels"]):
        raise RuntimeError(f"unexpected sample shape {samples.shape}")
    if target.shape != (samples.shape[0], PRED_LEN, DATASETS[args.dataset]["channels"]):
        raise RuntimeError(f"unexpected target shape {target.shape}")
    metrics = score_raw_ensemble(samples, target)
    payload = {
        "status": "forward_smoke_complete",
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
        "ratd": source_identity(),
        "data": audit,
        "device": str(device),
        "smoke_config": bool(args.smoke_config),
        "forward_loss": float(loss.detach().cpu().item()),
        "shape": {
            "model_raw_bsc_l": list(raw_bsc_l.shape),
            "r3d_samples_bshc": list(samples.shape),
            "target_bhc": list(target.shape),
        },
        "metrics_from_same_raw_ensemble": metrics,
        "test_access": "forbidden",
    }
    write_json(Path(args.output), payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RATD matched 336->192 adapter")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "loader-smoke", "forward-smoke"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--dataset", choices=sorted(DATASETS), default="ETTm1")
        sub.add_argument("--output", required=True)
        if name != "preflight":
            sub.add_argument("--batch-size", type=int, default=1)
            sub.add_argument("--max-rows", type=int, default=2)
        if name == "forward-smoke":
            sub.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
            sub.add_argument("--smoke-config", action="store_true")
            sub.add_argument("--fail-on-no-go", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "preflight":
        payload = command_preflight(args)
    elif args.command == "loader-smoke":
        payload = command_loader_smoke(args)
    elif args.command == "forward-smoke":
        payload = command_forward_smoke(args)
    else:
        raise ValueError(args.command)
    print(json.dumps({"status": payload["status"], "output": args.output}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
