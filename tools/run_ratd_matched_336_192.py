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
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.utils.checkpoint
import torch.nn as nn
import yaml
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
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
            "test": [45744, 57600],
            "test_boundary_only": [45744, 57600],
        },
        "window_counts": {"train": 34033, "val": 11329, "test": 11329},
        "scaler_mean_sha256": "efbb44e7d11445f1b25737c4fa7b4045edfd64e3b43a36eb4cf628f64470784c",
        "scaler_std_sha256": "8509f7eee3d52da66b07e2bf06e245577d9335f7e04d2cd0efe321a9a663efa0",
    },
    "Weather": {
        "path": Path("/root/coding/dataset/weather/weather.csv"),
        "sha256": "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63",
        "rows": 52696,
        "channels": 21,
        "split_ranges": {
            "train": [0, 36887],
            "val": [36551, 42157],
            "test": [41821, 52696],
            "test_boundary_only": [41821, 52696],
        },
        "window_counts": {"train": 36360, "val": 5079, "test": 10348},
        "scaler_mean_sha256": "7796a7bad42925747c2c2fe7d6d7fb92f820da719c5655d41b8e44f3804b9160",
        "scaler_std_sha256": "0c07fbdc2b0d1cd44e4139a70afc46484ffdab7b7a2a30447631c0cab7a7494f",
    },
    "ECL": {
        "path": Path("/root/coding/dataset/electricity/electricity.csv"),
        "sha256": "7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad",
        "rows": 26304,
        "channels": 321,
        "split_ranges": {
            "train": [0, 18412],
            "val": [18076, 21044],
            "test": [20708, 26304],
            "test_boundary_only": [20708, 26304],
        },
        "window_counts": {"train": 17885, "val": 2441, "test": 5069},
        "scaler_mean_sha256": "121a80881f03ec6b204298bf392658d21a5b0ab3cfa75a47f752d6206dfd0e38",
        "scaler_std_sha256": "dbfac006310f5f1775f137de1e03dee43db080249f6aac6fca8baec00e440ca0",
    },
    "Traffic": {
        "path": Path("/root/coding/dataset/traffic/traffic.csv"),
        "sha256": "cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16",
        "rows": 17544,
        "channels": 862,
        "split_ranges": {
            "train": [0, 12280],
            "val": [11944, 14036],
            "test": [13700, 17544],
            "test_boundary_only": [13700, 17544],
        },
        "window_counts": {"train": 11753, "val": 1565, "test": 3317},
        "scaler_mean_sha256": "3145d51d6a77cdf7b725424d7dcd51ee8e135795563951eb903eed8a14090b47",
        "scaler_std_sha256": "99c48fc8bcf36467bef05bcf176c6e37c2fc22c84b6aa209403eea49750bce8e",
    },
}
SEQ_LEN = 336
PRED_LEN = 192
TOTAL_LEN = SEQ_LEN + PRED_LEN
SAMPLES = 100
SEED = 2021
ReferenceMode = Literal["disabled", "nearest_train_history"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()


def sha256_int64_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.int64).tobytes()).hexdigest()


def load_fixed_query_indices(path_text: str | None, dataset: str, split: str) -> tuple[np.ndarray | None, dict | None]:
    if path_text is None:
        return None, None
    path = Path(path_text).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "r3ddiff_fixed_query_set_v1":
        raise RuntimeError("fixed-query file schema mismatch")
    if payload.get("dataset") != dataset or payload.get("split") != split:
        raise RuntimeError("fixed-query file dataset/split mismatch")
    expected_count = DATASETS[dataset]["window_counts"]["val" if split == "validation" else "test"]
    if int(payload.get("full_query_count", -1)) != expected_count:
        raise RuntimeError("fixed-query file full query count mismatch")
    indices = np.asarray(payload.get("indices"), dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise RuntimeError("fixed-query file must contain a non-empty 1D indices list")
    if np.any(indices < 0) or np.any(indices >= expected_count):
        raise RuntimeError("fixed-query file contains an out-of-range index")
    if len(np.unique(indices)) != len(indices):
        raise RuntimeError("fixed-query file indices must be unique")
    actual_sha = sha256_int64_array(indices)
    if payload.get("indices_int64_sha256") != actual_sha:
        raise RuntimeError("fixed-query file indices SHA256 mismatch")
    return indices, {
        "path": str(path),
        "sha256": sha256_file(path),
        "indices_int64_sha256": actual_sha,
        "count": len(indices),
        "full_query_count": expected_count,
        "selection_method": payload.get("selection_method"),
    }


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


def matched_runner_identity() -> dict:
    runner_path = Path(__file__).resolve()
    return {
        "path": str(runner_path),
        "sha256": sha256_file(runner_path),
        "repository_head": run_git(["rev-parse", "HEAD"], REPO_ROOT),
        "repository_status_short_branch": run_git(["status", "--short", "--branch"], REPO_ROOT),
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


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
    if values.shape != (spec["rows"], spec["channels"]):
        raise RuntimeError(
            f"{dataset} data shape mismatch: {values.shape} != {(spec['rows'], spec['channels'])}"
        )
    for split in ("train", "val", "test"):
        split_start, split_end = spec["split_ranges"][split]
        actual_windows = split_end - split_start - TOTAL_LEN + 1
        if actual_windows != spec["window_counts"][split]:
            raise RuntimeError(
                f"{dataset} {split} window count mismatch: "
                f"{actual_windows} != {spec['window_counts'][split]}"
            )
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
    reference_mode: ReferenceMode = "disabled"
    max_rows: int = 0
    train_history_matrix: np.ndarray | None = None
    reference_indices: np.ndarray | None = None
    query_indices: np.ndarray | None = None
    allow_test_access: bool = False

    def __post_init__(self) -> None:
        if self.split == "test" and not self.allow_test_access:
            raise RuntimeError("test split construction is forbidden in no-test phase")
        self.channels = int(self.values.shape[1])
        self.full_window_count = self.split_end - self.split_start - TOTAL_LEN + 1
        if self.full_window_count <= 0:
            raise RuntimeError(f"{self.split} split has no windows")
        if self.query_indices is not None:
            if self.max_rows:
                raise RuntimeError("query_indices and max_rows are mutually exclusive")
            indices = np.asarray(self.query_indices, dtype=np.int64)
            if indices.ndim != 1 or len(indices) == 0:
                raise RuntimeError("query_indices must be a non-empty 1D array")
            if np.any(indices < 0) or np.any(indices >= self.full_window_count):
                raise RuntimeError(f"{self.split} query index is out of range")
            if len(np.unique(indices)) != len(indices):
                raise RuntimeError(f"{self.split} query indices must be unique")
            self.query_indices = indices
            self.window_count = len(indices)
        else:
            self.window_count = self.full_window_count
        if self.max_rows:
            self.window_count = min(self.window_count, int(self.max_rows))
        if (
            self.reference_mode == "nearest_train_history"
            and self.train_history_matrix is None
            and self.reference_indices is None
        ):
            raise RuntimeError("nearest_train_history requires a train history matrix")

    def __len__(self) -> int:
        return self.window_count

    def actual_query_index(self, index: int) -> int:
        if self.query_indices is None:
            return int(index)
        return int(self.query_indices[int(index)])

    def _reference_indices(self, local_index: int, actual_index: int) -> list[int]:
        if self.reference_mode == "disabled":
            return [0, 0, 0]
        if self.reference_indices is not None:
            return [int(item) for item in self.reference_indices[int(local_index)]]
        assert self.train_history_matrix is not None
        begin = self.split_start + int(actual_index)
        query = self.values[begin : begin + SEQ_LEN].reshape(1, -1).astype(np.float32, copy=False)
        query = query / max(float(np.linalg.norm(query)), 1e-12)
        scores = np.matmul(self.train_history_matrix, query.reshape(-1))
        if self.split == "train" and 0 <= actual_index < len(scores):
            scores[int(actual_index)] = -np.inf
        if len(scores) < 3:
            return [int(np.argmax(scores))] * 3
        top = np.argpartition(-scores, kth=2)[:3]
        top = top[np.argsort(-scores[top])]
        return [int(item) for item in top]

    def __getitem__(self, index: int) -> dict:
        local_index = int(index)
        actual_index = self.actual_query_index(local_index)
        begin = self.split_start + actual_index
        end = begin + TOTAL_LEN
        observed = self.values[begin:end]
        observed_mask = np.ones_like(observed, dtype=np.float32)
        gt_mask = observed_mask.copy()
        gt_mask[-PRED_LEN:] = 0.0
        reference = np.zeros((3 * PRED_LEN, self.channels), dtype=np.float32)
        if self.reference_mode != "disabled":
            for slot, ref_index in enumerate(self._reference_indices(local_index, actual_index)):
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


def build_train_history_matrix(values: np.ndarray, train_windows: int) -> np.ndarray:
    histories = np.empty((train_windows, SEQ_LEN * values.shape[1]), dtype=np.float32)
    for index in range(train_windows):
        histories[index] = values[index : index + SEQ_LEN].reshape(-1)
    norms = np.linalg.norm(histories, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    histories /= norms
    return histories


def reference_cache_paths(cache_dir: Path) -> dict:
    return {
        "train_indices": cache_dir / "train_reference_indices.npy",
        "val_indices": cache_dir / "val_reference_indices.npy",
        "manifest": cache_dir / "manifest.json",
    }


def test_reference_cache_paths(cache_dir: Path) -> dict:
    return {
        "test_indices": cache_dir / "test_reference_indices.npy",
        "manifest": cache_dir / "manifest.json",
    }


def evenly_spaced_query_indices(full_count: int, count: int) -> np.ndarray:
    if count <= 0 or count > full_count:
        raise ValueError("query subset count must satisfy 0 < count <= full_count")
    indices = np.rint(np.linspace(0, full_count - 1, count)).astype(np.int64)
    if len(np.unique(indices)) != count:
        raise RuntimeError("evenly spaced query selection produced duplicate indices")
    return indices


def reference_cache_complete(
    cache_dir: Path, dataset: str, max_rows: int, uniform_query_subset: bool = False
) -> bool:
    paths = reference_cache_paths(cache_dir)
    if not all(path.is_file() for path in paths.values()):
        return False
    try:
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    manifest_matches = (
        manifest.get("dataset") == dataset
        and int(manifest.get("max_rows", -1)) == int(max_rows)
        and manifest.get("reference_mode") == "nearest_train_history"
        and manifest.get("protocol", {}).get("seq_len") == SEQ_LEN
        and manifest.get("protocol", {}).get("pred_len") == PRED_LEN
        and bool(manifest.get("uniform_query_subset", False)) == bool(uniform_query_subset)
    )
    if not manifest_matches:
        return False
    expected_train_rows = DATASETS[dataset]["window_counts"]["train"]
    expected_val_rows = DATASETS[dataset]["window_counts"]["val"]
    if max_rows:
        expected_train_rows = min(expected_train_rows, int(max_rows))
        expected_val_rows = min(expected_val_rows, int(max_rows))
    train_query_indices = (
        evenly_spaced_query_indices(DATASETS[dataset]["window_counts"]["train"], expected_train_rows)
        if uniform_query_subset
        else None
    )
    val_query_indices = (
        evenly_spaced_query_indices(DATASETS[dataset]["window_counts"]["val"], expected_val_rows)
        if uniform_query_subset
        else None
    )
    try:
        train_indices = np.load(paths["train_indices"], mmap_mode="r")
        val_indices = np.load(paths["val_indices"], mmap_mode="r")
        return (
            train_indices.shape == (expected_train_rows, 3)
            and val_indices.shape == (expected_val_rows, 3)
            and manifest.get("train_indices_shape") == list(train_indices.shape)
            and manifest.get("val_indices_shape") == list(val_indices.shape)
            and manifest.get("train_indices_sha256") == sha256_array(train_indices.astype(np.float64))
            and manifest.get("val_indices_sha256") == sha256_array(val_indices.astype(np.float64))
            and manifest.get("train_query_indices_int64_sha256")
            == (sha256_int64_array(train_query_indices) if train_query_indices is not None else None)
            and manifest.get("val_query_indices_int64_sha256")
            == (sha256_int64_array(val_query_indices) if val_query_indices is not None else None)
        )
    except (OSError, ValueError):
        return False


def compute_reference_indices(
    values: np.ndarray,
    split: str,
    split_start: int,
    rows: int,
    train_history_matrix: np.ndarray,
    device_text: str,
    status_path: Path | None,
    progress_interval: int,
    query_indices: np.ndarray | None = None,
) -> np.ndarray:
    device = torch.device(device_text)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA reference-cache device requested but CUDA is unavailable")
    matrix = torch.from_numpy(train_history_matrix).to(device)
    out = np.empty((rows, 3), dtype=np.int64)
    chunk_size = 512
    with torch.no_grad():
        for start in range(0, rows, chunk_size):
            end = min(rows, start + chunk_size)
            queries = np.empty((end - start, SEQ_LEN * values.shape[1]), dtype=np.float32)
            for offset, local_index in enumerate(range(start, end)):
                index = int(query_indices[local_index]) if query_indices is not None else local_index
                begin = split_start + index
                queries[offset] = values[begin : begin + SEQ_LEN].reshape(-1)
            norms = np.linalg.norm(queries, axis=1, keepdims=True)
            np.maximum(norms, 1e-12, out=norms)
            queries /= norms
            scores = torch.matmul(torch.from_numpy(queries).to(device), matrix.T)
            if split == "train":
                diagonal = (
                    torch.from_numpy(query_indices[start:end]).to(device)
                    if query_indices is not None
                    else torch.arange(start, end, device=device)
                )
                scores[torch.arange(end - start, device=device), diagonal] = -torch.inf
            top = torch.topk(scores, k=3, dim=1).indices.detach().cpu().numpy()
            out[start:end] = top
            if status_path is not None and (
                start == 0 or end == rows or ((end // max(progress_interval, 1)) != (start // max(progress_interval, 1)))
            ):
                write_status(
                    status_path,
                    status="running",
                    phase="reference_cache",
                    reference_split=split,
                    reference_rows_done=end,
                    reference_rows_total=rows,
                )
    return out


def ensure_reference_cache(
    cache_dir: Path,
    dataset: str,
    values: np.ndarray,
    max_rows: int,
    device_text: str,
    status_path: Path | None = None,
    progress_interval: int = 1000,
    uniform_query_subset: bool = False,
) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = reference_cache_paths(cache_dir)
    if reference_cache_complete(cache_dir, dataset, max_rows, uniform_query_subset):
        return json.loads(paths["manifest"].read_text(encoding="utf-8"))
    train_start, train_end = DATASETS[dataset]["split_ranges"]["train"]
    val_start, val_end = DATASETS[dataset]["split_ranges"]["val"]
    train_rows = train_end - train_start - TOTAL_LEN + 1
    val_rows = val_end - val_start - TOTAL_LEN + 1
    if max_rows:
        train_rows = min(train_rows, int(max_rows))
        val_rows = min(val_rows, int(max_rows))
    train_query_indices = (
        evenly_spaced_query_indices(DATASETS[dataset]["window_counts"]["train"], train_rows)
        if uniform_query_subset
        else None
    )
    val_query_indices = (
        evenly_spaced_query_indices(DATASETS[dataset]["window_counts"]["val"], val_rows)
        if uniform_query_subset
        else None
    )
    train_windows = DATASETS[dataset]["window_counts"]["train"]
    train_history_matrix = build_train_history_matrix(values, train_windows)
    train_indices = compute_reference_indices(
        values, "train", train_start, train_rows, train_history_matrix, device_text, status_path,
        progress_interval, query_indices=train_query_indices
    )
    val_indices = compute_reference_indices(
        values, "val", val_start, val_rows, train_history_matrix, device_text, status_path,
        progress_interval, query_indices=val_query_indices
    )
    np.save(paths["train_indices"], train_indices)
    np.save(paths["val_indices"], val_indices)
    manifest = {
        "status": "reference_cache_complete",
        "dataset": dataset,
        "reference_mode": "nearest_train_history",
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "seed": SEED},
        "max_rows": int(max_rows),
        "uniform_query_subset": bool(uniform_query_subset),
        "train_query_indices_int64_sha256": (
            sha256_int64_array(train_query_indices) if train_query_indices is not None else None
        ),
        "val_query_indices_int64_sha256": (
            sha256_int64_array(val_query_indices) if val_query_indices is not None else None
        ),
        "reference_source": "train_only_nearest_history_cosine",
        "train_self_reference_excluded": True,
        "val_queries_retrieve_train_only": True,
        "train_indices_shape": list(train_indices.shape),
        "val_indices_shape": list(val_indices.shape),
        "train_indices_sha256": sha256_array(train_indices.astype(np.float64)),
        "val_indices_sha256": sha256_array(val_indices.astype(np.float64)),
        "device": device_text,
        "created_at": utc_now(),
    }
    write_json(paths["manifest"], manifest)
    return manifest


def test_reference_cache_complete(
    cache_dir: Path,
    dataset: str,
    max_rows: int,
    checkpoint_sha256: str,
    query_indices: np.ndarray | None = None,
) -> bool:
    paths = test_reference_cache_paths(cache_dir)
    if not all(path.is_file() for path in paths.values()):
        return False
    try:
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    manifest_matches = (
        manifest.get("dataset") == dataset
        and int(manifest.get("max_rows", -1)) == int(max_rows)
        and manifest.get("reference_mode") == "nearest_train_history"
        and manifest.get("checkpoint_sha256") == checkpoint_sha256
        and manifest.get("query_indices_int64_sha256")
        == (sha256_int64_array(query_indices) if query_indices is not None else None)
        and manifest.get("protocol", {}).get("seq_len") == SEQ_LEN
        and manifest.get("protocol", {}).get("pred_len") == PRED_LEN
    )
    if not manifest_matches:
        return False
    expected_rows = len(query_indices) if query_indices is not None else DATASETS[dataset]["window_counts"]["test"]
    if max_rows and query_indices is None:
        expected_rows = min(expected_rows, int(max_rows))
    try:
        test_indices = np.load(paths["test_indices"], mmap_mode="r")
        return (
            test_indices.shape == (expected_rows, 3)
            and manifest.get("test_indices_shape") == list(test_indices.shape)
            and manifest.get("test_indices_sha256") == sha256_array(test_indices.astype(np.float64))
        )
    except (OSError, ValueError):
        return False


def ensure_test_reference_cache(
    cache_dir: Path,
    dataset: str,
    values: np.ndarray,
    max_rows: int,
    device_text: str,
    checkpoint_sha256: str,
    status_path: Path | None = None,
    progress_interval: int = 1000,
    query_indices: np.ndarray | None = None,
) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = test_reference_cache_paths(cache_dir)
    if test_reference_cache_complete(cache_dir, dataset, max_rows, checkpoint_sha256, query_indices):
        return json.loads(paths["manifest"].read_text(encoding="utf-8"))
    test_start, test_end = DATASETS[dataset]["split_ranges"]["test"]
    test_rows = len(query_indices) if query_indices is not None else test_end - test_start - TOTAL_LEN + 1
    if max_rows and query_indices is None:
        test_rows = min(test_rows, int(max_rows))
    train_windows = DATASETS[dataset]["window_counts"]["train"]
    train_history_matrix = build_train_history_matrix(values, train_windows)
    test_indices = compute_reference_indices(
        values,
        "test",
        test_start,
        test_rows,
        train_history_matrix,
        device_text,
        status_path,
        progress_interval,
        query_indices=query_indices,
    )
    np.save(paths["test_indices"], test_indices)
    manifest = {
        "status": "test_reference_cache_complete",
        "dataset": dataset,
        "reference_mode": "nearest_train_history",
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "seed": SEED},
        "max_rows": int(max_rows),
        "query_indices_int64_sha256": sha256_int64_array(query_indices) if query_indices is not None else None,
        "query_count": len(query_indices) if query_indices is not None else None,
        "reference_source": "train_only_nearest_history_cosine",
        "test_queries_retrieve_train_only": True,
        "test_indices_shape": list(test_indices.shape),
        "test_indices_sha256": sha256_array(test_indices.astype(np.float64)),
        "checkpoint_sha256": checkpoint_sha256,
        "device": device_text,
        "created_at": utc_now(),
    }
    write_json(paths["manifest"], manifest)
    return manifest


def build_loaders(
    dataset: str,
    batch_size: int,
    max_rows: int,
    reference_mode: ReferenceMode = "disabled",
    reference_cache_dir: Path | None = None,
    reference_cache_device: str = "cuda:0",
    status_path: Path | None = None,
    progress_interval: int = 1000,
    uniform_query_subset: bool = False,
) -> tuple[DataLoader, DataLoader, dict]:
    _frame, values, _scaler, audit = load_frame(dataset)
    train_start, train_end = DATASETS[dataset]["split_ranges"]["train"]
    val_start, val_end = DATASETS[dataset]["split_ranges"]["val"]
    train_windows = DATASETS[dataset]["window_counts"]["train"]
    train_history_matrix = None
    train_reference_indices = None
    val_reference_indices = None
    reference_manifest = None
    if reference_mode == "nearest_train_history":
        if reference_cache_dir is not None:
            reference_manifest = ensure_reference_cache(
                reference_cache_dir,
                dataset,
                values,
                max_rows,
                reference_cache_device,
                status_path=status_path,
                progress_interval=progress_interval,
                uniform_query_subset=uniform_query_subset,
            )
            paths = reference_cache_paths(reference_cache_dir)
            train_reference_indices = np.load(paths["train_indices"], mmap_mode="r")
            val_reference_indices = np.load(paths["val_indices"], mmap_mode="r")
        else:
            train_history_matrix = build_train_history_matrix(values, train_windows)
    train_query_indices = (
        evenly_spaced_query_indices(DATASETS[dataset]["window_counts"]["train"], min(max_rows, DATASETS[dataset]["window_counts"]["train"]))
        if uniform_query_subset and max_rows
        else None
    )
    val_query_indices = (
        evenly_spaced_query_indices(DATASETS[dataset]["window_counts"]["val"], min(max_rows, DATASETS[dataset]["window_counts"]["val"]))
        if uniform_query_subset and max_rows
        else None
    )
    dataset_max_rows = 0 if uniform_query_subset else max_rows
    train_set = RatdForecastDataset(
        values,
        "train",
        train_start,
        train_end,
        train_windows,
        reference_mode=reference_mode,
        max_rows=dataset_max_rows,
        train_history_matrix=train_history_matrix,
        reference_indices=train_reference_indices,
        query_indices=train_query_indices,
    )
    val_set = RatdForecastDataset(
        values,
        "val",
        val_start,
        val_end,
        train_windows,
        reference_mode=reference_mode,
        max_rows=dataset_max_rows,
        train_history_matrix=train_history_matrix,
        reference_indices=val_reference_indices,
        query_indices=val_query_indices,
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    first_train = next(iter(train_loader))
    first_val = next(iter(val_loader))
    audit.update(
        {
            "test_access": "forbidden",
            "test_dataset_instantiated": False,
            "test_loader_instantiated": False,
            "reference_mode": reference_mode,
            "reference_source": "disabled_zero_reference"
            if reference_mode == "disabled"
            else "train_only_nearest_history_cosine",
            "reference_cache": reference_manifest,
            "train_self_reference_excluded": reference_mode == "nearest_train_history",
            "train_len": len(train_set),
            "val_len": len(val_set),
            "uniform_query_subset": bool(uniform_query_subset),
            "train_query_indices_int64_sha256": (
                sha256_int64_array(train_query_indices) if train_query_indices is not None else None
            ),
            "val_query_indices_int64_sha256": (
                sha256_int64_array(val_query_indices) if val_query_indices is not None else None
            ),
            "train_batch_shapes": {key: list(value.shape) for key, value in first_train.items()},
            "val_batch_shapes": {key: list(value.shape) for key, value in first_val.items()},
        }
    )
    return train_loader, val_loader, audit


def build_test_loader(
    dataset: str,
    batch_size: int,
    max_rows: int,
    reference_cache_dir: Path,
    reference_cache_device: str,
    checkpoint_sha256: str,
    status_path: Path | None = None,
    progress_interval: int = 1000,
    query_indices: np.ndarray | None = None,
) -> tuple[DataLoader, dict]:
    _frame, values, _scaler, audit = load_frame(dataset)
    test_start, test_end = DATASETS[dataset]["split_ranges"]["test"]
    train_windows = DATASETS[dataset]["window_counts"]["train"]
    reference_manifest = ensure_test_reference_cache(
        reference_cache_dir,
        dataset,
        values,
        max_rows,
        reference_cache_device,
        checkpoint_sha256,
        status_path=status_path,
        progress_interval=progress_interval,
        query_indices=query_indices,
    )
    test_reference_indices = np.load(test_reference_cache_paths(reference_cache_dir)["test_indices"], mmap_mode="r")
    test_set = RatdForecastDataset(
        values,
        "test",
        test_start,
        test_end,
        train_windows,
        reference_mode="nearest_train_history",
        max_rows=max_rows,
        reference_indices=test_reference_indices,
        query_indices=query_indices,
        allow_test_access=True,
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
    first_test = next(iter(test_loader))
    audit.update(
        {
            "test_access": "authorized_by_user_current_task",
            "test_dataset_instantiated": True,
            "test_loader_instantiated": True,
            "reference_mode": "nearest_train_history",
            "reference_source": "train_only_nearest_history_cosine",
            "reference_cache": reference_manifest,
            "test_queries_retrieve_train_only": True,
            "test_len": len(test_set),
            "fixed_query_indices_int64_sha256": (
                sha256_int64_array(query_indices) if query_indices is not None else None
            ),
            "test_batch_shapes": {key: list(value.shape) for key, value in first_test.items()},
        }
    )
    return test_loader, audit


def make_ratd_config(smoke_config: bool, use_reference: bool = True) -> dict:
    with (RATD_ROOT / "config" / "base_forecasting.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["diffusion"]["h_size"] = SEQ_LEN
    config["diffusion"]["ref_size"] = PRED_LEN
    config["model"]["is_unconditional"] = False
    config["model"]["target_strategy"] = "test"
    config["model"]["use_reference"] = bool(use_reference)
    if smoke_config:
        config["diffusion"]["layers"] = 1
        config["diffusion"]["channels"] = 8
        config["diffusion"]["nheads"] = 1
        config["diffusion"]["diffusion_embedding_dim"] = 32
        config["diffusion"]["num_steps"] = 2
        config["model"]["timeemb"] = 16
        config["model"]["featureemb"] = 4
    return config


def enable_chunked_rma(model: nn.Module, chunk_size: int) -> int:
    """Replace RATD's quadratic RMA materialization with exact axis chunks.

    The attention equations are unchanged. During training, checkpointing each
    chunk prevents all softmax intermediates from remaining live until backward.
    This is diagnostic execution support for high-channel Traffic, not a model
    architecture change.
    """
    if chunk_size <= 0:
        return 0

    def chunked_forward(self, x, cond_info, reference, return_attn=False):
        if return_attn:
            raise RuntimeError("chunked RMA does not materialize full attention tensors")
        batch, hidden_channels, features, width = x.shape
        heads = self.heads
        x = self.norm(x)
        reference = self.norm(reference)
        cond_info = self.context_norm(cond_info)
        reference_width = reference.shape[-1]
        reference = reference[:, None].expand(-1, hidden_channels, -1, -1).reshape(
            batch * hidden_channels, features, reference_width
        )
        x_flat = x.reshape(batch * hidden_channels, features, width)
        cond_flat = cond_info.reshape(batch * hidden_channels, features, width)
        cond = self.cond_to_k(torch.cat((x_flat, cond_flat, reference), dim=-1))
        ref = self.ref_to_v(torch.cat((x_flat, reference), dim=-1))

        def split_heads(tensor):
            head_dim = tensor.shape[-1] // heads
            return tensor.reshape(tensor.shape[0], tensor.shape[1], heads, head_dim).permute(0, 2, 1, 3)

        cond, ref = map(split_heads, (cond, ref))

        def row_chunk(start, end, cond_all, ref_all):
            sim = torch.einsum("bhid,bhjd->bhij", cond_all[:, :, start:end], ref_all) * self.scale
            attn = self.talking_heads(self.dropout(sim.softmax(dim=-1)))
            return torch.einsum("bhij,bhjd->bhid", attn, ref_all)

        checkpoint_chunks = torch.is_grad_enabled() and any(
            tensor.requires_grad for tensor in (cond, ref)
        )

        def run_chunk(function, start, end):
            if checkpoint_chunks:
                return torch.utils.checkpoint.checkpoint(
                    lambda cond_arg, ref_arg: function(start, end, cond_arg, ref_arg),
                    cond,
                    ref,
                    use_reentrant=False,
                )
            return function(start, end, cond, ref)

        out = torch.cat(
            [run_chunk(row_chunk, start, min(start + chunk_size, features)) for start in range(0, features, chunk_size)],
            dim=2,
        )
        out = out.permute(0, 2, 1, 3).reshape(batch * hidden_channels, features, -1)
        return self.to_out(out)

    patched = 0
    for module in model.modules():
        if module.__class__.__name__ == "ReferenceModulatedCrossAttention":
            # Patch the runtime class rather than one bound instance so
            # nn.DataParallel replicas bind ``self`` to their local device.
            module.__class__.forward = chunked_forward
            patched += 1
    if patched == 0:
        raise RuntimeError("no RATD ReferenceModulatedCrossAttention modules found")
    return patched


def import_ratd_model():
    if str(RATD_ROOT) not in sys.path:
        sys.path.insert(0, str(RATD_ROOT))
    from main_model import RATD_Forecasting  # noqa: WPS433

    class MatchedRATD(RATD_Forecasting):
        vectorized_sampling = True
        sample_chunk_size = SAMPLES
        cache_sampling_invariants = False

        def _sync_runtime_device(self, device=None) -> None:
            if device is None:
                try:
                    device = next(self.parameters()).device
                except StopIteration:
                    device = torch.device(self.device)
            self.device = str(device)
            if getattr(self, "alpha_torch", None) is not None and self.alpha_torch.device != device:
                self.alpha_torch = self.alpha_torch.to(device)

        def process_data(self, batch):
            self._sync_runtime_device(batch["observed_data"].device)
            return super().process_data(batch)

        def time_embedding(self, pos, d_model=128):
            self._sync_runtime_device(pos.device)
            return super().time_embedding(pos, d_model=d_model)

        def impute(self, observed_data, cond_mask, side_info, n_samples, reference=None):
            self._sync_runtime_device(observed_data.device)
            if not self.vectorized_sampling:
                if reference is None:
                    return super().impute(observed_data, cond_mask, side_info, n_samples)
                return self._impute_serial_with_reference(observed_data, cond_mask, side_info, n_samples, reference)
            if self.is_unconditional:
                return super().impute(observed_data, cond_mask, side_info, n_samples)
            return self._impute_vectorized(observed_data, cond_mask, side_info, n_samples, reference=reference)

        def _impute_serial_with_reference(self, observed_data, cond_mask, side_info, n_samples, reference):
            batch_size, channels, length = observed_data.shape
            chunks = []
            for _sample_no in range(n_samples):
                current_sample = torch.randn_like(observed_data)
                for step in range(self.num_steps - 1, -1, -1):
                    cond_obs = (cond_mask * observed_data).unsqueeze(1)
                    noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
                    diff_input = torch.cat([cond_obs, noisy_target], dim=1)
                    diffusion_step = torch.full((batch_size,), step, dtype=torch.long, device=current_sample.device)
                    predicted = self.diffmodel(diff_input, side_info, diffusion_step, reference=reference)
                    coeff1 = 1 / self.alpha_hat[step] ** 0.5
                    coeff2 = (1 - self.alpha_hat[step]) / (1 - self.alpha[step]) ** 0.5
                    current_sample = coeff1 * (current_sample - coeff2 * predicted)
                    if step > 0:
                        sigma = (
                            (1.0 - self.alpha[step - 1]) / (1.0 - self.alpha[step]) * self.beta[step]
                        ) ** 0.5
                        current_sample += sigma * torch.randn_like(current_sample)
                chunks.append(current_sample.reshape(batch_size, 1, channels, length).detach())
            return torch.cat(chunks, dim=1)

        def _impute_vectorized(self, observed_data, cond_mask, side_info, n_samples, reference=None):
            batch_size, channels, length = observed_data.shape
            chunks = []
            chunk_size = max(1, int(getattr(self, "sample_chunk_size", n_samples)))
            for start in range(0, n_samples, chunk_size):
                current_n = min(chunk_size, n_samples - start)
                expanded_observed = observed_data.repeat_interleave(current_n, dim=0)
                expanded_cond = cond_mask.repeat_interleave(current_n, dim=0)
                expanded_side = side_info.repeat_interleave(current_n, dim=0)
                expanded_reference = None
                if reference is not None:
                    expanded_reference = reference.repeat_interleave(current_n, dim=0)
                current_sample = torch.randn_like(expanded_observed)
                expanded_batch = current_sample.shape[0]
                cached_cond_obs = None
                cached_target_mask = None
                if self.cache_sampling_invariants:
                    cached_cond_obs = (expanded_cond * expanded_observed).unsqueeze(1)
                    cached_target_mask = 1 - expanded_cond
                for step in range(self.num_steps - 1, -1, -1):
                    cond_obs = (
                        cached_cond_obs
                        if cached_cond_obs is not None
                        else (expanded_cond * expanded_observed).unsqueeze(1)
                    )
                    target_mask = cached_target_mask if cached_target_mask is not None else 1 - expanded_cond
                    noisy_target = (target_mask * current_sample).unsqueeze(1)
                    diff_input = torch.cat([cond_obs, noisy_target], dim=1)
                    diffusion_step = torch.full((expanded_batch,), step, dtype=torch.long, device=current_sample.device)
                    predicted = self.diffmodel(diff_input, expanded_side, diffusion_step, reference=expanded_reference)
                    coeff1 = 1 / self.alpha_hat[step] ** 0.5
                    coeff2 = (1 - self.alpha_hat[step]) / (1 - self.alpha[step]) ** 0.5
                    current_sample = coeff1 * (current_sample - coeff2 * predicted)
                    if step > 0:
                        sigma = (
                            (1.0 - self.alpha[step - 1]) / (1.0 - self.alpha[step]) * self.beta[step]
                        ) ** 0.5
                        current_sample += sigma * torch.randn_like(current_sample)
                chunk = current_sample.reshape(batch_size, current_n, channels, length)
                chunks.append(chunk.detach())
            return torch.cat(chunks, dim=1)

    return MatchedRATD


class RatdTaskModule(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.use_amp = False
        self.amp_dtype = torch.float16

    def forward(
        self,
        batch,
        mode: str = "loss",
        n_samples: int = SAMPLES,
        validation_timestep: int | None = None,
    ):
        device_type = "cuda" if batch["observed_data"].is_cuda else "cpu"
        with torch.autocast(
            device_type=device_type,
            dtype=self.amp_dtype,
            enabled=self.use_amp and device_type == "cuda",
        ):
            if mode == "loss":
                return self.model(batch, is_train=1)
            if mode == "val_loss":
                return self.model(batch, is_train=0)
            if mode == "val_loss_t":
                if validation_timestep is None:
                    raise ValueError("val_loss_t requires validation_timestep")
                (
                    observed_data,
                    observed_mask,
                    observed_tp,
                    gt_mask,
                    _for_pattern_mask,
                    _cut_length,
                    reference,
                ) = self.model.process_data(batch)
                cond_mask = gt_mask
                side_info = self.model.get_side_info(observed_tp, cond_mask)
                return self.model.calc_loss(
                    observed_data,
                    cond_mask,
                    observed_mask,
                    side_info,
                    is_train=0,
                    reference=reference,
                    set_t=int(validation_timestep),
                )
            if mode == "sample":
                (
                    observed_data,
                    _observed_mask,
                    observed_tp,
                    gt_mask,
                    _for_pattern_mask,
                    _cut_length,
                    reference,
                ) = self.model.process_data(batch)
                cond_mask = gt_mask
                side_info = self.model.get_side_info(observed_tp, cond_mask)
                samples_bsc_l = self.model.impute(observed_data, cond_mask, side_info, n_samples, reference=reference)
                target_mask = 1.0 - gt_mask
                return samples_bsc_l, observed_data, target_mask
        raise ValueError(mode)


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


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tensor_batch_to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def parse_devices(text: str) -> list[str]:
    raw = [part.strip() for part in text.split(",") if part.strip()]
    devices = []
    prefix = ""
    for part in raw:
        if ":" in part:
            prefix = part.split(":", 1)[0] + ":"
            devices.append(part)
        elif prefix:
            devices.append(prefix + part)
        else:
            devices.append(part)
    if not devices:
        raise ValueError("at least one device is required")
    return devices


def maybe_data_parallel(module: nn.Module, devices: list[str]) -> nn.Module:
    if len(devices) == 1:
        return module
    ids = [int(device.split(":", 1)[1]) for device in devices]
    return nn.DataParallel(module, device_ids=ids, output_device=ids[0])


def unwrap_task(module: nn.Module) -> RatdTaskModule:
    return module.module if isinstance(module, nn.DataParallel) else module


def task_forward(module: nn.Module, batch: dict, primary_device: torch.device, **kwargs):
    if isinstance(module, nn.DataParallel):
        batch_rows = int(batch["observed_data"].shape[0])
        if batch_rows < len(module.device_ids):
            return module.module(batch, **kwargs)
    return module(batch, **kwargs)


def samples_target_from_parallel_output(output) -> tuple[np.ndarray, np.ndarray]:
    samples_bsc_l, observed_data, _target_mask = output
    samples = samples_bsc_l.permute(0, 1, 3, 2)[:, :, -PRED_LEN:, :].detach().cpu().numpy()
    target = observed_data.permute(0, 2, 1)[:, -PRED_LEN:, :].detach().cpu().numpy()
    return samples.astype(np.float32), target.astype(np.float32)


def write_sample_part(part_path: Path, *, samples, target, mu, prior_y, split_name, query_indices, metadata=None) -> None:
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
    with tmp_path.open("wb") as handle:
        np.savez(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, part_path)


def existing_part_rows(
    part_path: Path,
    expected_samples: int,
    expected_horizon: int,
    expected_channels: int,
    expected_query_indices: np.ndarray | None = None,
) -> int | None:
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
            if expected_query_indices is not None:
                part_query_indices = np.asarray(loaded["query_indices"], dtype=np.int64)
                if not np.array_equal(part_query_indices, np.asarray(expected_query_indices, dtype=np.int64)):
                    return None
            return int(samples.shape[0])
    except Exception:
        return None


def stream_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_status(path: Path, **items) -> None:
    base = {"updated_at": utc_now()}
    base.update(items)
    write_json(path, base)


def validation_metrics(module: nn.Module, loader: DataLoader, primary_device: torch.device, args, status_path: Path) -> dict:
    all_samples = []
    all_target = []
    total_batches = len(loader)
    module.eval()
    with torch.no_grad():
        for batch_no, batch in enumerate(loader, start=1):
            batch = tensor_batch_to_device(batch, primary_device)
            output = task_forward(module, batch, primary_device, mode="sample", n_samples=SAMPLES)
            samples, target = samples_target_from_parallel_output(output)
            all_samples.append(samples)
            all_target.append(target)
            if batch_no == 1 or batch_no % args.progress_interval == 0 or batch_no == total_batches:
                done_rows = sum(part.shape[0] for part in all_target)
                write_status(
                    status_path,
                    status="running",
                    phase="validation",
                    epoch=args._current_epoch,
                    val_batch=batch_no,
                    val_batches=total_batches,
                    val_rows_done=done_rows,
                    val_rows_total=len(loader.dataset),
                    best_val_crps=args._best_val_crps,
                    early_stop_counter=args._early_stop_counter,
                )
        samples_full = np.concatenate(all_samples, axis=0)
        target_full = np.concatenate(all_target, axis=0)
    return score_raw_ensemble(samples_full, target_full)


def balanced_proxy_timestep(batch_no: int, num_steps: int) -> int:
    if batch_no < 1:
        raise ValueError("batch_no must be positive")
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    # 17 is coprime with RATD's 50 diffusion steps, so every consecutive
    # 50-batch block covers every timestep exactly once without correlating
    # adjacent time-series batches with adjacent diffusion steps.
    return ((batch_no - 1) * 17 + SEED) % num_steps


def validation_proxy_loss(module: nn.Module, loader: DataLoader, primary_device: torch.device, args, status_path: Path) -> float:
    total_loss = 0.0
    total_rows = 0
    total_batches = len(loader)
    module.eval()
    task = unwrap_task(module)
    num_steps = int(task.model.num_steps)
    cuda_devices = module.device_ids if isinstance(module, nn.DataParallel) else []
    with torch.no_grad(), torch.random.fork_rng(devices=cuda_devices):
        # Reuse the same validation noise for every checkpoint so changes in
        # the proxy reflect model changes rather than a different noise draw.
        torch.manual_seed(SEED + 336192)
        for batch_no, batch in enumerate(loader, start=1):
            batch = tensor_batch_to_device(batch, primary_device)
            if args.proxy_timestep_mode == "balanced_single":
                validation_timestep = balanced_proxy_timestep(batch_no, num_steps)
                loss = task_forward(
                    module,
                    batch,
                    primary_device,
                    mode="val_loss_t",
                    validation_timestep=validation_timestep,
                )
                phase = "validation_proxy_balanced_single"
            else:
                loss = task_forward(module, batch, primary_device, mode="val_loss")
                phase = "validation_proxy_full_timesteps"
            if loss.ndim:
                loss = loss.mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite validation proxy loss at batch={batch_no}: {loss}")
            batch_rows = int(batch["observed_data"].shape[0])
            total_loss += float(loss.detach().cpu().item()) * batch_rows
            total_rows += batch_rows
            if batch_no == 1 or batch_no % args.progress_interval == 0 or batch_no == total_batches:
                write_status(
                    status_path,
                    status="running",
                    phase=phase,
                    epoch=args._current_epoch,
                    val_batch=batch_no,
                    val_batches=total_batches,
                    val_rows_done=total_rows,
                    val_rows_total=len(loader.dataset),
                    best_selection_metric=args._best_selection_metric,
                    early_stop_counter=args._early_stop_counter,
                )
    return total_loss / max(total_rows, 1)


def build_validation_loader_from_full_reference_cache(
    dataset: str,
    batch_size: int,
    max_rows: int,
    reference_cache_dir: Path,
    query_indices: np.ndarray | None = None,
    reference_cache_device: str = "cuda:0",
) -> tuple[DataLoader, dict]:
    _frame, values, _scaler, audit = load_frame(dataset)
    if reference_cache_complete(reference_cache_dir, dataset, 0):
        paths = reference_cache_paths(reference_cache_dir)
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        full_val_indices = np.load(paths["val_indices"], mmap_mode="r")
        val_indices = full_val_indices[query_indices] if query_indices is not None else full_val_indices
    elif query_indices is not None:
        train_windows = DATASETS[dataset]["window_counts"]["train"]
        train_history_matrix = build_train_history_matrix(values, train_windows)
        val_start, _val_end = DATASETS[dataset]["split_ranges"]["val"]
        val_indices = compute_reference_indices(
            values,
            "val",
            val_start,
            len(query_indices),
            train_history_matrix,
            reference_cache_device,
            None,
            1000,
            query_indices=query_indices,
        )
        manifest = {
            "status": "fixed_query_validation_reference_computed",
            "dataset": dataset,
            "reference_source": "train_only_nearest_history_cosine",
            "query_indices_int64_sha256": sha256_int64_array(query_indices),
            "reference_indices_sha256": sha256_array(val_indices.astype(np.float64)),
            "device": reference_cache_device,
        }
    else:
        raise RuntimeError("full train/validation reference cache identity is incomplete or mismatched")
    val_start, val_end = DATASETS[dataset]["split_ranges"]["val"]
    val_set = RatdForecastDataset(
        values,
        "val",
        val_start,
        val_end,
        DATASETS[dataset]["window_counts"]["train"],
        reference_mode="nearest_train_history",
        max_rows=max_rows,
        reference_indices=val_indices,
        query_indices=query_indices,
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    first_val = next(iter(val_loader))
    audit.update(
        {
            "test_access": "forbidden",
            "test_dataset_instantiated": False,
            "test_loader_instantiated": False,
            "reference_mode": "nearest_train_history",
            "reference_source": "train_only_nearest_history_cosine",
            "reference_cache": manifest,
            "train_self_reference_excluded": True,
            "val_queries_retrieve_train_only": True,
            "val_len": len(val_set),
            "fixed_query_indices_int64_sha256": (
                sha256_int64_array(query_indices) if query_indices is not None else None
            ),
            "val_batch_shapes": {key: list(value.shape) for key, value in first_val.items()},
        }
    )
    return val_loader, audit


def command_preflight(args) -> dict:
    _frame, _values, _scaler, data_audit = load_frame(args.dataset)
    payload = {
        "status": "preflight_complete",
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
        "ratd": source_identity(),
        "matched_runner": matched_runner_identity(),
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
    _train_loader, _val_loader, audit = build_loaders(
        args.dataset, args.batch_size, args.max_rows, reference_mode=args.reference_mode
    )
    payload = {
        "status": "loader_smoke_complete",
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
        "ratd": source_identity(),
        "matched_runner": matched_runner_identity(),
        "data": audit,
    }
    write_json(Path(args.output), payload)
    return payload


def command_forward_smoke(args) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_loader, val_loader, audit = build_loaders(
        args.dataset, args.batch_size, args.max_rows, reference_mode=args.reference_mode
    )
    batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))
    device = torch.device(args.device)
    config = make_ratd_config(smoke_config=args.smoke_config, use_reference=args.reference_mode != "disabled")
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
            "matched_runner": matched_runner_identity(),
            "data": audit,
            "test_access": "forbidden",
        }
        write_json(Path(args.output), payload)
        if args.fail_on_no_go:
            raise
        return payload
    model = model_cls(config, str(device), target_dim=DATASETS[args.dataset]["channels"]).to(device)
    rma_modules_patched = enable_chunked_rma(model, args.rma_chunk_size)
    model.vectorized_sampling = not args.serial_sampling
    model.sample_chunk_size = args.sample_chunk_size
    task = RatdTaskModule(model).to(device)
    task.use_amp = bool(args.amp)
    task.amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    task.train()
    loss = task(tensor_batch_to_device(batch, device), mode="loss")
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite RATD smoke loss: {loss}")
    if args.backward:
        loss.backward()
        for name, parameter in task.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"non-finite RATD smoke gradient: {name}")
    cuda_memory = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        cuda_memory = {
            "allocated_mib": torch.cuda.memory_allocated(device) / (1024**2),
            "reserved_mib": torch.cuda.memory_reserved(device) / (1024**2),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024**2),
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024**2),
        }
    if args.skip_sampling:
        payload = {
            "status": "forward_backward_smoke_complete" if args.backward else "forward_smoke_complete",
            "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
            "ratd": source_identity(),
            "matched_runner": matched_runner_identity(),
            "data": audit,
            "device": str(device),
            "smoke_config": bool(args.smoke_config),
            "reference_mode": args.reference_mode,
            "rma_chunk_size": args.rma_chunk_size,
            "rma_modules_patched": rma_modules_patched,
            "forward_loss": float(loss.detach().cpu().item()),
            "backward": bool(args.backward),
            "sampling_skipped": True,
            "cuda_memory": cuda_memory,
            "test_access": "forbidden",
        }
        write_json(Path(args.output), payload)
        return payload
    model.eval()
    with torch.no_grad():
        raw_bsc_l, observed_data, _target_mask = task(tensor_batch_to_device(val_batch, device), mode="sample", n_samples=SAMPLES)
    samples, target = samples_target_from_parallel_output((raw_bsc_l, observed_data, _target_mask))
    if samples.shape != (samples.shape[0], SAMPLES, PRED_LEN, DATASETS[args.dataset]["channels"]):
        raise RuntimeError(f"unexpected sample shape {samples.shape}")
    if target.shape != (samples.shape[0], PRED_LEN, DATASETS[args.dataset]["channels"]):
        raise RuntimeError(f"unexpected target shape {target.shape}")
    metrics = score_raw_ensemble(samples, target)
    cuda_memory_after_sampling = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        cuda_memory_after_sampling = {
            "allocated_mib": torch.cuda.memory_allocated(device) / (1024**2),
            "reserved_mib": torch.cuda.memory_reserved(device) / (1024**2),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024**2),
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024**2),
        }
    payload = {
        "status": "forward_smoke_complete",
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
        "ratd": source_identity(),
        "matched_runner": matched_runner_identity(),
        "data": audit,
        "device": str(device),
        "smoke_config": bool(args.smoke_config),
        "reference_mode": args.reference_mode,
        "forward_loss": float(loss.detach().cpu().item()),
        "backward": bool(args.backward),
        "sampling_skipped": False,
        "cuda_memory_after_backward": cuda_memory,
        "cuda_memory_after_sampling": cuda_memory_after_sampling,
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


def command_train_val(args) -> dict:
    if args.confirm_long_run is not True:
        raise RuntimeError("train-val requires --confirm-long-run")
    if args.max_rows == 0 and args.reference_mode == "disabled":
        raise RuntimeError(
            "formal RATD reproduction requires the official TCN reference-conditioning path; "
            "disabled reference mode is diagnostic-only and requires --max-rows > 0"
        )
    if args.max_rows == 0 and args.reference_mode == "nearest_train_history" and not args.adapter_reproduction:
        raise RuntimeError(
            "full nearest_train_history train-val is a non-official RATD adapter reproduction; "
            "pass --adapter-reproduction to acknowledge this label explicitly"
        )
    if (
        args.reference_mode == "nearest_train_history"
        and args.amp
        and not (args.resource_capped_diagnostic and args.amp_dtype == "bfloat16")
    ):
        raise RuntimeError(
            "nearest_train_history AMP is allowed only for an explicitly labeled "
            "resource-capped diagnostic using bfloat16"
        )
    if args.resource_capped_diagnostic and not args.adapter_reproduction:
        raise RuntimeError("resource-capped diagnostic requires --adapter-reproduction")
    if args.uniform_query_subset and not args.resource_capped_diagnostic:
        raise RuntimeError("uniform query subsets are limited to resource-capped diagnostics")
    if args.defer_raw_validation_audit and args.checkpoint_selection != "proxy_loss":
        raise RuntimeError("--defer-raw-validation-audit requires --checkpoint-selection proxy_loss")
    if args.proxy_timestep_mode != "full" and args.checkpoint_selection != "proxy_loss":
        raise RuntimeError("non-full proxy timestep modes require --checkpoint-selection proxy_loss")
    if args.schedule_total_epochs is not None and args.schedule_total_epochs < args.epochs:
        raise RuntimeError("--schedule-total-epochs must be >= --epochs")
    if args.warm_start_checkpoint_sha256 and not args.warm_start_checkpoint:
        raise RuntimeError("--warm-start-checkpoint-sha256 requires --warm-start-checkpoint")
    if args.warm_start_checkpoint and args.resume_training_state:
        raise RuntimeError("warm start and exact training-state resume are mutually exclusive")
    if args.start_epoch < 0 or args.start_epoch >= args.epochs:
        raise RuntimeError("--start-epoch must satisfy 0 <= start_epoch < epochs")
    if args.warm_start_checkpoint is not None and args.start_epoch == 0:
        raise RuntimeError("warm-start recovery requires --start-epoch > 0")
    devices = parse_devices(args.device)
    if len(devices) > 1 and not all(device.startswith("cuda:") for device in devices):
        raise RuntimeError("multi-device train-val requires cuda devices")
    primary_device = torch.device(devices[0])
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "train_val_status.json"
    history_path = output_root / "validation_history.jsonl"
    checkpoint_dir = output_root / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    completion_marker = output_root / "validation_freeze.json"

    write_status(
        status_path,
        status="running",
        phase="initializing",
        epoch=0,
        train_batch=0,
        train_batches=0,
        best_val_crps=None,
        early_stop_counter=0,
    )
    reference_cache_dir = None
    if args.reference_mode == "nearest_train_history":
        reference_cache_dir = (
            Path(args.reference_cache_root).resolve()
            if args.reference_cache_root
            else output_root / "reference_cache"
        )
    train_loader, val_loader, audit = build_loaders(
        args.dataset,
        args.batch_size,
        max_rows=args.max_rows,
        reference_mode=args.reference_mode,
        reference_cache_dir=reference_cache_dir,
        reference_cache_device=args.reference_cache_device,
        status_path=status_path,
        progress_interval=args.progress_interval,
        uniform_query_subset=args.uniform_query_subset,
    )
    _train_loader_for_count, val_loader_for_sampling, _audit2 = build_loaders(
        args.dataset,
        args.val_batch_size,
        max_rows=args.max_rows,
        reference_mode=args.reference_mode,
        reference_cache_dir=reference_cache_dir,
        reference_cache_device=args.reference_cache_device,
        status_path=status_path,
        progress_interval=args.progress_interval,
        uniform_query_subset=args.uniform_query_subset,
    )
    config = make_ratd_config(smoke_config=False, use_reference=args.reference_mode != "disabled")
    model_cls = import_ratd_model()
    model = model_cls(config, str(primary_device), target_dim=DATASETS[args.dataset]["channels"]).to(primary_device)
    rma_modules_patched = enable_chunked_rma(model, args.rma_chunk_size)
    warm_start = None
    resume_state = None
    resume_identity = None
    if args.resume_training_state is not None:
        resume_path = Path(args.resume_training_state).resolve()
        if not resume_path.is_file():
            raise RuntimeError(f"resume training state is missing: {resume_path}")
        resume_state = torch.load(resume_path, map_location=primary_device)
        if resume_state.get("schema") != "ratd_adapter_training_state_v1":
            raise RuntimeError("unsupported RATD training-state schema")
        if resume_state.get("dataset") != args.dataset:
            raise RuntimeError("resume training-state dataset mismatch")
        if resume_state.get("proxy_timestep_mode") != args.proxy_timestep_mode:
            raise RuntimeError("resume training-state proxy mode mismatch")
        if int(resume_state.get("next_epoch", -1)) != args.start_epoch:
            raise RuntimeError("resume training-state next_epoch does not match --start-epoch")
        expected_protocol = {
            "seq_len": SEQ_LEN,
            "pred_len": PRED_LEN,
            "features": "M",
            "seed": SEED,
        }
        if resume_state.get("protocol") != expected_protocol:
            raise RuntimeError("resume training-state protocol mismatch")
        model.load_state_dict(resume_state["model"])
        resume_identity = {
            "path": str(resume_path),
            "sha256": sha256_file(resume_path),
            "next_epoch": args.start_epoch,
            "saved_at": resume_state.get("saved_at"),
            "exact_optimizer_scheduler_resume": True,
        }
    if args.warm_start_checkpoint is not None:
        warm_start_path = Path(args.warm_start_checkpoint).resolve()
        if not warm_start_path.is_file():
            raise RuntimeError(f"warm-start checkpoint is missing: {warm_start_path}")
        warm_start_sha256 = sha256_file(warm_start_path)
        if (
            args.warm_start_checkpoint_sha256
            and warm_start_sha256 != args.warm_start_checkpoint_sha256
        ):
            raise RuntimeError(
                "warm-start checkpoint SHA256 mismatch: "
                f"{warm_start_sha256} != {args.warm_start_checkpoint_sha256}"
            )
        state = torch.load(warm_start_path, map_location=primary_device)
        model.load_state_dict(state)
        warm_start = {
            "checkpoint_path": str(warm_start_path),
            "checkpoint_sha256": warm_start_sha256,
            "source_epoch": args.start_epoch - 1,
            "source_selection_metric": args.warm_start_source_selection_metric,
            "optimizer_state_restored": False,
            "scheduler_state_restored": False,
            "recovery_semantics": "model_only_warm_start_after_server_restart",
        }
    model.vectorized_sampling = not args.serial_sampling
    model.sample_chunk_size = args.sample_chunk_size
    task = RatdTaskModule(model).to(primary_device)
    task.use_amp = bool(args.amp)
    task.amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    parallel_task = maybe_data_parallel(task, devices)
    optimizer = torch.optim.Adam(parallel_task.parameters(), lr=args.lr, weight_decay=1e-6)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=args.amp and args.amp_dtype == "float16" and primary_device.type == "cuda",
    )
    schedule_total_epochs = args.schedule_total_epochs or args.epochs
    milestones = [int(0.75 * schedule_total_epochs), int(0.9 * schedule_total_epochs)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        scaler.load_state_dict(resume_state["scaler"])
    elif args.start_epoch:
        scheduler.last_epoch = args.start_epoch - 1

    launch_record = {
        "status": "train_val_started",
        "started_at": utc_now(),
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
        "baseline_label": "RATD_adapter_reproduction" if args.adapter_reproduction else "RATD_official_or_diagnostic",
        "official_faithful_reproduction": False if args.adapter_reproduction else None,
        "adapter_reason": (
            "official TCN checkpoint/config are tied to L=96,H=168 and public 336/192 artifacts are unavailable"
            if args.adapter_reproduction
            else None
        ),
        "ratd": source_identity(),
        "matched_runner": matched_runner_identity(),
        "data": audit,
        "train": {
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "val_batch_size": args.val_batch_size,
            "lr": args.lr,
            "device": devices,
            "checkpoint_selection": args.checkpoint_selection,
            "selection_metric": "validation proxy diffusion loss"
            if args.checkpoint_selection == "proxy_loss"
            else "raw validation sample CRPS",
            "raw_validation_audit": "final_selected_checkpoint_only"
            if args.checkpoint_selection == "proxy_loss" and not args.defer_raw_validation_audit
            else "deferred_resumable_validation_audit"
            if args.checkpoint_selection == "proxy_loss"
            else "every_validated_checkpoint",
            "validation_interval": args.validation_interval,
            "proxy_timestep_mode": args.proxy_timestep_mode,
            "proxy_timestep_schedule": (
                "t=((batch_no-1)*17+2021)%50; fixed validation RNG seed"
                if args.proxy_timestep_mode == "balanced_single"
                else "all_50_timesteps_per_validation_batch"
            ),
            "start_epoch": args.start_epoch,
            "end_epoch_exclusive": args.epochs,
            "schedule_total_epochs": schedule_total_epochs,
            "warm_start": warm_start,
            "resume_training_state": resume_identity,
            "reference_cache_root": str(reference_cache_dir) if reference_cache_dir else None,
            "test_access": "forbidden",
            "amp": bool(args.amp),
            "amp_dtype": args.amp_dtype,
            "resource_capped_diagnostic": bool(args.resource_capped_diagnostic),
            "uniform_query_subset": bool(args.uniform_query_subset),
            "rma_chunk_size": args.rma_chunk_size,
            "rma_modules_patched": rma_modules_patched,
            "sample_chunk_size": args.sample_chunk_size,
            "reference_mode": args.reference_mode,
            "reference_cache_device": args.reference_cache_device,
            "adapter_reproduction": bool(args.adapter_reproduction),
        },
    }
    launch_record_path = output_root / (
        f"resume_launch_record_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        if resume_state is not None
        else "launch_record.json"
    )
    write_json(launch_record_path, launch_record)

    best_selection_metric = (
        float(resume_state["best_selection_metric"])
        if resume_state is not None
        else float("inf")
    )
    best_val_crps = resume_state.get("best_val_crps") if resume_state is not None else None
    best_row = resume_state.get("best_row") if resume_state is not None else None
    early_stop_counter = int(resume_state.get("early_stop_counter", 0)) if resume_state is not None else 0
    train_batches = len(train_loader)
    started = time.time()
    deadline = started + args.max_hours * 3600.0
    args._best_val_crps = None
    args._best_selection_metric = None
    args._early_stop_counter = early_stop_counter
    training_state_path = checkpoint_dir / "last_training_state.pth"

    def save_training_state(next_epoch: int) -> None:
        atomic_torch_save(
            {
                "schema": "ratd_adapter_training_state_v1",
                "saved_at": utc_now(),
                "next_epoch": next_epoch,
                "model": unwrap_task(parallel_task).model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_selection_metric": best_selection_metric,
                "best_val_crps": best_val_crps,
                "best_row": best_row,
                "early_stop_counter": early_stop_counter,
                "proxy_timestep_mode": args.proxy_timestep_mode,
                "dataset": args.dataset,
                "protocol": {
                    "seq_len": SEQ_LEN,
                    "pred_len": PRED_LEN,
                    "features": "M",
                    "seed": SEED,
                },
            },
            training_state_path,
        )

    if warm_start is not None:
        args._current_epoch = warm_start["source_epoch"]
        warm_start_metric = validation_proxy_loss(
            parallel_task, val_loader, primary_device, args, status_path
        )
        warm_start["comparable_recovery_proxy_metric"] = warm_start_metric
        warm_start["comparable_recovery_proxy_mode"] = args.proxy_timestep_mode
        launch_record["train"]["warm_start"] = warm_start
        write_json(launch_record_path, launch_record)
        best_selection_metric = warm_start_metric
        best_row = {
            "epoch": warm_start["source_epoch"],
            "avg_train_loss": None,
            "validated": True,
            "checkpoint_selection": "proxy_loss",
            "selection_metric_name": (
                "balanced single-timestep validation proxy diffusion loss"
                if args.proxy_timestep_mode == "balanced_single"
                else "full-timestep validation proxy diffusion loss"
            ),
            "selection_metric": warm_start_metric,
            "metrics": None,
            "time": utc_now(),
            "checkpoint_path": warm_start["checkpoint_path"],
            "checkpoint_sha256": warm_start["checkpoint_sha256"],
            "warm_start_baseline": True,
        }
        stream_jsonl(history_path, best_row)
        args._best_selection_metric = best_selection_metric
    budget_stop_reason = None
    for epoch in range(args.start_epoch, args.epochs):
        if time.time() > deadline:
            if best_row is None:
                raise TimeoutError(f"train-val exceeded {args.max_hours} hours before checkpoint selection")
            budget_stop_reason = "time_budget_reached_at_epoch_boundary"
            break
        args._current_epoch = epoch
        total_loss = 0.0
        parallel_task.train()
        for batch_no, batch in enumerate(train_loader, start=1):
            batch = tensor_batch_to_device(batch, primary_device)
            optimizer.zero_grad(set_to_none=True)
            loss = task_forward(parallel_task, batch, primary_device, mode="loss")
            if loss.ndim:
                loss = loss.mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch={epoch} batch={batch_no}: {loss}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu().item())
            if batch_no == 1 or batch_no % args.progress_interval == 0 or batch_no == train_batches:
                write_status(
                    status_path,
                    status="running",
                    phase="train",
                    epoch=epoch,
                    train_batch=batch_no,
                    train_batches=train_batches,
                    avg_train_loss=total_loss / batch_no,
                    best_val_crps=best_val_crps,
                    best_selection_metric=None
                    if best_selection_metric == float("inf")
                    else best_selection_metric,
                    early_stop_counter=early_stop_counter,
                )
        scheduler.step()
        avg_loss = total_loss / max(train_batches, 1)
        should_validate = (epoch + 1) % args.validation_interval == 0 or epoch + 1 == args.epochs
        if not should_validate:
            stream_jsonl(history_path, {"epoch": epoch, "avg_train_loss": avg_loss, "validated": False, "time": utc_now()})
            save_training_state(epoch + 1)
            continue
        args._best_val_crps = best_val_crps
        args._best_selection_metric = None if best_selection_metric == float("inf") else best_selection_metric
        args._early_stop_counter = early_stop_counter
        metrics = None
        val_crps = None
        if args.checkpoint_selection == "proxy_loss":
            selection_metric = validation_proxy_loss(parallel_task, val_loader, primary_device, args, status_path)
            selection_metric_name = (
                "balanced single-timestep validation proxy diffusion loss"
                if args.proxy_timestep_mode == "balanced_single"
                else "full-timestep validation proxy diffusion loss"
            )
        else:
            metrics = validation_metrics(parallel_task, val_loader_for_sampling, primary_device, args, status_path)
            val_crps = float(metrics["crps_sample"])
            selection_metric = val_crps
            selection_metric_name = "raw validation sample CRPS"
        row = {
            "epoch": epoch,
            "avg_train_loss": avg_loss,
            "validated": True,
            "checkpoint_selection": args.checkpoint_selection,
            "selection_metric_name": selection_metric_name,
            "selection_metric": selection_metric,
            "metrics": metrics,
            "time": utc_now(),
        }
        improved = selection_metric < best_selection_metric
        if improved:
            best_selection_metric = selection_metric
            best_val_crps = val_crps
            early_stop_counter = 0
            checkpoint_path = checkpoint_dir / f"best_epoch_{epoch:03d}.pth"
            torch.save(unwrap_task(parallel_task).model.state_dict(), checkpoint_path)
            row["checkpoint_path"] = str(checkpoint_path)
            row["checkpoint_sha256"] = sha256_file(checkpoint_path)
            best_row = dict(row)
        else:
            early_stop_counter += 1
        stream_jsonl(history_path, row)
        args._best_val_crps = best_val_crps
        args._best_selection_metric = best_selection_metric
        args._early_stop_counter = early_stop_counter
        write_status(
            status_path,
            status="running",
            phase="post_validation",
            epoch=epoch,
            train_batch=train_batches,
            train_batches=train_batches,
            best_val_crps=best_val_crps,
            best_selection_metric=best_selection_metric,
            early_stop_counter=early_stop_counter,
            last_val_crps=val_crps,
            last_selection_metric=selection_metric,
        )
        save_training_state(epoch + 1)
        if early_stop_counter >= args.patience:
            break

    if best_row is None:
        raise RuntimeError("no validation checkpoint was selected")
    if args.defer_raw_validation_audit:
        training_complete = {
            "status": "checkpoint_selection_complete_validation_audit_deferred",
            "ended_at": utc_now(),
            "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
            "baseline_label": "RATD_adapter_reproduction" if args.adapter_reproduction else "RATD_official_or_diagnostic",
            "official_faithful_reproduction": False if args.adapter_reproduction else None,
            "evidence_class": (
                "resource_capped_fixed_query_diagnostic_training"
                if args.resource_capped_diagnostic
                else "adapter_checkpoint_selection"
            ),
            "paper_level_eligible": False if args.resource_capped_diagnostic else None,
            "comparison_unit_eligible": False if args.resource_capped_diagnostic else None,
            "ratd": source_identity(),
            "matched_runner": matched_runner_identity(),
            "data": audit,
            "selection": {
                "metric": best_row["selection_metric_name"],
                "selected_epoch": best_row["epoch"],
                "selection_metric": best_row["selection_metric"],
                "checkpoint_path": best_row["checkpoint_path"],
                "checkpoint_sha256": best_row["checkpoint_sha256"],
            },
            "raw_validation_audit": "required_before_validation_freeze",
            "training_stop_reason": budget_stop_reason or (
                "validation_early_stop"
                if early_stop_counter >= args.patience
                else "configured_epoch_limit"
            ),
            "validation_freeze_created": False,
            "test_access": "forbidden",
            "post_hoc_calibration_used": False,
        }
        write_json(output_root / "training_complete.json", training_complete)
        write_status(
            status_path,
            status="complete",
            phase="checkpoint_selection_complete_validation_audit_deferred",
            epoch=best_row["epoch"],
            best_val_crps=None,
            best_selection_metric=best_selection_metric,
            early_stop_counter=early_stop_counter,
        )
        return training_complete
    selected_raw_validation_metrics = best_row["metrics"]
    if args.checkpoint_selection == "proxy_loss":
        best_checkpoint = torch.load(best_row["checkpoint_path"], map_location=primary_device)
        unwrap_task(parallel_task).model.load_state_dict(best_checkpoint)
        args._current_epoch = best_row["epoch"]
        args._best_val_crps = None
        args._best_selection_metric = best_selection_metric
        args._early_stop_counter = early_stop_counter
        selected_raw_validation_metrics = validation_metrics(
            parallel_task, val_loader_for_sampling, primary_device, args, status_path
        )
        best_row["metrics"] = selected_raw_validation_metrics
        best_val_crps = float(selected_raw_validation_metrics["crps_sample"])
    freeze = {
        "status": "validation_freeze_complete",
        "ended_at": utc_now(),
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
        "baseline_label": "RATD_adapter_reproduction" if args.adapter_reproduction else "RATD_official_or_diagnostic",
        "official_faithful_reproduction": False if args.adapter_reproduction else None,
        "adapter_reason": (
            "official TCN checkpoint/config are tied to L=96,H=168 and public 336/192 artifacts are unavailable"
            if args.adapter_reproduction
            else None
        ),
        "ratd": source_identity(),
        "matched_runner": matched_runner_identity(),
        "data": audit,
        "selection": {
            "metric": best_row["selection_metric_name"],
            "selected_epoch": best_row["epoch"],
            "selection_metric": best_row["selection_metric"],
            "raw_validation_audit_metric": "raw validation sample CRPS",
            "val_crps": selected_raw_validation_metrics["crps_sample"],
            "raw_validation_metrics": selected_raw_validation_metrics,
            "checkpoint_path": best_row["checkpoint_path"],
            "checkpoint_sha256": best_row["checkpoint_sha256"],
        },
        "test_access_before_freeze": False,
        "post_hoc_calibration_used": False,
        "resource_capped_diagnostic": bool(args.resource_capped_diagnostic),
        "precision": {
            "amp": bool(args.amp),
            "amp_dtype": args.amp_dtype if args.amp else None,
            "rma_chunk_size": args.rma_chunk_size,
            "rma_modules_patched": rma_modules_patched,
        },
    }
    write_json(completion_marker, freeze)
    write_status(
        status_path,
        status="complete",
        phase="validation_freeze_complete",
        epoch=best_row["epoch"],
        best_val_crps=selected_raw_validation_metrics["crps_sample"],
        best_selection_metric=best_selection_metric,
        early_stop_counter=early_stop_counter,
    )
    return freeze


def command_validation_audit(args) -> dict:
    if not args.confirm_long_run:
        raise RuntimeError("validation-audit requires --confirm-long-run")
    if args.reference_mode != "nearest_train_history" or not args.adapter_reproduction:
        raise RuntimeError(
            "RATD adapter validation-audit requires --reference-mode nearest_train_history --adapter-reproduction"
        )
    if args.amp and not (
        args.resource_capped_diagnostic and args.deadline_diagnostic and args.amp_dtype == "bfloat16"
    ):
        raise RuntimeError(
            "validation-audit AMP is allowed only for a BF16 resource-capped fixed-query diagnostic"
        )
    query_indices, query_identity = load_fixed_query_indices(
        args.query_index_file, args.dataset, "validation"
    )
    diagnostic_mode = bool(args.deadline_diagnostic)
    acceleration_gate_mode = bool(args.acceleration_gate)
    if diagnostic_mode and acceleration_gate_mode:
        raise RuntimeError("deadline diagnostic and acceleration gate modes are mutually exclusive")
    fixed_query_mode = diagnostic_mode or acceleration_gate_mode
    if fixed_query_mode != (query_indices is not None):
        raise RuntimeError("fixed validation modes require exactly one fixed validation query file")
    if query_indices is not None and args.max_rows:
        raise RuntimeError("fixed validation query file and --max-rows are mutually exclusive")
    devices = parse_devices(args.device)
    if len(devices) > 1 and not all(device.startswith("cuda:") for device in devices):
        raise RuntimeError("multi-device validation-audit requires cuda devices")
    if devices[0].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for validation-audit; no CPU fallback")
    primary_device = torch.device(devices[0])
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    training_root = Path(args.training_run_root).resolve()
    output_root = Path(args.output_root).resolve()
    launch_path = training_root / "launch_record.json"
    history_path = training_root / "validation_history.jsonl"
    if not launch_path.is_file() or not history_path.is_file():
        raise RuntimeError("training run is missing launch_record.json or validation_history.jsonl")
    launch = json.loads(launch_path.read_text(encoding="utf-8"))
    reference_cache_root = launch.get("train", {}).get("reference_cache_root")
    reference_cache_dir = (
        Path(reference_cache_root).resolve()
        if reference_cache_root
        else training_root / "reference_cache"
    )
    if launch.get("baseline_label") != "RATD_adapter_reproduction":
        raise RuntimeError("training run is not labeled RATD_adapter_reproduction")
    if launch.get("protocol") != {
        "seq_len": SEQ_LEN,
        "pred_len": PRED_LEN,
        "features": "M",
        "samples": SAMPLES,
        "seed": SEED,
    }:
        raise RuntimeError("training run protocol identity mismatch")
    train_config = launch.get("train", {})
    if train_config.get("test_access") != "forbidden":
        raise RuntimeError("training run does not preserve test_access=forbidden")
    if train_config.get("checkpoint_selection") != "proxy_loss":
        raise RuntimeError("validation-audit recovery requires proxy-loss checkpoint selection")
    if train_config.get("reference_mode") != "nearest_train_history":
        raise RuntimeError("training run reference mode mismatch")

    history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    validated = [row for row in history if row.get("validated")]
    if not validated:
        raise RuntimeError("training run has no validated checkpoint candidates")
    best_row = min(validated, key=lambda row: float(row["selection_metric"]))
    checkpoint_path = Path(best_row.get("checkpoint_path", "")).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing selected checkpoint: {checkpoint_path}")
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != best_row.get("checkpoint_sha256"):
        raise RuntimeError("selected checkpoint SHA256 does not match validation history")

    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "validation_audit_recovery_status.json"
    completion_marker = output_root / (
        "diagnostic_validation_complete.json"
        if diagnostic_mode
        else "acceleration_gate_validation_complete.json"
        if acceleration_gate_mode
        else "validation_freeze.json"
    )
    if completion_marker.exists():
        raise RuntimeError(f"validation freeze already exists: {completion_marker}")
    part_dir = output_root / "sample_part_cache" / "val_sample_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    write_status(
        status_path,
        status="running",
        phase="initializing",
        val_part=0,
        val_parts_total=0,
        val_rows_done=0,
        val_rows_total=None,
    )
    val_loader, audit = build_validation_loader_from_full_reference_cache(
        args.dataset,
        args.batch_size,
        args.max_rows,
        reference_cache_dir,
        query_indices=query_indices,
        reference_cache_device=str(primary_device),
    )
    config = make_ratd_config(smoke_config=False, use_reference=True)
    model_cls = import_ratd_model()
    model = model_cls(config, str(primary_device), target_dim=DATASETS[args.dataset]["channels"]).to(primary_device)
    rma_modules_patched = enable_chunked_rma(model, args.rma_chunk_size)
    model.load_state_dict(torch.load(checkpoint_path, map_location=primary_device))
    model.vectorized_sampling = not args.serial_sampling
    model.sample_chunk_size = args.sample_chunk_size
    sampling_backend = args.sampling_backend
    optimized_backend = sampling_backend != "eager_fp32"
    tf32_enabled = sampling_backend == "compile_tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
    model.cache_sampling_invariants = optimized_backend
    if sampling_backend in {"compile_fp32", "compile_tf32"}:
        model.diffmodel = torch.compile(model.diffmodel, mode="default", fullgraph=False)
    task = RatdTaskModule(model).to(primary_device)
    task.use_amp = bool(args.amp)
    task.amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    parallel_task = maybe_data_parallel(task, devices)
    parallel_task.eval()
    compile_warmup_seconds = 0.0
    if sampling_backend in {"compile_fp32", "compile_tf32"}:
        warmup_batch = next(iter(val_loader))
        warmup_batch = tensor_batch_to_device(warmup_batch, primary_device)
        warmup_started = time.monotonic()
        with torch.inference_mode():
            warmup_output = task_forward(
                parallel_task, warmup_batch, primary_device, mode="sample", n_samples=SAMPLES
            )
        if primary_device.type == "cuda":
            torch.cuda.synchronize(primary_device)
        compile_warmup_seconds = time.monotonic() - warmup_started
        del warmup_output, warmup_batch
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        np.random.seed(SEED)

    manifest = {
        "status": "validation_audit_recovery_started",
        "started_at": utc_now(),
        "baseline_label": "RATD_adapter_reproduction",
        "official_faithful_reproduction": False,
        "evidence_class": (
            "fixed_query_diagnostic"
            if diagnostic_mode
            else "validation_acceleration_gate"
            if acceleration_gate_mode
            else "full_validation_audit"
        ),
        "paper_level_eligible": not fixed_query_mode,
        "comparison_unit_eligible": not fixed_query_mode,
        "allows_only_fixed_query_diagnostic_test": diagnostic_mode,
        "test_authorized_by_this_result": False,
        "fixed_query_set": query_identity,
        "test_access": "forbidden",
        "raw_to_raw": True,
        "post_hoc_calibration_used": False,
        "resource_capped_diagnostic": bool(args.resource_capped_diagnostic),
        "precision": {
            "amp": bool(args.amp),
            "amp_dtype": args.amp_dtype if args.amp else None,
            "rma_chunk_size": args.rma_chunk_size,
            "rma_modules_patched": rma_modules_patched,
        },
        "protocol": launch["protocol"],
        "ratd": source_identity(),
        "matched_runner": matched_runner_identity(),
        "data": audit,
        "training_run": {
            "path": str(training_root),
            "history_rows": len(history),
            "validated_rows": len(validated),
            "selected_epoch": best_row["epoch"],
            "selection_metric": best_row["selection_metric"],
            "selection_metric_name": best_row["selection_metric_name"],
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
        },
        "audit": {
            "device": devices,
            "batch_size": args.batch_size,
            "sample_chunk_size": args.sample_chunk_size,
            "part_dir": str(part_dir),
            "resume": True,
            "full_validation_query_count": DATASETS[args.dataset]["window_counts"]["val"],
            "sampling_backend": sampling_backend,
            "inference_mode": optimized_backend,
            "cache_sampling_invariants": optimized_backend,
            "compile_diffmodel": sampling_backend in {"compile_fp32", "compile_tf32"},
            "matmul_tf32": tf32_enabled,
            "compile_warmup_seconds": compile_warmup_seconds,
        },
    }
    write_json(output_root / "validation_audit_recovery_manifest.json", manifest)

    total_parts = len(val_loader)
    rows_total = len(val_loader.dataset)
    rows_done = 0
    skipped_rows = 0
    channels = DATASETS[args.dataset]["channels"]
    inference_context = torch.inference_mode if optimized_backend else torch.no_grad
    sampling_started_at = utc_now()
    sampling_started_monotonic = time.monotonic()
    with inference_context():
        for part_index, batch in enumerate(val_loader):
            part_path = part_dir / f"part_{part_index:05d}.npz"
            batch_rows = int(batch["observed_data"].shape[0])
            query_start = part_index * args.batch_size
            part_query_indices = (
                query_indices[query_start : query_start + batch_rows]
                if query_indices is not None
                else np.arange(query_start, query_start + batch_rows, dtype=np.int64)
            )
            existing_rows = existing_part_rows(
                part_path,
                SAMPLES,
                PRED_LEN,
                channels,
                expected_query_indices=part_query_indices,
            )
            if existing_rows is not None:
                if existing_rows != batch_rows:
                    raise RuntimeError(f"existing validation part row mismatch: {existing_rows} != {batch_rows}")
                rows_done += existing_rows
                skipped_rows += existing_rows
            else:
                batch = tensor_batch_to_device(batch, primary_device)
                output = task_forward(parallel_task, batch, primary_device, mode="sample", n_samples=SAMPLES)
                samples, target = samples_target_from_parallel_output(output)
                if samples.shape != (batch_rows, SAMPLES, PRED_LEN, channels):
                    raise RuntimeError(f"unexpected validation sample shape {samples.shape}")
                if target.shape != (batch_rows, PRED_LEN, channels):
                    raise RuntimeError(f"unexpected validation target shape {target.shape}")
                if not np.isfinite(samples).all() or not np.isfinite(target).all():
                    raise RuntimeError(f"non-finite validation samples/target at part {part_index}")
                mu = samples.mean(axis=1).astype(np.float32)
                write_sample_part(
                    part_path,
                    samples=samples,
                    target=target,
                    mu=mu,
                    prior_y=mu.copy(),
                    split_name="val",
                    query_indices=part_query_indices,
                    metadata={
                        "test_access": "forbidden",
                        "raw_protocol": "raw_to_raw",
                        "baseline_label": "RATD_adapter_reproduction",
                        "evidence_class": (
                            "fixed_query_diagnostic"
                            if diagnostic_mode
                            else "validation_acceleration_gate"
                            if acceleration_gate_mode
                            else "full_validation_audit"
                        ),
                    },
                )
                rows_done += batch_rows
            if part_index == 0 or (part_index + 1) % args.progress_interval == 0 or part_index + 1 == total_parts:
                write_status(
                    status_path,
                    status="running",
                    phase="validation_audit_sampling",
                    val_part=part_index + 1,
                    val_parts_total=total_parts,
                    val_rows_done=rows_done,
                    val_rows_total=rows_total,
                    last_part=str(part_path),
                    skipped_rows=skipped_rows,
                )
    if primary_device.type == "cuda":
        torch.cuda.synchronize(primary_device)
    sampling_wall_seconds = time.monotonic() - sampling_started_monotonic
    sampling_ended_at = utc_now()
    if rows_done != rows_total:
        raise RuntimeError(f"validation coverage mismatch: {rows_done} != {rows_total}")

    from tools.score_cached_r3ddiff_samples import evaluate_scaled, load_cache_from_parts

    write_status(
        status_path,
        status="running",
        phase="validation_audit_scoring",
        val_part=total_parts,
        val_parts_total=total_parts,
        val_rows_done=rows_done,
        val_rows_total=rows_total,
    )
    cache = load_cache_from_parts(str(output_root), "val")
    metrics = evaluate_scaled(cache, sum_scale=1.0, residual_scale=1.0, chunk_size=args.score_chunk_size)
    for key, value in metrics.items():
        if not np.isfinite(float(value)):
            raise RuntimeError(f"non-finite validation metric {key}={value}")

    freeze = {
        "status": (
            "diagnostic_validation_complete"
            if diagnostic_mode
            else "acceleration_gate_validation_complete"
            if acceleration_gate_mode
            else "validation_freeze_complete"
        ),
        "ended_at": utc_now(),
        "protocol": launch["protocol"],
        "baseline_label": "RATD_adapter_reproduction",
        "official_faithful_reproduction": False,
        "evidence_class": (
            "fixed_query_diagnostic"
            if diagnostic_mode
            else "validation_acceleration_gate"
            if acceleration_gate_mode
            else "full_validation_audit"
        ),
        "paper_level_eligible": not fixed_query_mode,
        "comparison_unit_eligible": not fixed_query_mode,
        "allows_only_fixed_query_diagnostic_test": diagnostic_mode,
        "test_authorized_by_this_result": False,
        "fixed_query_set": query_identity,
        "adapter_reason": launch.get("adapter_reason"),
        "ratd": source_identity(),
        "matched_runner": matched_runner_identity(),
        "data": audit,
        "selection": {
            "metric": best_row["selection_metric_name"],
            "selected_epoch": best_row["epoch"],
            "selection_metric": best_row["selection_metric"],
            "raw_validation_audit_metric": "raw validation sample CRPS",
            "val_crps": metrics["crps_sample"],
            "raw_validation_metrics": metrics,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
        },
        "recovery": {
            "reason": (
                "submission_deadline_resource_cap"
                if diagnostic_mode
                else "original full raw validation audit OOM"
            ),
            "training_repeated": False,
            "batch_size": args.batch_size,
            "sample_chunk_size": args.sample_chunk_size,
            "part_count": total_parts,
            "coverage": rows_done,
            "full_validation_query_count": DATASETS[args.dataset]["window_counts"]["val"],
            "skipped_existing_rows": skipped_rows,
            "sampling_backend": sampling_backend,
            "inference_mode": optimized_backend,
            "cache_sampling_invariants": optimized_backend,
            "compile_diffmodel": sampling_backend in {"compile_fp32", "compile_tf32"},
            "matmul_tf32": tf32_enabled,
            "compile_warmup_seconds": compile_warmup_seconds,
            "sampling_started_at": sampling_started_at,
            "sampling_ended_at": sampling_ended_at,
            "sampling_wall_seconds": sampling_wall_seconds,
        },
        "test_access_before_freeze": False,
        "post_hoc_calibration_used": False,
        "resource_capped_diagnostic": bool(args.resource_capped_diagnostic),
        "precision": {
            "amp": bool(args.amp),
            "amp_dtype": args.amp_dtype if args.amp else None,
            "rma_chunk_size": args.rma_chunk_size,
            "rma_modules_patched": rma_modules_patched,
        },
    }
    write_json(completion_marker, freeze)
    write_status(
        status_path,
        status="complete",
        phase=(
            "diagnostic_validation_complete"
            if diagnostic_mode
            else "acceleration_gate_validation_complete"
            if acceleration_gate_mode
            else "validation_freeze_complete"
        ),
        val_part=total_parts,
        val_parts_total=total_parts,
        val_rows_done=rows_done,
        val_rows_total=rows_total,
        crps=metrics["crps_sample"],
        crps_sum=metrics["crps_sum_quantile_d3u"],
    )
    return freeze


def load_validation_freeze(path: str, diagnostic_mode: bool = False) -> dict:
    freeze_path = Path(path).resolve()
    if not freeze_path.is_file():
        raise FileNotFoundError(freeze_path)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    expected_status = "diagnostic_validation_complete" if diagnostic_mode else "validation_freeze_complete"
    if freeze.get("status") != expected_status:
        raise RuntimeError(f"validation freeze is not complete: {freeze.get('status')}")
    if diagnostic_mode:
        if freeze.get("evidence_class") != "fixed_query_diagnostic":
            raise RuntimeError("diagnostic validation marker has the wrong evidence class")
        if freeze.get("paper_level_eligible") is not False:
            raise RuntimeError("diagnostic validation marker must not be paper-level eligible")
        if freeze.get("allows_only_fixed_query_diagnostic_test") is not True:
            raise RuntimeError("diagnostic validation marker does not authorize diagnostic-only test")
    if freeze.get("test_access_before_freeze") is not False:
        raise RuntimeError("validation freeze does not prove test_access_before_freeze=false")
    selection = freeze.get("selection", {})
    checkpoint_path = Path(selection.get("checkpoint_path", "")).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint_path}")
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != selection.get("checkpoint_sha256"):
        raise RuntimeError(f"checkpoint sha mismatch: {checkpoint_sha256} != {selection.get('checkpoint_sha256')}")
    return freeze


def validate_freeze_dataset_identity(freeze: dict, dataset: str) -> None:
    spec = DATASETS[dataset]
    protocol = freeze.get("protocol", {})
    expected_protocol = {
        "seq_len": SEQ_LEN,
        "pred_len": PRED_LEN,
        "features": "M",
        "samples": SAMPLES,
        "seed": SEED,
    }
    for key, expected in expected_protocol.items():
        if protocol.get(key) != expected:
            raise RuntimeError(f"validation freeze protocol mismatch for {key}: {protocol.get(key)} != {expected}")
    if freeze.get("baseline_label") != "RATD_adapter_reproduction":
        raise RuntimeError("validation freeze is not labeled RATD_adapter_reproduction")
    if freeze.get("official_faithful_reproduction") is not False:
        raise RuntimeError("validation freeze does not preserve official_faithful_reproduction=false")
    data = freeze.get("data", {})
    identity_checks = {
        "path": str(spec["path"]),
        "sha256": spec["sha256"],
        "rows": spec["rows"],
        "channels": spec["channels"],
        "window_counts": spec["window_counts"],
    }
    for key, expected in identity_checks.items():
        if data.get(key) != expected:
            raise RuntimeError(f"validation freeze dataset mismatch for {key}: {data.get(key)} != {expected}")
    if data.get("split_ranges", {}).get("train") != spec["split_ranges"]["train"]:
        raise RuntimeError("validation freeze train split mismatch")
    if data.get("split_ranges", {}).get("val") != spec["split_ranges"]["val"]:
        raise RuntimeError("validation freeze validation split mismatch")
    if data.get("scaler", {}).get("mean_sha256") != spec["scaler_mean_sha256"]:
        raise RuntimeError("validation freeze train-only scaler mean mismatch")
    if data.get("scaler", {}).get("std_sha256") != spec["scaler_std_sha256"]:
        raise RuntimeError("validation freeze train-only scaler std mismatch")
    if data.get("reference_mode") != "nearest_train_history":
        raise RuntimeError("validation freeze reference mode mismatch")
    if data.get("train_self_reference_excluded") is not True:
        raise RuntimeError("validation freeze does not prove train self-reference exclusion")
    if data.get("test_access") != "forbidden":
        raise RuntimeError("validation freeze data audit does not preserve test_access=forbidden")


def command_frozen_test(args) -> dict:
    if not args.confirm_test_access:
        raise RuntimeError("frozen-test requires --confirm-test-access")
    if args.reference_mode != "nearest_train_history" or not args.adapter_reproduction:
        raise RuntimeError("RATD adapter frozen-test requires --reference-mode nearest_train_history --adapter-reproduction")
    if args.amp and not (
        args.resource_capped_diagnostic and args.deadline_diagnostic and args.amp_dtype == "bfloat16"
    ):
        raise RuntimeError(
            "frozen-test AMP is allowed only for a BF16 resource-capped fixed-query diagnostic"
        )
    query_indices, query_identity = load_fixed_query_indices(args.query_index_file, args.dataset, "test")
    diagnostic_mode = bool(args.deadline_diagnostic)
    worker_shard_mode = bool(args.full_test_worker_shard)
    if diagnostic_mode and worker_shard_mode:
        raise RuntimeError("deadline diagnostic and full-test worker shard modes are mutually exclusive")
    resource_gate_mode = not diagnostic_mode and int(args.max_rows) > 0
    fixed_query_mode = diagnostic_mode or worker_shard_mode
    if fixed_query_mode != (query_indices is not None):
        raise RuntimeError("fixed test modes require exactly one fixed test query file")
    if query_indices is not None and args.max_rows:
        raise RuntimeError("fixed test query file and --max-rows are mutually exclusive")
    devices = parse_devices(args.device)
    if worker_shard_mode and (len(devices) != 1 or not devices[0].startswith("cuda:")):
        raise RuntimeError("full-test worker shard requires exactly one CUDA device")
    if worker_shard_mode and args.sampling_backend != "compile_tf32":
        raise RuntimeError("Weather full-test worker shard requires validation-frozen compile_tf32")
    if len(devices) > 1 and not all(device.startswith("cuda:") for device in devices):
        raise RuntimeError("multi-device frozen-test requires cuda devices")
    if devices[0].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for frozen-test; no CPU fallback")
    primary_device = torch.device(devices[0])
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    freeze = load_validation_freeze(args.validation_freeze, diagnostic_mode=diagnostic_mode)
    validate_freeze_dataset_identity(freeze, args.dataset)
    selection = freeze["selection"]
    checkpoint_path = Path(selection["checkpoint_path"]).resolve()
    checkpoint_sha256 = selection["checkpoint_sha256"]
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "frozen_test_status.json"
    completion_marker = output_root / (
        "diagnostic_test_metrics.json"
        if diagnostic_mode
        else "full_test_worker_shard_complete.json"
        if worker_shard_mode
        else "resource_gate_metrics.json"
        if resource_gate_mode
        else "test_metrics.json"
    )
    part_dir = output_root / "sample_part_cache" / "test_sample_parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    write_status(
        status_path,
        status="running",
        phase="initializing",
        part=0,
        parts_total=0,
        rows_done=0,
        rows_total=None,
    )
    reference_cache_dir = output_root / "reference_cache"
    test_loader, audit = build_test_loader(
        args.dataset,
        args.batch_size,
        max_rows=args.max_rows,
        reference_cache_dir=reference_cache_dir,
        reference_cache_device=args.reference_cache_device,
        checkpoint_sha256=checkpoint_sha256,
        status_path=status_path,
        progress_interval=args.progress_interval,
        query_indices=query_indices,
    )
    config = make_ratd_config(smoke_config=False, use_reference=True)
    model_cls = import_ratd_model()
    model = model_cls(config, str(primary_device), target_dim=DATASETS[args.dataset]["channels"]).to(primary_device)
    rma_modules_patched = enable_chunked_rma(model, args.rma_chunk_size)
    model.load_state_dict(torch.load(checkpoint_path, map_location=primary_device))
    model.vectorized_sampling = not args.serial_sampling
    model.sample_chunk_size = args.sample_chunk_size
    sampling_backend = args.sampling_backend
    optimized_backend = sampling_backend != "eager_fp32"
    tf32_enabled = sampling_backend == "compile_tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
    model.cache_sampling_invariants = optimized_backend
    if sampling_backend in {"compile_fp32", "compile_tf32"}:
        if len(devices) != 1:
            raise RuntimeError("compiled frozen-test backend requires one independent process per GPU")
        model.diffmodel = torch.compile(model.diffmodel, mode="default", fullgraph=False)
    task = RatdTaskModule(model).to(primary_device)
    task.use_amp = bool(args.amp)
    task.amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    parallel_task = maybe_data_parallel(task, devices)
    parallel_task.eval()

    manifest = {
        "status": "frozen_test_started",
        "started_at": utc_now(),
        "baseline_label": "RATD_adapter_reproduction",
        "official_faithful_reproduction": False,
        "test_access": "authorized_by_user_current_task",
        "raw_to_raw": True,
        "post_hoc_calibration_used": False,
        "evidence_class": (
            "fixed_query_diagnostic"
            if diagnostic_mode
            else "full_frozen_test_worker_shard"
            if worker_shard_mode
            else "frozen_test_resource_gate"
            if resource_gate_mode
            else "full_frozen_test"
        ),
        "paper_level_eligible": not diagnostic_mode and not resource_gate_mode and not worker_shard_mode,
        "comparison_unit_eligible": not diagnostic_mode and not resource_gate_mode and not worker_shard_mode,
        "fixed_query_set": query_identity,
        "protocol": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "features": "M", "samples": SAMPLES, "seed": SEED},
        "ratd": source_identity(),
        "matched_runner": matched_runner_identity(),
        "data": audit,
        "validation_freeze": {
            "path": str(Path(args.validation_freeze).resolve()),
            "selected_epoch": selection["selected_epoch"],
            "selection_metric": selection["selection_metric"],
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
        },
        "export": {
            "device": devices,
            "batch_size": args.batch_size,
            "sample_chunk_size": args.sample_chunk_size,
            "part_dir": str(part_dir),
            "resume": True,
            "full_test_query_count": DATASETS[args.dataset]["window_counts"]["test"],
            "sampling_backend": sampling_backend,
            "inference_mode": optimized_backend,
            "cache_sampling_invariants": optimized_backend,
            "compile_diffmodel": sampling_backend in {"compile_fp32", "compile_tf32"},
            "matmul_tf32": tf32_enabled,
        },
    }
    write_json(output_root / "frozen_test_manifest.json", manifest)

    total_parts = len(test_loader)
    rows_total = len(test_loader.dataset)
    rows_done = 0
    skipped_rows = 0
    channels = DATASETS[args.dataset]["channels"]
    inference_context = torch.inference_mode if optimized_backend else torch.no_grad
    with inference_context():
        for part_index, batch in enumerate(test_loader):
            part_path = part_dir / f"part_{part_index:05d}.npz"
            batch_rows = int(batch["observed_data"].shape[0])
            query_start = part_index * args.batch_size
            part_query_indices = (
                query_indices[query_start : query_start + batch_rows]
                if query_indices is not None
                else np.arange(query_start, query_start + batch_rows, dtype=np.int64)
            )
            existing_rows = existing_part_rows(
                part_path,
                SAMPLES,
                PRED_LEN,
                channels,
                expected_query_indices=part_query_indices,
            )
            if existing_rows is not None:
                if existing_rows != batch_rows:
                    raise RuntimeError(f"existing part row mismatch for {part_path}: {existing_rows} != {batch_rows}")
                if worker_shard_mode:
                    with np.load(part_path, allow_pickle=False) as loaded:
                        if "cuda_rng_state_after" not in loaded.files:
                            raise RuntimeError(f"worker shard resume part lacks CUDA RNG state: {part_path}")
                        rng_state = np.asarray(loaded["cuda_rng_state_after"], dtype=np.uint8)
                    torch.cuda.set_rng_state(torch.from_numpy(rng_state.copy()), device=primary_device)
                rows_done += existing_rows
                skipped_rows += existing_rows
            else:
                batch = tensor_batch_to_device(batch, primary_device)
                output = task_forward(parallel_task, batch, primary_device, mode="sample", n_samples=SAMPLES)
                samples, target = samples_target_from_parallel_output(output)
                if samples.shape != (batch_rows, SAMPLES, PRED_LEN, channels):
                    raise RuntimeError(f"unexpected sample shape {samples.shape}")
                if target.shape != (batch_rows, PRED_LEN, channels):
                    raise RuntimeError(f"unexpected target shape {target.shape}")
                if not np.isfinite(samples).all() or not np.isfinite(target).all():
                    raise RuntimeError(f"non-finite samples/target before writing part {part_index}")
                mu = samples.mean(axis=1).astype(np.float32)
                part_metadata = {
                    "test_access": "authorized_by_user_current_task",
                    "raw_protocol": "raw_to_raw",
                    "baseline_label": "RATD_adapter_reproduction",
                    "evidence_class": (
                        "fixed_query_diagnostic"
                        if diagnostic_mode
                        else "full_frozen_test_worker_shard"
                        if worker_shard_mode
                        else "frozen_test_resource_gate"
                        if resource_gate_mode
                        else "full_frozen_test"
                    ),
                }
                if worker_shard_mode:
                    part_metadata["cuda_rng_state_after"] = (
                        torch.cuda.get_rng_state(primary_device).detach().cpu().numpy().astype(np.uint8)
                    )
                write_sample_part(
                    part_path,
                    samples=samples,
                    target=target,
                    mu=mu,
                    prior_y=mu.copy(),
                    split_name="test",
                    query_indices=part_query_indices,
                    metadata=part_metadata,
                )
                rows_done += batch_rows
            if part_index == 0 or (part_index + 1) % args.progress_interval == 0 or part_index + 1 == total_parts:
                write_status(
                    status_path,
                    status="running",
                    phase="frozen_test_sampling",
                    part=part_index + 1,
                    parts_total=total_parts,
                    rows_done=rows_done,
                    rows_total=rows_total,
                    last_part=str(part_path),
                    skipped_rows=skipped_rows,
                )
    if rows_done != rows_total:
        raise RuntimeError(f"coverage mismatch: {rows_done} != {rows_total}")
    if worker_shard_mode:
        result = {
            "status": "full_test_worker_shard_complete",
            "ended_at": utc_now(),
            "baseline_label": "RATD_adapter_reproduction",
            "official_faithful_reproduction": False,
            "evidence_class": "full_frozen_test_worker_shard",
            "paper_level_eligible": False,
            "comparison_unit_eligible": False,
            "test_access": "authorized_by_user_current_task",
            "raw_to_raw": True,
            "post_hoc_calibration_used": False,
            "protocol": manifest["protocol"],
            "fixed_query_set": query_identity,
            "coverage": {
                "expected_rows": rows_total,
                "exported_rows": rows_done,
                "full_test_query_count": DATASETS[args.dataset]["window_counts"]["test"],
                "skipped_existing_rows": skipped_rows,
                "part_count": total_parts,
            },
            "sampling_backend": {
                "name": sampling_backend,
                "inference_mode": optimized_backend,
                "cache_sampling_invariants": optimized_backend,
                "compile_diffmodel": sampling_backend in {"compile_fp32", "compile_tf32"},
                "matmul_tf32": tf32_enabled,
                "amp": bool(args.amp),
                "amp_dtype": args.amp_dtype if args.amp else None,
                "rma_chunk_size": args.rma_chunk_size,
            },
            "validation_freeze": manifest["validation_freeze"],
            "data": audit,
            "part_dir": str(part_dir),
        }
        write_json(completion_marker, result)
        write_status(
            status_path,
            status="complete",
            phase="full_test_worker_shard_complete",
            part=total_parts,
            parts_total=total_parts,
            rows_done=rows_done,
            rows_total=rows_total,
        )
        return result
    from tools.score_cached_r3ddiff_samples import evaluate_scaled, load_cache_from_parts

    write_status(
        status_path,
        status="running",
        phase="scoring",
        part=total_parts,
        parts_total=total_parts,
        rows_done=rows_done,
        rows_total=rows_total,
    )
    cache = load_cache_from_parts(str(output_root), "test")
    metrics = evaluate_scaled(cache, sum_scale=1.0, residual_scale=1.0, chunk_size=args.score_chunk_size)
    for key, value in metrics.items():
        if not np.isfinite(float(value)):
            raise RuntimeError(f"non-finite metric {key}={value}")
    result = {
        "status": (
            "diagnostic_test_complete"
            if diagnostic_mode
            else "resource_gate_complete"
            if resource_gate_mode
            else "frozen_test_complete"
        ),
        "ended_at": utc_now(),
        "baseline_label": "RATD_adapter_reproduction",
        "official_faithful_reproduction": False,
        "evidence_class": (
            "fixed_query_diagnostic"
            if diagnostic_mode
            else "frozen_test_resource_gate"
            if resource_gate_mode
            else "full_frozen_test"
        ),
        "paper_level_eligible": not diagnostic_mode and not resource_gate_mode,
        "comparison_unit_eligible": not diagnostic_mode and not resource_gate_mode,
        "fixed_query_set": query_identity,
        "test_access": "authorized_by_user_current_task",
        "raw_to_raw": True,
        "post_hoc_calibration_used": False,
        "resource_capped_diagnostic": bool(args.resource_capped_diagnostic),
        "precision": {
            "amp": bool(args.amp),
            "amp_dtype": args.amp_dtype if args.amp else None,
            "rma_chunk_size": args.rma_chunk_size,
            "rma_modules_patched": rma_modules_patched,
        },
        "protocol": manifest["protocol"],
        "coverage": {
            "expected_rows": rows_total,
            "exported_rows": rows_done,
            "full_test_query_count": DATASETS[args.dataset]["window_counts"]["test"],
            "skipped_existing_rows": skipped_rows,
            "part_count": total_parts,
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
        "data": audit,
        "part_dir": str(part_dir),
    }
    write_json(completion_marker, result)
    write_status(
        status_path,
        status="complete",
        phase=(
            "diagnostic_test_complete"
            if diagnostic_mode
            else "resource_gate_complete"
            if resource_gate_mode
            else "frozen_test_complete"
        ),
        part=total_parts,
        parts_total=total_parts,
        rows_done=rows_done,
        rows_total=rows_total,
        mse=metrics["sample_mean_mse"],
        mae=metrics["sample_mean_mae"],
        crps=metrics["crps_sample"],
        crps_sum=metrics["crps_sum_quantile_d3u"],
        picp90=metrics["picp90"],
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RATD matched 336->192 adapter")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "loader-smoke", "forward-smoke", "train-val", "validation-audit", "frozen-test"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--dataset", choices=sorted(DATASETS), default="ETTm1")
        if name in {"train-val", "validation-audit", "frozen-test"}:
            sub.add_argument("--output-root", required=True)
        else:
            sub.add_argument("--output", required=True)
        if name != "preflight":
            sub.add_argument("--batch-size", type=int, default=1)
            sub.add_argument("--max-rows", type=int, default=0 if name in {"train-val", "validation-audit", "frozen-test"} else 2)
            sub.add_argument(
                "--reference-mode",
                choices=("disabled", "nearest_train_history"),
                default="disabled",
                help="RATD reference conditioning source. disabled avoids fake references; nearest_train_history is train-only cosine retrieval.",
            )
        if name == "forward-smoke":
            sub.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
            sub.add_argument("--smoke-config", action="store_true")
            sub.add_argument("--sample-chunk-size", type=int, default=SAMPLES)
            sub.add_argument("--serial-sampling", action="store_true")
            sub.add_argument("--amp", action="store_true")
            sub.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
            sub.add_argument("--rma-chunk-size", type=int, default=0)
            sub.add_argument("--backward", action="store_true")
            sub.add_argument("--skip-sampling", action="store_true")
            sub.add_argument("--fail-on-no-go", action="store_true")
        if name == "train-val":
            sub.add_argument("--device", default="cuda:0,1,2,3")
            sub.add_argument("--val-batch-size", type=int, default=16)
            sub.add_argument("--epochs", type=int, default=50)
            sub.add_argument("--patience", type=int, default=10)
            sub.add_argument("--validation-interval", type=int, default=1)
            sub.add_argument("--checkpoint-selection", choices=("proxy_loss", "raw_crps"), default="proxy_loss")
            sub.add_argument(
                "--proxy-timestep-mode",
                choices=("full", "balanced_single"),
                default="full",
                help="full reproduces RATD's 50-timestep validation loss; balanced_single uses one fixed, balanced timestep per validation batch as a cheaper validation-only selector",
            )
            sub.add_argument("--lr", type=float, default=3e-4)
            sub.add_argument("--max-hours", type=float, default=48.0)
            sub.add_argument("--progress-interval", type=int, default=20)
            sub.add_argument("--sample-chunk-size", type=int, default=SAMPLES)
            sub.add_argument("--serial-sampling", action="store_true")
            sub.add_argument("--amp", action="store_true")
            sub.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
            sub.add_argument("--resource-capped-diagnostic", action="store_true")
            sub.add_argument("--uniform-query-subset", action="store_true")
            sub.add_argument("--rma-chunk-size", type=int, default=0)
            sub.add_argument("--confirm-long-run", action="store_true")
            sub.add_argument("--adapter-reproduction", action="store_true")
            sub.add_argument("--defer-raw-validation-audit", action="store_true")
            sub.add_argument("--reference-cache-device", default="cuda:0")
            sub.add_argument("--reference-cache-root")
            sub.add_argument("--warm-start-checkpoint")
            sub.add_argument("--warm-start-checkpoint-sha256")
            sub.add_argument("--warm-start-source-selection-metric", type=float)
            sub.add_argument("--resume-training-state")
            sub.add_argument("--start-epoch", type=int, default=0)
            sub.add_argument("--schedule-total-epochs", type=int)
        if name == "validation-audit":
            sub.add_argument("--device", default="cuda:0,1,2,3")
            sub.add_argument("--training-run-root", required=True)
            sub.add_argument("--sample-chunk-size", type=int, default=10)
            sub.add_argument("--serial-sampling", action="store_true")
            sub.add_argument("--amp", action="store_true")
            sub.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
            sub.add_argument("--resource-capped-diagnostic", action="store_true")
            sub.add_argument("--rma-chunk-size", type=int, default=0)
            sub.add_argument("--adapter-reproduction", action="store_true")
            sub.add_argument("--progress-interval", type=int, default=5)
            sub.add_argument("--score-chunk-size", type=int, default=16)
            sub.add_argument("--confirm-long-run", action="store_true")
            sub.add_argument("--deadline-diagnostic", action="store_true")
            sub.add_argument("--acceleration-gate", action="store_true")
            sub.add_argument(
                "--sampling-backend",
                choices=("eager_fp32", "optimized_fp32", "compile_fp32", "compile_tf32"),
                default="eager_fp32",
            )
            sub.add_argument("--query-index-file")
        if name == "frozen-test":
            sub.add_argument("--device", default="cuda:0,1,2,3")
            sub.add_argument("--validation-freeze", required=True)
            sub.add_argument("--sample-chunk-size", type=int, default=25)
            sub.add_argument("--serial-sampling", action="store_true")
            sub.add_argument("--amp", action="store_true")
            sub.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
            sub.add_argument("--resource-capped-diagnostic", action="store_true")
            sub.add_argument("--rma-chunk-size", type=int, default=0)
            sub.add_argument("--adapter-reproduction", action="store_true")
            sub.add_argument("--reference-cache-device", default="cuda:0")
            sub.add_argument("--progress-interval", type=int, default=5)
            sub.add_argument("--score-chunk-size", type=int, default=64)
            sub.add_argument("--confirm-test-access", action="store_true")
            sub.add_argument("--deadline-diagnostic", action="store_true")
            sub.add_argument("--full-test-worker-shard", action="store_true")
            sub.add_argument(
                "--sampling-backend",
                choices=("eager_fp32", "optimized_fp32", "compile_fp32", "compile_tf32"),
                default="eager_fp32",
            )
            sub.add_argument("--query-index-file")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "preflight":
        payload = command_preflight(args)
    elif args.command == "loader-smoke":
        payload = command_loader_smoke(args)
    elif args.command == "forward-smoke":
        payload = command_forward_smoke(args)
    elif args.command == "train-val":
        payload = command_train_val(args)
    elif args.command == "validation-audit":
        payload = command_validation_audit(args)
    elif args.command == "frozen-test":
        payload = command_frozen_test(args)
    else:
        raise ValueError(args.command)
    output = args.output_root if args.command in {"train-val", "validation-audit", "frozen-test"} else args.output
    print(json.dumps({"status": payload["status"], "output": output}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
