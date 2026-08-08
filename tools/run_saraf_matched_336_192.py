#!/usr/bin/env python3
"""Protocol-guarded SARAF reproduction with resumable exact retrieval.

The preflight command uses only the standard library. Training commands import
numpy, pandas, and torch lazily so identity checks remain portable.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "r3ddiff_analysis" / "simdiff_matched_336_192_data_manifest_v1.json"
PROTOCOL_PATH = REPO_ROOT / "r3ddiff_analysis" / "saraf_matched_336_192_protocol_v1.json"

FROZEN = {
    "seq_len": 336,
    "pred_len": 192,
    "features": "M",
    "seed": 2021,
    "periods": [1],
    "candidate_pool": 100,
    "mmr_temperature": 0.1,
    "sigma_min": 0.05,
    "sigma_max": 0.3,
    "lambda_min": 0.3,
    "lambda_max": 0.9,
    "epochs": 10,
    "batch_size": 32,
}

METHOD_HPARAMS = {
    "ETTm1": {"learning_rate": 1e-4, "time_aware_weight": 0.1, "topm": 20},
    "Weather": {"learning_rate": 1e-3, "time_aware_weight": 0.5, "topm": 20},
    "ECL": {"learning_rate": 1e-2, "time_aware_weight": 0.9, "topm": 20},
    "Traffic": {"learning_rate": 1e-3, "time_aware_weight": 0.5, "topm": 10},
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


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
    return rows, features, header


def dataset_file(data_root, spec):
    return Path(data_root).resolve() / spec["relative_path"]


def check_dataset(data_root, name, spec):
    path = dataset_file(data_root, spec)
    result = {"dataset": name, "path": str(path), "errors": []}
    if not path.is_file():
        result["errors"].append("missing CSV")
        result["status"] = "fail"
        return result
    actual_sha = sha256_file(path)
    rows, features, header = csv_shape(path)
    result.update({"sha256": actual_sha, "rows": rows, "features": features, "header_tail": header[-3:]})
    if actual_sha != spec["expected_sha256"]:
        result["errors"].append("SHA256 mismatch")
    if rows != spec["expected_rows"]:
        result["errors"].append("row-count mismatch")
    if features != spec["expected_features"]:
        result["errors"].append("feature-count mismatch")
    for split, expected in spec["window_counts"].items():
        start, end = spec["split_ranges"]["test_boundary_only" if split == "test" else split]
        actual = end - start - FROZEN["seq_len"] - FROZEN["pred_len"] + 1
        if actual != expected:
            result["errors"].append(f"{split} window-count mismatch")
    result["status"] = "pass" if not result["errors"] else "fail"
    return result


def build_preflight(args):
    protocol = load_json(PROTOCOL_PATH)
    manifest = load_json(MANIFEST_PATH)
    source = git_identity(args.saraf_root)
    pdf_path = REPO_ROOT / protocol["paper"]["local_pdf"]
    datasets = {
        name: check_dataset(args.data_root, name, spec)
        for name, spec in manifest["datasets"].items()
    }
    errors = []
    if source["commit"] != protocol["source"]["expected_commit"]:
        errors.append("SARAF source commit mismatch")
    if source["status_short"]:
        errors.append("SARAF source is dirty")
    if source["remote"] != protocol["source"]["repository"]:
        errors.append("SARAF source remote mismatch")
    if not pdf_path.is_file():
        errors.append("paper PDF missing")
        pdf_sha = None
    else:
        pdf_sha = sha256_file(pdf_path)
        if pdf_sha != protocol["paper"]["local_pdf_sha256"]:
            errors.append("paper PDF SHA256 mismatch")
    for result in datasets.values():
        errors.extend(f"{result['dataset']}: {error}" for error in result["errors"])
    payload = {
        "status": "pass" if not errors else "fail",
        "checked_at_unix": time.time(),
        "protocol": protocol["protocol_version"],
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "paper_pdf": str(pdf_path),
        "paper_pdf_sha256": pdf_sha,
        "saraf_source": source,
        "data_root": str(Path(args.data_root).resolve()),
        "datasets": datasets,
        "errors": errors,
        "execution_authorized": False,
        "test_accessed": False,
    }
    output = getattr(args, "output", None)
    if output:
        atomic_json(output, payload)
    return payload


def require_preflight(args):
    payload = build_preflight(args)
    if payload["status"] != "pass":
        raise RuntimeError("preflight failed: " + "; ".join(payload["errors"]))
    return payload


def import_runtime(saraf_root):
    try:
        import numpy as np
        import pandas as pd
        import torch
        import torch.nn.functional as functional
        from sklearn.preprocessing import StandardScaler
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError(
            "SARAF runtime dependencies are missing; use an explicit compatible virtual environment"
        ) from exc

    saraf_root = str(Path(saraf_root).resolve())
    if saraf_root not in sys.path:
        sys.path.insert(0, saraf_root)
    model_path = Path(saraf_root) / "models" / "SARAF.py"
    spec = importlib.util.spec_from_file_location("_r3ddiff_official_saraf_model", model_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load official SARAF model: {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return SimpleNamespace(
        np=np,
        pd=pd,
        torch=torch,
        functional=functional,
        DataLoader=DataLoader,
        Dataset=Dataset,
        StandardScaler=StandardScaler,
        Model=module.Model,
    )


def set_seed(runtime, seed):
    random.seed(seed)
    runtime.np.random.seed(seed)
    runtime.torch.manual_seed(seed)
    runtime.torch.cuda.manual_seed_all(seed)
    runtime.torch.backends.cudnn.deterministic = True
    runtime.torch.backends.cudnn.benchmark = False


def load_normalized_data(runtime, args, dataset):
    manifest = load_json(MANIFEST_PATH)
    spec = manifest["datasets"][dataset]
    path = dataset_file(args.data_root, spec)
    frame = runtime.pd.read_csv(path)
    if frame.columns[0].lower() != "date":
        raise RuntimeError(f"first CSV column must be date: {path}")
    values = frame.iloc[:, 1:].to_numpy(dtype="float64", copy=True)
    train_start, train_end = spec["split_ranges"]["train"]
    train_values = values[train_start:train_end]
    scaler = runtime.StandardScaler()
    scaler.fit(train_values)
    normalized = scaler.transform(values).astype("float32", copy=False)
    timestamps = runtime.pd.to_datetime(frame.iloc[:, 0])
    marks = runtime.np.stack([
        timestamps.dt.year.to_numpy(),
        timestamps.dt.month.to_numpy(),
        timestamps.dt.day.to_numpy(),
        timestamps.dt.weekday.to_numpy(),
        timestamps.dt.hour.to_numpy(),
    ], axis=1).astype("float32")
    if dataset == "ETTm1":
        marks = runtime.np.concatenate(
            [marks, (timestamps.dt.minute.to_numpy() // 15).astype("float32")[:, None]],
            axis=1,
        )
    return normalized, marks, scaler.mean_, scaler.scale_, spec


def make_window_dataset(runtime, normalized, marks, split_range):
    seq_len = FROZEN["seq_len"]
    pred_len = FROZEN["pred_len"]
    start, end = split_range
    local = runtime.np.ascontiguousarray(normalized[start:end])
    local_marks = runtime.np.ascontiguousarray(marks[start:end])

    class WindowDataset(runtime.Dataset):
        def __len__(self):
            return len(local) - seq_len - pred_len + 1

        def __getitem__(self, index):
            x = local[index:index + seq_len]
            y = local[index + seq_len:index + seq_len + pred_len]
            x_mark = local_marks[index:index + seq_len]
            return (
                index,
                runtime.torch.from_numpy(x),
                runtime.torch.from_numpy(y),
                runtime.torch.from_numpy(x_mark),
            )

    dataset = WindowDataset()
    dataset.data = local
    dataset.marks = local_marks
    dataset.split_range = [start, end]
    return dataset


def split_key(split):
    return "test_boundary_only" if split == "test" else split


def model_config(dataset, channels, device):
    gpu = 0
    if str(device).startswith("cuda:"):
        gpu = int(str(device).split(":", 1)[1])
    return SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=FROZEN["seq_len"],
        pred_len=FROZEN["pred_len"],
        enc_in=channels,
        features="M",
        use_gpu=True,
        n_period=1,
        topm=METHOD_HPARAMS[dataset]["topm"],
        freq="t" if dataset == "ETTm1" else "h",
        time_aware_weight=METHOD_HPARAMS[dataset]["time_aware_weight"],
        fusion_method="weighted",
        gpu=gpu,
    )


def window_view(runtime, data, length, offset=0, count=None):
    tensor = runtime.torch.from_numpy(data)
    channels = tensor.shape[1]
    available = tensor.shape[0] - offset - length + 1
    if count is None:
        count = available
    if count > available:
        raise RuntimeError("window view exceeds available sequence")
    return runtime.torch.as_strided(
        tensor[offset:],
        size=(count, length, channels),
        stride=(channels, channels, 1),
    )


def period_embedding(runtime, windows, period, device):
    x = windows.to(device=device, dtype=runtime.torch.float32, non_blocking=False)
    if period != 1:
        x = x.reshape(x.shape[0], x.shape[1] // period, period, x.shape[2]).mean(dim=2)
    x = x - x[:, -1:, :]
    x = x.flatten(start_dim=1)
    x = x - x.mean(dim=1, keepdim=True)
    return runtime.functional.normalize(x, dim=1)


def cache_identity(args, dataset, split, n_queries, n_train, candidate_limit=None):
    manifest = load_json(MANIFEST_PATH)
    protocol = load_json(PROTOCOL_PATH)
    return {
        "protocol": protocol["protocol_version"],
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "dataset": dataset,
        "split": split,
        "seq_len": FROZEN["seq_len"],
        "pred_len": FROZEN["pred_len"],
        "periods": FROZEN["periods"],
        "candidate_pool": FROZEN["candidate_pool"],
        "topm": METHOD_HPARAMS[dataset]["topm"],
        "time_aware_weight": METHOD_HPARAMS[dataset]["time_aware_weight"],
        "n_queries": n_queries,
        "n_train": n_train,
        "candidate_limit": candidate_limit,
        "data_sha256": manifest["datasets"][dataset]["expected_sha256"],
        "saraf_commit": protocol["source"]["expected_commit"],
    }


def open_memmap(runtime, path, dtype, shape, mode="r+"):
    return runtime.np.memmap(path, dtype=dtype, mode=mode, shape=shape)


def initialize_period_cache(runtime, period_dir, n_queries, width, identity):
    period_dir.mkdir(parents=True, exist_ok=True)
    shape = (n_queries, width)
    scores_path = period_dir / "scores.f32"
    indices_path = period_dir / "indices.i32"
    if not scores_path.exists():
        scores = open_memmap(runtime, scores_path, "float32", shape, mode="w+")
        scores[:] = -runtime.np.inf
        scores.flush()
    if not indices_path.exists():
        indices = open_memmap(runtime, indices_path, "int32", shape, mode="w+")
        indices[:] = -1
        indices.flush()
    state_path = period_dir / "state.json"
    if state_path.exists():
        state = load_json(state_path)
        if state["identity"] != identity:
            raise RuntimeError(f"retrieval cache identity mismatch: {period_dir}")
    else:
        state = {"identity": identity, "candidate_cursor": 0, "complete": False}
        atomic_json(state_path, state)
    return state


def raw_time_bonus(runtime, query_marks, train_marks, device):
    query = runtime.torch.as_tensor(query_marks, dtype=runtime.torch.float32, device=device)
    train = runtime.torch.as_tensor(train_marks, dtype=runtime.torch.float32, device=device)
    hour_diff = (query[:, 4:5] - train[None, :, 4]).abs()
    hour = runtime.torch.exp(-runtime.torch.minimum(hour_diff, 24 - hour_diff) / 4.0)
    weekday = (query[:, 3:4] == train[None, :, 3]).float()
    query_weekend = (query[:, 3:4] >= 5).float()
    train_weekend = (train[None, :, 3] >= 5).float()
    weekend = (query_weekend == train_weekend).float()
    month_diff = (query[:, 1:2] - train[None, :, 1]).abs()
    month = runtime.torch.exp(-runtime.torch.minimum(month_diff, 12 - month_diff) / 2.0)
    return 0.3 * hour + 0.2 * weekday + 0.1 * weekend + 0.4 * month


def compute_stationarity(runtime, train_windows, device, block_size):
    total = 0.0
    count = 0
    for start in range(0, len(train_windows), block_size):
        block = train_windows[start:start + block_size].to(device=device, dtype=runtime.torch.float32)
        local_means = []
        local_stds = []
        width = block.shape[1] // 6
        for window in range(6):
            left = window * width
            right = (window + 1) * width if window < 5 else block.shape[1]
            local = block[:, left:right]
            local_means.append(local.mean(dim=1))
            local_stds.append(local.std(dim=1))
        mean_variation = runtime.torch.stack(local_means, dim=1).std(dim=1).mean(dim=1)
        std_variation = runtime.torch.stack(local_stds, dim=1).std(dim=1).mean(dim=1)
        global_std = block.std(dim=1).mean(dim=1)
        score = 0.5 * (1 - (mean_variation / (global_std + 1e-8)).clamp(0, 1))
        score += 0.5 * (1 - (std_variation / (global_std + 1e-8)).clamp(0, 1))
        total += score.sum().item()
        count += score.numel()
    return total / count


def finalize_mmr(runtime, scores_map, indices_map, topm, stationarity, seed, device):
    n_queries = scores_map.shape[0]
    selected_indices = runtime.np.memmap(
        Path(indices_map.filename).parent / "selected_indices.i32",
        dtype="int32", mode="w+", shape=(n_queries, topm),
    )
    selected_weights = runtime.np.memmap(
        Path(indices_map.filename).parent / "selected_weights.f32",
        dtype="float32", mode="w+", shape=(n_queries, topm),
    )
    generator = runtime.torch.Generator(device=device)
    generator.manual_seed(seed)
    lambda_value = FROZEN["lambda_min"] + stationarity * (
        FROZEN["lambda_max"] - FROZEN["lambda_min"]
    )
    sigma = FROZEN["sigma_min"] + (1 - stationarity) * (
        FROZEN["sigma_max"] - FROZEN["sigma_min"]
    )
    for row in range(n_queries):
        candidate_scores = runtime.torch.from_numpy(runtime.np.asarray(scores_map[row])).to(device)
        chosen = [0]
        mask = runtime.torch.zeros(len(candidate_scores), dtype=runtime.torch.bool, device=device)
        mask[0] = True
        proximity = 1 - (candidate_scores[:, None] - candidate_scores[None, :]).abs()
        while len(chosen) < topm:
            redundancy = proximity[:, chosen].max(dim=1).values
            mmr = lambda_value * candidate_scores - (1 - lambda_value) * redundancy
            mmr[mask] = -runtime.torch.inf
            probability = runtime.functional.softmax(mmr / FROZEN["mmr_temperature"], dim=0)
            choice = int(runtime.torch.multinomial(probability, 1, generator=generator).item())
            chosen.append(choice)
            mask[choice] = True
        chosen_tensor = runtime.torch.tensor(chosen, dtype=runtime.torch.long, device=device)
        chosen_scores = candidate_scores[chosen_tensor]
        gaussian = runtime.torch.exp(-((1 - chosen_scores) ** 2) / (2 * sigma ** 2))
        weights = gaussian / gaussian.sum().clamp_min(1e-12)
        selected_indices[row] = runtime.np.asarray(indices_map[row])[chosen]
        selected_weights[row] = weights.cpu().numpy()
    selected_indices.flush()
    selected_weights.flush()


def precompute_retrieval(
    runtime,
    args,
    dataset,
    split,
    train_dataset,
    query_dataset,
    cache_root,
    progress_path,
    max_queries=None,
    candidate_limit=None,
):
    device = runtime.torch.device(args.device)
    if device.type != "cuda" or not runtime.torch.cuda.is_available():
        raise RuntimeError("formal SARAF retrieval requires CUDA; CPU fallback is forbidden")
    n_train_full = len(train_dataset)
    n_candidates = min(n_train_full, candidate_limit or n_train_full)
    n_queries = min(len(query_dataset), max_queries or len(query_dataset))
    topm = METHOD_HPARAMS[dataset]["topm"]
    pool = min(FROZEN["candidate_pool"], n_candidates)
    if n_candidates <= topm or pool < topm:
        raise RuntimeError("candidate limit must exceed topm and candidate pool")
    identity = cache_identity(args, dataset, split, n_queries, n_train_full, candidate_limit)
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_root / "metadata.json"
    if metadata_path.exists() and load_json(metadata_path) != identity:
        raise RuntimeError(f"retrieval cache metadata mismatch: {cache_root}")
    atomic_json(metadata_path, identity)
    complete_path = cache_root / "complete.json"
    if complete_path.is_file():
        complete = load_json(complete_path)
        if all(complete.get(key) == value for key, value in identity.items()):
            return complete
        raise RuntimeError(f"retrieval completion identity mismatch: {cache_root}")

    train_windows = window_view(
        runtime,
        train_dataset.data,
        FROZEN["seq_len"],
        count=n_train_full,
    )
    query_windows = window_view(
        runtime,
        query_dataset.data,
        FROZEN["seq_len"],
        count=n_queries,
    )
    train_mid_marks = train_dataset.marks[FROZEN["seq_len"] // 2:n_train_full + FROZEN["seq_len"] // 2]
    query_mid_marks = query_dataset.marks[FROZEN["seq_len"] // 2:n_queries + FROZEN["seq_len"] // 2]
    shared_cache_root = cache_root.parent if cache_root.name in {"train", "val", "test"} else cache_root
    stationarity_path = shared_cache_root / "train_stationarity.json"
    stationarity_identity = {
        "dataset": dataset,
        "data_sha256": identity["data_sha256"],
        "seq_len": FROZEN["seq_len"],
        "train_windows": n_train_full,
    }
    if stationarity_path.is_file():
        stationarity_payload = load_json(stationarity_path)
        if stationarity_payload.get("identity") != stationarity_identity:
            raise RuntimeError(f"stationarity cache identity mismatch: {stationarity_path}")
        stationarity = float(stationarity_payload["value"])
    else:
        stationarity = compute_stationarity(runtime, train_windows, device, args.query_block)
        atomic_json(stationarity_path, {"identity": stationarity_identity, "value": stationarity})
    time_scales = runtime.np.empty(n_queries, dtype="float32")
    for query_start in range(0, n_queries, 1024):
        query_end = min(query_start + 1024, n_queries)
        raw = raw_time_bonus(runtime, query_mid_marks[query_start:query_end], train_mid_marks, device)
        time_scales[query_start:query_end] = float(raw.max().clamp_min(1e-8).item())
        del raw

    started = time.time()
    for period in FROZEN["periods"]:
        period_dir = cache_root / f"period_{period}"
        period_identity = dict(identity, period=period)
        state = initialize_period_cache(runtime, period_dir, n_queries, pool, period_identity)
        if state["complete"]:
            continue
        shape = (n_queries, pool)
        scores_map = open_memmap(runtime, period_dir / "scores.f32", "float32", shape)
        indices_map = open_memmap(runtime, period_dir / "indices.i32", "int32", shape)
        cursor = int(state["candidate_cursor"])
        while cursor < n_candidates:
            candidate_end = min(cursor + args.candidate_block, n_candidates)
            candidate_embeddings = period_embedding(
                runtime,
                train_windows[cursor:candidate_end],
                period,
                device,
            )
            next_scores = runtime.np.array(scores_map, copy=True)
            next_indices = runtime.np.array(indices_map, copy=True)
            for query_start in range(0, n_queries, args.query_block):
                query_end = min(query_start + args.query_block, n_queries)
                query_embeddings = period_embedding(
                    runtime,
                    query_windows[query_start:query_end],
                    period,
                    device,
                )
                similarities = runtime.torch.matmul(query_embeddings, candidate_embeddings.transpose(0, 1))
                weight = METHOD_HPARAMS[dataset]["time_aware_weight"]
                if weight:
                    bonus = raw_time_bonus(
                        runtime,
                        query_mid_marks[query_start:query_end],
                        train_mid_marks[cursor:candidate_end],
                        device,
                    ) / runtime.torch.from_numpy(time_scales[query_start:query_end, None]).to(device)
                    similarities = (1 - weight) * similarities + weight * bonus
                if split == "train":
                    query_ids = runtime.torch.arange(query_start, query_end, device=device)[:, None]
                    candidate_ids = runtime.torch.arange(cursor, candidate_end, device=device)[None, :]
                    radius = FROZEN["seq_len"] + FROZEN["pred_len"] - 1
                    similarities.masked_fill_((candidate_ids - query_ids).abs() <= radius, -runtime.torch.inf)
                old_scores = runtime.torch.from_numpy(next_scores[query_start:query_end]).to(device)
                old_indices = runtime.torch.from_numpy(next_indices[query_start:query_end].astype("int64")).to(device)
                candidate_indices = runtime.torch.arange(cursor, candidate_end, device=device)
                candidate_indices = candidate_indices[None, :].expand(query_end - query_start, -1)
                merged_scores = runtime.torch.cat([old_scores, similarities], dim=1)
                merged_indices = runtime.torch.cat([old_indices, candidate_indices], dim=1)
                values, positions = runtime.torch.topk(merged_scores, pool, dim=1)
                selected = runtime.torch.gather(merged_indices, 1, positions)
                next_scores[query_start:query_end] = values.cpu().numpy()
                next_indices[query_start:query_end] = selected.cpu().numpy().astype("int32")
                del query_embeddings, similarities, old_scores, old_indices, merged_scores, merged_indices
            del candidate_embeddings
            scores_map[:] = next_scores
            indices_map[:] = next_indices
            scores_map.flush()
            indices_map.flush()
            cursor = candidate_end
            state = {"identity": period_identity, "candidate_cursor": cursor, "complete": False}
            atomic_json(period_dir / "state.json", state)
            progress = {
                "stage": "retrieval",
                "dataset": dataset,
                "split": split,
                "period": period,
                "candidate_complete": cursor,
                "candidate_total": n_candidates,
                "query_total": n_queries,
                "coverage": cursor / n_candidates,
                "elapsed_seconds": time.time() - started,
            }
            atomic_json(progress_path, progress)
            print(json.dumps(progress, sort_keys=True), flush=True)
        if (indices_map < 0).any() or not runtime.np.isfinite(scores_map).all():
            raise RuntimeError(f"incomplete Top-{pool} cache for period {period}")
        finalize_mmr(
            runtime, scores_map, indices_map, topm, stationarity,
            FROZEN["seed"] + {"train": 0, "val": 1, "test": 2}[split], device,
        )
        state = {"identity": period_identity, "candidate_cursor": n_candidates, "complete": True}
        atomic_json(period_dir / "state.json", state)
    complete = dict(
        identity,
        status="complete",
        dataset_stationarity=stationarity,
        adaptive_sigma=FROZEN["sigma_min"] + (1 - stationarity) * (FROZEN["sigma_max"] - FROZEN["sigma_min"]),
        adaptive_lambda=FROZEN["lambda_min"] + stationarity * (FROZEN["lambda_max"] - FROZEN["lambda_min"]),
        completed_at_unix=time.time(),
    )
    atomic_json(complete_path, complete)
    return complete


class RetrievalStore:
    def __init__(self, runtime, cache_root, train_data, n_queries, topm):
        self.runtime = runtime
        self.cache_root = Path(cache_root)
        self.train_data = train_data
        self.n_queries = n_queries
        self.topm = topm
        self.device = runtime.torch.device("cpu")
        self.indices = {}
        self.weights = {}
        for period in FROZEN["periods"]:
            shape = (n_queries, topm)
            period_dir = self.cache_root / f"period_{period}"
            state = load_json(period_dir / "state.json")
            if not state["complete"]:
                raise RuntimeError(f"retrieval period is incomplete: {period_dir}")
            self.indices[period] = open_memmap(runtime, period_dir / "selected_indices.i32", "int32", shape, mode="r")
            self.weights[period] = open_memmap(runtime, period_dir / "selected_weights.f32", "float32", shape, mode="r")

    def __getitem__(self, item):
        if not isinstance(item, tuple) or len(item) != 2 or item[0] != slice(None):
            raise IndexError("SARAF retrieval store expects [:, indices]")
        query_indices = item[1]
        if hasattr(query_indices, "detach"):
            query_indices = query_indices.detach().cpu().numpy()
        query_indices = self.runtime.np.asarray(query_indices, dtype="int64")
        outputs = []
        horizon = self.runtime.np.arange(FROZEN["pred_len"], dtype="int64")
        for period in FROZEN["periods"]:
            selected = self.runtime.np.asarray(self.indices[period][query_indices], dtype="int64")
            weights = self.runtime.np.asarray(self.weights[period][query_indices], dtype="float32")
            starts = selected[..., None] + FROZEN["seq_len"] + horizon
            values = self.train_data[starts]
            pooled = values.reshape(
                len(query_indices),
                self.topm,
                FROZEN["pred_len"] // period,
                period,
                self.train_data.shape[1],
            ).mean(axis=3, dtype="float32")
            pooled = pooled - pooled[:, :, -1:, :]
            retrieved = (pooled * weights[:, :, None, None]).sum(axis=1, dtype="float32")
            retrieved = self.runtime.np.repeat(retrieved, period, axis=1)
            outputs.append(self.runtime.torch.from_numpy(retrieved))
        return self.runtime.torch.stack(outputs, dim=0).to(self.device)


def build_model(runtime, args, dataset, channels, stores):
    model = runtime.Model(model_config(dataset, channels, args.device)).float()
    for store in stores.values():
        store.device = runtime.torch.device(args.device)
    model.retrieval_temporal_dict = stores
    if hasattr(model, "rt"):
        del model.rt
    model.device = runtime.torch.device(args.device)
    return model.to(model.device)


def data_loader(runtime, dataset, batch_size, shuffle, seed):
    generator = runtime.torch.Generator()
    generator.manual_seed(seed)
    return runtime.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
        generator=generator,
    )


def evaluate(runtime, model, loader, mode, device, progress_path=None, epoch=None):
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    elements = 0
    with runtime.torch.no_grad():
        for batch_number, (indices, batch_x, batch_y, batch_x_mark) in enumerate(loader, start=1):
            batch_x = batch_x.to(device=device, dtype=runtime.torch.float32)
            batch_y = batch_y.to(device=device, dtype=runtime.torch.float32)
            batch_x_mark = batch_x_mark.to(device=device, dtype=runtime.torch.float32)
            prediction = model(batch_x, batch_x_mark, indices, mode=mode)
            difference = prediction - batch_y
            squared_error += difference.square().sum().item()
            absolute_error += difference.abs().sum().item()
            elements += difference.numel()
            if progress_path:
                atomic_json(progress_path, {
                    "stage": mode,
                    "epoch": epoch,
                    "batch_complete": batch_number,
                    "batch_total": len(loader),
                    "row_complete": min(batch_number * loader.batch_size, len(loader.dataset)),
                    "row_total": len(loader.dataset),
                })
    model.train()
    return {"mse": squared_error / elements, "mae": absolute_error / elements, "elements": elements}


def checkpoint_payload(runtime, model, optimizer, epoch, best_epoch, best_val_mse):
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return {
        "model": state,
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse,
    }


def train_val(args):
    if not args.confirm_long_run:
        raise RuntimeError("train-val requires --confirm-long-run")
    preflight = require_preflight(args)
    runtime = import_runtime(args.saraf_root)
    set_seed(runtime, FROZEN["seed"])
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(run_dir / "preflight.json", preflight)
    normalized, marks, mean, std, spec = load_normalized_data(runtime, args, args.dataset)
    train_dataset = make_window_dataset(runtime, normalized, marks, spec["split_ranges"]["train"])
    val_dataset = make_window_dataset(runtime, normalized, marks, spec["split_ranges"]["val"])
    progress_path = run_dir / "progress.json"
    train_cache = run_dir / "retrieval" / "train"
    val_cache = run_dir / "retrieval" / "val"
    precompute_retrieval(runtime, args, args.dataset, "train", train_dataset, train_dataset, train_cache, progress_path)
    precompute_retrieval(runtime, args, args.dataset, "val", train_dataset, val_dataset, val_cache, progress_path)
    topm = METHOD_HPARAMS[args.dataset]["topm"]
    stores = {
        "train": RetrievalStore(runtime, train_cache, train_dataset.data, len(train_dataset), topm),
        "valid": RetrievalStore(runtime, val_cache, train_dataset.data, len(val_dataset), topm),
    }
    model = build_model(runtime, args, args.dataset, spec["expected_features"], stores)
    device = runtime.torch.device(args.device)
    optimizer = runtime.torch.optim.Adam(model.parameters(), lr=METHOD_HPARAMS[args.dataset]["learning_rate"])
    criterion = runtime.torch.nn.MSELoss()
    val_loader = data_loader(runtime, val_dataset, args.batch_size, False, FROZEN["seed"])
    last_path = run_dir / "last_checkpoint.pt"
    best_path = run_dir / "best_checkpoint.pt"
    start_epoch = 0
    best_epoch = None
    best_val_mse = math.inf
    history = []
    if last_path.exists():
        saved = runtime.torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = int(saved["epoch"]) + 1
        best_epoch = saved["best_epoch"]
        best_val_mse = float(saved["best_val_mse"])
        history_path = run_dir / "train_history.json"
        if history_path.exists():
            history = load_json(history_path)["epochs"]
    for epoch in range(start_epoch, args.epochs):
        train_loader = data_loader(
            runtime,
            train_dataset,
            args.batch_size,
            True,
            FROZEN["seed"] + epoch,
        )
        model.train()
        train_sum = 0.0
        train_elements = 0
        epoch_start = time.time()
        for batch_number, (indices, batch_x, batch_y, batch_x_mark) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            batch_x = batch_x.to(device=device, dtype=runtime.torch.float32)
            batch_y = batch_y.to(device=device, dtype=runtime.torch.float32)
            batch_x_mark = batch_x_mark.to(device=device, dtype=runtime.torch.float32)
            prediction = model(batch_x, batch_x_mark, indices, mode="train")
            loss = criterion(prediction, batch_y)
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * batch_y.numel()
            train_elements += batch_y.numel()
            atomic_json(progress_path, {
                "stage": "train",
                "epoch": epoch + 1,
                "epoch_total": args.epochs,
                "batch_complete": batch_number,
                "batch_total": len(train_loader),
                "best_epoch": best_epoch,
                "best_val_mse": best_val_mse,
            })
        validation = evaluate(runtime, model, val_loader, "valid", device, progress_path, epoch + 1)
        train_mse = train_sum / train_elements
        improved = validation["mse"] < best_val_mse
        if improved:
            best_val_mse = validation["mse"]
            best_epoch = epoch + 1
            runtime.torch.save(
                checkpoint_payload(runtime, model, optimizer, epoch, best_epoch, best_val_mse),
                best_path,
            )
        history.append({
            "epoch": epoch + 1,
            "train_mse": train_mse,
            "val_mse": validation["mse"],
            "val_mae": validation["mae"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "improved": improved,
            "elapsed_seconds": time.time() - epoch_start,
        })
        atomic_json(run_dir / "train_history.json", {"epochs": history})
        next_lr = METHOD_HPARAMS[args.dataset]["learning_rate"] * (0.5 ** epoch)
        for group in optimizer.param_groups:
            group["lr"] = next_lr
        current = checkpoint_payload(runtime, model, optimizer, epoch, best_epoch, best_val_mse)
        runtime.torch.save(current, last_path)
        print(json.dumps(history[-1], sort_keys=True), flush=True)
    if not best_path.is_file() or best_epoch is None:
        raise RuntimeError("training finished without a validation-selected checkpoint")
    freeze = {
        "status": "validation_freeze_complete",
        "dataset": args.dataset,
        "protocol": load_json(PROTOCOL_PATH)["protocol_version"],
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "saraf_commit": preflight["saraf_source"]["commit"],
        "data_sha256": spec["expected_sha256"],
        "seq_len": FROZEN["seq_len"],
        "pred_len": FROZEN["pred_len"],
        "features": FROZEN["features"],
        "seed": FROZEN["seed"],
        "topm": topm,
        "candidate_pool": FROZEN["candidate_pool"],
        "time_aware_weight": METHOD_HPARAMS[args.dataset]["time_aware_weight"],
        "learning_rate": METHOD_HPARAMS[args.dataset]["learning_rate"],
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse,
        "checkpoint": str(best_path),
        "checkpoint_sha256": sha256_file(best_path),
        "train_windows": len(train_dataset),
        "val_windows": len(val_dataset),
        "test_accessed": False,
        "test_authorized": False,
        "scaler_mean_sha256": hashlib.sha256(mean.tobytes()).hexdigest(),
        "scaler_std_sha256": hashlib.sha256(std.tobytes()).hexdigest(),
    }
    atomic_json(run_dir / "validation_freeze.json", freeze)
    atomic_json(run_dir / "train_val_status.json", {"status": "complete", "reason": "validation_freeze_complete"})
    return freeze


def frozen_test(args):
    if not args.confirm_long_run or not args.confirm_test_access:
        raise RuntimeError("frozen-test requires --confirm-long-run and --confirm-test-access")
    run_dir = Path(args.run_dir).resolve()
    freeze_path = run_dir / "validation_freeze.json"
    if not freeze_path.is_file():
        raise RuntimeError("validation_freeze.json is required before test access")
    freeze = load_json(freeze_path)
    if freeze["status"] != "validation_freeze_complete":
        raise RuntimeError("validation freeze is not complete")
    if sha256_file(freeze["checkpoint"]) != freeze["checkpoint_sha256"]:
        raise RuntimeError("frozen checkpoint SHA256 mismatch")
    args.dataset = freeze["dataset"]
    preflight = require_preflight(args)
    runtime = import_runtime(args.saraf_root)
    set_seed(runtime, FROZEN["seed"])
    normalized, marks, _, _, spec = load_normalized_data(runtime, args, args.dataset)
    train_dataset = make_window_dataset(runtime, normalized, marks, spec["split_ranges"]["train"])
    test_dataset = make_window_dataset(runtime, normalized, marks, spec["split_ranges"]["test_boundary_only"])
    progress_path = run_dir / "test_progress.json"
    test_cache = run_dir / "retrieval" / "test"
    precompute_retrieval(runtime, args, args.dataset, "test", train_dataset, test_dataset, test_cache, progress_path)
    topm = METHOD_HPARAMS[args.dataset]["topm"]
    stores = {"test": RetrievalStore(runtime, test_cache, train_dataset.data, len(test_dataset), topm)}
    model = build_model(runtime, args, args.dataset, spec["expected_features"], stores)
    checkpoint = runtime.torch.load(freeze["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    loader = data_loader(runtime, test_dataset, args.batch_size, False, FROZEN["seed"])
    metrics = evaluate(runtime, model, loader, "test", runtime.torch.device(args.device), progress_path)
    result = {
        "status": "frozen_test_complete",
        "baseline": "SARAF",
        "role": "point-only supplementary baseline",
        "dataset": args.dataset,
        "protocol": freeze["protocol"],
        "seq_len": FROZEN["seq_len"],
        "pred_len": FROZEN["pred_len"],
        "features": FROZEN["features"],
        "seed": FROZEN["seed"],
        "test_windows": len(test_dataset),
        "prediction_shape": [len(test_dataset), FROZEN["pred_len"], spec["expected_features"]],
        "mse": metrics["mse"],
        "mae": metrics["mae"],
        "checkpoint_sha256": freeze["checkpoint_sha256"],
        "data_sha256": spec["expected_sha256"],
        "saraf_commit": preflight["saraf_source"]["commit"],
        "weather_out_of_paper_extension": args.dataset == "Weather",
        "raw_prediction_arrays_written": False,
        "probability_metrics_authorized": False,
    }
    atomic_json(run_dir / "test_metrics.json", result)
    atomic_json(run_dir / "test_status.json", {"status": "complete", "reason": "frozen_test_complete"})
    return result


def retrieval_smoke(args):
    preflight = require_preflight(args)
    runtime = import_runtime(args.saraf_root)
    set_seed(runtime, FROZEN["seed"])
    normalized, marks, _, _, spec = load_normalized_data(runtime, args, args.dataset)
    train_dataset = make_window_dataset(runtime, normalized, marks, spec["split_ranges"]["train"])
    query_dataset = train_dataset if args.split == "train" else make_window_dataset(
        runtime, normalized, marks, spec["split_ranges"][split_key(args.split)]
    )
    output = Path(args.output).resolve()
    cache_root = output.parent / (output.stem + "_cache")
    started = time.time()
    complete = precompute_retrieval(
        runtime,
        args,
        args.dataset,
        args.split,
        train_dataset,
        query_dataset,
        cache_root,
        output.parent / (output.stem + "_progress.json"),
        max_queries=args.max_queries,
        candidate_limit=args.max_candidates,
    )
    topm = METHOD_HPARAMS[args.dataset]["topm"]
    store = RetrievalStore(runtime, cache_root, train_dataset.data, complete["n_queries"], topm)
    mode = "train" if args.split == "train" else "valid"
    stores = {mode: store}
    model = build_model(runtime, args, args.dataset, spec["expected_features"], stores)
    forward_rows = min(args.batch_size, complete["n_queries"])
    indices = runtime.torch.arange(forward_rows)
    batch_x = runtime.torch.stack([query_dataset[index][1] for index in range(forward_rows)]).to(args.device)
    batch_y = runtime.torch.stack([query_dataset[index][2] for index in range(forward_rows)]).to(args.device)
    batch_x_mark = runtime.torch.stack([query_dataset[index][3] for index in range(forward_rows)]).to(args.device)
    with runtime.torch.no_grad():
        prediction = model(batch_x, batch_x_mark, indices, mode=mode)
    difference = prediction - batch_y
    payload = {
        "status": "retrieval_smoke_complete",
        "paper_and_source_preflight": preflight["status"],
        "dataset": args.dataset,
        "split": args.split,
        "queries": complete["n_queries"],
        "candidates": complete["candidate_limit"],
        "candidate_total_formal": complete["n_train"],
        "elapsed_seconds": time.time() - started,
        "formal_result": False,
        "test_accessed": args.split == "test",
        "cache_root": str(cache_root),
        "forward_rows": forward_rows,
        "prediction_shape": list(prediction.shape),
        "target_shape": list(batch_y.shape),
        "forward_mse": difference.square().mean().item(),
        "forward_mae": difference.abs().mean().item(),
        "finite": bool(runtime.torch.isfinite(prediction).all().item()),
    }
    atomic_json(output, payload)
    return payload


def add_common(parser):
    parser.add_argument("--data-root", default="/home/epoc/coding/dataset")
    parser.add_argument("--saraf-root", default="/home/epoc/coding/SARAF")


def add_runtime(parser):
    add_common(parser)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidate-block", type=int, default=512)
    parser.add_argument("--query-block", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=FROZEN["batch_size"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preflight_parser = sub.add_parser("preflight")
    add_common(preflight_parser)
    preflight_parser.add_argument("--output")

    smoke_parser = sub.add_parser("retrieval-smoke")
    add_runtime(smoke_parser)
    smoke_parser.add_argument("--dataset", required=True, choices=sorted(METHOD_HPARAMS))
    smoke_parser.add_argument("--split", default="val", choices=["train", "val"])
    smoke_parser.add_argument("--max-queries", type=int, default=2)
    smoke_parser.add_argument("--max-candidates", type=int, default=1024)
    smoke_parser.add_argument("--output", required=True)

    train_parser = sub.add_parser("train-val")
    add_runtime(train_parser)
    train_parser.add_argument("--dataset", required=True, choices=sorted(METHOD_HPARAMS))
    train_parser.add_argument("--run-dir", required=True)
    train_parser.add_argument("--epochs", type=int, default=FROZEN["epochs"])
    train_parser.add_argument("--confirm-long-run", action="store_true")

    test_parser = sub.add_parser("frozen-test")
    add_runtime(test_parser)
    test_parser.add_argument("--run-dir", required=True)
    test_parser.add_argument("--confirm-long-run", action="store_true")
    test_parser.add_argument("--confirm-test-access", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "preflight":
        payload = build_preflight(args)
    elif args.command == "retrieval-smoke":
        payload = retrieval_smoke(args)
    elif args.command == "train-val":
        payload = train_val(args)
    else:
        payload = frozen_test(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("status") not in {"fail", "error"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
