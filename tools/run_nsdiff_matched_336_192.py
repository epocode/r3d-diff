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
from pathlib import Path

import numpy as np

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

NSDIFF_DATASET_NAMES = {
    "ETTm1": "ETTm1",
    "Weather": "Weather",
    "ECL": "Electricity",
    "Traffic": "Traffic",
}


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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
