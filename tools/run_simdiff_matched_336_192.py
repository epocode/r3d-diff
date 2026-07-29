#!/usr/bin/env python3
"""Portable preflight and command generator for matched SimDiff reproduction.

This tool deliberately does not train by default. It verifies data identity and
source state with only the Python standard library, then can generate a
protocol-pinned SimDiff command for a separate long-running execution.
"""

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "r3ddiff_analysis" / "simdiff_matched_336_192_data_manifest_v1.json"
PROTOCOL_PATH = REPO_ROOT / "r3ddiff_analysis" / "simdiff_matched_336_192_protocol_v1.json"

FROZEN = {
    "seq_len": 336,
    "pred_len": 192,
    "features": "M",
    "seed": 2021,
}

SIMDIFF_DEFAULT_CONFLICTS = {
    "ETTm1": {"seq_len": 1440, "pred_len": 192},
    "Weather": {"seq_len": 1440, "pred_len": 672},
    "ECL": {"seq_len": 720, "pred_len": 168},
    "Traffic": {"seq_len": 1440, "pred_len": 168},
}

DATASET_HPARAMS = {
    "ETTm1": {
        "e_layers": 1,
        "d_model": 32,
        "stride": 8,
        "patch_len": 16,
        "num_heads": 2,
        "skip_dropout": 0.5,
        "dropout": 0.0,
        "s_steps": 3,
        "skip_type": "time_quadratic",
        "method": "multistep",
        "order": 2,
        "lower_order_final": "true",
        "coss": 5.0,
        "is_diff": 1,
        "loss_type": "MAE",
        "rmom": 20,
        "n_b": 5,
        "vs_times": 10,
        "sample_times": 50,
        "use_mom": 1,
        "new_norm": 1,
    },
    "Weather": {
        "e_layers": 1,
        "d_model": 32,
        "stride": 16,
        "patch_len": 16,
        "num_heads": 4,
        "skip_dropout": 0.3,
        "dropout": 0.0,
        "s_steps": 2,
        "skip_type": "time_uniform",
        "method": "multistep",
        "order": 2,
        "lower_order_final": "true",
        "coss": 5.0,
        "is_diff": 1,
        "loss_type": "MAE",
        "rmom": 15,
        "n_b": 5,
        "vs_times": 10,
        "sample_times": 50,
        "use_mom": 1,
        "new_norm": 1,
    },
    "ECL": {
        "e_layers": 1,
        "d_model": 256,
        "stride": 24,
        "patch_len": 48,
        "num_heads": 64,
        "skip_dropout": 0.2,
        "dropout": 0.0,
        "s_steps": 2,
        "skip_type": "time_uniform",
        "method": "multistep",
        "order": 2,
        "lower_order_final": "true",
        "coss": 5.0,
        "is_diff": 1,
        "loss_type": "MAE",
        "rmom": 1,
        "n_b": 1,
        "vs_times": 5,
        "sample_times": 50,
        "use_mom": 1,
        "new_norm": 1,
    },
    "Traffic": {
        "e_layers": 1,
        "d_model": 256,
        "stride": 48,
        "patch_len": 96,
        "num_heads": 8,
        "skip_dropout": 0.4,
        "dropout": 0.0,
        "s_steps": 2,
        "skip_type": "time_uniform",
        "method": "multistep",
        "order": 2,
        "lower_order_final": "true",
        "coss": 5.0,
        "is_diff": 1,
        "loss_type": "MAE",
        "rmom": 15,
        "n_b": 3,
        "vs_times": 6,
        "sample_times": 50,
        "use_mom": 1,
        "new_norm": 1,
    },
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path, payload):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def run_git(args, cwd, required=False):
    try:
        result = subprocess.run(
            ["git"] + list(args),
            cwd=str(cwd),
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.stdout.strip()
    except Exception:
        if required:
            raise
        return None


def git_identity(root):
    root = Path(root).resolve()
    return {
        "path": str(root),
        "is_git_repository": (root / ".git").exists(),
        "commit": run_git(["rev-parse", "HEAD"], root),
        "branch": run_git(["rev-parse", "--abbrev-ref", "HEAD"], root),
        "status_short": run_git(["status", "--short"], root),
    }


def csv_shape(path):
    rows = 0
    header = None
    with open(path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for idx, row in enumerate(reader):
            if idx == 0:
                header = row
                continue
            rows += 1
    if not header:
        raise RuntimeError(f"empty CSV: {path}")
    feature_count = len(header) - 1 if header[0].lower() == "date" else len(header)
    return {"rows": rows, "features": feature_count, "header": header[:8]}


def expected_window_count(split_range, seq_len, pred_len):
    start, end = split_range
    return end - start - seq_len - pred_len + 1


def dataset_path(data_root, spec):
    return Path(data_root).resolve() / spec["relative_path"]


def check_dataset(data_root, name, spec):
    path = dataset_path(data_root, spec)
    result = {
        "dataset": name,
        "path": str(path),
        "status": "pass",
        "errors": [],
        "expected": {
            "sha256": spec["expected_sha256"],
            "rows": spec["expected_rows"],
            "features": spec["expected_features"],
            "split_ranges": spec["split_ranges"],
            "window_counts": spec["window_counts"],
        },
    }
    if not path.exists():
        result["status"] = "fail"
        result["errors"].append("missing dataset CSV")
        return result

    actual_hash = sha256_file(path)
    shape = csv_shape(path)
    actual_windows = {
        split: expected_window_count(bounds, FROZEN["seq_len"], FROZEN["pred_len"])
        for split, bounds in spec["split_ranges"].items()
    }
    actual_windows["test"] = actual_windows.pop("test_boundary_only")
    result["actual"] = {
        "sha256": actual_hash,
        "rows": shape["rows"],
        "features": shape["features"],
        "header_prefix": shape["header"],
        "window_counts": actual_windows,
    }

    checks = [
        (actual_hash == spec["expected_sha256"], "dataset SHA256 mismatch"),
        (shape["rows"] == spec["expected_rows"], "dataset row count mismatch"),
        (shape["features"] == spec["expected_features"], "dataset feature count mismatch"),
        (actual_windows["train"] == spec["window_counts"]["train"], "train window count mismatch"),
        (actual_windows["val"] == spec["window_counts"]["val"], "validation window count mismatch"),
        (actual_windows["test"] == spec["window_counts"]["test"], "test window count mismatch"),
    ]
    for ok, message in checks:
        if not ok:
            result["errors"].append(message)
    if result["errors"]:
        result["status"] = "fail"
    return result


def simdiff_identity(simdiff_root):
    root = Path(simdiff_root).resolve()
    identity = git_identity(root)
    identity["required_files"] = {}
    required = [
        "run.py",
        "models/SimDiff.py",
        "exp/exp_long_term_forecasting.py",
        "data_provider/data_loader.py",
        "utils/metrics.py",
    ]
    for rel in required:
        path = root / rel
        identity["required_files"][rel] = {
            "exists": path.exists(),
            "sha256": sha256_file(path) if path.exists() else None,
        }
    return identity


def build_preflight(args):
    manifest = load_json(MANIFEST_PATH)
    protocol = load_json(PROTOCOL_PATH)
    data_results = {
        name: check_dataset(args.data_root, name, spec)
        for name, spec in manifest["datasets"].items()
    }
    repo_identity = git_identity(REPO_ROOT)
    simdiff = simdiff_identity(args.simdiff_root)

    errors = []
    if not Path(args.simdiff_root, "run.py").exists():
        errors.append("SimDiff run.py missing")
    if simdiff["status_short"]:
        errors.append("SimDiff worktree is not clean")
    for name, result in data_results.items():
        for error in result["errors"]:
            errors.append(f"{name}: {error}")

    payload = {
        "status": "fail" if errors else "pass",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": protocol["protocol_version"],
        "frozen": FROZEN,
        "data_root": str(Path(args.data_root).resolve()),
        "simdiff_root": str(Path(args.simdiff_root).resolve()),
        "errors": errors,
        "repository_identity": repo_identity,
        "simdiff_identity": simdiff,
        "datasets": data_results,
        "note": "Passing preflight verifies identity only; long training/test still requires explicit authorization and run logging.",
    }
    if args.output:
        dump_json(args.output, payload)
    return payload


def q(value):
    return shlex.quote(str(value))


def make_command(args):
    manifest = load_json(MANIFEST_PATH)
    if args.dataset not in manifest["datasets"]:
        raise SystemExit(f"unsupported dataset: {args.dataset}")
    if not args.confirm_long_run:
        raise SystemExit("refusing to generate train command without --confirm-long-run")

    spec = manifest["datasets"][args.dataset]
    hparams = DATASET_HPARAMS[args.dataset]
    data_path = dataset_path(args.data_root, spec)
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    model_id = f"{args.dataset}_336_192_matched_seed{FROZEN['seed']}"

    defaults = SIMDIFF_DEFAULT_CONFLICTS[args.dataset]
    if defaults["seq_len"] == FROZEN["seq_len"] and defaults["pred_len"] == FROZEN["pred_len"]:
        conflict_note = "official default happens to match frozen length"
    else:
        conflict_note = (
            f"official default is seq_len={defaults['seq_len']}, pred_len={defaults['pred_len']}; "
            "generated command overrides it"
        )

    command = [
        "python",
        "-u",
        str(Path(args.simdiff_root).resolve() / "run.py"),
        "--task_name",
        "long_term_forecast",
        "--is_training",
        "1",
        "--root_path",
        str(data_path.parent) + "/",
        "--data_path",
        data_path.name,
        "--model_id",
        model_id,
        "--model",
        "SimDiff",
        "--data",
        spec["simdiff_data_name"],
        "--features",
        FROZEN["features"],
        "--seq_len",
        str(FROZEN["seq_len"]),
        "--pred_len",
        str(FROZEN["pred_len"]),
        "--enc_in",
        str(spec["expected_features"]),
        "--dec_in",
        str(spec["expected_features"]),
        "--c_out",
        str(spec["expected_features"]),
        "--label_len",
        str(args.label_len),
        "--des",
        "R3DMatched",
        "--itr",
        "1",
        "--train_epochs",
        str(args.train_epochs),
        "--patience",
        str(args.patience),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--seed",
        str(FROZEN["seed"]),
    ]
    for key, value in hparams.items():
        command.extend([f"--{key}", str(value)])
    if args.extra_args:
        command.extend(shlex.split(args.extra_args))

    env_prefix = f"CUDA_VISIBLE_DEVICES={q(args.gpu)}"
    rendered = (
        f"mkdir -p {q(output_root)} && cd {q(output_root)} && "
        f"PYTHONPATH={q(Path(args.simdiff_root).resolve())} {env_prefix} "
        + " ".join(q(part) for part in command)
    )

    payload = {
        "status": "command_generated",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": args.dataset,
        "protocol": "simdiff_matched_336_192_protocol_v1",
        "frozen": FROZEN,
        "official_default_conflict": conflict_note,
        "stock_simdiff_test_access_note": (
            "SimDiff stock train() constructs a test loader before validation freeze and run.py "
            "calls test immediately after training. Treat this generated command as an authorized "
            "continuous train/validation/test command, not as a no-test validation-only stage."
        ),
        "output_root": str(output_root),
        "data_path": str(data_path),
        "expected_test_rows": spec["window_counts"]["test"],
        "official_hyperparameters_with_matched_lengths": hparams,
        "command": rendered,
        "manual_next_step": "Run preflight into this output root, then run launch_command.txt only after resource and test-access authorization.",
    }
    dump_json(output_root / "protocol_snapshot.json", payload)
    (output_root / "launch_command.txt").write_text(rendered + "\n", encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preflight", help="verify data and SimDiff source identity")
    p.add_argument("--data-root", default="/root/coding/dataset")
    p.add_argument("--simdiff-root", default="/root/coding/SimDiff")
    p.add_argument("--output")

    c = sub.add_parser("make-command", help="generate a matched SimDiff command")
    c.add_argument("--dataset", required=True, choices=["ETTm1", "Weather", "ECL", "Traffic"])
    c.add_argument("--data-root", default="/root/coding/dataset")
    c.add_argument("--simdiff-root", default="/root/coding/SimDiff")
    c.add_argument("--output-root", required=True)
    c.add_argument("--gpu", default="0")
    c.add_argument("--train-epochs", type=int, default=100)
    c.add_argument("--patience", type=int, default=10)
    c.add_argument("--batch-size", type=int, default=32)
    c.add_argument("--num-workers", type=int, default=0)
    c.add_argument("--label-len", type=int, default=48)
    c.add_argument("--extra-args", default="")
    c.add_argument("--confirm-long-run", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        payload = build_preflight(args)
    elif args.cmd == "make-command":
        payload = make_command(args)
    else:
        raise AssertionError(args.cmd)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 1 if payload.get("status") == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
