#!/usr/bin/env python3
"""Launch the resumable four-dataset TEDM matched campaign."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "tools" / "run_tedm_matched_336_192.py"
DATA_MANIFEST = REPO_ROOT / "r3ddiff_analysis" / "simdiff_matched_336_192_data_manifest_v1.json"
TEDM_PYTHON = Path("/home/epoc/coding/TEDM/.venv/bin/python")
DATASETS = ("ETTm1", "Weather", "ECL", "Traffic")
NUMERICAL_GUARD = "tedm_exact_zero_neutral_scale_v1"


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def directory_bytes(root):
    total = 0
    for path in Path(root).rglob("*"):
        if path.is_file():
            total += path.stat().st_size
    return total


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_contiguous_parts(parts_dir, count):
    parts_dir = Path(parts_dir)
    names = sorted(path.name for path in parts_dir.glob("part_*.npz"))
    expected = [f"part_{index:05d}.npz" for index in range(count)]
    if names != expected:
        raise RuntimeError(f"completed dataset part coverage mismatch: {parts_dir}")


def validate_completed_dataset(campaign_dir, dataset):
    run_dir = Path(campaign_dir) / dataset / "seed_2021"
    required = {
        name: run_dir / name
        for name in (
            "validation_freeze.json",
            "raw_val_metrics.json",
            "raw_val_result.json",
            "raw_test_metrics.json",
            "raw_test_result.json",
            "test_sampling_status.json",
        )
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"cannot skip incomplete {dataset}: missing {missing[0]}")

    freeze = load_json(required["validation_freeze.json"])
    val_metrics = load_json(required["raw_val_metrics.json"])
    val_result = load_json(required["raw_val_result.json"])
    test_metrics = load_json(required["raw_test_metrics.json"])
    test_result = load_json(required["raw_test_result.json"])
    test_status = load_json(required["test_sampling_status.json"])
    checkpoint = Path(freeze.get("checkpoint", ""))
    checkpoint_sha256 = freeze.get("checkpoint_sha256")
    checks = (
        freeze.get("status") == "validation_freeze_complete",
        freeze.get("raw_validation_audit_complete") is True,
        freeze.get("test_accessed") is False,
        checkpoint.is_file(),
        checkpoint_sha256 and sha256_file(checkpoint) == checkpoint_sha256,
        val_result.get("status") == "raw_val_complete",
        val_result.get("test_accessed") is False,
        val_result.get("checkpoint_sha256") == checkpoint_sha256,
        val_result.get("metrics") == val_metrics,
        test_result.get("status") == "raw_test_complete",
        test_result.get("test_accessed") is True,
        test_result.get("checkpoint_sha256") == checkpoint_sha256,
        test_result.get("metrics") == test_metrics == test_status.get("metrics"),
        test_status.get("status") == "raw_test_complete",
        test_status.get("phase") == "test_complete",
        val_result.get("samples") == test_result.get("samples") == 100,
        val_result.get("numerical_guard") == NUMERICAL_GUARD,
        test_result.get("numerical_guard") == NUMERICAL_GUARD,
    )
    if not all(checks):
        raise RuntimeError(f"cannot skip incomplete or mismatched {dataset}")

    windows = load_json(DATA_MANIFEST)["datasets"][dataset]["window_counts"]
    require_contiguous_parts(run_dir / "raw_val_parts", int(windows["val"]))
    require_contiguous_parts(run_dir / "raw_test_parts", int(windows["test"]))


def datasets_from_start(start_dataset):
    if start_dataset not in DATASETS:
        raise RuntimeError(f"unknown start dataset: {start_dataset}")
    return DATASETS[DATASETS.index(start_dataset):]


def stage_commands(args, dataset, run_dir):
    common = [
        str(TEDM_PYTHON),
        str(RUNNER),
        "--tedm-root", args.tedm_root,
        "--data-root", args.data_root,
    ]
    resource = ["--min-free-gib", str(args.min_free_gib), "--confirm-long-run"]
    return [
        (
            "train_val",
            common + [
                "train-val", "--dataset", dataset, "--run-dir", str(run_dir),
                *resource,
            ],
        ),
        (
            "raw_validation",
            common + [
                "sample-split", "--dataset", dataset, "--split", "val",
                "--run-dir", str(run_dir), "--track-chunk", "100", *resource,
            ],
        ),
        (
            "frozen_test",
            common + [
                "sample-split", "--dataset", dataset, "--split", "test",
                "--run-dir", str(run_dir), "--track-chunk", "100", *resource,
                "--confirm-test-access", "--confirm-frozen-config",
            ],
        ),
    ]


def child_progress(run_dir, stage):
    names = {
        "train_val": "train_val_status.json",
        "raw_validation": "val_sampling_status.json",
        "frozen_test": "test_sampling_status.json",
    }
    path = Path(run_dir) / names[stage]
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run_stage(args, campaign_dir, dataset, stage, command, deadline):
    run_dir = campaign_dir / dataset / "seed_2021"
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = logs_dir / f"{stage}.stdout.log"
    stderr_path = logs_dir / f"{stage}.stderr.log"
    status_path = campaign_dir / "campaign_status.json"
    environment = os.environ.copy()
    environment["R3DDIFF_CAMPAIGN_DEADLINE_UNIX"] = str(deadline)
    with open(stdout_path, "a", encoding="utf-8") as stdout, open(
        stderr_path, "a", encoding="utf-8"
    ) as stderr:
        process = subprocess.Popen(
            command,
            cwd=str(REPO_ROOT),
            env=environment,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        last_size_scan = 0.0
        campaign_bytes = 0
        while process.poll() is None:
            now = time.time()
            if now - last_size_scan >= 300.0:
                campaign_bytes = directory_bytes(campaign_dir)
                last_size_scan = now
            payload = {
                "status": "running",
                "dataset": dataset,
                "stage": stage,
                "child_pid": process.pid,
                "command": command,
                "run_dir": str(run_dir),
                "progress": child_progress(run_dir, stage),
                "campaign_bytes_last_scan": campaign_bytes,
                "campaign_bytes_scanned_at_unix": last_size_scan,
                "deadline_unix": deadline,
                "monitor": "disabled_by_explicit_user_instruction_for_this_server",
                "test_accessed": stage == "frozen_test",
            }
            atomic_json(status_path, payload)
            if now >= deadline:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=30)
                raise RuntimeError("campaign deadline reached")
            time.sleep(10)
        if process.returncode != 0:
            raise RuntimeError(f"{dataset} {stage} failed with exit {process.returncode}")


def prepare_manifest(args, campaign_dir, now=None):
    now = time.time() if now is None else float(now)
    manifest_path = Path(campaign_dir) / "campaign_manifest.json"
    expected = {
        "datasets": list(DATASETS),
        "seed": 2021,
        "seq_len": 336,
        "pred_len": 192,
        "samples": 100,
        "max_hours": args.max_hours,
        "max_bytes": int(args.max_gib * 2**30),
        "min_free_gib": args.min_free_gib,
        "test_access_authorized": True,
        "cpu_fallback": False,
        "monitor": "disabled_by_explicit_user_instruction_for_this_server",
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise RuntimeError(f"campaign resume manifest mismatch: {key}")
        deadline = float(manifest["deadline_unix"])
        if now >= deadline:
            raise RuntimeError("campaign deadline reached before resume")
        manifest.update({
            "status": "authorized_campaign_manifest",
            "numerical_guard": NUMERICAL_GUARD,
            "resume_count": int(manifest.get("resume_count", 0)) + 1,
            "resumed_at_unix": now,
        })
    else:
        deadline = now + args.max_hours * 3600.0
        manifest = {
            **expected,
            "status": "authorized_campaign_manifest",
            "numerical_guard": NUMERICAL_GUARD,
            "deadline_unix": deadline,
            "resume_count": 0,
        }
    atomic_json(manifest_path, manifest)
    return manifest, deadline


def launch(args):
    if not args.confirm_four_dataset_long_run:
        raise RuntimeError("campaign requires --confirm-four-dataset-long-run")
    if not args.confirm_test_access:
        raise RuntimeError("campaign requires --confirm-test-access")
    if not args.confirm_raw_100_samples:
        raise RuntimeError("campaign requires --confirm-raw-100-samples")
    if not args.confirm_monitor_exception:
        raise RuntimeError("campaign requires --confirm-monitor-exception")
    campaign_dir = Path(args.campaign_dir).resolve()
    campaign_dir.mkdir(parents=True, exist_ok=True)
    selected_datasets = datasets_from_start(args.start_dataset)
    for dataset in DATASETS[:DATASETS.index(args.start_dataset)]:
        validate_completed_dataset(campaign_dir, dataset)
    manifest, deadline = prepare_manifest(args, campaign_dir)
    try:
        for dataset in selected_datasets:
            run_dir = campaign_dir / dataset / "seed_2021"
            for stage, command in stage_commands(args, dataset, run_dir):
                if directory_bytes(campaign_dir) > int(args.max_gib * 2**30):
                    raise RuntimeError("campaign disk byte limit reached")
                run_stage(args, campaign_dir, dataset, stage, command, deadline)
        result = {
            **manifest,
            "status": "four_dataset_frozen_test_complete",
            "resume_start_dataset": args.start_dataset,
            "completed_at_unix": time.time(),
            "campaign_bytes": directory_bytes(campaign_dir),
        }
        atomic_json(campaign_dir / "campaign_status.json", result)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return result
    except Exception as exc:
        failure = {
            **manifest,
            "status": "failed_closed",
            "failed_at_unix": time.time(),
            "error": str(exc),
            "campaign_bytes": directory_bytes(campaign_dir),
        }
        atomic_json(campaign_dir / "campaign_status.json", failure)
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", required=True)
    parser.add_argument("--tedm-root", default="/home/epoc/coding/TEDM")
    parser.add_argument("--data-root", default="/home/epoc/coding/dataset")
    parser.add_argument("--max-hours", type=float, default=96.0)
    parser.add_argument("--max-gib", type=float, default=550.0)
    parser.add_argument("--min-free-gib", type=float, default=250.0)
    parser.add_argument("--start-dataset", choices=DATASETS, default=DATASETS[0])
    parser.add_argument("--confirm-four-dataset-long-run", action="store_true")
    parser.add_argument("--confirm-test-access", action="store_true")
    parser.add_argument("--confirm-raw-100-samples", action="store_true")
    parser.add_argument("--confirm-monitor-exception", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    launch(args)


if __name__ == "__main__":
    main()
