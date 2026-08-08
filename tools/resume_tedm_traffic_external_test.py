#!/usr/bin/env python3
"""Resume the frozen Traffic test with new sample parts stored externally."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "tools" / "run_tedm_matched_336_192.py"
TEDM_PYTHON = Path("/home/epoc/coding/TEDM/.venv/bin/python")
TOTAL_PARTS = 3317
SAMPLES = 100


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def physical_bytes(root):
    total = 0
    for path in Path(root).rglob("*"):
        if path.is_symlink():
            continue
        if path.is_file():
            total += path.stat().st_size
    return total


def process_start_ticks(pid):
    fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
    return int(fields[21])


def part_names(root):
    return sorted(path.name for path in Path(root).glob("part_*.npz"))


def require_contiguous_prefix(root, total=TOTAL_PARTS):
    names = part_names(root)
    expected = [f"part_{index:05d}.npz" for index in range(len(names))]
    if names != expected or len(names) > total:
        raise RuntimeError(f"non-contiguous part prefix: {root}")
    return names


def reusable_canonical_prefix(root, total=TOTAL_PARTS):
    root = Path(root)
    names = require_contiguous_prefix(root, total)
    first_empty = next(
        (index for index, name in enumerate(names) if (root / name).stat().st_size == 0),
        len(names),
    )
    invalid = names[first_empty:]
    if any((root / name).stat().st_size != 0 for name in invalid):
        raise RuntimeError("zero-byte canonical Traffic parts are not a suffix")
    return names[:first_empty], invalid


def prepare_external_parts(canonical_parts, external_parts, total=TOTAL_PARTS):
    canonical_parts = Path(canonical_parts).resolve()
    external_parts = Path(external_parts).resolve()
    canonical_names, invalid_canonical_names = reusable_canonical_prefix(canonical_parts, total)
    if not canonical_names:
        raise RuntimeError("canonical Traffic test prefix is empty")
    external_parts.mkdir(parents=True, exist_ok=True)
    for name in canonical_names:
        source = canonical_parts / name
        link = external_parts / name
        if link.is_symlink():
            if link.resolve() != source:
                raise RuntimeError(f"external link target mismatch: {link}")
        elif link.exists():
            raise RuntimeError(f"external path collides with canonical prefix: {link}")
        else:
            link.symlink_to(source)
    for name in invalid_canonical_names:
        link = external_parts / name
        source = canonical_parts / name
        if link.is_symlink() and link.resolve() == source:
            link.unlink()
        elif link.exists() or link.is_symlink():
            raise RuntimeError(f"invalid canonical suffix collides with external part: {link}")
    external_names = require_contiguous_prefix(external_parts, total)
    if len(external_names) < len(canonical_names):
        raise RuntimeError("external prefix does not cover canonical prefix")
    for index in range(len(canonical_names)):
        link = external_parts / f"part_{index:05d}.npz"
        if not link.is_symlink() or link.resolve() != canonical_parts / link.name:
            raise RuntimeError(f"canonical part is not indexed exactly once: {link}")
    return {
        "canonical_parts": str(canonical_parts),
        "external_parts": str(external_parts),
        "canonical_parts_indexed": len(canonical_names),
        "invalid_zero_byte_canonical_parts": invalid_canonical_names,
        "external_completed_parts": len(external_names),
        "first_missing_part": len(external_names),
        "total_parts": total,
    }


def terminate(process):
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)


def validate_ready(run_dir):
    freeze = load_json(run_dir / "validation_freeze.json")
    val = load_json(run_dir / "raw_val_result.json")
    if freeze.get("status") != "validation_freeze_complete":
        raise RuntimeError("Traffic validation freeze is incomplete")
    if freeze.get("raw_validation_audit_complete") is not True:
        raise RuntimeError("Traffic raw validation audit is incomplete")
    if val.get("status") != "raw_val_complete" or val.get("test_accessed") is not False:
        raise RuntimeError("Traffic raw validation result is invalid")
    if val.get("checkpoint_sha256") != freeze.get("checkpoint_sha256"):
        raise RuntimeError("Traffic validation checkpoint identity mismatch")
    return freeze


def prepare(args):
    campaign_dir = Path(args.campaign_dir).resolve()
    run_dir = campaign_dir / "Traffic" / "seed_2021"
    canonical_parts = run_dir / "raw_test_parts"
    external_parts = Path(args.external_parts_dir).resolve()
    manifest = load_json(campaign_dir / "campaign_manifest.json")
    deadline = float(manifest["deadline_unix"])
    if time.time() >= deadline:
        raise RuntimeError("campaign deadline reached before external resume")
    freeze = validate_ready(run_dir)
    layout = prepare_external_parts(canonical_parts, external_parts)
    free = os.statvfs(external_parts)
    free_bytes = free.f_bavail * free.f_frsize
    minimum_free_bytes = int(args.external_min_free_gib * 2**30)
    if free_bytes < minimum_free_bytes:
        raise RuntimeError("external disk reserve already breached")
    layout.update({
        "status": "external_parts_layout_ready",
        "checkpoint_sha256": freeze["checkpoint_sha256"],
        "external_min_free_gib": args.external_min_free_gib,
        "combined_max_gib": args.max_gib,
        "deadline_unix": deadline,
        "prepared_at_unix": time.time(),
        "existing_parts_moved": 0,
        "storage_only_change": True,
    })
    atomic_json(run_dir / "external_test_storage.json", layout)
    return campaign_dir, run_dir, external_parts, manifest, deadline, freeze, layout


def launch(args):
    campaign_dir, run_dir, external_parts, manifest, deadline, freeze, layout = prepare(args)

    command = [
        str(TEDM_PYTHON), str(RUNNER),
        "--tedm-root", args.tedm_root,
        "--data-root", args.data_root,
        "sample-split", "--dataset", "Traffic", "--split", "test",
        "--run-dir", str(run_dir),
        "--parts-dir", str(external_parts),
        "--track-chunk", "100",
        "--min-free-gib", str(args.external_min_free_gib),
        "--confirm-long-run", "--confirm-test-access", "--confirm-frozen-config",
    ]
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status_path = campaign_dir / "campaign_status.json"
    environment = os.environ.copy()
    environment["R3DDIFF_CAMPAIGN_DEADLINE_UNIX"] = str(deadline)
    with open(logs / "frozen_test_external.stdout.log", "a", encoding="utf-8") as stdout, open(
        logs / "frozen_test_external.stderr.log", "a", encoding="utf-8"
    ) as stderr:
        process = subprocess.Popen(
            command,
            cwd=str(REPO_ROOT),
            env=environment,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        atomic_json(run_dir / "external_resume_launch_record.json", {
            "status": "external_resume_launched",
            "authorization": "user_confirmed_E_drive_split_storage_resume",
            "launched_at_unix": time.time(),
            "session": args.session_name,
            "launcher_pid": os.getpid(),
            "launcher_start_ticks": process_start_ticks(os.getpid()),
            "child_pid": process.pid,
            "child_start_ticks": process_start_ticks(process.pid),
            "command": command,
            "run_dir": str(run_dir),
            "external_parts_dir": str(external_parts),
            "stdout": str(logs / "frozen_test_external.stdout.log"),
            "stderr": str(logs / "frozen_test_external.stderr.log"),
            "status_file": str(status_path),
            "completion_marker": "campaign_status.json:status=four_dataset_frozen_test_complete",
            "deadline_unix": deadline,
            "combined_max_gib": args.max_gib,
            "external_min_free_gib": args.external_min_free_gib,
            "monitor": "disabled_by_explicit_user_instruction_for_this_server",
        })
        try:
            while process.poll() is None:
                progress_path = run_dir / "test_sampling_status.json"
                progress = load_json(progress_path) if progress_path.exists() else None
                combined_bytes = physical_bytes(campaign_dir) + physical_bytes(external_parts)
                payload = {
                    "status": "running",
                    "dataset": "Traffic",
                    "stage": "frozen_test_external_storage",
                    "child_pid": process.pid,
                    "command": command,
                    "run_dir": str(run_dir),
                    "external_parts_dir": str(external_parts),
                    "progress": progress,
                    "combined_physical_bytes": combined_bytes,
                    "combined_max_bytes": int(args.max_gib * 2**30),
                    "deadline_unix": deadline,
                    "monitor": "disabled_by_explicit_user_instruction_for_this_server",
                    "test_accessed": True,
                }
                atomic_json(status_path, payload)
                if combined_bytes > int(args.max_gib * 2**30):
                    terminate(process)
                    raise RuntimeError("combined campaign disk byte limit reached")
                if time.time() >= deadline:
                    terminate(process)
                    raise RuntimeError("campaign deadline reached")
                time.sleep(10)
            if process.returncode != 0:
                raise RuntimeError(f"Traffic external frozen test failed with exit {process.returncode}")
            names = require_contiguous_prefix(external_parts)
            if len(names) != TOTAL_PARTS:
                raise RuntimeError("Traffic external test returned without full part coverage")
            result = load_json(run_dir / "raw_test_result.json")
            if not (
                result.get("status") == "raw_test_complete"
                and result.get("test_accessed") is True
                and result.get("samples") == SAMPLES
                and result.get("checkpoint_sha256") == freeze["checkpoint_sha256"]
                and Path(result.get("parts_dir", "")).resolve() == external_parts
            ):
                raise RuntimeError("Traffic external raw test result identity mismatch")
            complete = {
                **manifest,
                "status": "four_dataset_frozen_test_complete",
                "completed_at_unix": time.time(),
                "resume_storage": layout,
                "campaign_physical_bytes": physical_bytes(campaign_dir),
                "external_physical_bytes": physical_bytes(external_parts),
                "combined_physical_bytes": physical_bytes(campaign_dir) + physical_bytes(external_parts),
            }
            atomic_json(status_path, complete)
            return complete
        except Exception as exc:
            failure = {
                **manifest,
                "status": "failed_closed",
                "failed_at_unix": time.time(),
                "error": str(exc),
                "resume_storage": layout,
                "progress": (
                    load_json(run_dir / "test_sampling_status.json")
                    if (run_dir / "test_sampling_status.json").exists() else None
                ),
                "campaign_physical_bytes": physical_bytes(campaign_dir),
                "external_physical_bytes": physical_bytes(external_parts),
            }
            atomic_json(status_path, failure)
            raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", required=True)
    parser.add_argument("--external-parts-dir", required=True)
    parser.add_argument("--tedm-root", default="/home/epoc/coding/TEDM")
    parser.add_argument("--data-root", default="/home/epoc/coding/dataset")
    parser.add_argument("--max-gib", type=float, default=550.0)
    parser.add_argument("--external-min-free-gib", type=float, default=100.0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--session-name", default="tedm-traffic-external-resume")
    parser.add_argument("--confirm-external-storage-resume", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.confirm_external_storage_resume:
        raise RuntimeError("external storage resume requires explicit confirmation")
    if args.prepare_only:
        *_, result = prepare(args)
    else:
        result = launch(args)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
