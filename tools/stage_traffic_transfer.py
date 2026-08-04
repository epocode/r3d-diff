#!/usr/bin/env python3
"""Stage the completed Traffic reproduction artifacts as split tar.zst volumes."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = REPO_ROOT / "r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z"
TEDM_TRAFFIC = CAMPAIGN / "Traffic"
TEDM_RUN = TEDM_TRAFFIC / "seed_2021"
EXTERNAL_PARTS = Path(
    "/mnt/e/r3ddiff_artifacts/tedm_matched_336_192/"
    "campaign_20260801T055500Z/Traffic/seed_2021/raw_test_parts"
)
TRAFFIC_CSV = Path("/home/epoc/coding/dataset/traffic/traffic.csv")
SOURCES = {
    "SimDiff": REPO_ROOT / "r3ddiff_analysis/simdiff_matched_336_192/Traffic",
    "RAFT": REPO_ROOT / (
        "r3ddiff_analysis/raft_matched_336_192/"
        "campaign_20260731T181812Z/Traffic"
    ),
    "SARAF": REPO_ROOT / (
        "r3ddiff_analysis/saraf_matched_336_192/"
        "campaign_20260801T011132Z/Traffic"
    ),
}
EXPECTED_PARTS = 3317
EXPECTED_LINKS = 2316
EXPECTED_PHYSICAL = 1001
ARCHIVE_BASE = "r3ddiff_Traffic_336_192_seed2021.tar.zst"


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_sources():
    required = [TRAFFIC_CSV, TEDM_TRAFFIC, EXTERNAL_PARTS, *SOURCES.values()]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"missing Traffic transfer sources: {missing}")
    links = sum(path.is_symlink() for path in EXTERNAL_PARTS.glob("part_*.npz"))
    physical = sum(path.is_file() and not path.is_symlink() for path in EXTERNAL_PARTS.glob("part_*.npz"))
    names = sorted(path.name for path in EXTERNAL_PARTS.glob("part_*.npz"))
    expected = [f"part_{index:05d}.npz" for index in range(EXPECTED_PARTS)]
    if names != expected or links != EXPECTED_LINKS or physical != EXPECTED_PHYSICAL:
        raise RuntimeError(
            f"Traffic external view mismatch: parts={len(names)} links={links} physical={physical}"
        )
    result = json.loads((TEDM_RUN / "raw_test_result.json").read_text(encoding="utf-8"))
    if not (
        result.get("status") == "raw_test_complete"
        and result.get("queries") == EXPECTED_PARTS
        and result.get("samples") == 100
        and Path(result.get("parts_dir", "")).resolve() == EXTERNAL_PARTS.resolve()
    ):
        raise RuntimeError("Traffic TEDM result is not the completed external-storage result")
    return result


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source)


def build_staging_tree(stage_root):
    stage_root = Path(stage_root).resolve()
    if stage_root != Path("/tmp/r3ddiff_traffic_transfer_20260804"):
        raise RuntimeError("refusing unexpected staging path")
    if stage_root.exists():
        shutil.rmtree(stage_root)
    traffic = stage_root / "Traffic"
    link(TRAFFIC_CSV, traffic / "dataset/traffic.csv")
    for name, source in SOURCES.items():
        link(source, traffic / "artifacts" / name)

    tedm_stage = traffic / "artifacts/TEDM"
    tedm_stage.mkdir(parents=True)
    campaign_metadata = tedm_stage / "campaign_metadata"
    campaign_metadata.mkdir()
    for child in sorted(CAMPAIGN.iterdir()):
        if child.is_file() or child.is_symlink():
            link(child, campaign_metadata / child.name)
    for child in sorted(TEDM_TRAFFIC.iterdir()):
        if child.name == "seed_2021":
            continue
        link(child, tedm_stage / child.name)
    tedm_run_stage = tedm_stage / "seed_2021"
    tedm_run_stage.mkdir()
    for child in sorted(TEDM_RUN.iterdir()):
        if child.name == "raw_test_parts":
            continue
        link(child, tedm_run_stage / child.name)
    link(EXTERNAL_PARTS, tedm_run_stage / "raw_test_parts")

    failure = traffic / "artifacts/TEDM/failure_evidence/zero_byte_canonical_test_parts"
    failure.mkdir(parents=True)
    for index in range(2316, 2319):
        source = TEDM_RUN / "raw_test_parts" / f"part_{index:05d}.npz"
        if not source.exists() or source.stat().st_size != 0:
            raise RuntimeError(f"missing expected zero-byte failure evidence: {source}")
        link(source, failure / source.name)
    return traffic


def atomic_probe(output_dir):
    source = output_dir / ".atomic_probe.tmp"
    target = output_dir / ".atomic_probe.ok"
    source.write_bytes(b"r3ddiff-traffic-transfer\n")
    os.replace(source, target)
    if target.read_bytes() != b"r3ddiff-traffic-transfer\n":
        raise RuntimeError("F-drive atomic rename probe content mismatch")
    target.unlink()


def free_bytes(path):
    stats = os.statvfs(path)
    return stats.f_bavail * stats.f_frsize


def package(args):
    result = require_sources()
    stage_root = Path("/tmp/r3ddiff_traffic_transfer_20260804")
    traffic = build_staging_tree(stage_root)
    if args.prepare_only:
        return {"status": "prepared_only", "stage_root": str(stage_root), "traffic_root": str(traffic)}

    output_dir = Path(args.output_root).resolve() / "Traffic"
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_probe(output_dir)
    available = free_bytes(output_dir)
    if available < int(args.minimum_free_gib * 2**30):
        raise RuntimeError(
            f"insufficient F-drive space: {available} bytes < {args.minimum_free_gib} GiB"
        )
    final_prefix = output_dir / f"{ARCHIVE_BASE}.part-"
    partial_prefix = output_dir / f".{ARCHIVE_BASE}.partial.part-"
    collisions = list(output_dir.glob(f"{ARCHIVE_BASE}.part-*")) + list(
        output_dir.glob(f".{ARCHIVE_BASE}.partial.part-*")
    )
    if collisions:
        raise RuntimeError(f"refusing to overwrite existing archive volumes: {collisions[:3]}")

    status_path = output_dir / "TRANSFER_STATUS.json"
    started = time.time()
    base_status = {
        "status": "running",
        "phase": "compressing",
        "started_at_unix": started,
        "output_dir": str(output_dir),
        "archive_base": ARCHIVE_BASE,
        "split_bytes": args.split_gib * 2**30,
        "compression": "zstd level 3, all available threads",
        "source_policy": "read_only",
        "other_datasets_staged": False,
        "tedm_test_parts": EXPECTED_PARTS,
        "tedm_checkpoint_sha256": result["checkpoint_sha256"],
    }
    atomic_json(status_path, base_status)
    tar_log = (output_dir / "tar.stderr.log").open("wb")
    zstd_log = (output_dir / "zstd.stderr.log").open("wb")
    split_log = (output_dir / "split.stderr.log").open("wb")
    try:
        tar_process = subprocess.Popen(
            ["tar", "--dereference", "--hard-dereference", "--sort=name", "--format=posix", "-C", str(stage_root), "-cf", "-", "Traffic"],
            stdout=subprocess.PIPE,
            stderr=tar_log,
        )
        zstd_process = subprocess.Popen(
            ["zstd", "-3", "-T0", "-q", "-c"],
            stdin=tar_process.stdout,
            stdout=subprocess.PIPE,
            stderr=zstd_log,
        )
        tar_process.stdout.close()
        split_process = subprocess.Popen(
            [
                "split", "--numeric-suffixes=0", "--suffix-length=2",
                f"--bytes={args.split_gib}G", "-", str(partial_prefix),
            ],
            stdin=zstd_process.stdout,
            stderr=split_log,
        )
        zstd_process.stdout.close()
        while split_process.poll() is None:
            volumes = sorted(output_dir.glob(f".{ARCHIVE_BASE}.partial.part-*"))
            written = sum(path.stat().st_size for path in volumes)
            atomic_json(status_path, {
                **base_status,
                "updated_at_unix": time.time(),
                "partial_volumes": len(volumes),
                "compressed_bytes_written": written,
                "f_drive_free_bytes": free_bytes(output_dir),
            })
            time.sleep(10)
        split_rc = split_process.wait()
        zstd_rc = zstd_process.wait()
        tar_rc = tar_process.wait()
        if (tar_rc, zstd_rc, split_rc) != (0, 0, 0):
            raise RuntimeError(f"archive pipeline failed: tar={tar_rc} zstd={zstd_rc} split={split_rc}")
    finally:
        tar_log.close()
        zstd_log.close()
        split_log.close()

    partials = sorted(output_dir.glob(f".{ARCHIVE_BASE}.partial.part-*"))
    if not partials:
        raise RuntimeError("archive pipeline produced no volumes")
    finals = []
    for partial in partials:
        suffix = partial.name.rsplit("part-", 1)[1]
        final = Path(str(final_prefix) + suffix)
        os.replace(partial, final)
        finals.append(final)

    checksums = []
    for index, volume in enumerate(finals, start=1):
        atomic_json(status_path, {
            **base_status,
            "phase": "checksumming",
            "updated_at_unix": time.time(),
            "completed_checksum_volumes": index - 1,
            "total_volumes": len(finals),
            "archive_bytes": sum(path.stat().st_size for path in finals),
            "f_drive_free_bytes": free_bytes(output_dir),
        })
        checksums.append({
            "name": volume.name,
            "bytes": volume.stat().st_size,
            "sha256": sha256(volume),
        })

    sums_path = output_dir / "SHA256SUMS"
    sums_path.write_text(
        "".join(f"{item['sha256']}  {item['name']}\n" for item in checksums),
        encoding="utf-8",
    )
    manifest = {
        "status": "traffic_transfer_complete",
        "completed_at_unix": time.time(),
        "archive_format": "tar.zst split volumes",
        "archive_base": ARCHIVE_BASE,
        "archive_bytes": sum(item["bytes"] for item in checksums),
        "volume_count": len(checksums),
        "volumes": checksums,
        "traffic_csv": str(TRAFFIC_CSV),
        "traffic_csv_sha256": sha256(TRAFFIC_CSV),
        "artifact_sources": {name: str(path) for name, path in SOURCES.items()},
        "tedm_canonical_source": str(TEDM_TRAFFIC),
        "tedm_external_test_parts": str(EXTERNAL_PARTS),
        "tedm_external_layout": {
            "logical_parts": EXPECTED_PARTS,
            "canonical_links": EXPECTED_LINKS,
            "external_physical_parts": EXPECTED_PHYSICAL,
        },
        "source_repositories_packaged": False,
        "source_identities": {
            "SimDiff": "36bc1514a9dc46d3d10f36053ff1675dc2b67ce7 (dirty; preserve separately)",
            "RAFT": "bfe2320f5d719d1e2a024330de3410b370bbb2a9 (clean)",
            "SARAF": "d3eee1b9542af29799847c2718ec7fc5ae7e07ea (clean)",
            "TEDM": "1d65888cc1ead587f738a0081a150d3c15d97b17 (clean)",
        },
        "other_datasets_staged": False,
        "f_drive_free_bytes_after": free_bytes(output_dir),
        "sha256sums_sha256": sha256(sums_path),
    }
    atomic_json(output_dir / "MANIFEST.json", manifest)
    atomic_json(status_path, {
        "status": "complete",
        "phase": "complete",
        "completed_at_unix": manifest["completed_at_unix"],
        "archive_bytes": manifest["archive_bytes"],
        "volume_count": manifest["volume_count"],
        "f_drive_free_bytes": manifest["f_drive_free_bytes_after"],
        "manifest": str(output_dir / "MANIFEST.json"),
        "sha256sums": str(sums_path),
    })
    shutil.rmtree(stage_root)
    return manifest


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="/mnt/f/r3ddiff_transfer_20260804")
    parser.add_argument("--split-gib", type=int, default=20)
    parser.add_argument("--minimum-free-gib", type=float, default=300.0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--confirm-large-transfer", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.prepare_only and not args.confirm_large_transfer:
        raise RuntimeError("large Traffic transfer requires explicit confirmation")
    result = package(args)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
