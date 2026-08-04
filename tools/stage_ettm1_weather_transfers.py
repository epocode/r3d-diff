#!/usr/bin/env python3
"""Stage complete per-dataset reproduction artifacts on a confirmed destination."""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from stage_traffic_transfer import atomic_json, free_bytes, link, sha256


REPO_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = REPO_ROOT / "r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z"
DIAGNOSTIC = REPO_ROOT / "r3ddiff_analysis/tedm_sde_ode_validation_diagnostic_2026-08-02"
SPECS = {
    "ECL": {
        "csv": Path("/home/epoc/coding/dataset/electricity/electricity.csv"),
        "csv_sha256": "7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad",
        "diagnostics": [],
    },
    "ETTm1": {
        "csv": Path("/home/epoc/coding/dataset/ETT-small/ETTm1.csv"),
        "csv_sha256": "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
        "diagnostics": ["ETTm1", "ETTm1_official_batch"],
    },
    "Weather": {
        "csv": Path("/home/epoc/coding/dataset/weather/weather.csv"),
        "csv_sha256": "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63",
        "diagnostics": [
            "Weather", "Weather_batch16_benchmark", "Weather_batch256_benchmark",
            "Weather_batched", "Weather_official_batch",
        ],
    },
}
SOURCE_COMMITS = {
    "SimDiff": "36bc1514a9dc46d3d10f36053ff1675dc2b67ce7 (dirty; preserve separately)",
    "RAFT": "bfe2320f5d719d1e2a024330de3410b370bbb2a9 (clean)",
    "SARAF": "d3eee1b9542af29799847c2718ec7fc5ae7e07ea (clean)",
    "TEDM": "1d65888cc1ead587f738a0081a150d3c15d97b17 (clean)",
}


def artifact_sources(dataset):
    return {
        "SimDiff": REPO_ROOT / f"r3ddiff_analysis/simdiff_matched_336_192/{dataset}",
        "RAFT": REPO_ROOT / (
            "r3ddiff_analysis/raft_matched_336_192/"
            f"campaign_20260731T181812Z/{dataset}"
        ),
        "SARAF": REPO_ROOT / (
            "r3ddiff_analysis/saraf_matched_336_192/"
            f"campaign_20260801T011132Z/{dataset}"
        ),
        "TEDM": CAMPAIGN / dataset,
    }


def require_sources(dataset):
    spec = SPECS[dataset]
    sources = artifact_sources(dataset)
    required = [spec["csv"], *sources.values()]
    required.extend(DIAGNOSTIC / name for name in spec["diagnostics"])
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"missing {dataset} transfer sources: {missing}")
    if sha256(spec["csv"]) != spec["csv_sha256"]:
        raise RuntimeError(f"{dataset} CSV identity mismatch")
    result_path = CAMPAIGN / dataset / "seed_2021/raw_test_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not (result.get("status") == "raw_test_complete" and result.get("samples") == 100):
        raise RuntimeError(f"{dataset} TEDM result is incomplete")
    return sources, result


def build_staging_tree(dataset):
    spec = SPECS[dataset]
    sources, result = require_sources(dataset)
    stage_root = Path(f"/tmp/r3ddiff_{dataset.lower()}_transfer_20260804")
    if stage_root.exists():
        shutil.rmtree(stage_root)
    dataset_root = stage_root / dataset
    link(spec["csv"], dataset_root / "dataset" / spec["csv"].name)
    for name, source in sources.items():
        link(source, dataset_root / "artifacts" / name)
    campaign_metadata = dataset_root / "artifacts/TEDM_campaign_metadata"
    campaign_metadata.mkdir(parents=True)
    for child in sorted(CAMPAIGN.iterdir()):
        if child.is_file() or child.is_symlink():
            link(child, campaign_metadata / child.name)
    diagnostic_root = dataset_root / "artifacts/TEDM_SDE_ODE_diagnostic"
    diagnostic_root.mkdir(parents=True)
    for name in spec["diagnostics"]:
        link(DIAGNOSTIC / name, diagnostic_root / name)
    for suffix in (".md", ".json"):
        report = Path(str(DIAGNOSTIC) + suffix)
        if report.exists():
            link(report, diagnostic_root / report.name)
    return stage_root, sources, result


def package_dataset(dataset, args):
    stage_root, sources, result = build_staging_tree(dataset)
    if args.prepare_only:
        return {"dataset": dataset, "status": "prepared_only", "stage_root": str(stage_root)}
    output_dir = Path(args.output_root).resolve() / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_base = f"r3ddiff_{dataset}_336_192_seed2021.tar.zst"
    partial_prefix = output_dir / f".{archive_base}.partial.part-"
    final_prefix = output_dir / f"{archive_base}.part-"
    collisions = list(output_dir.glob(f"{archive_base}.part-*")) + list(
        output_dir.glob(f".{archive_base}.partial.part-*")
    )
    if collisions:
        raise RuntimeError(f"refusing to overwrite {dataset} archive volumes")
    probe = output_dir / ".atomic_probe.tmp"
    probe.write_bytes(b"r3ddiff-small-transfer\n")
    probe_done = output_dir / ".atomic_probe.ok"
    os.replace(probe, probe_done)
    probe_done.unlink()
    status_path = output_dir / "TRANSFER_STATUS.json"
    base_status = {
        "status": "running",
        "phase": "compressing",
        "dataset": dataset,
        "started_at_unix": time.time(),
        "source_policy": "read_only",
        "other_datasets_staged_by_this_process": False,
        "tedm_checkpoint_sha256": result["checkpoint_sha256"],
        "destination_root": str(output_dir),
    }
    atomic_json(status_path, base_status)
    logs = {
        name: (output_dir / f"{name}.stderr.log").open("wb")
        for name in ("tar", "zstd", "split")
    }
    try:
        tar_process = subprocess.Popen(
            ["tar", "--dereference", "--hard-dereference", "--sort=name", "--format=posix", "-C", str(stage_root), "-cf", "-", dataset],
            stdout=subprocess.PIPE, stderr=logs["tar"],
        )
        zstd_process = subprocess.Popen(
            ["zstd", "-3", "-T0", "-q", "-c"], stdin=tar_process.stdout,
            stdout=subprocess.PIPE, stderr=logs["zstd"],
        )
        tar_process.stdout.close()
        split_process = subprocess.Popen(
            ["split", "--numeric-suffixes=0", "--suffix-length=2", f"--bytes={args.split_gib}G", "-", str(partial_prefix)],
            stdin=zstd_process.stdout, stderr=logs["split"],
        )
        zstd_process.stdout.close()
        while split_process.poll() is None:
            partials = sorted(output_dir.glob(f".{archive_base}.partial.part-*"))
            atomic_json(status_path, {
                **base_status,
                "updated_at_unix": time.time(),
                "partial_volumes": len(partials),
                "compressed_bytes_written": sum(path.stat().st_size for path in partials),
                "destination_free_bytes": free_bytes(output_dir),
            })
            time.sleep(10)
        return_codes = (tar_process.wait(), zstd_process.wait(), split_process.wait())
        if return_codes != (0, 0, 0):
            raise RuntimeError(f"{dataset} archive pipeline failed: {return_codes}")
    finally:
        for handle in logs.values():
            handle.close()
    partials = sorted(output_dir.glob(f".{archive_base}.partial.part-*"))
    if not partials:
        raise RuntimeError(f"{dataset} archive produced no volumes")
    volumes = []
    for partial in partials:
        suffix = partial.name.rsplit("part-", 1)[1]
        final = Path(str(final_prefix) + suffix)
        os.replace(partial, final)
        volumes.append(final)
    checksums = []
    for index, volume in enumerate(volumes):
        atomic_json(status_path, {
            **base_status,
            "phase": "checksumming",
            "completed_checksum_volumes": index,
            "total_volumes": len(volumes),
            "archive_bytes": sum(path.stat().st_size for path in volumes),
            "destination_free_bytes": free_bytes(output_dir),
        })
        checksums.append({"name": volume.name, "bytes": volume.stat().st_size, "sha256": sha256(volume)})
    sums_path = output_dir / "SHA256SUMS"
    sums_path.write_text(
        "".join(f"{item['sha256']}  {item['name']}\n" for item in checksums), encoding="utf-8"
    )
    manifest = {
        "status": f"{dataset}_transfer_complete",
        "dataset": dataset,
        "completed_at_unix": time.time(),
        "archive_format": "tar.zst split volumes",
        "archive_base": archive_base,
        "archive_bytes": sum(item["bytes"] for item in checksums),
        "volume_count": len(checksums),
        "volumes": checksums,
        "csv": str(SPECS[dataset]["csv"]),
        "csv_sha256": SPECS[dataset]["csv_sha256"],
        "artifact_sources": {name: str(path) for name, path in sources.items()},
        "source_repositories_packaged": False,
        "source_identities": SOURCE_COMMITS,
        "destination_root": str(output_dir),
        "destination_free_bytes_after": free_bytes(output_dir),
        "sha256sums_sha256": sha256(sums_path),
    }
    atomic_json(output_dir / "MANIFEST.json", manifest)
    atomic_json(status_path, {
        "status": "complete", "phase": "complete", "dataset": dataset,
        "archive_bytes": manifest["archive_bytes"], "volume_count": len(checksums),
        "destination_root": str(output_dir),
        "destination_free_bytes": manifest["destination_free_bytes_after"],
    })
    shutil.rmtree(stage_root)
    return manifest


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="/mnt/f/r3ddiff_transfer_20260804")
    parser.add_argument("--datasets", nargs="+", choices=sorted(SPECS), default=["ETTm1", "Weather"])
    parser.add_argument("--split-gib", type=int, default=10)
    parser.add_argument("--minimum-start-free-gib", type=float, default=100.0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--confirm-large-transfer", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.prepare_only and not args.confirm_large_transfer:
        raise RuntimeError("large artifact transfer requires explicit confirmation")
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if not args.prepare_only and free_bytes(output_root) < int(args.minimum_start_free_gib * 2**30):
        raise RuntimeError("insufficient initial destination space")
    results = [package_dataset(dataset, args) for dataset in args.datasets]
    print(json.dumps(results, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
