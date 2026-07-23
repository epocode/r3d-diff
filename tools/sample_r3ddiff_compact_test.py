"""Generate immutable full-test samples from an exactly frozen validation selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.r3ddiff_compact_test_cache import TestCompactShardDataset, build_test_cache, file_sha256
from tools.sample_r3ddiff_compact_validation import (
    AtomicPartWriter,
    SEED_MODE,
    atomic_json,
    atomic_npz,
    json_identity,
    load_checkpoint,
    set_deterministic_seed,
    validate_four_cuda_devices,
)
from tools.train_r3ddiff_standard import prepare_training_batch


SCHEMA = "r3ddiff_compact_diagnostic_test_samples_v1"
EVIDENCE_CLASS = "single_seed_diagnostic_standard_test"


def indexed_test_seed(base_seed: int, part_index: int) -> int:
    payload = "{}:test:{}:100".format(int(base_seed), int(part_index)).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


def _selection(
    path: Path,
    expected_sha256: str,
    expected_protocol_sha256: str,
    *,
    expected_schema: str = "traffic_single_seed_diagnostic_validation_selection_v1",
    expected_selected_power: float = 2.0,
    expected_crps_scales: tuple[float, float] = (1.5, 0.25),
    expected_crps_sum_scales: tuple[float, float] = (1.5, 0.25),
    expected_dataset: str | None = None,
) -> dict:
    if file_sha256(path) != expected_sha256:
        raise RuntimeError("validation selection SHA256 mismatch")
    value = json.loads(path.read_text())
    expected_rows = {
        "crps": (*expected_crps_scales, "val_crps_sample"),
        "crps_sum": (*expected_crps_sum_scales, "val_crps_sum_quantile_d3u"),
    }
    if (
        value.get("schema") != expected_schema
        or value.get("test_loaded") != 0
        or float(value.get("selected_power", float("nan"))) != float(expected_selected_power)
        or value.get("num_samples") != 100
        or value.get("protocol_sha256") != expected_protocol_sha256
        or value.get("raw_row_retained") != {"sum_scale": 1.0, "residual_scale": 1.0}
        or (expected_dataset is not None and value.get("dataset") != expected_dataset)
    ):
        raise RuntimeError("validation selection content differs from frozen test plan")
    rows = {row["metric"]: row for row in value.get("metric_specific_calibration", [])}
    for metric, (sum_scale, residual_scale, key) in expected_rows.items():
        row = rows.get(metric, {})
        if (
            row.get("best_sum_scale") != sum_scale
            or row.get("best_residual_scale") != residual_scale
            or row.get("metric_key") != key
        ):
            raise RuntimeError("frozen {} calibration row differs".format(metric))
    return value


def validate_part(
    path: Path,
    manifest_identity: str,
    part_index: int,
    expected_query_indices: np.ndarray,
    expected_shape: tuple,
    expected_power: float = 2.0,
    seed: int = 2021,
) -> None:
    with np.load(path, allow_pickle=False) as loaded:
        required = {
            "samples", "target", "mu", "prior_y", "query_indices", "split_name",
            "part_index", "rng_seed_mode", "rng_seed", "sample_manifest_identity",
            "uncert_noise_power",
        }
        if set(loaded.files) != required:
            raise RuntimeError("test sample part fields differ")
        if tuple(loaded["samples"].shape) != expected_shape:
            raise RuntimeError("test sample part shape differs")
        target_shape = expected_shape[:1] + expected_shape[2:]
        for key in ("target", "mu", "prior_y"):
            if tuple(loaded[key].shape) != target_shape:
                raise RuntimeError("test sample part {} shape differs".format(key))
        if not np.array_equal(loaded["query_indices"], expected_query_indices):
            raise RuntimeError("test query order differs")
        scalar = lambda key: loaded[key].item()
        if scalar("split_name") != "test" or int(scalar("part_index")) != int(part_index):
            raise RuntimeError("test sample part role/index differs")
        if scalar("rng_seed_mode") != SEED_MODE or int(scalar("rng_seed")) != indexed_test_seed(seed, part_index):
            raise RuntimeError("test sample part RNG identity differs")
        if scalar("sample_manifest_identity") != manifest_identity:
            raise RuntimeError("test sample manifest identity differs")
        if float(scalar("uncert_noise_power")) != float(expected_power):
            raise RuntimeError("test sample power differs")
        for key in ("samples", "target", "mu", "prior_y"):
            if loaded[key].dtype != np.float32 or not np.isfinite(loaded[key]).all():
                raise RuntimeError("test sample part {} is invalid".format(key))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen, confirmation-gated full-test sampler.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--training_cache_dir", required=True)
    parser.add_argument("--memory_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--validation_selection", required=True)
    parser.add_argument("--expected_checkpoint_sha256", required=True)
    parser.add_argument("--expected_model_sha256", required=True)
    parser.add_argument("--expected_prior_mode", choices=["similarity", "zero"], default="similarity")
    parser.add_argument("--expected_shrink_alpha", type=float, default=0.5)
    parser.add_argument("--expected_joint_uncert_weight", type=float, default=1.0)
    parser.add_argument("--expected_training_cache_identity", required=True)
    parser.add_argument("--expected_training_cache_manifest_sha256", required=True)
    parser.add_argument("--expected_train_sha256", required=True)
    parser.add_argument("--expected_train_size", type=int, required=True)
    parser.add_argument("--expected_test_size", type=int, required=True)
    parser.add_argument("--expected_train_zip_identity", required=True)
    parser.add_argument("--expected_test_zip_identity", required=True)
    parser.add_argument("--expected_validation_selection_sha256", required=True)
    parser.add_argument("--expected_validation_protocol_sha256", required=True)
    parser.add_argument("--test_protocol_sha256", required=True)
    parser.add_argument("--expected_test_queries", type=int, default=3317)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument("--query_chunk_size", type=int, default=4)
    parser.add_argument("--async_part_writes", action="store_true")
    parser.add_argument("--uncompressed_parts", action="store_true")
    parser.add_argument("--test_cache_shard_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--dataset", default="Traffic")
    parser.add_argument("--sample_schema", default=SCHEMA)
    parser.add_argument("--evidence_class", default=EVIDENCE_CLASS)
    parser.add_argument(
        "--selection_schema",
        default="traffic_single_seed_diagnostic_validation_selection_v1",
    )
    parser.add_argument("--selected_power", type=float, default=2.0)
    parser.add_argument("--crps_sum_scale", type=float, default=1.5)
    parser.add_argument("--crps_residual_scale", type=float, default=0.25)
    parser.add_argument("--crps_sum_metric_sum_scale", type=float, default=1.5)
    parser.add_argument("--crps_sum_metric_residual_scale", type=float, default=0.25)
    parser.add_argument("--historically_test_exposed", type=int, choices=[0, 1], default=1)
    parser.add_argument("--prospective_untouched", type=int, choices=[0, 1], default=0)
    parser.add_argument("--paper_level_eligible", type=int, choices=[0, 1], default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (
        args.expected_test_queries <= 0
        or args.num_samples != 100
        or args.sample_steps != 20
        or args.query_chunk_size != 4
        or args.test_cache_shard_size != 128
        or args.seed != 2021
    ):
        raise ValueError("test sampling dimensions/configuration are frozen")
    validate_four_cuda_devices([0, 1, 2, 3])
    selection = _selection(
        Path(args.validation_selection),
        args.expected_validation_selection_sha256,
        args.expected_validation_protocol_sha256,
        expected_schema=args.selection_schema,
        expected_selected_power=args.selected_power,
        expected_crps_scales=(args.crps_sum_scale, args.crps_residual_scale),
        expected_crps_sum_scales=(
            args.crps_sum_metric_sum_scale,
            args.crps_sum_metric_residual_scale,
        ),
        expected_dataset=args.dataset,
    )
    output = Path(args.output_dir)
    test_cache_dir = output / "compact_test_cache"
    training_manifest_path = Path(args.training_cache_dir) / "manifest.json"
    test_cache_manifest = build_test_cache(
        train_archive=Path(args.memory_dir) / "train.npz",
        test_archive=Path(args.memory_dir) / "test.npz",
        training_cache_manifest=training_manifest_path,
        cache_dir=test_cache_dir,
        expected_train_size=args.expected_train_size,
        expected_test_size=args.expected_test_size,
        expected_train_sha256=args.expected_train_sha256,
        expected_train_zip_identity=args.expected_train_zip_identity,
        expected_test_zip_identity=args.expected_test_zip_identity,
        expected_training_cache_manifest_sha256=args.expected_training_cache_manifest_sha256,
        expected_training_cache_identity=args.expected_training_cache_identity,
        expected_test_queries=args.expected_test_queries,
        protocol_sha256=args.test_protocol_sha256,
        validation_selection_sha256=args.expected_validation_selection_sha256,
        shard_size=args.test_cache_shard_size,
    )
    dataset = TestCompactShardDataset(test_cache_dir, test_cache_manifest)
    if len(dataset) != args.expected_test_queries:
        raise RuntimeError("compact test coverage differs")
    device = torch.device("cuda:0")
    model, train_args, checkpoint = load_checkpoint(
        args.checkpoint,
        args.expected_checkpoint_sha256,
        args.expected_model_sha256,
        args.expected_training_cache_identity,
        device,
        expected_prior_mode=args.expected_prior_mode,
        expected_shrink_alpha=args.expected_shrink_alpha,
        expected_joint_uncert_weight=args.expected_joint_uncert_weight,
    )
    if Path(train_args.memory_dir).resolve() != Path(args.memory_dir).resolve():
        raise RuntimeError("checkpoint memory root differs")
    normalization = test_cache_manifest["immutable"]["normalization"]
    residual_mean = torch.tensor(normalization["residual_mean"], dtype=torch.float32)
    residual_std = torch.tensor(normalization["residual_std"], dtype=torch.float32).clamp_min(1e-4)
    expected_parts = int(math.ceil(len(dataset) / args.query_chunk_size))
    sample_manifest = {
        "schema": args.sample_schema,
        "dataset": args.dataset,
        "evidence_class": args.evidence_class,
        "historically_test_exposed": args.historically_test_exposed,
        "prospective_untouched": args.prospective_untouched,
        "paper_level_eligible": args.paper_level_eligible,
        "test_loaded": 1,
        "checkpoint_sha256": args.expected_checkpoint_sha256,
        "model_sha256": args.expected_model_sha256,
        "model_variant": {
            "prior_mode": args.expected_prior_mode,
            "shrink_alpha": args.expected_shrink_alpha,
            "joint_uncert_weight": args.expected_joint_uncert_weight,
        },
        "training_manifest_identity": checkpoint["manifest_identity"],
        "training_cache_identity": args.expected_training_cache_identity,
        "training_cache_manifest_sha256": args.expected_training_cache_manifest_sha256,
        "test_cache_identity": test_cache_manifest["identity"],
        "test_archive_sha256": test_cache_manifest["immutable"]["archives"]["test"]["sha256"],
        "test_protocol_sha256": args.test_protocol_sha256,
        "validation_selection_sha256": args.expected_validation_selection_sha256,
        "validation_selection_identity": json_identity(selection),
        "split": "test",
        "test_queries": len(dataset),
        "expected_parts": expected_parts,
        "num_samples": args.num_samples,
        "sample_steps": args.sample_steps,
        "query_chunk_size": args.query_chunk_size,
        "part_write_mode": "async" if args.async_part_writes else "sync",
        "part_storage": "npz_stored" if args.uncompressed_parts else "npz_deflated",
        "seed": args.seed,
        "rng_seed_mode": SEED_MODE,
        "uncert_noise_power": args.selected_power,
        "sampling": {
            "eta": 0.0,
            "init_mode": "prior",
            "start_t": 30,
            "x0_clip": 3.0,
            "base_noise_scale": 1.0,
            "uncert_noise_scale": 1.0,
            "common_noise_sample": 0.0,
            "center_samples": "prior",
        },
    }
    sample_manifest["identity"] = json_identity(sample_manifest)
    manifest_path = output / "sample_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != sample_manifest:
            raise RuntimeError("immutable test sample manifest differs")
    else:
        atomic_json(manifest_path, sample_manifest)

    part_dir = output / "sample_part_cache" / "test_sample_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=args.query_chunk_size, shuffle=False, num_workers=0, pin_memory=True)
    mean = residual_mean.to(device).reshape(1, 1, -1)
    std = residual_std.to(device).reshape(1, 1, -1)
    completed = []
    started = time.monotonic()
    set_deterministic_seed(args.seed)
    writer = AtomicPartWriter(
        asynchronous=args.async_part_writes,
        compressed=not args.uncompressed_parts,
    )
    pending_metadata = None
    previous_grad_state = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        for part_index, batch in enumerate(loader):
            rows = int(batch["query_mu"].shape[0])
            query_indices = batch["query_index"].cpu().numpy().astype(np.int64, copy=False)
            expected_shape = (rows, args.num_samples, int(train_args.pred_len), int(train_args.channels))
            part_path = part_dir / "part_{:05d}.npz".format(part_index)
            if part_path.exists():
                validate_part(
                    part_path,
                    sample_manifest["identity"],
                    part_index,
                    query_indices,
                    expected_shape,
                    args.selected_power,
                    args.seed,
                )
                completed.append({"part_index": part_index, "rows": rows, "sha256": file_sha256(part_path)})
                continue
            mu, _residual, prior, uncertainty, _target, _weight = prepare_training_batch(
                batch, residual_mean, residual_std, train_args, device
            )
            target = (batch["query_mu"] + batch["query_residual"]).numpy().astype(np.float32)
            rng_seed = indexed_test_seed(args.seed, part_index)
            torch.manual_seed(rng_seed)
            torch.cuda.manual_seed_all(rng_seed)
            normalized = model.sample(
                (rows * args.num_samples, int(train_args.pred_len), int(train_args.channels)),
                mu.repeat_interleave(args.num_samples, dim=0),
                prior.repeat_interleave(args.num_samples, dim=0),
                uncertainty.repeat_interleave(args.num_samples, dim=0),
                args.sample_steps,
                0.0,
                init_mode="prior",
                start_t=30,
                x0_clip=3.0,
                base_noise_scale=1.0,
                uncert_noise_scale=1.0,
                uncert_noise_power=args.selected_power,
                common_noise_sample=0.0,
            ).reshape(rows, args.num_samples, int(train_args.pred_len), int(train_args.channels))
            prior_residual = prior * std + mean
            residual_samples = normalized * std + mean
            residual_samples = residual_samples - residual_samples.mean(dim=1, keepdim=True) + prior_residual[:, None]
            arrays = {
                "samples": (mu[:, None] + residual_samples).cpu().numpy().astype(np.float32),
                "target": target,
                "mu": mu.cpu().numpy().astype(np.float32),
                "prior_y": (mu + prior_residual).cpu().numpy().astype(np.float32),
                "query_indices": query_indices,
                "split_name": np.array("test"),
                "part_index": np.array(part_index, dtype=np.int64),
                "rng_seed_mode": np.array(SEED_MODE),
                "rng_seed": np.array(rng_seed, dtype=np.int64),
                "sample_manifest_identity": np.array(sample_manifest["identity"]),
                "uncert_noise_power": np.array(args.selected_power, dtype=np.float64),
            }
            validator = lambda path=part_path, index=part_index, indices=query_indices.copy(), shape=expected_shape: validate_part(
                path,
                sample_manifest["identity"],
                index,
                indices,
                shape,
                args.selected_power,
                args.seed,
            )
            digest, prior_digest = writer.submit(part_path, arrays, validator)
            if prior_digest is not None:
                if pending_metadata is None:
                    raise RuntimeError("completed asynchronous part lacks metadata")
                completed.append({**pending_metadata, "sha256": prior_digest})
                pending_metadata = None
            metadata = {"part_index": part_index, "rows": rows}
            if digest is None:
                pending_metadata = metadata
            else:
                completed.append({**metadata, "sha256": digest})
            print(json.dumps({
                "part": part_index + 1,
                "parts": expected_parts,
                "rows": int(query_indices[-1]) + 1,
                "elapsed_seconds": time.monotonic() - started,
            }), flush=True)
    finally:
        torch.set_grad_enabled(previous_grad_state)
        final_digest = writer.close()
        if final_digest is not None and pending_metadata is not None:
            completed.append({**pending_metadata, "sha256": final_digest})
    if len(completed) != expected_parts or sum(x["rows"] for x in completed) != len(dataset):
        raise RuntimeError("test sample coverage is incomplete")
    completion = {
        "schema": args.sample_schema,
        "state": "complete",
        "sample_manifest_identity": sample_manifest["identity"],
        "test_cache_identity": test_cache_manifest["identity"],
        "test_queries": len(dataset),
        "num_samples": args.num_samples,
        "parts": completed,
        "validation_reselection": 0,
        "test_loaded": 1,
        "evidence_class": args.evidence_class,
        "paper_level_eligible": args.paper_level_eligible,
    }
    atomic_json(output / "completion.json", completion)
    print(json.dumps(completion, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
