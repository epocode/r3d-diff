"""Generate resumable validation-only R3D samples from compact shards.

This entry point deliberately has no test split, memory archive, or fallback
device argument.  It consumes the immutable compact validation cache produced
for standard-benchmark training and writes one atomic sample part per query
chunk.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import tempfile
import time
from argparse import Namespace
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.r3ddiff_compact_cache import CompactShardDataset, validate_cache
from tools.train_r3ddiff_standard import (
    build_model,
    canonical_model_state,
    prepare_training_batch,
    set_deterministic_seed,
    state_dict_sha256,
    validate_four_cuda_devices,
)


SCHEMA = "r3ddiff_compact_validation_samples_v1"
SEED_MODE = "indexed_common_random_numbers_v1"
_TEST_TOKEN = re.compile(r"(^|[._/\\-])test([._/\\-]|$)", re.IGNORECASE)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def json_identity(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def reject_test_path(value, label):
    text = str(value)
    if _TEST_TOKEN.search(text.replace(os.sep, "/")):
        raise ValueError("{} contains a forbidden test token".format(label))


def fsync_directory(path):
    descriptor = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_npz(path, arrays, *, compressed=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".tmp.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        writer = np.savez_compressed if compressed else np.savez
        writer(temporary, **arrays)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


class AtomicPartWriter:
    """Optionally overlap durable sample-part writes with GPU sampling.

    A single worker preserves commit order and bounds the extra host-memory
    footprint to one pending part.  Validation runs in the worker after the
    atomic rename, so a completed future has exactly the same durability and
    integrity guarantees as the historical synchronous path.
    """

    def __init__(self, *, asynchronous=False, compressed=True):
        self.asynchronous = bool(asynchronous)
        self.compressed = bool(compressed)
        self.executor = ThreadPoolExecutor(max_workers=1) if self.asynchronous else None
        self.pending = None

    def _write(self, path, arrays, validator):
        atomic_npz(path, arrays, compressed=self.compressed)
        validator()
        return file_sha256(path)

    def submit(self, path, arrays, validator):
        completed = self.finish_pending()
        if self.executor is None:
            return self._write(path, arrays, validator), completed
        self.pending = self.executor.submit(self._write, path, arrays, validator)
        return None, completed

    def finish_pending(self):
        if self.pending is None:
            return None
        digest = self.pending.result()
        self.pending = None
        return digest

    def close(self):
        try:
            return self.finish_pending()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)


def indexed_seed(base_seed, part_index):
    # Power is intentionally absent: all power candidates receive common RNG.
    payload = "{}:val:{}".format(int(base_seed), int(part_index)).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


def load_checkpoint(
    path,
    expected_sha256,
    expected_model_sha256,
    cache_identity,
    device,
    *,
    expected_prior_mode="similarity",
    expected_shrink_alpha=0.5,
    expected_joint_uncert_weight=1.0,
):
    if file_sha256(path) != expected_sha256:
        raise RuntimeError("checkpoint SHA256 mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    required = {"args", "model", "model_sha256", "manifest_identity", "checkpoint_kind"}
    if not required.issubset(checkpoint):
        raise RuntimeError("checkpoint schema is incomplete")
    if checkpoint["checkpoint_kind"] != "best":
        raise RuntimeError("only the canonical best checkpoint is accepted")
    if checkpoint["model_sha256"] != expected_model_sha256:
        raise RuntimeError("checkpoint canonical model identity mismatch")
    args = Namespace(**checkpoint["args"])
    if int(args.seed) != 2021 or int(args.cache_seed) != 2021:
        raise RuntimeError("checkpoint seed identity differs from 2021/2021")
    observed_variant = (
        str(args.prior_mode),
        float(args.shrink_alpha),
        float(args.joint_uncert_weight),
    )
    expected_variant = (
        str(expected_prior_mode),
        float(expected_shrink_alpha),
        float(expected_joint_uncert_weight),
    )
    if observed_variant != expected_variant:
        raise RuntimeError(
            "checkpoint model variant differs: observed={} expected={}".format(
                observed_variant, expected_variant
            )
        )
    model = build_model(args, int(args.pred_len), int(args.channels))
    model.load_state_dict(checkpoint["model"])
    if state_dict_sha256(canonical_model_state(model)) != expected_model_sha256:
        raise RuntimeError("loaded model state identity mismatch")
    model = model.to(device)
    model.denoiser = torch.nn.DataParallel(model.denoiser, device_ids=[0, 1, 2, 3], output_device=0)
    model.eval()
    return model, args, checkpoint


def expected_part_shape(rows, num_samples, pred_len, channels):
    return (int(rows), int(num_samples), int(pred_len), int(channels))


def validate_part(path, manifest_identity, part_index, expected_query_indices, shape, power):
    try:
        with np.load(path, allow_pickle=False) as loaded:
            required = {
                "samples", "target", "mu", "prior_y", "query_indices", "split_name",
                "part_index", "rng_seed_mode", "sample_manifest_identity", "uncert_noise_power",
            }
            if set(loaded.files) != required:
                raise RuntimeError("sample part fields differ")
            if tuple(loaded["samples"].shape) != tuple(shape):
                raise RuntimeError("sample part shape differs")
            if tuple(loaded["target"].shape) != shape[:1] + shape[2:]:
                raise RuntimeError("target shape differs")
            if tuple(loaded["mu"].shape) != shape[:1] + shape[2:]:
                raise RuntimeError("mu shape differs")
            if tuple(loaded["prior_y"].shape) != shape[:1] + shape[2:]:
                raise RuntimeError("prior shape differs")
            if not np.array_equal(loaded["query_indices"], expected_query_indices):
                raise RuntimeError("query order differs")
            scalar = lambda key: loaded[key].item()
            if scalar("split_name") != "val" or int(scalar("part_index")) != int(part_index):
                raise RuntimeError("sample part role/index differs")
            if scalar("rng_seed_mode") != SEED_MODE:
                raise RuntimeError("sample part RNG mode differs")
            if scalar("sample_manifest_identity") != manifest_identity:
                raise RuntimeError("sample part manifest identity differs")
            if float(scalar("uncert_noise_power")) != float(power):
                raise RuntimeError("sample part power differs")
            for key in ("samples", "target", "mu", "prior_y"):
                if loaded[key].dtype != np.float32 or not np.isfinite(loaded[key]).all():
                    raise RuntimeError("sample part {} is invalid".format(key))
    except (OSError, ValueError, EOFError) as exc:
        raise RuntimeError("cannot validate sample part {}: {}".format(path, exc)) from exc


def parse_args():
    parser = argparse.ArgumentParser(description="Sample R3D validation only from an immutable compact cache.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--expected_checkpoint_sha256", required=True)
    parser.add_argument("--expected_model_sha256", required=True)
    parser.add_argument("--expected_cache_identity", required=True)
    parser.add_argument("--expected_cache_manifest_sha256", required=True)
    parser.add_argument("--protocol_sha256", required=True)
    parser.add_argument("--expected_prior_mode", choices=["similarity", "zero"], default="similarity")
    parser.add_argument("--expected_shrink_alpha", type=float, default=0.5)
    parser.add_argument("--expected_joint_uncert_weight", type=float, default=1.0)
    parser.add_argument("--dataset", choices=["Traffic", "Weather"], default="Traffic")
    parser.add_argument(
        "--evidence_class",
        default="single_seed_diagnostic_validation_only",
    )
    parser.add_argument("--uncert_noise_power", type=float, required=True, choices=[0.5, 1.0, 2.0])
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument("--query_chunk_size", type=int, default=4)
    parser.add_argument("--async_part_writes", action="store_true")
    parser.add_argument("--uncompressed_parts", action="store_true")
    parser.add_argument("--max_queries", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2021)
    return parser.parse_args()


def main():
    args = parse_args()
    for label in ("checkpoint", "cache_dir", "output_dir"):
        reject_test_path(getattr(args, label), label)
    if args.num_samples <= 0 or args.sample_steps <= 0 or args.query_chunk_size <= 0 or args.max_queries < 0:
        raise ValueError("sample/count/chunk arguments are invalid")
    if args.seed != 2021:
        raise ValueError("diagnostic sample seed is frozen to 2021")
    validate_four_cuda_devices([0, 1, 2, 3])
    device = torch.device("cuda:0")

    cache_path = Path(args.cache_dir)
    if file_sha256(cache_path / "manifest.json") != args.expected_cache_manifest_sha256:
        raise RuntimeError("cache manifest SHA256 mismatch")
    manifest = validate_cache(cache_path, expected_identity=args.expected_cache_identity)
    if manifest.get("state") != "complete" or manifest.get("test_loaded") != 0:
        raise RuntimeError("cache is not complete and test-free")
    dataset = CompactShardDataset(cache_path, "val", args.expected_cache_identity, verified_manifest=manifest)
    total_queries = len(dataset) if args.max_queries == 0 else min(len(dataset), args.max_queries)
    expected_parts = int(math.ceil(total_queries / args.query_chunk_size))

    model, train_args, checkpoint = load_checkpoint(
        args.checkpoint,
        args.expected_checkpoint_sha256,
        args.expected_model_sha256,
        args.expected_cache_identity,
        device,
        expected_prior_mode=args.expected_prior_mode,
        expected_shrink_alpha=args.expected_shrink_alpha,
        expected_joint_uncert_weight=args.expected_joint_uncert_weight,
    )
    if str(getattr(train_args, "dataset", "")) != args.dataset:
        raise RuntimeError("checkpoint dataset differs from requested validation dataset")
    if Path(train_args.cache_dir).resolve() != cache_path.resolve():
        raise RuntimeError("checkpoint cache root differs")
    residual_mean = torch.tensor(manifest["residual_mean"], dtype=torch.float32)
    residual_std = torch.tensor(manifest["residual_std"], dtype=torch.float32).clamp_min(1e-4)

    output = Path(args.output_dir)
    part_dir = output / "sample_part_cache" / "val_sample_parts"
    manifest_value = {
        "schema": SCHEMA,
        "dataset": args.dataset,
        "evidence_class": args.evidence_class,
        "paper_level_eligible": 0,
        "test_access": "forbidden",
        "test_loaded": 0,
        "checkpoint_sha256": args.expected_checkpoint_sha256,
        "model_sha256": args.expected_model_sha256,
        "training_manifest_identity": checkpoint["manifest_identity"],
        "cache_identity": args.expected_cache_identity,
        "cache_manifest_sha256": args.expected_cache_manifest_sha256,
        "protocol_sha256": args.protocol_sha256,
        "model_variant": {
            "prior_mode": args.expected_prior_mode,
            "shrink_alpha": args.expected_shrink_alpha,
            "joint_uncert_weight": args.expected_joint_uncert_weight,
        },
        "split": "val",
        "validation_queries": total_queries,
        "expected_parts": expected_parts,
        "num_samples": args.num_samples,
        "sample_steps": args.sample_steps,
        "query_chunk_size": args.query_chunk_size,
        "part_write_mode": "async" if args.async_part_writes else "sync",
        "part_storage": "npz_stored" if args.uncompressed_parts else "npz_deflated",
        "seed": args.seed,
        "rng_seed_mode": SEED_MODE,
        "common_random_numbers_across_power": True,
        "uncert_noise_power": args.uncert_noise_power,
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
    manifest_value["identity"] = json_identity(manifest_value)
    manifest_path = output / "sample_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest_value:
            raise RuntimeError("immutable sample manifest differs")
    else:
        atomic_json(manifest_path, manifest_value)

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
            offset = part_index * args.query_chunk_size
            if offset >= total_queries:
                break
            rows = min(int(batch["query_mu"].shape[0]), total_queries - offset)
            batch = {key: value[:rows] for key, value in batch.items()}
            query_indices = batch["query_index"].cpu().numpy().astype(np.int64, copy=False)
            shape = expected_part_shape(rows, args.num_samples, int(train_args.pred_len), int(train_args.channels))
            part_path = part_dir / "part_{:05d}.npz".format(part_index)
            if part_path.exists():
                validate_part(part_path, manifest_value["identity"], part_index, query_indices, shape, args.uncert_noise_power)
                completed.append({"part_index": part_index, "rows": rows, "sha256": file_sha256(part_path)})
                continue

            mu, _residual, prior, uncertainty, _target, _weight = prepare_training_batch(
                batch, residual_mean, residual_std, train_args, device
            )
            target = (batch["query_mu"] + batch["query_residual"]).numpy().astype(np.float32)
            rng_seed = indexed_seed(args.seed, part_index)
            torch.manual_seed(rng_seed)
            torch.cuda.manual_seed_all(rng_seed)
            mu_samples = mu.repeat_interleave(args.num_samples, dim=0)
            prior_samples = prior.repeat_interleave(args.num_samples, dim=0)
            uncertainty_samples = uncertainty.repeat_interleave(args.num_samples, dim=0)
            normalized = model.sample(
                (rows * args.num_samples, int(train_args.pred_len), int(train_args.channels)),
                mu_samples,
                prior_samples,
                uncertainty_samples,
                args.sample_steps,
                0.0,
                init_mode="prior",
                start_t=30,
                x0_clip=3.0,
                base_noise_scale=1.0,
                uncert_noise_scale=1.0,
                uncert_noise_power=args.uncert_noise_power,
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
                "split_name": np.array("val"),
                "part_index": np.array(part_index, dtype=np.int64),
                "rng_seed_mode": np.array(SEED_MODE),
                "sample_manifest_identity": np.array(manifest_value["identity"]),
                "uncert_noise_power": np.array(args.uncert_noise_power, dtype=np.float64),
            }
            validator = lambda path=part_path, index=part_index, indices=query_indices.copy(), expected=shape: validate_part(
                path, manifest_value["identity"], index, indices, expected, args.uncert_noise_power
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
            elapsed = time.monotonic() - started
            print(json.dumps({"part": part_index + 1, "parts": expected_parts, "rows": offset + rows, "elapsed_seconds": elapsed}), flush=True)
    finally:
        torch.set_grad_enabled(previous_grad_state)
        final_digest = writer.close()
        if final_digest is not None and pending_metadata is not None:
            completed.append({**pending_metadata, "sha256": final_digest})

    if len(completed) != expected_parts or sum(item["rows"] for item in completed) != total_queries:
        raise RuntimeError("validation part coverage is incomplete")
    completion = {
        "schema": SCHEMA,
        "state": "complete",
        "sample_manifest_identity": manifest_value["identity"],
        "validation_queries": total_queries,
        "parts": completed,
        "test_access": "forbidden",
        "test_loaded": 0,
    }
    atomic_json(output / "completion.json", completion)
    print(json.dumps(completion, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
