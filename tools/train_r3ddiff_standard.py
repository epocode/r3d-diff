"""Test-free, resumable R3D-Diff trainer for frozen standard benchmarks.

This entry point deliberately has no test-split argument and performs no sample
generation or scoring.  Its only inputs are validated compact train/validation
shards produced by :mod:`tools.r3ddiff_compact_cache`.
"""

import argparse
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler

from tools.train_r3ddiff_v0 import (
    R3DResidualDenoiser,
    ResidualDiffusion,
    diffusion_training_loss,
)


CONTROLLED_STOP_RC = 75
TRAINER_SCHEMA_VERSION = 2
ALLOWED_AUDIT_TEST_KEYS = {"test_access", "test_loaded"}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def json_identity(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
    ).strip()


def fsync_directory(path):
    descriptor = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        fsync_directory(path.parent)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp_name, "wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        fsync_directory(path.parent)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def assert_no_forbidden_test_metrics(value, location="root"):
    if isinstance(value, dict):
        for key, item in value.items():
            text = str(key).lower()
            if text.startswith("test_") and text not in ALLOWED_AUDIT_TEST_KEYS:
                raise RuntimeError("forbidden test metric/result key at {}: {}".format(location, key))
            assert_no_forbidden_test_metrics(item, "{}.{}".format(location, key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_no_forbidden_test_metrics(item, "{}[{}]".format(location, index))


def unwrap_denoiser(model):
    denoiser = model.denoiser
    return denoiser.module if isinstance(denoiser, nn.DataParallel) else denoiser


def canonical_model_state(model):
    denoiser = model.denoiser
    if not isinstance(denoiser, nn.DataParallel):
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    state = {}
    for key, value in model.state_dict().items():
        if key.startswith("denoiser.module."):
            key = "denoiser." + key[len("denoiser.module.") :]
        state[key] = value.detach().cpu().clone()
    return state


def state_dict_sha256(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def capture_rng_state(loader_generator=None):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if loader_generator is not None:
        state["loader_generator"] = loader_generator.get_state()
    return state


def restore_rng_state(state, loader_generator=None):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda") is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if loader_generator is not None:
        loader_generator.set_state(state["loader_generator"])


def set_deterministic_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def parse_device_ids(text):
    try:
        values = [int(part) for part in str(text).split(",")]
    except ValueError as exc:
        raise ValueError("device ids must be comma-separated integers") from exc
    if not values or len(set(values)) != len(values):
        raise ValueError("device ids must be non-empty and unique")
    return values


def validate_four_cuda_devices(device_ids):
    if device_ids != [0, 1, 2, 3]:
        raise RuntimeError("logical CUDA devices are frozen to 0,1,2,3")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing CPU fallback")
    if torch.cuda.device_count() != 4:
        raise RuntimeError("expected exactly four visible CUDA devices, got {}".format(torch.cuda.device_count()))
    expected_name = "NVIDIA GeForce RTX 2080 Ti"
    for index in device_ids:
        name = torch.cuda.get_device_properties(index).name
        if name != expected_name:
            raise RuntimeError("unexpected CUDA device {}: {}".format(index, name))


def build_model(args, pred_len, channels):
    denoiser = R3DResidualDenoiser(
        pred_len=pred_len,
        channels=channels,
        hidden=args.hidden,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        common_head_scale=args.common_head_scale,
    )
    return ResidualDiffusion(
        denoiser,
        args.diffusion_steps,
        diffusion_mode=args.diffusion_mode,
        bridge_noise_scale=args.bridge_noise_scale,
        bridge_objective=args.bridge_objective,
    )


def retrieval_condition_torch(
    retrieved_residual,
    top_scores,
    prior_mode,
    softmax_temperature,
    shrink_alpha,
    prior_shrink_mode,
    prior_shrink_tau,
):
    if prior_mode == "zero":
        prior = torch.zeros_like(retrieved_residual[:, 0])
        return prior, torch.zeros_like(prior)
    if prior_mode == "mean":
        weights = torch.full_like(top_scores, 1.0 / top_scores.shape[1])
    elif prior_mode == "similarity":
        weights = torch.softmax(top_scores / max(float(softmax_temperature), 1e-6), dim=1)
    else:
        raise ValueError("unsupported safe prior_mode: {}".format(prior_mode))

    raw_prior = torch.einsum("bk,bkhc->bhc", weights, retrieved_residual)
    uncertainty = torch.einsum(
        "bk,bkhc->bhc", weights, torch.abs(retrieved_residual - raw_prior[:, None])
    )
    tau = max(float(prior_shrink_tau), 1e-6)
    if prior_shrink_mode == "global":
        reliability = torch.ones_like(raw_prior)
    elif prior_shrink_mode in {"uncertainty", "residual_consistency"}:
        reliability = torch.exp(-uncertainty.mean(dim=(1, 2), keepdim=True) / tau)
    elif prior_shrink_mode == "element_uncertainty":
        reliability = torch.exp(-uncertainty / tau)
    elif prior_shrink_mode == "similarity_entropy":
        entropy = -(weights * torch.log(weights.clamp_min(1e-12))).sum(dim=1)
        concentration = 1.0 - entropy / max(float(np.log(weights.shape[1])), 1e-6)
        reliability = concentration.clamp(0.0, 1.0)[:, None, None]
    elif prior_shrink_mode == "adaptive":
        residual_reliability = torch.exp(-uncertainty.mean(dim=(1, 2)) / tau)
        entropy = -(weights * torch.log(weights.clamp_min(1e-12))).sum(dim=1)
        concentration = (1.0 - entropy / max(float(np.log(weights.shape[1])), 1e-6)).clamp(0.0, 1.0)
        reliability = (residual_reliability * (0.25 + 0.75 * concentration))[:, None, None]
    elif prior_shrink_mode == "element_adaptive":
        element_reliability = torch.exp(-uncertainty / tau)
        entropy = -(weights * torch.log(weights.clamp_min(1e-12))).sum(dim=1)
        concentration = (1.0 - entropy / max(float(np.log(weights.shape[1])), 1e-6)).clamp(0.0, 1.0)
        reliability = element_reliability * (0.25 + 0.75 * concentration[:, None, None])
    else:
        raise ValueError("unsupported safe prior_shrink_mode: {}".format(prior_shrink_mode))
    return float(shrink_alpha) * reliability * raw_prior, uncertainty


def prepare_training_batch(batch, residual_mean, residual_std, args, device):
    mu = batch["query_mu"].to(device=device, dtype=torch.float32, non_blocking=True)
    residual = batch["query_residual"].to(device=device, dtype=torch.float32, non_blocking=True)
    retrieved = batch["retrieved_residual"].to(device=device, dtype=torch.float32, non_blocking=True)
    scores = batch["top_scores"].to(device=device, dtype=torch.float32, non_blocking=True)
    prior, uncertainty = retrieval_condition_torch(
        retrieved,
        scores,
        args.prior_mode,
        args.softmax_temperature,
        args.shrink_alpha,
        args.prior_shrink_mode,
        args.prior_shrink_tau,
    )
    mean = residual_mean.to(device).reshape(1, 1, -1)
    std = residual_std.to(device).reshape(1, 1, -1)
    residual = (residual - mean) / std
    prior = (prior - mean) / std
    uncertainty = uncertainty / std
    if args.joint_uncert_weight > 0:
        uncertainty = uncertainty + float(args.joint_uncert_weight) * uncertainty.mean(dim=-1, keepdim=True)
    consistency_target = torch.zeros_like(residual)
    consistency_weight = torch.zeros((residual.shape[0], 1, 1), device=device, dtype=residual.dtype)
    return mu, residual, prior, uncertainty, consistency_target, consistency_weight


def move_optimizer_state(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def clone_to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: clone_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_to_cpu(item) for item in value)
    return copy.deepcopy(value)


class ShardGroupedRandomSampler(Sampler):
    """Shuffle shards and rows deterministically while keeping disk reads local."""

    def __init__(self, dataset, generator):
        ranges = getattr(dataset, "shard_ranges", None)
        if ranges is None:
            ranges = ((0, len(dataset)),)
        self.ranges = tuple((int(start), int(end)) for start, end in ranges)
        if not self.ranges or self.ranges[0][0] != 0 or self.ranges[-1][1] != len(dataset):
            raise RuntimeError("dataset shard ranges do not cover the dataset")
        if any(start >= end for start, end in self.ranges):
            raise RuntimeError("dataset shard ranges must be non-empty")
        if any(left[1] != right[0] for left, right in zip(self.ranges, self.ranges[1:])):
            raise RuntimeError("dataset shard ranges must be contiguous")
        self.generator = generator

    def __len__(self):
        return sum(end - start for start, end in self.ranges)

    def __iter__(self):
        shard_order = torch.randperm(len(self.ranges), generator=self.generator).tolist()
        for ordinal in shard_order:
            start, end = self.ranges[ordinal]
            local_order = torch.randperm(end - start, generator=self.generator).tolist()
            for local_index in local_order:
                yield start + local_index


def checkpoint_payload(
    model,
    optimizer,
    epoch,
    best_val,
    best_epoch,
    patience_count,
    manifest_identity,
    loader_generator,
    args,
    checkpoint_kind,
    best_snapshot,
    history,
    total_train_batches,
    total_val_batches,
    elapsed_seconds,
):
    state = canonical_model_state(model)
    if best_snapshot is None:
        raise RuntimeError("complete best snapshot is missing")
    value = {
        "schema_version": TRAINER_SCHEMA_VERSION,
        "checkpoint_kind": checkpoint_kind,
        "manifest_identity": manifest_identity,
        "epoch": int(epoch),
        "best_val_loss": float(best_val),
        "best_epoch": int(best_epoch),
        "patience_count": int(patience_count),
        "model": state,
        "model_sha256": state_dict_sha256(state),
        "best_snapshot": clone_to_cpu(best_snapshot),
        "optimizer": clone_to_cpu(optimizer.state_dict()),
        "rng": capture_rng_state(loader_generator),
        "history": copy.deepcopy(history),
        "total_train_batches": int(total_train_batches),
        "total_val_batches": int(total_val_batches),
        "elapsed_seconds": float(elapsed_seconds),
        "args": vars(args),
        "evidence_class": "standard_benchmark_candidate_validation_only",
        "test_loaded": 0,
        "test_access": "forbidden",
        "preflight_only": int(bool(args.preflight_only)),
        "paper_level_eligible": 0,
    }
    assert_no_forbidden_test_metrics(value)
    return value


def validate_resume_checkpoint(checkpoint, manifest_identity, expected_kind=None):
    if int(checkpoint.get("schema_version", -1)) != TRAINER_SCHEMA_VERSION:
        raise RuntimeError("checkpoint schema mismatch")
    if checkpoint.get("manifest_identity") != manifest_identity:
        raise RuntimeError("checkpoint manifest identity mismatch")
    if expected_kind is not None and checkpoint.get("checkpoint_kind") != expected_kind:
        raise RuntimeError("checkpoint kind mismatch")
    if int(checkpoint.get("test_loaded", -1)) != 0 or checkpoint.get("test_access") != "forbidden":
        raise RuntimeError("checkpoint does not prove test-free selection")
    if any(key.startswith("module.") or key.startswith("denoiser.module.") for key in checkpoint["model"]):
        raise RuntimeError("checkpoint contains non-canonical DataParallel prefixes")
    actual_hash = state_dict_sha256(checkpoint["model"])
    if actual_hash != checkpoint.get("model_sha256"):
        raise RuntimeError("checkpoint model hash mismatch")
    best_snapshot = checkpoint.get("best_snapshot")
    if not isinstance(best_snapshot, dict):
        raise RuntimeError("checkpoint complete best snapshot is missing")
    best_model = best_snapshot.get("model")
    if not isinstance(best_model, dict):
        raise RuntimeError("checkpoint best model is missing")
    if any(key.startswith("module.") or key.startswith("denoiser.module.") for key in best_model):
        raise RuntimeError("checkpoint best model contains non-canonical DataParallel prefixes")
    best_hash = state_dict_sha256(best_model)
    if best_hash != best_snapshot.get("model_sha256"):
        raise RuntimeError("checkpoint best-model hash mismatch")
    if int(best_snapshot.get("epoch", -1)) != int(checkpoint.get("best_epoch", -2)):
        raise RuntimeError("checkpoint best epoch is inconsistent")
    if float(best_snapshot.get("val_loss", float("nan"))) != float(checkpoint.get("best_val_loss", float("inf"))):
        raise RuntimeError("checkpoint best validation value is inconsistent")
    if not isinstance(checkpoint.get("history"), list):
        raise RuntimeError("checkpoint history is missing")
    assert_no_forbidden_test_metrics(checkpoint)


def make_run_manifest(cache_manifest, args):
    trainer_path = Path(__file__).resolve()
    cache_source = REPO_ROOT / "tools" / "r3ddiff_compact_cache.py"
    value = {
        "schema_version": TRAINER_SCHEMA_VERSION,
        "git_head": git_head(),
        "trainer_sha256": file_sha256(trainer_path),
        "cache_code_sha256": file_sha256(cache_source),
        "cache_manifest_identity": cache_manifest["identity"],
        "allowed_splits": ["train", "val"],
        "test_access": "forbidden",
        "test_loaded": 0,
        "evidence_class": "standard_benchmark_candidate_validation_only",
        "protocol": {
            "dataset": args.dataset,
            "seq_len": int(args.seq_len),
            "pred_len": int(args.pred_len),
            "features": "M",
            "channels": int(args.channels),
            "train_rows": int(args.train_rows),
            "val_rows": int(args.val_rows),
            "top_k": int(args.top_k),
        },
        "training": {
            key: getattr(args, key)
            for key in (
                "seed",
                "cache_seed",
                "hidden",
                "layers",
                "heads",
                "dropout",
                "diffusion_steps",
                "diffusion_mode",
                "bridge_noise_scale",
                "bridge_objective",
                "prior_mode",
                "softmax_temperature",
                "shrink_alpha",
                "prior_shrink_mode",
                "prior_shrink_tau",
                "common_noise_train",
                "joint_uncert_weight",
                "common_head_scale",
                "consistency_weight",
                "x0_loss_weight",
                "low_t_loss_weight",
                "low_t_x0_weight",
                "low_t_max",
                "batch_size",
                "epochs",
                "min_epochs",
                "patience",
                "min_delta",
                "lr",
                "weight_decay",
                "grad_clip",
                "max_train_batches",
                "max_val_batches",
                "device_ids",
                "preflight_only",
            )
        },
    }
    value["manifest_identity"] = json_identity(value)
    assert_no_forbidden_test_metrics(value)
    return value


def write_or_validate_manifest(path, value):
    path = Path(path)
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != value:
            raise RuntimeError("immutable run manifest differs: {}".format(path))
    else:
        atomic_json(path, value)


def run_training(train_dataset, val_dataset, residual_mean, residual_std, args, manifest_identity, device):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    last_path = output_dir / "last.pt"
    best_path = output_dir / "best.pt"
    metrics_path = output_dir / "training_metrics.json"

    set_deterministic_seed(args.seed)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed + 1009)
    train_sampler = ShardGroupedRandomSampler(train_dataset, loader_generator)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        drop_last=True,
        num_workers=0,
        generator=loader_generator,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError("train/validation loader is empty")

    model = build_model(args, args.pred_len, args.channels)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False, fused=False
    )
    start_epoch = 0
    best_val = float("inf")
    best_epoch = 0
    patience_count = 0
    best_snapshot = None

    resume_checkpoint = None
    if args.resume:
        if not last_path.is_file():
            raise RuntimeError("resume requested but last checkpoint is missing")
        resume_checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        validate_resume_checkpoint(resume_checkpoint, manifest_identity, expected_kind="last")
        model.load_state_dict(resume_checkpoint["model"])
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        start_epoch = int(resume_checkpoint["epoch"])
        best_val = float(resume_checkpoint["best_val_loss"])
        best_epoch = int(resume_checkpoint["best_epoch"])
        patience_count = int(resume_checkpoint["patience_count"])
        best_snapshot = resume_checkpoint["best_snapshot"]
    elif last_path.exists() or best_path.exists() or metrics_path.exists():
        raise RuntimeError("existing training state requires --resume; refusing overwrite")

    model = model.to(device)
    move_optimizer_state(optimizer, device)
    device_ids = parse_device_ids(args.device_ids) if device.type == "cuda" else []
    if device.type == "cuda" and len(device_ids) > 1:
        model.denoiser = nn.DataParallel(model.denoiser, device_ids=device_ids, output_device=device_ids[0])

    if resume_checkpoint is not None:
        restore_rng_state(resume_checkpoint["rng"], loader_generator)
        rebuild_best = True
        if best_path.is_file():
            try:
                existing_best = torch.load(best_path, map_location="cpu", weights_only=False)
                validate_resume_checkpoint(existing_best, manifest_identity, expected_kind="best")
                rebuild_best = (
                    existing_best.get("model_sha256")
                    != resume_checkpoint["best_snapshot"].get("model_sha256")
                    or int(existing_best.get("epoch", -1)) != int(resume_checkpoint.get("best_epoch", -2))
                )
            except Exception:
                rebuild_best = True
        if rebuild_best:
            repaired = dict(resume_checkpoint)
            repaired["checkpoint_kind"] = "best"
            snapshot = resume_checkpoint["best_snapshot"]
            repaired["epoch"] = snapshot["epoch"]
            repaired["model"] = snapshot["model"]
            repaired["model_sha256"] = snapshot["model_sha256"]
            repaired["optimizer"] = snapshot["optimizer"]
            repaired["rng"] = snapshot["rng"]
            repaired["patience_count"] = snapshot["patience_count"]
            atomic_torch_save(best_path, repaired)

    residual_mean = torch.as_tensor(residual_mean, dtype=torch.float32)
    residual_std = torch.as_tensor(residual_std, dtype=torch.float32).clamp_min(1e-4)
    previous_metrics = None
    if args.resume and metrics_path.is_file():
        previous_metrics = json.loads(metrics_path.read_text())
        if previous_metrics.get("manifest_identity") != manifest_identity:
            raise RuntimeError("training metrics manifest identity mismatch")
        assert_no_forbidden_test_metrics(previous_metrics)
    history = list(resume_checkpoint.get("history", [])) if resume_checkpoint else []
    started = time.monotonic()
    prior_elapsed = float(resume_checkpoint.get("elapsed_seconds", 0.0)) if resume_checkpoint else 0.0
    total_train_batches = int(resume_checkpoint.get("total_train_batches", 0)) if resume_checkpoint else 0
    total_val_batches = int(resume_checkpoint.get("total_val_batches", 0)) if resume_checkpoint else 0
    stop_reason = "max_epochs"

    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        epoch_train_batches = 0
        for batch_index, batch in enumerate(train_loader):
            if args.max_train_batches > 0 and batch_index >= args.max_train_batches:
                break
            mu, residual, prior, uncertainty, consistency_target, consistency_weight = prepare_training_batch(
                batch, residual_mean, residual_std, args, device
            )
            optimizer.zero_grad(set_to_none=True)
            loss, _diffusion, _regularizer = diffusion_training_loss(
                model,
                residual,
                mu,
                prior,
                uncertainty,
                consistency_target,
                consistency_weight,
                args,
            )
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, foreach=False)
            optimizer.step()
            train_total += float(loss.detach().item()) * residual.shape[0]
            train_count += residual.shape[0]
            epoch_train_batches += 1
        if epoch_train_batches == 0:
            raise RuntimeError("no training batch completed")
        total_train_batches += epoch_train_batches

        training_rng_before_validation = capture_rng_state()
        set_deterministic_seed(args.seed + 7919)
        model.eval()
        val_total = 0.0
        val_count = 0
        epoch_val_batches = 0
        with torch.no_grad():
            for batch_index, batch in enumerate(val_loader):
                if args.max_val_batches > 0 and batch_index >= args.max_val_batches:
                    break
                mu, residual, prior, uncertainty, consistency_target, consistency_weight = prepare_training_batch(
                    batch, residual_mean, residual_std, args, device
                )
                loss, _diffusion, _regularizer = diffusion_training_loss(
                    model,
                    residual,
                    mu,
                    prior,
                    uncertainty,
                    consistency_target,
                    consistency_weight,
                    args,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite validation loss")
                val_total += float(loss.detach().item()) * residual.shape[0]
                val_count += residual.shape[0]
                epoch_val_batches += 1
        if epoch_val_batches == 0:
            raise RuntimeError("no validation batch completed")
        restore_rng_state(training_rng_before_validation)
        total_val_batches += epoch_val_batches

        train_loss = train_total / max(train_count, 1)
        val_loss = val_total / max(val_count, 1)
        improved = val_loss < best_val - float(args.min_delta)
        if improved:
            best_val = val_loss
            best_epoch = epoch
            patience_count = 0
        elif epoch >= args.min_epochs:
            patience_count += 1

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "improved": bool(improved),
            "patience_count": patience_count,
            "train_batches": epoch_train_batches,
            "val_batches": epoch_val_batches,
        }
        history.append(row)
        current_rng = capture_rng_state(loader_generator)
        if improved:
            current_state = canonical_model_state(model)
            best_snapshot = {
                "epoch": int(epoch),
                "val_loss": float(val_loss),
                "patience_count": int(patience_count),
                "model": current_state,
                "model_sha256": state_dict_sha256(current_state),
                "optimizer": clone_to_cpu(optimizer.state_dict()),
                "rng": current_rng,
            }
        elapsed_seconds = prior_elapsed + time.monotonic() - started
        last_payload = checkpoint_payload(
            model,
            optimizer,
            epoch,
            best_val,
            best_epoch,
            patience_count,
            manifest_identity,
            loader_generator,
            args,
            "last",
            best_snapshot,
            history,
            total_train_batches,
            total_val_batches,
            elapsed_seconds,
        )
        atomic_torch_save(last_path, last_payload)
        if improved:
            best_payload = dict(last_payload)
            best_payload["checkpoint_kind"] = "best"
            atomic_torch_save(best_path, best_payload)

        print(json.dumps(row, sort_keys=True), flush=True)

        summary = {
            "schema_version": TRAINER_SCHEMA_VERSION,
            "evidence_class": "standard_benchmark_candidate_validation_only",
            "test_loaded": 0,
            "test_access": "forbidden",
            "preflight_only": int(bool(args.preflight_only)),
            "paper_level_eligible": 0,
            "manifest_identity": manifest_identity,
            "completed_epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "last_model_sha256": last_payload["model_sha256"],
            "total_train_batches": total_train_batches,
            "total_val_batches": total_val_batches,
            "elapsed_seconds": elapsed_seconds,
            "stop_reason": "running",
            "history": history,
        }
        assert_no_forbidden_test_metrics(summary)
        atomic_json(metrics_path, summary)

        if args.stop_after_epoch > 0 and epoch >= args.stop_after_epoch:
            summary["stop_reason"] = "controlled_stop_after_atomic_epoch"
            atomic_json(metrics_path, summary)
            return CONTROLLED_STOP_RC, summary
        if epoch >= args.min_epochs and patience_count >= args.patience:
            stop_reason = "validation_early_stop"
            break

    if not best_path.is_file():
        raise RuntimeError("best checkpoint was not created")
    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    validate_resume_checkpoint(best_checkpoint, manifest_identity, expected_kind="best")
    summary = {
        "schema_version": TRAINER_SCHEMA_VERSION,
        "evidence_class": "standard_benchmark_candidate_validation_only",
        "test_loaded": 0,
        "test_access": "forbidden",
        "preflight_only": int(bool(args.preflight_only)),
        "paper_level_eligible": 0,
        "manifest_identity": manifest_identity,
        "completed_epoch": int(torch.load(last_path, map_location="cpu", weights_only=False)["epoch"]),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "best_model_sha256": best_checkpoint["model_sha256"],
        "total_train_batches": total_train_batches,
        "total_val_batches": total_val_batches,
        "elapsed_seconds": prior_elapsed + time.monotonic() - started,
        "stop_reason": stop_reason,
        "history": history,
    }
    assert_no_forbidden_test_metrics(summary)
    atomic_json(metrics_path, summary)
    return 0, summary


def parse_args():
    parser = argparse.ArgumentParser(description="Train R3D-Diff from compact train/validation shards only.")
    parser.add_argument("--dataset", choices=["Traffic", "Weather"], default="Traffic")
    parser.add_argument("--seq_len", type=int, default=336)
    parser.add_argument("--memory_dir", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--expected_train_sha256", required=True)
    parser.add_argument("--expected_val_sha256", required=True)
    parser.add_argument("--expected_setting_sha256", required=True)
    parser.add_argument("--max_train_queries", type=int, default=128)
    parser.add_argument("--max_val_queries", type=int, default=64)
    parser.add_argument("--cache_shard_size", type=int, default=64)
    parser.add_argument("--retrieval_chunk_size", type=int, default=64)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--cache_seed", type=int, default=2021)
    parser.add_argument("--pred_len", type=int, default=192)
    parser.add_argument("--channels", type=int, default=862)
    parser.add_argument("--train_rows", type=int, default=11753)
    parser.add_argument("--val_rows", type=int, default=1565)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--diffusion_steps", type=int, default=50)
    parser.add_argument("--diffusion_mode", choices=["ddpm", "bridge"], default="ddpm")
    parser.add_argument("--bridge_noise_scale", type=float, default=1.0)
    parser.add_argument("--bridge_objective", choices=["delta", "noise"], default="delta")
    parser.add_argument("--prior_mode", choices=["zero", "mean", "similarity"], default="similarity")
    parser.add_argument("--softmax_temperature", type=float, default=0.15)
    parser.add_argument("--shrink_alpha", type=float, default=0.5)
    parser.add_argument(
        "--prior_shrink_mode",
        choices=[
            "global",
            "uncertainty",
            "residual_consistency",
            "element_uncertainty",
            "similarity_entropy",
            "adaptive",
            "element_adaptive",
        ],
        default="element_adaptive",
    )
    parser.add_argument("--prior_shrink_tau", type=float, default=1.0)
    parser.add_argument("--common_noise_train", type=float, default=0.25)
    parser.add_argument("--joint_uncert_weight", type=float, default=1.0)
    parser.add_argument("--common_head_scale", type=float, default=0.5)
    parser.add_argument("--consistency_weight", type=float, default=0.0)
    parser.add_argument("--consistency_tau", type=float, default=0.5)
    parser.add_argument("--consistency_temperature", type=float, default=0.1)
    parser.add_argument("--consistency_min_weight", type=float, default=0.0)
    parser.add_argument("--x0_loss_weight", type=float, default=0.0)
    parser.add_argument("--low_t_loss_weight", type=float, default=0.0)
    parser.add_argument("--low_t_x0_weight", type=float, default=0.0)
    parser.add_argument("--low_t_max", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--min_epochs", type=int, default=1)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--max_train_batches", type=int, default=2)
    parser.add_argument("--max_val_batches", type=int, default=1)
    parser.add_argument("--device_ids", default="0,1,2,3")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop_after_epoch", type=int, default=0)
    parser.add_argument("--preflight_only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.preflight_only:
        confirmation_key = "CONFIRM_LONG_{}_TRAIN".format(args.dataset.upper())
        if os.environ.get(confirmation_key) != "1":
            raise RuntimeError("long training requires {}=1".format(confirmation_key))
    if args.seq_len != 336 or args.pred_len != 192 or args.top_k != 5:
        raise RuntimeError(
            "{} standard protocol is frozen to seq_len=336, pred_len=192, top_k=5".format(
                args.dataset
            )
        )
    if args.channels <= 0 or args.train_rows <= 0 or args.val_rows <= 0:
        raise RuntimeError("channels and train/validation row counts must be positive")
    device_ids = parse_device_ids(args.device_ids)
    validate_four_cuda_devices(device_ids)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be frozen to :4096:8")
    if os.environ.get("PYTHONHASHSEED") != str(args.seed):
        raise RuntimeError("PYTHONHASHSEED must equal the frozen training seed")
    if args.batch_size < 4 or args.batch_size % 4 != 0:
        raise RuntimeError("four-GPU batch_size must be at least four and divisible by four")
    if args.consistency_weight != 0:
        raise RuntimeError("compact standard trainer currently freezes consistency_weight=0")
    device = torch.device("cuda:0")

    from tools.r3ddiff_compact_cache import (
        CacheIncompleteError,
        CompactShardDataset,
        build_compact_cache,
        reuse_compact_cache,
    )

    memory_dir = Path(args.memory_dir)
    setting_path = memory_dir / "setting.txt"
    if setting_path.is_symlink() or not setting_path.is_file():
        raise RuntimeError("{} memory setting.txt must be a regular non-symlink file".format(args.dataset))
    actual_setting_sha256 = file_sha256(setting_path)
    if actual_setting_sha256 != args.expected_setting_sha256.lower():
        raise RuntimeError("{} memory setting.txt SHA256 mismatch".format(args.dataset))

    cache_config = {
        "dataset": args.dataset,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "features": "M",
        "channels": args.channels,
        "memory_setting_sha256": actual_setting_sha256,
        "test_loaded": 0,
    }
    cache_kwargs = {
        "memory_dir": args.memory_dir,
        "cache_dir": args.cache_dir,
        "max_train_queries": args.max_train_queries,
        "max_val_queries": args.max_val_queries,
        "top_k": args.top_k,
        "shard_size": args.cache_shard_size,
        "seed": args.cache_seed,
        "config": cache_config,
        "candidate_chunk_size": args.retrieval_chunk_size,
        "expected_train_sha256": args.expected_train_sha256,
        "expected_val_sha256": args.expected_val_sha256,
    }

    if (Path(args.cache_dir) / "manifest.json").is_file():
        try:
            cache_manifest = reuse_compact_cache(**cache_kwargs)
        except CacheIncompleteError:
            cache_manifest = build_compact_cache(**cache_kwargs)
    else:
        cache_manifest = build_compact_cache(**cache_kwargs)
    archives = cache_manifest["immutable"]["archives"]
    expected_shapes = {
        "train": {
            "x": [args.train_rows, args.seq_len, args.channels],
            "mu": [args.train_rows, args.pred_len, args.channels],
            "residual": [args.train_rows, args.pred_len, args.channels],
        },
        "val": {
            "x": [args.val_rows, args.seq_len, args.channels],
            "mu": [args.val_rows, args.pred_len, args.channels],
            "residual": [args.val_rows, args.pred_len, args.channels],
        },
    }
    for split, fields in expected_shapes.items():
        schema = archives[split]["schema"]
        for field, expected_shape in fields.items():
            if schema[field]["shape"] != expected_shape or np.dtype(schema[field]["dtype"]) != np.dtype(np.float32):
                raise RuntimeError(
                    "{} {} {} archive schema differs from frozen protocol".format(
                        args.dataset, split, field
                    )
                )
    cache_identity = cache_manifest["identity"]
    train_dataset = CompactShardDataset(
        args.cache_dir, "train", cache_identity, verified_manifest=cache_manifest
    )
    val_dataset = CompactShardDataset(
        args.cache_dir, "val", cache_identity, verified_manifest=cache_manifest
    )
    normalization = cache_manifest["immutable"]["normalization"]
    residual_mean = np.asarray(normalization["residual_mean"], dtype=np.float32)
    residual_std = np.asarray(normalization["residual_std"], dtype=np.float32)

    run_manifest = make_run_manifest(cache_manifest, args)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    write_or_validate_manifest(Path(args.output_dir) / "run_manifest.json", run_manifest)
    rc, summary = run_training(
        train_dataset,
        val_dataset,
        residual_mean,
        residual_std,
        args,
        run_manifest["manifest_identity"],
        device,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
