"""Test-free, identity-bound compact retrieval shards for R3D-Diff training.

This module deliberately has no test-split API.  It reads exactly ``train.npz``
and ``val.npz`` from a memory directory, computes retrieval normalization from
train histories only, and writes small independently verifiable NPZ shards.
"""

from __future__ import annotations

import bisect
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - the project training environment has torch
    class Dataset:  # type: ignore[no-redef]
        pass


CACHE_FORMAT = "r3ddiff_compact_cache_v1"
ALGORITHM = "train_stats_precomputed_cosine_topk_stable_index_tiebreak_v2"
REQUIRED_ARCHIVE_FIELDS = ("x", "mu", "residual")
REQUIRED_SHARD_FIELDS = (
    "query_mu",
    "query_residual",
    "retrieved_residual",
    "top_scores",
    "query_indices",
)
OPTIONAL_SHARD_FIELDS = ("residual_l1",)
ALLOWED_SPLITS = ("train", "val")
_TEST_TOKEN = re.compile(r"(^|[^a-z0-9])test([^a-z0-9]|$)", re.IGNORECASE)


class CompactCacheError(RuntimeError):
    """Base class for compact-cache failures."""


class TestIsolationError(CompactCacheError):
    """Raised when an input could grant the training path test access."""


class CacheIdentityError(CompactCacheError):
    """Raised when an existing cache belongs to another immutable plan."""


class CacheCorruptionError(CompactCacheError):
    """Raised when a manifest or shard is malformed or changed."""


class CacheIncompleteError(CompactCacheError):
    """Raised when a consumer tries to open an unfinished cache."""


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("identity/config mapping keys must be strings")
            out[key] = _json_value(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("identity/config values must be finite")
        return value
    raise TypeError("identity/config value is not JSON-compatible: {!r}".format(type(value)))


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        _json_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def _digest_json(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(_canonical_bytes(list(value.shape)))
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    descriptor = os.open(str(path), flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".{}-".format(path.name), suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_bytes(value))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> str:
    """Write an uncompressed NPZ, bind metadata in its ZIP comment, then replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".{}-".format(path.name), suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        with zipfile.ZipFile(temporary, "a") as archive:
            comment = _canonical_bytes(metadata)
            if len(comment) > 65535:
                raise ValueError("shard identity metadata exceeds the ZIP comment limit")
            archive.comment = comment
        sync_descriptor = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(sync_descriptor)
        finally:
            os.close(sync_descriptor)
        digest = _sha256_file(Path(temporary))
        os.replace(temporary, path)
        _fsync_directory(path.parent)
        return digest
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CacheCorruptionError("cannot read {}: {}".format(path, exc)) from exc
    if not isinstance(value, dict):
        raise CacheCorruptionError("{} must contain a JSON object".format(path))
    return value


def _read_zip_comment(path: Path) -> Dict[str, Any]:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            comment = archive.comment
        value = json.loads(comment.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise CacheCorruptionError("invalid shard identity comment in {}: {}".format(path, exc)) from exc
    if not isinstance(value, dict):
        raise CacheCorruptionError("invalid shard identity comment in {}".format(path))
    return value


def _npy_header(stream: Any) -> Tuple[Tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(stream)
    # NumPy exposes no public header-only NPZ inspection function.  These
    # readers are stable across the v1/v2/v3 NPY formats and do not read data.
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version in {(2, 0), (3, 0)}:
        return np.lib.format.read_array_header_2_0(stream)
    raise CacheCorruptionError("unsupported NPY version {}".format(version))


def _archive_schema(path: Path) -> Dict[str, Dict[str, Any]]:
    schema: Dict[str, Dict[str, Any]] = {}
    try:
        with zipfile.ZipFile(path, "r") as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.endswith(".npy"):
                    continue
                name = member.filename[:-4]
                if "/" in name or name in schema:
                    raise CacheCorruptionError("unsupported or duplicate NPZ member {!r}".format(name))
                with archive.open(member, "r") as stream:
                    shape, fortran_order, dtype = _npy_header(stream)
                schema[name] = {
                    "shape": [int(item) for item in shape],
                    "dtype": np.dtype(dtype).str,
                    "fortran_order": bool(fortran_order),
                }
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        if isinstance(exc, CacheCorruptionError):
            raise
        raise CacheCorruptionError("cannot inspect archive {}: {}".format(path, exc)) from exc
    if not schema:
        raise CacheCorruptionError("archive {} contains no NPY members".format(path))
    return schema


def _contains_test_token(value: str) -> bool:
    return bool(_TEST_TOKEN.search(value.replace("-", "_")))


def _assert_test_free_metadata(value: Any, trail: str = "config") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            lower = str(key).lower()
            location = "{}.{}".format(trail, key)
            if lower == "test_loaded":
                if item not in (0, False, None):
                    raise TestIsolationError("{} claims test access".format(location))
            elif _contains_test_token(lower):
                raise TestIsolationError("test-related metadata is forbidden: {}".format(location))
            _assert_test_free_metadata(item, location)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_test_free_metadata(item, "{}[{}]".format(trail, index))


def _validate_archive_role(path: Path, role: str) -> None:
    if role not in ALLOWED_SPLITS:
        raise TestIsolationError("only train and val roles are accepted")
    if path.name.lower() != "{}.npz".format(role):
        raise TestIsolationError(
            "{} archive must be physically named {}.npz, got {}".format(role, role, path.name)
        )
    if path.is_symlink():
        raise TestIsolationError("{} archive must not be a symbolic link".format(role))
    if not path.is_file() or not stat.S_ISREG(path.stat(follow_symlinks=False).st_mode):
        raise FileNotFoundError(path)


def _safe_cache_child(cache_dir: Path, relative: Any) -> Path:
    """Resolve a manifest shard path without following an unsafe link."""

    if not isinstance(relative, str):
        raise CacheCorruptionError("invalid shard path in manifest")
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts or not relative_path.parts:
        raise CacheCorruptionError("invalid shard path in manifest")
    root = cache_dir.resolve()
    cursor = cache_dir
    for part in relative_path.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise CacheCorruptionError("cache shard path contains a symbolic link: {}".format(cursor))
    try:
        mode = cursor.stat(follow_symlinks=False).st_mode
    except FileNotFoundError as exc:
        raise CacheCorruptionError("manifest shard is absent: {}".format(cursor)) from exc
    if not stat.S_ISREG(mode):
        raise CacheCorruptionError("cache shard is not a regular file: {}".format(cursor))
    try:
        cursor.resolve().relative_to(root)
    except ValueError as exc:
        raise CacheCorruptionError("cache shard escapes cache root: {}".format(cursor)) from exc
    return cursor


def _inspect_archive(path: Path, role: str, expected_sha256: Optional[str]) -> Dict[str, Any]:
    _validate_archive_role(path, role)
    schema = _archive_schema(path)
    for name in schema:
        if _contains_test_token(name):
            raise TestIsolationError("{} contains forbidden test-related field {!r}".format(path, name))
    missing = sorted(set(REQUIRED_ARCHIVE_FIELDS) - set(schema))
    if missing:
        raise CacheCorruptionError("{} is missing required fields {}".format(path, missing))
    digest = _sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise CacheIdentityError(
            "{} SHA256 mismatch: expected {}, found {}".format(role, expected_sha256, digest)
        )
    return {
        "role": role,
        "path": str(path.resolve()),
        "size_bytes": int(path.stat().st_size),
        "sha256": digest,
        "schema": schema,
        "schema_sha256": _digest_json(schema),
    }


def _validate_compatible_schemas(train: Mapping[str, Any], val: Mapping[str, Any]) -> None:
    def shape(identity: Mapping[str, Any], name: str) -> Tuple[int, ...]:
        return tuple(identity["schema"][name]["shape"])

    train_x = shape(train, "x")
    train_mu = shape(train, "mu")
    train_residual = shape(train, "residual")
    val_x = shape(val, "x")
    val_mu = shape(val, "mu")
    val_residual = shape(val, "residual")
    for role, x_shape, mu_shape, residual_shape in (
        ("train", train_x, train_mu, train_residual),
        ("val", val_x, val_mu, val_residual),
    ):
        if len(x_shape) != 3 or len(mu_shape) != 3 or len(residual_shape) != 3:
            raise CacheCorruptionError("{} x/mu/residual must all be rank three".format(role))
        if mu_shape != residual_shape:
            raise CacheCorruptionError("{} mu and residual shapes differ".format(role))
        if x_shape[0] != mu_shape[0] or x_shape[2] != mu_shape[2]:
            raise CacheCorruptionError("{} archive has inconsistent row/channel dimensions".format(role))
    if train_x[1:] != val_x[1:] or train_mu[1:] != val_mu[1:]:
        raise CacheCorruptionError("train and val sequence/prediction/channel schemas differ")
    for identity in (train, val):
        for name in REQUIRED_ARCHIVE_FIELDS:
            dtype = np.dtype(identity["schema"][name]["dtype"])
            if not np.issubdtype(dtype, np.number) or dtype.hasobject:
                raise CacheCorruptionError("{} field {} is not a plain numeric array".format(identity["role"], name))


def _load_fields(path: Path) -> Dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in REQUIRED_ARCHIVE_FIELDS}
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise CacheCorruptionError("cannot load required arrays from {}: {}".format(path, exc)) from exc


def choose_query_indices(row_count: int, max_queries: int, seed: int) -> np.ndarray:
    """Choose a deterministic, sorted query subset without replacement."""

    row_count = int(row_count)
    max_queries = int(max_queries)
    if row_count <= 0:
        raise ValueError("row_count must be positive")
    if max_queries <= 0 or max_queries >= row_count:
        return np.arange(row_count, dtype=np.int64)
    generator = np.random.default_rng(int(seed))
    return np.sort(generator.choice(row_count, size=max_queries, replace=False)).astype(np.int64)


def _validate_query_indices(indices: Sequence[int], row_count: int, split: str) -> np.ndarray:
    value = np.asarray(indices)
    if value.ndim != 1 or value.size == 0:
        raise ValueError("{} query_indices must be a non-empty one-dimensional array".format(split))
    if not np.issubdtype(value.dtype, np.integer):
        raise TypeError("{} query_indices must be integers".format(split))
    value = value.astype(np.int64, copy=False)
    if value.min() < 0 or value.max() >= row_count:
        raise IndexError("{} query_indices are outside [0, {})".format(split, row_count))
    if np.unique(value).size != value.size:
        raise ValueError("{} query_indices must be unique".format(split))
    return np.ascontiguousarray(value)


def _train_feature_stats(train_x: np.ndarray, row_chunk_size: int) -> Tuple[np.ndarray, np.ndarray]:
    rows = int(train_x.shape[0])
    feature_count = int(np.prod(train_x.shape[1:]))
    total = np.zeros(feature_count, dtype=np.float64)
    total_square = np.zeros(feature_count, dtype=np.float64)
    for start in range(0, rows, row_chunk_size):
        values = np.asarray(train_x[start : start + row_chunk_size], dtype=np.float32).reshape(-1, feature_count)
        if not np.isfinite(values).all():
            raise CacheCorruptionError("train histories contain non-finite values")
        total += values.sum(axis=0, dtype=np.float64)
        total_square += np.square(values, dtype=np.float64).sum(axis=0, dtype=np.float64)
    mean64 = total / rows
    variance64 = np.maximum(total_square / rows - np.square(mean64), 0.0)
    return mean64.astype(np.float32), np.maximum(np.sqrt(variance64), 1e-6).astype(np.float32)


def _residual_stats(train_residual: np.ndarray, query_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(train_residual[query_indices], dtype=np.float32)
    if not np.isfinite(selected).all():
        raise CacheCorruptionError("selected train residuals contain non-finite values")
    mean = selected.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = selected.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    return mean, np.maximum(std, 1e-4).astype(np.float32)


def _normalized_features(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float32).reshape(values.shape[0], -1)
    transformed = (flat - mean) / std
    norms = np.linalg.norm(transformed, axis=1, keepdims=True)
    if not np.isfinite(transformed).all() or not np.isfinite(norms).all():
        raise CacheCorruptionError("history normalization produced non-finite values")
    return (transformed / np.maximum(norms, 1e-12)).astype(np.float32)


def _normalized_feature_matrix(
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    row_chunk_size: int,
) -> np.ndarray:
    """Normalize a large archive once without a second full-size temporary.

    Traffic histories occupy about 13 GiB. Re-normalizing them once per output
    shard makes a full cache build needlessly quadratic in memory traffic. The
    returned host matrix is shared by every train/validation retrieval shard.
    """

    rows = int(values.shape[0])
    feature_count = int(np.prod(values.shape[1:]))
    output = np.empty((rows, feature_count), dtype=np.float32)
    for start in range(0, rows, row_chunk_size):
        end = min(start + row_chunk_size, rows)
        source = np.asarray(values[start:end], dtype=np.float32).reshape(end - start, feature_count)
        target = output[start:end]
        np.subtract(source, mean, out=target)
        np.divide(target, std, out=target)
        norms = np.linalg.norm(target, axis=1, keepdims=True)
        if not np.isfinite(target).all() or not np.isfinite(norms).all():
            raise CacheCorruptionError("history normalization produced non-finite values")
        np.divide(target, np.maximum(norms, 1e-12), out=target)
    return output


def _stable_topk(
    train_features: np.ndarray,
    query_features: np.ndarray,
    query_indices: np.ndarray,
    split: str,
    top_k: int,
    candidate_chunk_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rows = query_features.shape[0]
    best_scores = np.full((rows, top_k), -np.inf, dtype=np.float32)
    best_indices = np.full((rows, top_k), np.iinfo(np.int64).max, dtype=np.int64)
    for start in range(0, train_features.shape[0], candidate_chunk_size):
        end = min(start + candidate_chunk_size, train_features.shape[0])
        candidate_features = train_features[start:end]
        scores = query_features @ candidate_features.T
        indices = np.broadcast_to(np.arange(start, end, dtype=np.int64), scores.shape)
        if split == "train":
            local = query_indices - start
            rows_with_self = np.flatnonzero((local >= 0) & (local < end - start))
            scores[rows_with_self, local[rows_with_self]] = -np.inf
        merged_scores = np.concatenate((best_scores, scores), axis=1)
        merged_indices = np.concatenate((best_indices, indices), axis=1)
        next_scores = np.empty_like(best_scores)
        next_indices = np.empty_like(best_indices)
        for row in range(rows):
            # Primary order: descending similarity.  Exact ties are resolved by
            # ascending train index, making results independent of chunking.
            order = np.lexsort((merged_indices[row], -merged_scores[row]))[:top_k]
            next_scores[row] = merged_scores[row, order]
            next_indices[row] = merged_indices[row, order]
        best_scores, best_indices = next_scores, next_indices
    if not np.isfinite(best_scores).all() or (best_indices == np.iinfo(np.int64).max).any():
        raise CompactCacheError("not enough finite retrieval candidates for {}".format(split))
    if split == "train" and np.any(best_indices == query_indices[:, None]):
        raise CompactCacheError("train self-retrieval exclusion failed")
    return best_indices, best_scores


def _empty_manifest(immutable: Mapping[str, Any], identity: str) -> Dict[str, Any]:
    split_counts = {
        split: int(immutable["queries"][split]["count"])
        for split in ALLOWED_SPLITS
    }
    return {
        "format": CACHE_FORMAT,
        "identity": identity,
        "state": "building",
        "test_loaded": 0,
        "immutable": immutable,
        "split_counts": split_counts,
        "residual_mean": immutable["normalization"]["residual_mean"],
        "residual_std": immutable["normalization"]["residual_std"],
        "splits": {
            split: {
                "count": split_counts[split],
                "expected_shards": int(immutable["queries"][split]["expected_shards"]),
                "shards": [],
            }
            for split in ALLOWED_SPLITS
        },
    }


def _load_or_create_manifest(cache_dir: Path, immutable: Mapping[str, Any], identity: str) -> Dict[str, Any]:
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        if manifest.get("format") != CACHE_FORMAT:
            raise CacheIdentityError("existing cache format does not match {}".format(CACHE_FORMAT))
        if manifest.get("identity") != identity or manifest.get("immutable") != immutable:
            raise CacheIdentityError("existing cache identity differs from the requested immutable plan")
        if manifest.get("test_loaded") != 0:
            raise TestIsolationError("existing cache claims test access")
        return manifest
    cache_dir.mkdir(parents=True, exist_ok=True)
    unexpected = [path for path in cache_dir.iterdir() if path.name not in {"shards", ".build.lock"}]
    if unexpected:
        raise CacheCorruptionError("cache directory has files but no manifest: {}".format(unexpected[0]))
    manifest = _empty_manifest(immutable, identity)
    _atomic_json(manifest_path, manifest)
    return manifest


def _shard_metadata(
    identity: str,
    split: str,
    ordinal: int,
    offset: int,
    query_indices_sha256: str,
    neighbor_indices_sha256: str,
    fields: Iterable[str],
) -> Dict[str, Any]:
    return {
        "format": CACHE_FORMAT,
        "cache_identity": identity,
        "split": split,
        "ordinal": int(ordinal),
        "query_offset": int(offset),
        "query_indices_sha256": query_indices_sha256,
        "neighbor_indices_sha256": neighbor_indices_sha256,
        "fields": sorted(fields),
    }


def _validate_arrays(
    arrays: Mapping[str, np.ndarray],
    expected_indices: np.ndarray,
    top_k: int,
    pred_shape: Tuple[int, int],
    include_residual_l1: bool,
    path: Path,
) -> None:
    expected_fields = set(REQUIRED_SHARD_FIELDS)
    if include_residual_l1:
        expected_fields.add("residual_l1")
    if set(arrays) != expected_fields:
        raise CacheCorruptionError(
            "{} fields differ: expected {}, found {}".format(path, sorted(expected_fields), sorted(arrays))
        )
    rows = expected_indices.size
    horizon, channels = pred_shape
    expected_shapes = {
        "query_mu": (rows, horizon, channels),
        "query_residual": (rows, horizon, channels),
        "retrieved_residual": (rows, top_k, horizon, channels),
        "top_scores": (rows, top_k),
        "query_indices": (rows,),
    }
    if include_residual_l1:
        expected_shapes["residual_l1"] = (rows, top_k)
    for field, expected_shape in expected_shapes.items():
        value = arrays[field]
        if value.shape != expected_shape:
            raise CacheCorruptionError("{} {} shape {} != {}".format(path, field, value.shape, expected_shape))
        expected_dtype = np.dtype(np.int64 if field == "query_indices" else np.float32)
        if value.dtype != expected_dtype:
            raise CacheCorruptionError("{} {} dtype {} != {}".format(path, field, value.dtype, expected_dtype))
        if field != "query_indices" and not np.isfinite(value).all():
            raise CacheCorruptionError("{} {} contains non-finite values".format(path, field))
    if not np.array_equal(arrays["query_indices"], expected_indices):
        raise CacheCorruptionError("{} query order differs from the immutable plan".format(path))


def _read_shard(path: Path) -> Dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile) as exc:
        raise CacheCorruptionError("cannot read shard {}: {}".format(path, exc)) from exc


def _entry_by_ordinal(manifest: Mapping[str, Any], split: str) -> Dict[int, Mapping[str, Any]]:
    entries: Dict[int, Mapping[str, Any]] = {}
    try:
        values = manifest["splits"][split]["shards"]
    except (KeyError, TypeError) as exc:
        raise CacheCorruptionError("manifest is missing split {}".format(split)) from exc
    if not isinstance(values, list):
        raise CacheCorruptionError("manifest shards for {} must be a list".format(split))
    for entry in values:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("ordinal"), int):
            raise CacheCorruptionError("malformed shard entry for {}".format(split))
        ordinal = int(entry["ordinal"])
        if ordinal in entries:
            raise CacheCorruptionError("duplicate shard ordinal {} for {}".format(ordinal, split))
        entries[ordinal] = entry
    return entries


def _validate_existing_shard(
    cache_dir: Path,
    entry: Mapping[str, Any],
    identity: str,
    split: str,
    ordinal: int,
    offset: int,
    expected_indices: np.ndarray,
    top_k: int,
    pred_shape: Tuple[int, int],
    include_residual_l1: bool,
) -> None:
    path = _safe_cache_child(cache_dir, entry.get("path"))
    digest = _sha256_file(path)
    if digest != entry.get("sha256"):
        raise CacheCorruptionError("shard SHA256 mismatch: {}".format(path))
    query_hash = _sha256_array(expected_indices)
    if entry.get("query_indices_sha256") != query_hash:
        raise CacheCorruptionError("manifest query order differs for {} shard {}".format(split, ordinal))
    neighbor_hash = entry.get("neighbor_indices_sha256")
    if not isinstance(neighbor_hash, str) or len(neighbor_hash) != 64:
        raise CacheCorruptionError("missing neighbor identity for {}".format(path))
    fields = list(REQUIRED_SHARD_FIELDS) + (["residual_l1"] if include_residual_l1 else [])
    expected_metadata = _shard_metadata(
        identity, split, ordinal, offset, query_hash, neighbor_hash, fields
    )
    if _read_zip_comment(path) != expected_metadata:
        raise CacheCorruptionError("shard identity metadata mismatch: {}".format(path))
    arrays = _read_shard(path)
    _validate_arrays(arrays, expected_indices, top_k, pred_shape, include_residual_l1, path)


def _write_or_adopt_shard(
    cache_dir: Path,
    manifest: Dict[str, Any],
    arrays: Mapping[str, np.ndarray],
    neighbors: np.ndarray,
    split: str,
    ordinal: int,
    offset: int,
    expected_indices: np.ndarray,
    top_k: int,
    pred_shape: Tuple[int, int],
    include_residual_l1: bool,
) -> None:
    identity = manifest["identity"]
    relative = "shards/{}-{:05d}.npz".format(split, ordinal)
    path = cache_dir / relative
    query_hash = _sha256_array(expected_indices)
    neighbor_hash = _sha256_array(neighbors)
    fields = list(arrays)
    metadata = _shard_metadata(identity, split, ordinal, offset, query_hash, neighbor_hash, fields)
    _validate_arrays(arrays, expected_indices, top_k, pred_shape, include_residual_l1, path)
    if path.exists():
        # Recover the narrow crash window after shard replacement but before
        # manifest replacement only if every byte-level value matches the
        # deterministic reconstruction for this identity.
        if _read_zip_comment(path) != metadata:
            raise CacheCorruptionError("unregistered shard identity mismatch: {}".format(path))
        existing = _read_shard(path)
        _validate_arrays(existing, expected_indices, top_k, pred_shape, include_residual_l1, path)
        for field in arrays:
            if not np.array_equal(existing[field], arrays[field]):
                raise CacheCorruptionError("unregistered shard content mismatch: {}".format(path))
        digest = _sha256_file(path)
    else:
        digest = _atomic_npz(path, arrays, metadata)
    entry = {
        "ordinal": ordinal,
        "path": relative,
        "sha256": digest,
        "rows": int(expected_indices.size),
        "query_offset": int(offset),
        "query_indices_sha256": query_hash,
        "neighbor_indices_sha256": neighbor_hash,
    }
    manifest["splits"][split]["shards"].append(entry)
    manifest["splits"][split]["shards"].sort(key=lambda item: item["ordinal"])
    _atomic_json(cache_dir / "manifest.json", manifest)


def _build_compact_retrieval_cache_unlocked(
    train_archive: os.PathLike[str] | str,
    val_archive: os.PathLike[str] | str,
    cache_dir: os.PathLike[str] | str,
    *,
    train_query_indices: Sequence[int],
    val_query_indices: Sequence[int],
    top_k: int,
    shard_size: int,
    seed: int,
    config: Optional[Mapping[str, Any]] = None,
    candidate_chunk_size: int = 256,
    stats_chunk_size: int = 64,
    include_residual_l1: bool = False,
    expected_train_sha256: Optional[str] = None,
    expected_val_sha256: Optional[str] = None,
    max_new_shards: Optional[int] = None,
) -> Dict[str, Any]:
    """Build or resume a complete train/validation compact retrieval cache.

    ``max_new_shards`` is a preflight/testing interruption hook.  When its
    limit is reached the durable manifest remains in ``building`` state, and
    an identical call resumes it without rewriting verified shards.
    """

    train_path = Path(train_archive)
    val_path = Path(val_archive)
    root = Path(cache_dir)
    _validate_archive_role(train_path, "train")
    _validate_archive_role(val_path, "val")
    if train_path.parent.resolve() != val_path.parent.resolve():
        raise TestIsolationError("train and val archives must share one audited memory directory")
    if train_path.resolve() == val_path.resolve():
        raise TestIsolationError("train and val archives must be physically distinct")
    if top_k <= 0 or shard_size <= 0 or candidate_chunk_size <= 0 or stats_chunk_size <= 0:
        raise ValueError("top_k, shard_size, candidate_chunk_size, and stats_chunk_size must be positive")
    if max_new_shards is not None and max_new_shards < 0:
        raise ValueError("max_new_shards cannot be negative")
    safe_config = _json_value(dict(config or {}))
    _assert_test_free_metadata(safe_config)
    train_identity = _inspect_archive(train_path, "train", expected_train_sha256)
    val_identity = _inspect_archive(val_path, "val", expected_val_sha256)
    _validate_compatible_schemas(train_identity, val_identity)
    train_rows = int(train_identity["schema"]["x"]["shape"][0])
    val_rows = int(val_identity["schema"]["x"]["shape"][0])
    train_queries = _validate_query_indices(train_query_indices, train_rows, "train")
    val_queries = _validate_query_indices(val_query_indices, val_rows, "val")
    if top_k > train_rows:
        raise ValueError("top_k exceeds train rows")
    if top_k >= train_rows:
        raise ValueError("train self-exclusion requires top_k < train rows")

    train = _load_fields(train_path)
    val = _load_fields(val_path)
    feature_mean, feature_std = _train_feature_stats(train["x"], stats_chunk_size)
    train_features = _normalized_feature_matrix(
        train["x"], feature_mean, feature_std, stats_chunk_size
    )
    residual_mean, residual_std = _residual_stats(train["residual"], train_queries)
    module_sha256 = _sha256_file(Path(__file__))
    query_map = {"train": train_queries, "val": val_queries}
    immutable: Dict[str, Any] = {
        "format": CACHE_FORMAT,
        "algorithm": ALGORITHM,
        "module_sha256": module_sha256,
        "archives": {"train": train_identity, "val": val_identity},
        "config": safe_config,
        "config_sha256": _digest_json(safe_config),
        "seed": int(seed),
        "retrieval": {
            "top_k": int(top_k),
            "candidate_chunk_size": int(candidate_chunk_size),
            "standardization_source": "train.x_only",
            "self_exclusion": {"train": True, "val": False},
            "stable_tie_break": "ascending_train_index",
        },
        "sharding": {
            "shard_size": int(shard_size),
            "include_residual_l1": bool(include_residual_l1),
            "fields": list(REQUIRED_SHARD_FIELDS) + (["residual_l1"] if include_residual_l1 else []),
        },
        "queries": {
            split: {
                "count": int(query_map[split].size),
                "order_sha256": _sha256_array(query_map[split]),
                "expected_shards": int(math.ceil(query_map[split].size / shard_size)),
            }
            for split in ALLOWED_SPLITS
        },
        "normalization": {
            "history_mean_sha256": _sha256_array(feature_mean),
            "history_std_sha256": _sha256_array(feature_std),
            "residual_source": "selected_train_queries_only",
            "residual_mean": residual_mean.tolist(),
            "residual_std": residual_std.tolist(),
            "residual_stats_sha256": _digest_json(
                {"mean": residual_mean.tolist(), "std": residual_std.tolist()}
            ),
        },
        "test_loaded": 0,
    }
    immutable = _json_value(immutable)
    identity = _digest_json(immutable)
    manifest = _load_or_create_manifest(root, immutable, identity)
    pred_shape = tuple(train_identity["schema"]["residual"]["shape"][1:])
    new_shards = 0

    for split, source in (("train", train), ("val", val)):
        entries = _entry_by_ordinal(manifest, split)
        queries = query_map[split]
        for ordinal, offset in enumerate(range(0, queries.size, shard_size)):
            shard_queries = queries[offset : offset + shard_size]
            if ordinal in entries:
                _validate_existing_shard(
                    root,
                    entries[ordinal],
                    identity,
                    split,
                    ordinal,
                    offset,
                    shard_queries,
                    top_k,
                    pred_shape,  # type: ignore[arg-type]
                    include_residual_l1,
                )
                continue
            if max_new_shards is not None and new_shards >= max_new_shards:
                manifest["state"] = "building"
                _atomic_json(root / "manifest.json", manifest)
                return manifest
            query_features = (
                train_features[shard_queries]
                if split == "train"
                else _normalized_features(source["x"][shard_queries], feature_mean, feature_std)
            )
            neighbor_indices, top_scores = _stable_topk(
                train_features,
                query_features,
                shard_queries,
                split,
                top_k,
                candidate_chunk_size,
            )
            retrieved = np.asarray(train["residual"][neighbor_indices], dtype=np.float32)
            query_residual = np.asarray(source["residual"][shard_queries], dtype=np.float32)
            arrays: Dict[str, np.ndarray] = {
                "query_mu": np.ascontiguousarray(source["mu"][shard_queries], dtype=np.float32),
                "query_residual": np.ascontiguousarray(query_residual),
                "retrieved_residual": np.ascontiguousarray(retrieved),
                "top_scores": np.ascontiguousarray(top_scores, dtype=np.float32),
                "query_indices": np.ascontiguousarray(shard_queries, dtype=np.int64),
            }
            if include_residual_l1:
                arrays["residual_l1"] = np.ascontiguousarray(
                    np.abs(retrieved - query_residual[:, None]).mean(axis=(2, 3)), dtype=np.float32
                )
            _write_or_adopt_shard(
                root,
                manifest,
                arrays,
                neighbor_indices,
                split,
                ordinal,
                offset,
                shard_queries,
                top_k,
                pred_shape,  # type: ignore[arg-type]
                include_residual_l1,
            )
            new_shards += 1

    for split in ALLOWED_SPLITS:
        expected = manifest["splits"][split]["expected_shards"]
        if len(_entry_by_ordinal(manifest, split)) != expected:
            raise CacheIncompleteError("{} has incomplete shard coverage".format(split))
    manifest["state"] = "complete"
    _atomic_json(root / "manifest.json", manifest)
    validate_cache(root, expected_identity=identity)
    return _read_json(root / "manifest.json")


def build_compact_retrieval_cache(
    train_archive: os.PathLike[str] | str,
    val_archive: os.PathLike[str] | str,
    cache_dir: os.PathLike[str] | str,
    *,
    train_query_indices: Sequence[int],
    val_query_indices: Sequence[int],
    top_k: int,
    shard_size: int,
    seed: int,
    config: Optional[Mapping[str, Any]] = None,
    candidate_chunk_size: int = 256,
    stats_chunk_size: int = 64,
    include_residual_l1: bool = False,
    expected_train_sha256: Optional[str] = None,
    expected_val_sha256: Optional[str] = None,
    max_new_shards: Optional[int] = None,
) -> Dict[str, Any]:
    """Serialize builders so manifest/shard commit points cannot interleave."""

    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".build.lock"
    if lock_path.is_symlink():
        raise CacheCorruptionError("cache build lock must not be a symbolic link")
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        return _build_compact_retrieval_cache_unlocked(
            train_archive,
            val_archive,
            root,
            train_query_indices=train_query_indices,
            val_query_indices=val_query_indices,
            top_k=top_k,
            shard_size=shard_size,
            seed=seed,
            config=config,
            candidate_chunk_size=candidate_chunk_size,
            stats_chunk_size=stats_chunk_size,
            include_residual_l1=include_residual_l1,
            expected_train_sha256=expected_train_sha256,
            expected_val_sha256=expected_val_sha256,
            max_new_shards=max_new_shards,
        )


def build_compact_cache(
    memory_dir: os.PathLike[str] | str,
    cache_dir: os.PathLike[str] | str,
    max_train_queries: int,
    max_val_queries: int,
    top_k: int,
    shard_size: int,
    seed: int,
    *,
    config: Optional[Mapping[str, Any]] = None,
    candidate_chunk_size: int = 256,
    stats_chunk_size: int = 64,
    include_residual_l1: bool = False,
    expected_train_sha256: Optional[str] = None,
    expected_val_sha256: Optional[str] = None,
    max_new_shards: Optional[int] = None,
) -> Dict[str, Any]:
    """Convenience API that selects deterministic queries from ``memory_dir``."""

    memory = Path(memory_dir)
    train_path = memory / "train.npz"
    val_path = memory / "val.npz"
    # Read header metadata here only to select query indices.  The delegated
    # builder performs the single full-file hash and strong identity check.
    _validate_archive_role(train_path, "train")
    _validate_archive_role(val_path, "val")
    train_identity = {"role": "train", "schema": _archive_schema(train_path)}
    val_identity = {"role": "val", "schema": _archive_schema(val_path)}
    _validate_compatible_schemas(train_identity, val_identity)
    train_queries = choose_query_indices(
        int(train_identity["schema"]["x"]["shape"][0]), max_train_queries, seed
    )
    val_queries = choose_query_indices(
        int(val_identity["schema"]["x"]["shape"][0]), max_val_queries, seed + 1
    )
    return build_compact_retrieval_cache(
        train_path,
        val_path,
        cache_dir,
        train_query_indices=train_queries,
        val_query_indices=val_queries,
        top_k=top_k,
        shard_size=shard_size,
        seed=seed,
        config=config,
        candidate_chunk_size=candidate_chunk_size,
        stats_chunk_size=stats_chunk_size,
        include_residual_l1=include_residual_l1,
        expected_train_sha256=expected_train_sha256,
        expected_val_sha256=expected_val_sha256,
        max_new_shards=max_new_shards,
    )


def reuse_compact_cache(
    memory_dir: os.PathLike[str] | str,
    cache_dir: os.PathLike[str] | str,
    max_train_queries: int,
    max_val_queries: int,
    top_k: int,
    shard_size: int,
    seed: int,
    *,
    config: Optional[Mapping[str, Any]] = None,
    candidate_chunk_size: int = 256,
    include_residual_l1: bool = False,
    expected_train_sha256: Optional[str] = None,
    expected_val_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Reuse a complete verified cache without reopening multi-GiB archives.

    Fast reuse is allowed only when the caller supplies the frozen archive
    SHA256 values. The cache already binds those full-file hashes and all
    compact shard bytes; current source files are checked as ordinary files at
    the same absolute paths with the same sizes. A changed request, code hash,
    cache byte, schema, query order, or source identity fails closed.
    """

    if expected_train_sha256 is None or expected_val_sha256 is None:
        raise CacheIdentityError("fast cache reuse requires frozen train and val SHA256 values")
    memory = Path(memory_dir)
    train_path = memory / "train.npz"
    val_path = memory / "val.npz"
    _validate_archive_role(train_path, "train")
    _validate_archive_role(val_path, "val")
    if train_path.parent.resolve() != val_path.parent.resolve():
        raise TestIsolationError("train and val archives must share one audited memory directory")
    manifest = validate_cache(cache_dir)
    immutable = manifest["immutable"]
    safe_config = _json_value(dict(config or {}))
    _assert_test_free_metadata(safe_config)
    archives = immutable.get("archives", {})
    for role, path, expected_hash in (
        ("train", train_path, expected_train_sha256.lower()),
        ("val", val_path, expected_val_sha256.lower()),
    ):
        identity = archives.get(role)
        if not isinstance(identity, Mapping):
            raise CacheIdentityError("cache is missing the {} archive identity".format(role))
        expected_path = str(path.resolve())
        if (
            identity.get("path") != expected_path
            or identity.get("sha256") != expected_hash
            or int(identity.get("size_bytes", -1)) != path.stat().st_size
        ):
            raise CacheIdentityError("cached {} archive identity differs from the frozen source".format(role))
    train_rows = int(archives["train"]["schema"]["x"]["shape"][0])
    val_rows = int(archives["val"]["schema"]["x"]["shape"][0])
    train_queries = choose_query_indices(train_rows, max_train_queries, seed)
    val_queries = choose_query_indices(val_rows, max_val_queries, seed + 1)
    expected_request = {
        "format": CACHE_FORMAT,
        "algorithm": ALGORITHM,
        "module_sha256": _sha256_file(Path(__file__)),
        "config": safe_config,
        "config_sha256": _digest_json(safe_config),
        "seed": int(seed),
        "retrieval": {
            "top_k": int(top_k),
            "candidate_chunk_size": int(candidate_chunk_size),
            "standardization_source": "train.x_only",
            "self_exclusion": {"train": True, "val": False},
            "stable_tie_break": "ascending_train_index",
        },
        "sharding": {
            "shard_size": int(shard_size),
            "include_residual_l1": bool(include_residual_l1),
            "fields": list(REQUIRED_SHARD_FIELDS) + (["residual_l1"] if include_residual_l1 else []),
        },
        "queries": {
            "train": {
                "count": int(train_queries.size),
                "order_sha256": _sha256_array(train_queries),
                "expected_shards": int(math.ceil(train_queries.size / shard_size)),
            },
            "val": {
                "count": int(val_queries.size),
                "order_sha256": _sha256_array(val_queries),
                "expected_shards": int(math.ceil(val_queries.size / shard_size)),
            },
        },
        "test_loaded": 0,
    }
    for key, expected_value in expected_request.items():
        if immutable.get(key) != expected_value:
            raise CacheIdentityError("complete cache differs from requested {}".format(key))
    return manifest


def validate_cache(
    cache_dir: os.PathLike[str] | str,
    expected_identity: Optional[str] = None,
    *,
    require_complete: bool = True,
) -> Dict[str, Any]:
    """Fully validate manifest identity, shard coverage, hashes, and order."""

    root = Path(cache_dir)
    manifest = _read_json(root / "manifest.json")
    if manifest.get("format") != CACHE_FORMAT:
        raise CacheIdentityError("cache format mismatch")
    immutable = manifest.get("immutable")
    if not isinstance(immutable, Mapping):
        raise CacheCorruptionError("manifest immutable identity is absent")
    identity = _digest_json(immutable)
    if manifest.get("identity") != identity:
        raise CacheCorruptionError("manifest immutable identity digest mismatch")
    if expected_identity is not None and identity != expected_identity:
        raise CacheIdentityError("cache identity does not match the requested identity")
    if manifest.get("test_loaded") != 0 or immutable.get("test_loaded") != 0:
        raise TestIsolationError("cache claims test access")
    normalization = immutable.get("normalization")
    if not isinstance(normalization, Mapping):
        raise CacheCorruptionError("cache normalization identity is absent")
    residual_values = {
        "mean": normalization.get("residual_mean"),
        "std": normalization.get("residual_std"),
    }
    if manifest.get("residual_mean") != residual_values["mean"] or manifest.get("residual_std") != residual_values["std"]:
        raise CacheCorruptionError("top-level residual statistics differ from immutable identity")
    if normalization.get("residual_stats_sha256") != _digest_json(residual_values):
        raise CacheCorruptionError("immutable residual statistics digest mismatch")
    include_residual_l1 = bool(immutable["sharding"]["include_residual_l1"])
    top_k = int(immutable["retrieval"]["top_k"])
    pred_shape = tuple(immutable["archives"]["train"]["schema"]["residual"]["shape"][1:])
    complete = True
    for split in ALLOWED_SPLITS:
        split_manifest = manifest.get("splits", {}).get(split)
        if not isinstance(split_manifest, Mapping):
            raise CacheCorruptionError("manifest split {} is absent".format(split))
        entries = _entry_by_ordinal(manifest, split)
        expected_shards = int(split_manifest["expected_shards"])
        split_complete = set(entries) == set(range(expected_shards))
        if not split_complete:
            complete = False
        order_parts = []
        covered_rows = 0
        for ordinal in sorted(entries):
            entry = entries[ordinal]
            path = _safe_cache_child(root, entry.get("path"))
            arrays = _read_shard(path)
            indices = arrays.get("query_indices")
            if indices is None:
                raise CacheCorruptionError("{} has no query_indices".format(path))
            offset = entry.get("query_offset")
            if not isinstance(offset, int) or offset < 0:
                raise CacheCorruptionError("invalid query offset for {}".format(path))
            _validate_existing_shard(
                root,
                entry,
                identity,
                split,
                ordinal,
                offset,
                indices,
                top_k,
                pred_shape,  # type: ignore[arg-type]
                include_residual_l1,
            )
            order_parts.append(indices)
            covered_rows += int(indices.size)
        if split_complete and order_parts:
            order = np.concatenate(order_parts)
            if _sha256_array(order) != immutable["queries"][split]["order_sha256"]:
                raise CacheCorruptionError("{} query order hash mismatch".format(split))
        if covered_rows != int(immutable["queries"][split]["count"]):
            complete = False
    if manifest.get("state") != "complete":
        complete = False
    if require_complete and not complete:
        raise CacheIncompleteError("compact cache is not complete")
    return manifest


class CompactShardDataset(Dataset):
    """A one-shard-at-a-time Dataset spanning immutable compact NPZ shards."""

    def __init__(
        self,
        cache_dir: os.PathLike[str] | str,
        split: str,
        expected_identity: Optional[str] = None,
        *,
        verified_manifest: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if split not in ALLOWED_SPLITS:
            raise TestIsolationError("CompactShardDataset only accepts train or val")
        self.cache_dir = Path(cache_dir)
        self.split = split
        if verified_manifest is None:
            self.manifest = validate_cache(self.cache_dir, expected_identity=expected_identity)
        else:
            self.manifest = _json_value(dict(verified_manifest))
            if (
                self.manifest.get("format") != CACHE_FORMAT
                or self.manifest.get("state") != "complete"
                or self.manifest.get("test_loaded") != 0
                or self.manifest.get("identity") != _digest_json(self.manifest.get("immutable"))
            ):
                raise CacheCorruptionError("supplied cache manifest is not a complete verified identity")
            if expected_identity is not None and self.manifest["identity"] != expected_identity:
                raise CacheIdentityError("cache identity mismatch")
        entries = sorted(self.manifest["splits"][split]["shards"], key=lambda item: item["ordinal"])
        self._entries = entries
        self._ends = []
        total = 0
        for entry in entries:
            total += int(entry["rows"])
            self._ends.append(total)
        if total != int(self.manifest["split_counts"][split]):
            raise CacheCorruptionError("{} dataset row coverage is inconsistent".format(split))
        self._loaded_ordinal: Optional[int] = None
        self._loaded_arrays: Optional[Dict[str, np.ndarray]] = None

    @property
    def identity(self) -> str:
        return str(self.manifest["identity"])

    @property
    def shard_ranges(self) -> Tuple[Tuple[int, int], ...]:
        """Logical half-open row ranges, in immutable shard order."""

        starts = (0,) + tuple(self._ends[:-1])
        return tuple(zip(starts, self._ends))

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    def _load(self, ordinal: int) -> Dict[str, np.ndarray]:
        if self._loaded_ordinal != ordinal:
            path = _safe_cache_child(self.cache_dir, self._entries[ordinal]["path"])
            self._loaded_arrays = _read_shard(path)
            self._loaded_ordinal = ordinal
        assert self._loaded_arrays is not None
        return self._loaded_arrays

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        ordinal = bisect.bisect_right(self._ends, index)
        start = 0 if ordinal == 0 else self._ends[ordinal - 1]
        arrays = self._load(ordinal)
        local = index - start
        item = {
            name: arrays[name][local]
            for name in arrays
            if name != "query_indices"
        }
        # Use the singular name at item granularity; DataLoader's default
        # collator turns it back into a batch vector.
        item["query_index"] = arrays["query_indices"][local]
        return item

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_loaded_ordinal"] = None
        state["_loaded_arrays"] = None
        return state


__all__ = [
    "CACHE_FORMAT",
    "CacheCorruptionError",
    "CacheIdentityError",
    "CacheIncompleteError",
    "CompactCacheError",
    "CompactShardDataset",
    "TestIsolationError",
    "build_compact_cache",
    "build_compact_retrieval_cache",
    "choose_query_indices",
    "reuse_compact_cache",
    "validate_cache",
]
