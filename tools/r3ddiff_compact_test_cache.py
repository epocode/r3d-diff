"""Dedicated, identity-bound compact retrieval cache for a frozen test run.

Unlike :mod:`tools.r3ddiff_compact_cache`, this module is intentionally test
capable.  It must only be invoked by a confirmation-gated evaluation runner.
The retrieval bank, normalization, and residual statistics are all rebuilt or
verified from the frozen training archive; test futures are stored only as
targets and never participate in retrieval or parameter selection.
"""

from __future__ import annotations

import bisect
import fcntl
import hashlib
import json
import math
import os
import stat
import zipfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from tools import r3ddiff_compact_cache as core


TEST_CACHE_FORMAT = "r3ddiff_compact_test_cache_v1"
REQUIRED_FIELDS = core.REQUIRED_ARCHIVE_FIELDS


def file_sha256(path: os.PathLike[str] | str, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def zip_directory_identity(path: os.PathLike[str] | str) -> str:
    source = Path(path)
    with zipfile.ZipFile(source) as archive:
        entries = [
            (item.filename, int(item.CRC), int(item.file_size), int(item.compress_size))
            for item in archive.infolist()
        ]
    value = {"entries": entries, "size": int(source.stat().st_size)}
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _validate_source(path: Path, role: str, expected_size: int, expected_zip_identity: str) -> None:
    if path.name != "{}.npz".format(role):
        raise core.CacheIdentityError("{} archive must be named {}.npz".format(role, role))
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat(follow_symlinks=False).st_mode):
        raise core.CacheIdentityError("{} archive must be a regular non-symlink file".format(role))
    if path.stat().st_size != int(expected_size):
        raise core.CacheIdentityError("{} archive size mismatch".format(role))
    if zip_directory_identity(path) != expected_zip_identity:
        raise core.CacheIdentityError("{} archive ZIP-directory identity mismatch".format(role))


def _compatible_schema(train_schema: Mapping[str, Any], test_schema: Mapping[str, Any]) -> None:
    for field in REQUIRED_FIELDS:
        if field not in train_schema or field not in test_schema:
            raise core.CacheCorruptionError("train/test archive is missing {}".format(field))
        train_shape = tuple(train_schema[field]["shape"])
        test_shape = tuple(test_schema[field]["shape"])
        if train_shape[1:] != test_shape[1:]:
            raise core.CacheCorruptionError("train/test {} shape mismatch".format(field))
        if np.dtype(train_schema[field]["dtype"]) != np.dtype(test_schema[field]["dtype"]):
            raise core.CacheCorruptionError("train/test {} dtype mismatch".format(field))
        if not np.issubdtype(np.dtype(test_schema[field]["dtype"]), np.number):
            raise core.CacheCorruptionError("test {} is not numeric".format(field))
    test_rows = int(test_schema["x"]["shape"][0])
    if any(int(test_schema[field]["shape"][0]) != test_rows for field in REQUIRED_FIELDS):
        raise core.CacheCorruptionError("test archive row counts differ")


def _read_training_manifest(
    path: Path,
    expected_sha256: str,
    expected_identity: str,
    train_path: Path,
    expected_train_sha256: str,
) -> Dict[str, Any]:
    if file_sha256(path) != expected_sha256:
        raise core.CacheIdentityError("training cache manifest SHA256 mismatch")
    value = json.loads(path.read_text())
    immutable = value.get("immutable")
    if (
        value.get("state") != "complete"
        or value.get("test_loaded") != 0
        or value.get("identity") != expected_identity
        or not isinstance(immutable, Mapping)
        or core._digest_json(immutable) != expected_identity
    ):
        raise core.CacheIdentityError("training cache manifest is not the frozen complete test-free identity")
    train_identity = immutable.get("archives", {}).get("train", {})
    if (
        train_identity.get("path") != str(train_path.resolve())
        or train_identity.get("sha256") != expected_train_sha256
        or int(train_identity.get("size_bytes", -1)) != train_path.stat().st_size
    ):
        raise core.CacheIdentityError("training archive differs from training cache identity")
    return value


def _new_manifest(immutable: Mapping[str, Any], identity: str) -> Dict[str, Any]:
    count = int(immutable["queries"]["count"])
    return {
        "format": TEST_CACHE_FORMAT,
        "identity": identity,
        "state": "building",
        "test_loaded": 1,
        "immutable": immutable,
        "split_counts": {"test": count},
        "residual_mean": immutable["normalization"]["residual_mean"],
        "residual_std": immutable["normalization"]["residual_std"],
        "splits": {
            "test": {
                "count": count,
                "expected_shards": int(immutable["queries"]["expected_shards"]),
                "shards": [],
            }
        },
    }


def _load_or_create(root: Path, immutable: Mapping[str, Any], identity: str) -> Dict[str, Any]:
    path = root / "manifest.json"
    if path.exists():
        value = json.loads(path.read_text())
        if value.get("format") != TEST_CACHE_FORMAT or value.get("identity") != identity:
            raise core.CacheIdentityError("existing test cache identity differs")
        if value.get("immutable") != immutable or value.get("test_loaded") != 1:
            raise core.CacheIdentityError("existing test cache plan differs")
        return value
    root.mkdir(parents=True, exist_ok=True)
    unexpected = [item for item in root.iterdir() if item.name not in {".build.lock", "shards"}]
    if unexpected:
        raise core.CacheCorruptionError("test cache has files but no manifest: {}".format(unexpected[0]))
    value = _new_manifest(immutable, identity)
    core._atomic_json(path, value)
    return value


def validate_test_cache(
    cache_dir: os.PathLike[str] | str,
    expected_identity: Optional[str] = None,
    require_complete: bool = True,
) -> Dict[str, Any]:
    root = Path(cache_dir)
    value = json.loads((root / "manifest.json").read_text())
    immutable = value.get("immutable")
    if value.get("format") != TEST_CACHE_FORMAT or not isinstance(immutable, Mapping):
        raise core.CacheCorruptionError("invalid compact test cache manifest")
    identity = core._digest_json(immutable)
    if value.get("identity") != identity or (expected_identity and identity != expected_identity):
        raise core.CacheIdentityError("compact test cache identity mismatch")
    if value.get("test_loaded") != 1 or immutable.get("test_loaded") != 1:
        raise core.CacheCorruptionError("compact test cache must explicitly record test_loaded=1")
    count = int(immutable["queries"]["count"])
    shard_size = int(immutable["sharding"]["shard_size"])
    top_k = int(immutable["retrieval"]["top_k"])
    pred_shape = tuple(immutable["archives"]["test"]["schema"]["residual"]["shape"][1:])
    queries = np.arange(count, dtype=np.int64)
    entries = core._entry_by_ordinal(value, "test")
    expected_shards = int(math.ceil(count / shard_size))
    if set(entries) != set(range(expected_shards)):
        if require_complete:
            raise core.CacheIncompleteError("compact test cache shard coverage is incomplete")
    for ordinal in sorted(entries):
        offset = ordinal * shard_size
        expected = queries[offset : offset + shard_size]
        core._validate_existing_shard(
            root, entries[ordinal], identity, "test", ordinal, offset, expected, top_k, pred_shape, False
        )
    complete = len(entries) == expected_shards and sum(int(x["rows"]) for x in entries.values()) == count
    if require_complete and (value.get("state") != "complete" or not complete):
        raise core.CacheIncompleteError("compact test cache is not complete")
    return value


def build_test_cache(
    *,
    train_archive: os.PathLike[str] | str,
    test_archive: os.PathLike[str] | str,
    training_cache_manifest: os.PathLike[str] | str,
    cache_dir: os.PathLike[str] | str,
    expected_train_size: int,
    expected_test_size: int,
    expected_train_sha256: str,
    expected_train_zip_identity: str,
    expected_test_zip_identity: str,
    expected_training_cache_manifest_sha256: str,
    expected_training_cache_identity: str,
    expected_test_queries: int,
    protocol_sha256: str,
    validation_selection_sha256: str,
    shard_size: int = 128,
    max_new_shards: Optional[int] = None,
) -> Dict[str, Any]:
    """Build or resume all-test-query retrieval shards from train-only memory."""

    train_path, test_path, root = Path(train_archive), Path(test_archive), Path(cache_dir)
    if train_path.parent.resolve() != test_path.parent.resolve() or train_path.resolve() == test_path.resolve():
        raise core.CacheIdentityError("train and test must be distinct archives in one frozen memory root")
    if shard_size <= 0 or (max_new_shards is not None and max_new_shards < 0):
        raise ValueError("invalid shard limit")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".build.lock").open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        _validate_source(train_path, "train", expected_train_size, expected_train_zip_identity)
        _validate_source(test_path, "test", expected_test_size, expected_test_zip_identity)
        training_manifest = _read_training_manifest(
            Path(training_cache_manifest),
            expected_training_cache_manifest_sha256,
            expected_training_cache_identity,
            train_path,
            expected_train_sha256,
        )
        train_schema = training_manifest["immutable"]["archives"]["train"]["schema"]
        test_schema = core._archive_schema(test_path)
        _compatible_schema(train_schema, test_schema)
        test_rows = int(test_schema["x"]["shape"][0])
        if test_rows != int(expected_test_queries):
            raise core.CacheIdentityError("test query count mismatch")
        if file_sha256(train_path) != expected_train_sha256:
            raise core.CacheIdentityError("training archive full SHA256 mismatch")
        actual_test_sha256 = file_sha256(test_path)

        train = core._load_fields(train_path)
        test = core._load_fields(test_path)
        normalization = training_manifest["immutable"]["normalization"]
        feature_mean, feature_std = core._train_feature_stats(train["x"], 64)
        if core._sha256_array(feature_mean) != normalization["history_mean_sha256"]:
            raise core.CacheIdentityError("recomputed train history mean differs")
        if core._sha256_array(feature_std) != normalization["history_std_sha256"]:
            raise core.CacheIdentityError("recomputed train history std differs")
        train_queries = np.arange(train["x"].shape[0], dtype=np.int64)
        residual_mean, residual_std = core._residual_stats(train["residual"], train_queries)
        if not np.array_equal(residual_mean, np.asarray(normalization["residual_mean"], dtype=np.float32)):
            raise core.CacheIdentityError("recomputed train residual mean differs")
        if not np.array_equal(residual_std, np.asarray(normalization["residual_std"], dtype=np.float32)):
            raise core.CacheIdentityError("recomputed train residual std differs")
        train_features = core._normalized_feature_matrix(train["x"], feature_mean, feature_std, 64)
        queries = np.arange(test_rows, dtype=np.int64)
        top_k = int(training_manifest["immutable"]["retrieval"]["top_k"])
        candidate_chunk_size = int(
            training_manifest["immutable"]["retrieval"]["candidate_chunk_size"]
        )
        test_identity = {
            "role": "test",
            "path": str(test_path.resolve()),
            "size_bytes": int(test_path.stat().st_size),
            "sha256": actual_test_sha256,
            "zip_directory_identity": expected_test_zip_identity,
            "schema": test_schema,
            "schema_sha256": core._digest_json(test_schema),
        }
        immutable: Dict[str, Any] = {
            "format": TEST_CACHE_FORMAT,
            "algorithm": core.ALGORITHM,
            "module_sha256": file_sha256(Path(__file__)),
            "protocol_sha256": protocol_sha256,
            "validation_selection_sha256": validation_selection_sha256,
            "training_cache_identity": expected_training_cache_identity,
            "training_cache_manifest_sha256": expected_training_cache_manifest_sha256,
            "archives": {
                "train": training_manifest["immutable"]["archives"]["train"],
                "test": test_identity,
            },
            "retrieval": {
                "memory_split": "train_only",
                "top_k": top_k,
                "candidate_chunk_size": candidate_chunk_size,
                "standardization_source": "train.x_only",
                "test_future_used_for_retrieval": False,
                "stable_tie_break": "ascending_train_index",
            },
            "sharding": {
                "shard_size": int(shard_size),
                "fields": list(core.REQUIRED_SHARD_FIELDS),
            },
            "queries": {
                "count": test_rows,
                "order": "all_test_rows_ascending",
                "order_sha256": core._sha256_array(queries),
                "expected_shards": int(math.ceil(test_rows / shard_size)),
            },
            "normalization": normalization,
            "test_loaded": 1,
        }
        immutable = core._json_value(immutable)
        identity = core._digest_json(immutable)
        manifest = _load_or_create(root, immutable, identity)
        entries = core._entry_by_ordinal(manifest, "test")
        pred_shape = tuple(test_schema["residual"]["shape"][1:])
        new_shards = 0
        for ordinal, offset in enumerate(range(0, test_rows, shard_size)):
            shard_queries = queries[offset : offset + shard_size]
            if ordinal in entries:
                core._validate_existing_shard(
                    root, entries[ordinal], identity, "test", ordinal, offset,
                    shard_queries, top_k, pred_shape, False
                )
                continue
            if max_new_shards is not None and new_shards >= max_new_shards:
                manifest["state"] = "building"
                core._atomic_json(root / "manifest.json", manifest)
                return manifest
            query_features = core._normalized_features(test["x"][shard_queries], feature_mean, feature_std)
            neighbors, scores = core._stable_topk(
                train_features, query_features, shard_queries, "test", top_k, candidate_chunk_size
            )
            arrays = {
                "query_mu": np.ascontiguousarray(test["mu"][shard_queries], dtype=np.float32),
                "query_residual": np.ascontiguousarray(test["residual"][shard_queries], dtype=np.float32),
                "retrieved_residual": np.ascontiguousarray(train["residual"][neighbors], dtype=np.float32),
                "top_scores": np.ascontiguousarray(scores, dtype=np.float32),
                "query_indices": np.ascontiguousarray(shard_queries, dtype=np.int64),
            }
            core._write_or_adopt_shard(
                root, manifest, arrays, neighbors, "test", ordinal, offset,
                shard_queries, top_k, pred_shape, False
            )
            entries[ordinal] = manifest["splits"]["test"]["shards"][-1]
            new_shards += 1
        manifest["state"] = "complete"
        core._atomic_json(root / "manifest.json", manifest)
        return validate_test_cache(root, expected_identity=identity)


class TestCompactShardDataset:
    """One-shard-at-a-time dataset for a verified compact test cache."""

    def __init__(self, cache_dir: os.PathLike[str] | str, manifest: Mapping[str, Any]) -> None:
        self.cache_dir = Path(cache_dir)
        self.manifest = core._json_value(dict(manifest))
        if self.manifest.get("state") != "complete" or self.manifest.get("test_loaded") != 1:
            raise core.CacheIncompleteError("test cache manifest is not complete")
        self.entries = sorted(self.manifest["splits"]["test"]["shards"], key=lambda x: x["ordinal"])
        self.ends = []
        total = 0
        for entry in self.entries:
            total += int(entry["rows"])
            self.ends.append(total)
        if total != int(self.manifest["split_counts"]["test"]):
            raise core.CacheCorruptionError("test dataset coverage mismatch")
        self.loaded_ordinal: Optional[int] = None
        self.loaded_arrays: Optional[Dict[str, np.ndarray]] = None

    def __len__(self) -> int:
        return self.ends[-1] if self.ends else 0

    def _load(self, ordinal: int) -> Dict[str, np.ndarray]:
        if ordinal != self.loaded_ordinal:
            path = core._safe_cache_child(self.cache_dir, self.entries[ordinal]["path"])
            self.loaded_arrays = core._read_shard(path)
            self.loaded_ordinal = ordinal
        assert self.loaded_arrays is not None
        return self.loaded_arrays

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        ordinal = bisect.bisect_right(self.ends, index)
        start = 0 if ordinal == 0 else self.ends[ordinal - 1]
        arrays = self._load(ordinal)
        local = index - start
        item = {name: arrays[name][local] for name in arrays if name != "query_indices"}
        item["query_index"] = arrays["query_indices"][local]
        return item


__all__ = [
    "TEST_CACHE_FORMAT",
    "TestCompactShardDataset",
    "build_test_cache",
    "file_sha256",
    "validate_test_cache",
    "zip_directory_identity",
]
