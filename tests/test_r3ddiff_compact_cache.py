import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.r3ddiff_compact_cache import (  # noqa: E402
    CacheCorruptionError,
    CacheIdentityError,
    CacheIncompleteError,
    CompactShardDataset,
    TestIsolationError,
    build_compact_cache,
    build_compact_retrieval_cache,
    choose_query_indices,
    reuse_compact_cache,
    validate_cache,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CompactCacheTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.memory = self.root / "memory"
        self.memory.mkdir()
        generator = np.random.default_rng(20260718)
        self.train_x = generator.normal(size=(7, 3, 2)).astype(np.float32)
        self.val_x = generator.normal(size=(4, 3, 2)).astype(np.float32)
        self.train_mu = generator.normal(size=(7, 2, 2)).astype(np.float32)
        self.val_mu = generator.normal(size=(4, 2, 2)).astype(np.float32)
        # Every train row is distinguishable, which lets the test infer that a
        # retrieved residual did not come from the train query itself.
        self.train_residual = np.stack(
            [np.full((2, 2), row + 0.125, dtype=np.float32) for row in range(7)]
        )
        self.val_residual = np.stack(
            [np.full((2, 2), 20 + row, dtype=np.float32) for row in range(4)]
        )
        self._write_archives()
        # An invalid test file in the same directory proves the builder never
        # even needs test.npz metadata for a successful train/val build.
        (self.memory / "test.npz").write_bytes(b"this is intentionally not an npz")
        self.cache = self.root / "cache"
        self.kwargs = {
            "max_train_queries": 6,
            "max_val_queries": 4,
            "top_k": 2,
            "shard_size": 2,
            "seed": 73,
            "config": {
                "dataset": "synthetic_traffic",
                "seq_len": 3,
                "pred_len": 2,
                "test_loaded": 0,
            },
            "candidate_chunk_size": 3,
            "stats_chunk_size": 2,
            "include_residual_l1": True,
        }

    def tearDown(self):
        self.temporary.cleanup()

    def _write_archives(self, train_extra=None, val_extra=None):
        train = {
            "x": self.train_x,
            "mu": self.train_mu,
            "residual": self.train_residual,
            "y": self.train_mu + self.train_residual,
        }
        val = {
            "x": self.val_x,
            "mu": self.val_mu,
            "residual": self.val_residual,
            "y": self.val_mu + self.val_residual,
        }
        train.update(train_extra or {})
        val.update(val_extra or {})
        np.savez(self.memory / "train.npz", **train)
        np.savez(self.memory / "val.npz", **val)

    def _build(self, **changes):
        options = dict(self.kwargs)
        options.update(changes)
        return build_compact_cache(self.memory, self.cache, **options)

    def test_build_is_test_free_compact_and_self_excluding(self):
        manifest = self._build()
        self.assertEqual(manifest["state"], "complete")
        self.assertEqual(manifest["test_loaded"], 0)
        self.assertEqual(manifest["split_counts"], {"train": 6, "val": 4})
        self.assertEqual(len(manifest["residual_mean"]), 2)
        self.assertEqual(len(manifest["residual_std"]), 2)
        self.assertEqual(
            manifest["immutable"]["retrieval"]["standardization_source"], "train.x_only"
        )
        self.assertEqual(
            manifest["immutable"]["normalization"]["residual_source"],
            "selected_train_queries_only",
        )

        fields = {
            "query_mu",
            "query_residual",
            "retrieved_residual",
            "top_scores",
            "query_indices",
            "residual_l1",
        }
        for split in ("train", "val"):
            for entry in manifest["splits"][split]["shards"]:
                with np.load(self.cache / entry["path"], allow_pickle=False) as shard:
                    self.assertEqual(set(shard.files), fields)

        train_data = CompactShardDataset(self.cache, "train")
        for row in range(len(train_data)):
            item = train_data[row]
            own = self.train_residual[int(item["query_index"])]
            for retrieved in item["retrieved_residual"]:
                self.assertFalse(np.array_equal(retrieved, own))
            expected_l1 = np.abs(item["retrieved_residual"] - item["query_residual"]).mean(axis=(1, 2))
            np.testing.assert_allclose(item["residual_l1"], expected_l1, rtol=0, atol=0)

        selected = choose_query_indices(7, 6, 73)
        expected_mean = self.train_residual[selected].mean(axis=(0, 1))
        expected_std = np.maximum(self.train_residual[selected].std(axis=(0, 1)), 1e-4)
        np.testing.assert_allclose(manifest["residual_mean"], expected_mean, rtol=1e-6)
        np.testing.assert_allclose(manifest["residual_std"], expected_std, rtol=1e-6)

    def test_atomic_interruption_resumes_without_rewriting_verified_shard(self):
        interrupted = self._build(max_new_shards=1)
        self.assertEqual(interrupted["state"], "building")
        first = self.cache / interrupted["splits"]["train"]["shards"][0]["path"]
        first_digest = sha256_file(first)
        first_stat = first.stat()
        with self.assertRaises(CacheIncompleteError):
            CompactShardDataset(self.cache, "train")

        resumed = self._build()
        self.assertEqual(resumed["state"], "complete")
        self.assertEqual(sha256_file(first), first_digest)
        self.assertEqual(first.stat().st_ino, first_stat.st_ino)
        self.assertEqual(first.stat().st_mtime_ns, first_stat.st_mtime_ns)
        validate_cache(self.cache, expected_identity=resumed["identity"])

    def test_lazy_dataset_crosses_shards_and_exposes_singular_index(self):
        manifest = self._build()
        dataset = CompactShardDataset(self.cache, "val", manifest["identity"])
        self.assertEqual(len(dataset), 4)
        first = dataset[0]
        self.assertEqual(dataset._loaded_ordinal, 0)
        third = dataset[2]
        self.assertEqual(dataset._loaded_ordinal, 1)
        self.assertIn("query_index", first)
        self.assertNotIn("query_indices", first)
        np.testing.assert_array_equal(first["query_mu"], self.val_mu[int(first["query_index"])])
        np.testing.assert_array_equal(third["query_mu"], self.val_mu[int(third["query_index"])])
        with self.assertRaises(TestIsolationError):
            CompactShardDataset(self.cache, "test")

    def test_identity_drift_and_reordered_queries_are_rejected(self):
        manifest = self._build()
        with self.assertRaises(CacheIdentityError):
            self._build(config={"dataset": "changed", "test_loaded": 0})

        train_queries = choose_query_indices(7, 6, 73)[::-1]
        val_queries = choose_query_indices(4, 4, 74)
        with self.assertRaises(CacheIdentityError):
            build_compact_retrieval_cache(
                self.memory / "train.npz",
                self.memory / "val.npz",
                self.cache,
                train_query_indices=train_queries,
                val_query_indices=val_queries,
                top_k=2,
                shard_size=2,
                seed=73,
                config=self.kwargs["config"],
                candidate_chunk_size=3,
                stats_chunk_size=2,
                include_residual_l1=True,
            )
        self.assertEqual(validate_cache(self.cache)["identity"], manifest["identity"])

    def test_corruption_is_rejected_and_not_overwritten(self):
        manifest = self._build()
        shard = self.cache / manifest["splits"]["train"]["shards"][0]["path"]
        with shard.open("ab") as handle:
            handle.write(b"corruption")
        corrupted_digest = sha256_file(shard)
        with self.assertRaises(CacheCorruptionError):
            validate_cache(self.cache)
        with self.assertRaises(CacheCorruptionError):
            self._build()
        self.assertEqual(sha256_file(shard), corrupted_digest)

    def test_archive_and_metadata_test_claims_fail_closed(self):
        with self.assertRaises(TestIsolationError):
            self._build(config={"test_mse": 0.1})
        with self.assertRaises(TestIsolationError):
            self._build(config={"test_loaded": 1})

        isolated = self.root / "isolated"
        isolated.mkdir()
        np.savez(
            isolated / "train.npz",
            x=self.train_x,
            mu=self.train_mu,
            residual=self.train_residual,
            test_metric=np.asarray(1.0),
        )
        np.savez(isolated / "val.npz", x=self.val_x, mu=self.val_mu, residual=self.val_residual)
        with self.assertRaises(TestIsolationError):
            build_compact_cache(isolated, self.root / "bad-cache", **self.kwargs)

        with self.assertRaises(TestIsolationError):
            build_compact_retrieval_cache(
                self.memory / "train.npz",
                self.memory / "test.npz",
                self.root / "other-cache",
                train_query_indices=[0, 1],
                val_query_indices=[0, 1],
                top_k=1,
                shard_size=1,
                seed=1,
            )

    def test_expected_archive_hash_and_schema_drift_fail_closed(self):
        train_hash = sha256_file(self.memory / "train.npz")
        val_hash = sha256_file(self.memory / "val.npz")
        manifest = self._build(expected_train_sha256=train_hash, expected_val_sha256=val_hash)
        self.assertEqual(manifest["immutable"]["archives"]["train"]["sha256"], train_hash)
        with self.assertRaises(CacheIdentityError):
            build_compact_cache(
                self.memory,
                self.root / "wrong-hash",
                **dict(self.kwargs, expected_train_sha256="0" * 64),
            )

        self.val_x = self.val_x[:, :, :1]
        self.val_mu = self.val_mu[:, :, :1]
        self.val_residual = self.val_residual[:, :, :1]
        self._write_archives()
        with self.assertRaises(CacheCorruptionError):
            build_compact_cache(self.memory, self.root / "schema-drift", **self.kwargs)

    def test_manifest_reordering_and_incompleteness_are_rejected(self):
        manifest = self._build()
        manifest_path = self.cache / "manifest.json"
        manifest["splits"]["train"]["shards"].reverse()
        # Reordering manifest entries alone is normalized by ordinal and safe.
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        validate_cache(self.cache)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["splits"]["train"]["shards"].pop()
        manifest["state"] = "building"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(CacheIncompleteError):
            validate_cache(self.cache)

    def test_symlink_archives_and_unsafe_shard_paths_fail_before_use(self):
        linked = self.root / "linked-memory"
        linked.mkdir()
        os.symlink(self.memory / "train.npz", linked / "train.npz")
        os.symlink(self.memory / "val.npz", linked / "val.npz")
        with self.assertRaisesRegex(TestIsolationError, "symbolic link"):
            build_compact_cache(linked, self.root / "linked-cache", **self.kwargs)

        manifest = self._build()
        manifest_path = self.cache / "manifest.json"
        manifest["splits"]["train"]["shards"][0]["path"] = "../test.npz"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(CacheCorruptionError, "invalid shard path"):
            validate_cache(self.cache)

    def test_immutable_residual_stats_and_fast_reuse_are_bound(self):
        train_hash = sha256_file(self.memory / "train.npz")
        val_hash = sha256_file(self.memory / "val.npz")
        manifest = self._build(
            expected_train_sha256=train_hash,
            expected_val_sha256=val_hash,
        )
        reused = reuse_compact_cache(
            self.memory,
            self.cache,
            max_train_queries=6,
            max_val_queries=4,
            top_k=2,
            shard_size=2,
            seed=73,
            config=self.kwargs["config"],
            candidate_chunk_size=3,
            include_residual_l1=True,
            expected_train_sha256=train_hash,
            expected_val_sha256=val_hash,
        )
        self.assertEqual(reused["identity"], manifest["identity"])
        with self.assertRaises(CacheIdentityError):
            reuse_compact_cache(
                self.memory,
                self.cache,
                max_train_queries=6,
                max_val_queries=4,
                top_k=2,
                shard_size=2,
                seed=73,
                config={"dataset": "drift", "test_loaded": 0},
                candidate_chunk_size=3,
                include_residual_l1=True,
                expected_train_sha256=train_hash,
                expected_val_sha256=val_hash,
            )

        tampered = json.loads((self.cache / "manifest.json").read_text(encoding="utf-8"))
        tampered["residual_mean"][0] += 1.0
        (self.cache / "manifest.json").write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaisesRegex(CacheCorruptionError, "residual statistics"):
            validate_cache(self.cache)


if __name__ == "__main__":
    unittest.main()
