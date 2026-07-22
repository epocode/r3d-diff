import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.r3ddiff_compact_cache import build_compact_retrieval_cache
from tools.r3ddiff_compact_test_cache import (
    TestCompactShardDataset,
    build_test_cache,
    file_sha256,
    validate_test_cache,
    zip_directory_identity,
)
from tools.sample_r3ddiff_compact_test import _selection, indexed_test_seed


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts/r3ddiff/eval_traffic_single_seed_diagnostic_test.sh"
PROTOCOL = REPO_ROOT / "r3ddiff_analysis/traffic_single_seed_diagnostic_test_protocol_v1.json"
SELECTION = (
    REPO_ROOT
    / "r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_validation_v1/20260719T103244Z/validation_selection.json"
)


def write_split(path, rows, seq_len=3, pred_len=2, channels=2, offset=0.0):
    base = np.arange(rows * seq_len * channels, dtype=np.float32).reshape(rows, seq_len, channels)
    x = base + np.float32(offset)
    mu = np.full((rows, pred_len, channels), offset, dtype=np.float32)
    residual = np.arange(rows * pred_len * channels, dtype=np.float32).reshape(rows, pred_len, channels)
    residual = residual / np.float32(10.0) + np.float32(offset)
    np.savez(path, x=x, mu=mu, residual=residual)


class TrafficDiagnosticTestPreparationTest(unittest.TestCase):
    def build_fixture(self, root):
        memory = root / "memory"
        memory.mkdir()
        train, val, test = memory / "train.npz", memory / "val.npz", memory / "test.npz"
        write_split(train, 6, offset=0.0)
        write_split(val, 3, offset=0.25)
        write_split(test, 5, offset=100.0)
        training_cache = root / "training_cache"
        training_manifest = build_compact_retrieval_cache(
            train,
            val,
            training_cache,
            train_query_indices=np.arange(6),
            val_query_indices=np.arange(3),
            top_k=2,
            shard_size=2,
            seed=2021,
            config={"fixture": True, "test_loaded": 0},
            candidate_chunk_size=2,
            stats_chunk_size=2,
        )
        return memory, train, test, training_cache, training_manifest

    def test_test_cache_interrupt_resume_and_train_only_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory, train, test, training_cache, training_manifest = self.build_fixture(root)
            kwargs = dict(
                train_archive=train,
                test_archive=test,
                training_cache_manifest=training_cache / "manifest.json",
                cache_dir=root / "test_cache",
                expected_train_size=train.stat().st_size,
                expected_test_size=test.stat().st_size,
                expected_train_sha256=file_sha256(train),
                expected_train_zip_identity=zip_directory_identity(train),
                expected_test_zip_identity=zip_directory_identity(test),
                expected_training_cache_manifest_sha256=file_sha256(training_cache / "manifest.json"),
                expected_training_cache_identity=training_manifest["identity"],
                expected_test_queries=5,
                protocol_sha256="a" * 64,
                validation_selection_sha256="b" * 64,
                shard_size=2,
            )
            interrupted = build_test_cache(**kwargs, max_new_shards=1)
            self.assertEqual(interrupted["state"], "building")
            first_path = root / "test_cache/shards/test-00000.npz"
            first_hash = file_sha256(first_path)
            complete = build_test_cache(**kwargs)
            self.assertEqual(complete["state"], "complete")
            self.assertEqual(file_sha256(first_path), first_hash)
            verified = validate_test_cache(root / "test_cache", complete["identity"])
            dataset = TestCompactShardDataset(root / "test_cache", verified)
            self.assertEqual(len(dataset), 5)
            self.assertEqual([int(dataset[i]["query_index"]) for i in range(5)], list(range(5)))
            train_residual = np.load(train)["residual"]
            retrieved = np.stack([dataset[i]["retrieved_residual"] for i in range(5)])
            self.assertTrue(np.isin(retrieved.reshape(-1), train_residual.reshape(-1)).all())

    def test_test_archive_identity_mismatch_fails_before_cache_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _memory, train, test, training_cache, training_manifest = self.build_fixture(root)
            with self.assertRaises(Exception):
                build_test_cache(
                    train_archive=train,
                    test_archive=test,
                    training_cache_manifest=training_cache / "manifest.json",
                    cache_dir=root / "test_cache",
                    expected_train_size=train.stat().st_size,
                    expected_test_size=test.stat().st_size,
                    expected_train_sha256=file_sha256(train),
                    expected_train_zip_identity=zip_directory_identity(train),
                    expected_test_zip_identity="0" * 64,
                    expected_training_cache_manifest_sha256=file_sha256(training_cache / "manifest.json"),
                    expected_training_cache_identity=training_manifest["identity"],
                    expected_test_queries=5,
                    protocol_sha256="a" * 64,
                    validation_selection_sha256="b" * 64,
                    shard_size=2,
                )
            self.assertFalse((root / "test_cache/manifest.json").exists())

    def test_validation_selection_is_exactly_frozen(self):
        value = _selection(
            SELECTION,
            "96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb",
            "f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067",
        )
        self.assertEqual(value["selected_power"], 2.0)
        self.assertEqual(value["raw_row_retained"], {"sum_scale": 1.0, "residual_scale": 1.0})
        self.assertEqual(
            [(r["best_sum_scale"], r["best_residual_scale"]) for r in value["metric_specific_calibration"]],
            [(1.5, 0.25), (1.5, 0.25)],
        )
        self.assertEqual(
            [(r["metric"], r["metric_key"]) for r in value["metric_specific_calibration"]],
            [("crps", "val_crps_sample"), ("crps_sum", "val_crps_sum_quantile_d3u")],
        )

    def test_indexed_test_seed_is_split_bound_and_part_stable(self):
        self.assertEqual(indexed_test_seed(2021, 7), indexed_test_seed(2021, 7))
        self.assertNotEqual(indexed_test_seed(2021, 7), indexed_test_seed(2021, 8))

    def test_protocol_labels_and_resource_gate(self):
        value = json.loads(PROTOCOL.read_text())
        self.assertEqual(value["evidence"]["evidence_class"], "single_seed_diagnostic_standard_test")
        self.assertEqual(value["evidence"]["paper_level_eligible"], 0)
        self.assertTrue(value["scope"]["validation_reselection_forbidden"])
        self.assertEqual(value["execution"]["maximum_output_gib"], 240)
        self.assertEqual(value["data"]["retrieval"]["memory_split"], "train_only")

    def test_default_dry_run_is_non_mutating_and_does_not_open_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "test_output"
            result = subprocess.run(
                ["bash", str(RUNNER)],
                cwd=REPO_ROOT,
                env={"PATH": "/usr/bin:/bin", "OUTPUT_ROOT": str(output)},
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("test archive was not opened", result.stdout)
            self.assertIn("paper_level_eligible=0", result.stdout)
            self.assertFalse(output.exists())

    def test_full_mode_requires_confirmation_before_any_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "test_output"
            result = subprocess.run(
                ["bash", str(RUNNER)],
                cwd=REPO_ROOT,
                env={
                    "PATH": "/usr/bin:/bin",
                    "MODE": "full",
                    "RUN_ID": "20260720T120000Z",
                    "OUTPUT_ROOT": str(output),
                },
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CONFIRM_LONG_TRAFFIC_TEST", result.stderr)
            self.assertFalse(output.exists())

    def test_runner_has_fail_closed_gpu_and_no_cpu_fallback(self):
        source = RUNNER.read_text()
        self.assertIn('PYTHONPATH="${REPO_ROOT}"', source)
        self.assertIn("clocks_throttle_reasons.sw_thermal_slowdown", source)
        self.assertIn("ACK_HISTORICALLY_TEST_EXPOSED", source)

    def test_runner_locks_the_current_sampler_identity(self):
        source = RUNNER.read_text()
        expected = next(
            line.split("=", 1)[1]
            for line in source.splitlines()
            if line.startswith("EXPECTED_SAMPLER_SHA256=")
        )
        self.assertEqual(expected, file_sha256(REPO_ROOT / "tools/sample_r3ddiff_compact_test.py"))
        self.assertIn("ACK_RESOURCE_BUDGET=24H_240G", source)
        self.assertNotIn("--device cpu", source)


if __name__ == "__main__":
    unittest.main()
