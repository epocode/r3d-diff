import os
import tempfile
import unittest
from argparse import Namespace

import numpy as np
import torch

from tools.calibrate_r3ddiff_sampling import (
    INDEXED_SEED_MODE,
    PAIR_CACHE_IDENTITY_VERSION,
    indexed_chunk_seed,
    pair_cache_identity,
    valid_sample_chunk,
    validate_existing_sample_part,
    validate_pair_cache_identity,
)


class R3DDiffResumeSafetyTest(unittest.TestCase):
    def test_indexed_chunk_seed_is_stable_and_index_specific(self):
        base = indexed_chunk_seed(2021, "test", 7, 0, 100)
        self.assertEqual(base, indexed_chunk_seed(2021, "test", 7, 0, 100))
        variants = {
            indexed_chunk_seed(2021, "val", 7, 0, 100),
            indexed_chunk_seed(2021, "test", 8, 0, 100),
            indexed_chunk_seed(2021, "test", 7, 50, 100),
            indexed_chunk_seed(2021, "test", 7, 0, 50),
        }
        self.assertNotIn(base, variants)
        self.assertEqual(len(variants), 4)

    def test_indexed_seed_replay_is_independent_of_resume_order(self):
        def draw(part_index):
            seed = indexed_chunk_seed(2021, "test", part_index, 0, 100)
            torch.manual_seed(seed)
            return torch.randn(3, 5)

        uninterrupted = {part_index: draw(part_index) for part_index in range(4)}
        resumed = {part_index: draw(part_index) for part_index in (3, 1, 2, 0)}
        for part_index in uninterrupted:
            self.assertTrue(torch.equal(uninterrupted[part_index], resumed[part_index]))

    def test_pair_cache_identity_binds_memory_content_and_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            for split, value in (("train", 1.0), ("test", 2.0)):
                np.savez_compressed(
                    os.path.join(root, "{}.npz".format(split)),
                    x=np.full((2, 3), value, dtype=np.float32),
                )
            with open(os.path.join(root, "setting.txt"), "w", encoding="utf-8") as handle:
                handle.write("traffic fixture\n")
            args = Namespace(max_queries=0, top_k=5)
            saved = Namespace(
                memory_dir=root,
                top_k=5,
                max_channels=0,
                pair_corr_channels=64,
                tau_future=0.75,
                tau_residual=0.5,
            )
            first = pair_cache_identity(args, saved, "test", 2023)
            self.assertEqual(first, pair_cache_identity(args, saved, "test", 2023))
            pairs = {
                "pair_cache_identity_version": np.array(PAIR_CACHE_IDENTITY_VERSION, dtype=np.int64),
                "pair_cache_identity": np.array(first),
            }
            validate_pair_cache_identity(pairs, first, "fixture.npz")
            with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
                validate_pair_cache_identity(pairs, "different", "fixture.npz")

            np.savez_compressed(
                os.path.join(root, "test.npz"),
                x=np.full((2, 3), 3.0, dtype=np.float32),
            )
            self.assertNotEqual(first, pair_cache_identity(args, saved, "test", 2023))

    def test_chunk_validation_includes_seed_metadata(self):
        shape = (2, 3, 4, 5)
        chunk = {
            "residual_samples": np.zeros(shape, dtype=np.float32),
            "sample_offset": np.array(0, dtype=np.int64),
            "sample_chunk_size": np.array(3, dtype=np.int64),
            "rng_seed_mode": np.array(INDEXED_SEED_MODE),
            "rng_seed": np.array(17, dtype=np.int64),
        }
        self.assertTrue(valid_sample_chunk(chunk, shape, 0, 3, INDEXED_SEED_MODE, 17))
        self.assertFalse(valid_sample_chunk(chunk, shape, 0, 3, INDEXED_SEED_MODE, 18))

    def test_strict_part_validation_rejects_order_or_seed_drift(self):
        samples = np.zeros((2, 3, 4, 5), dtype=np.float32)
        target = np.arange(40, dtype=np.float32).reshape(2, 4, 5)
        mu = target + np.float32(0.5)
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "part_00000.npz")
            np.savez_compressed(
                path,
                samples=samples,
                target=target,
                mu=mu,
                prior_y=mu,
                sample_chunk_size=np.array(3, dtype=np.int64),
                split_name=np.array("test"),
                part_index=np.array(0, dtype=np.int64),
                rng_seed_mode=np.array(INDEXED_SEED_MODE),
            )
            part = validate_existing_sample_part(
                path,
                samples.shape,
                target,
                mu,
                3,
                "test",
                0,
                INDEXED_SEED_MODE,
            )
            self.assertEqual(part["samples"].shape, samples.shape)
            with self.assertRaisesRegex(RuntimeError, "target/mu order mismatch"):
                validate_existing_sample_part(
                    path,
                    samples.shape,
                    target[::-1],
                    mu,
                    3,
                    "test",
                    0,
                    INDEXED_SEED_MODE,
                )
            with self.assertRaisesRegex(RuntimeError, "RNG seed mode mismatch"):
                validate_existing_sample_part(
                    path,
                    samples.shape,
                    target,
                    mu,
                    3,
                    "test",
                    0,
                    "different_mode",
                )


if __name__ == "__main__":
    unittest.main()
