import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.sample_r3ddiff_compact_validation import AtomicPartWriter


def arrays(seed=7):
    rng = np.random.default_rng(seed)
    return {
        "samples": rng.standard_normal((2, 3, 4, 5), dtype=np.float32),
        "target": rng.standard_normal((2, 4, 5), dtype=np.float32),
        "part_index": np.array(0, dtype=np.int64),
    }


def assert_equal(test, path: Path, expected):
    with np.load(path, allow_pickle=False) as loaded:
        test.assertEqual(set(loaded.files), set(expected))
        for key, value in expected.items():
            test.assertTrue(np.array_equal(loaded[key], value), key)


class AtomicPartWriterTest(unittest.TestCase):
    def test_stored_and_deflated_parts_are_numerically_identical(self):
        expected = arrays()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, compressed in (("deflated.npz", True), ("stored.npz", False)):
                path = root / name
                writer = AtomicPartWriter(asynchronous=False, compressed=compressed)
                digest, prior = writer.submit(path, expected, lambda p=path: assert_equal(self, p, expected))
                self.assertIsNone(prior)
                self.assertTrue(digest)
                self.assertIsNone(writer.close())
                assert_equal(self, path, expected)

    def test_async_writer_bounds_queue_and_preserves_commit_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            writer = AtomicPartWriter(asynchronous=True, compressed=False)
            first, second = arrays(1), arrays(2)
            path0, path1 = root / "part_00000.npz", root / "part_00001.npz"
            self.assertEqual(writer.submit(path0, first, lambda: assert_equal(self, path0, first)), (None, None))
            digest, prior = writer.submit(path1, second, lambda: assert_equal(self, path1, second))
            self.assertIsNone(digest)
            self.assertTrue(prior)
            self.assertTrue(writer.close())
            assert_equal(self, path0, first)
            assert_equal(self, path1, second)


if __name__ == "__main__":
    unittest.main()
