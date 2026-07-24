import unittest

import numpy as np

from tools.verify_r3ddiff_full_parts import (
    QUANTILES,
    aggregate,
    authoritative_target,
    pinball_sum,
    process_part,
    quantiles_from_sorted,
)


class IndependentFullPartVerificationTest(unittest.TestCase):
    def test_authoritative_target_supports_exact_reconstruction(self):
        import tempfile
        from pathlib import Path

        mu = np.array([[[0.1, 0.2]]], dtype=np.float32)
        residual = np.array([[[0.3, -0.4]]], dtype=np.float32)
        y = np.array([[[9.0, 8.0]]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "memory.npz"
            np.savez(path, mu=mu, residual=residual, y=y)
            with np.load(path, allow_pickle=False) as memory:
                direct, direct_mu = authoritative_target(memory, "y")
                reconstructed, reconstructed_mu = authoritative_target(memory, "mu_plus_residual")
        np.testing.assert_array_equal(direct, y)
        np.testing.assert_array_equal(direct_mu, mu)
        np.testing.assert_array_equal(reconstructed, (mu + residual).astype(np.float32))
        np.testing.assert_array_equal(reconstructed_mu, mu)

    def test_quantiles_match_numpy_linear(self):
        rng = np.random.default_rng(3)
        values = rng.normal(size=(2, 100, 4, 3)).astype(np.float32)
        actual = quantiles_from_sorted(np.sort(values, axis=1), QUANTILES)
        expected = np.quantile(values, QUANTILES, axis=1)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)

    def test_process_and_aggregate_match_direct_definitions(self):
        rng = np.random.default_rng(5)
        samples = rng.normal(size=(3, 9, 4, 2)).astype(np.float32)
        target = rng.normal(size=(3, 4, 2)).astype(np.float32)
        mu = rng.normal(size=(3, 4, 2)).astype(np.float32)
        import tempfile
        from pathlib import Path
        from tools.verify_r3ddiff_full_parts import array_sha256

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "part_00000.npz"
            np.savez(path, samples=samples, target=target, mu=mu)
            row = process_part(path, 0, 0, array_sha256(target), array_sha256(mu), 1.5, 0.25)
        self.assertEqual(row["samples_hash"], array_sha256(samples))
        metrics = aggregate([row])

        center = samples.mean(axis=1)
        deviation = samples - center[:, None]
        common = deviation.mean(axis=-1, keepdims=True)
        scaled = center[:, None] + 1.5 * common + 0.25 * (deviation - common)
        mean_pred = scaled.mean(axis=1)
        self.assertAlmostEqual(metrics["base_mse"], float(np.square(mu - target).mean()), delta=1e-6)
        self.assertAlmostEqual(metrics["sample_mean_mse"], float(np.square(mean_pred - target).mean()), delta=1e-6)

        term1 = np.abs(scaled - target[:, None]).mean()
        n = scaled.shape[1]
        coef = (2 * np.arange(1, n + 1) - n - 1).reshape(1, n, 1, 1)
        term2 = (coef * np.sort(scaled, axis=1)).sum() / (target.size * n * n)
        self.assertAlmostEqual(metrics["sample_crps"], float(term1 - term2), delta=1e-6)

        scaled_sum = scaled.sum(axis=-1)
        target_sum = target.sum(axis=-1)
        forecasts = np.quantile(scaled_sum, QUANTILES, axis=1)
        expected_sum = pinball_sum(target_sum, forecasts, QUANTILES) / np.abs(target_sum).sum() / len(QUANTILES)
        self.assertAlmostEqual(metrics["crps_sum_quantile_d3u"], expected_sum, delta=1e-6)

    def test_rejects_memory_order_mismatch(self):
        rng = np.random.default_rng(7)
        samples = rng.normal(size=(1, 5, 2, 2)).astype(np.float32)
        target = rng.normal(size=(1, 2, 2)).astype(np.float32)
        mu = rng.normal(size=(1, 2, 2)).astype(np.float32)
        import tempfile
        from pathlib import Path
        from tools.verify_r3ddiff_full_parts import array_sha256

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "part_00000.npz"
            np.savez(path, samples=samples, target=target, mu=mu)
            with self.assertRaisesRegex(ValueError, "memory order/content mismatch"):
                process_part(path, 0, 0, "0" * 64, array_sha256(mu), 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
