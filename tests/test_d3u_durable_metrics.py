import json
import os
import sys
import tempfile
import unittest

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D3U_ROOT = os.path.join(REPO_ROOT, "third_party", "D3U")
if D3U_ROOT not in sys.path:
    sys.path.insert(0, D3U_ROOT)

from utils.durable_metrics import (  # noqa: E402
    DurableMetricCache,
    batch_metric_state,
    merge_metric_states,
)


def legacy_metrics(samples, target):
    samples = samples.astype(np.float32)
    target = target.astype(np.float32)
    num_samples = samples.shape[1]
    mean = samples.mean(axis=1)
    term1 = np.abs(samples - target[:, None]).mean()
    pairwise = np.abs(samples[:, :, None] - samples[:, None, :]).mean()
    quantile_score = 0.0
    quantile_sum_score = 0.0
    target_sum = target.sum(axis=-1)
    for q in np.arange(0.05, 1.0, 0.05):
        q_pred = np.quantile(samples, q, axis=1)
        quantile_score += 2.0 * np.sum(
            np.abs((q_pred - target) * ((target <= q_pred).astype(np.float32) - q))
        )
        q_sum = np.quantile(samples.sum(axis=-1), q, axis=1)
        quantile_sum_score += 2.0 * np.sum(
            np.abs((q_sum - target_sum) * ((target_sum <= q_sum).astype(np.float32) - q))
        )
    q_all = np.quantile(samples, np.arange(0.05, 1.0, 0.05), axis=1)
    return {
        "rows": target.shape[0],
        "num_samples": num_samples,
        "mse": np.square(mean - target).mean(),
        "mae": np.abs(mean - target).mean(),
        "crps_sample": term1 - 0.5 * pairwise,
        "crps_quantile_d3u": quantile_score / np.abs(target).sum() / 19.0,
        "crps_sum_quantile_d3u": quantile_sum_score / np.abs(target_sum).sum() / 19.0,
        "picp90": ((target >= q_all[0]) & (target <= q_all[-1])).mean(),
        "sample_std_mean": samples.std(axis=1).mean(),
    }


class D3UDurableMetricsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2021)
        self.samples = rng.normal(size=(5, 7, 4, 3)).astype(np.float32)
        self.target = rng.normal(size=(5, 4, 3)).astype(np.float32)

    def test_merge_matches_direct_legacy_metrics(self):
        states = [
            batch_metric_state(self.samples[:2], self.target[:2]),
            batch_metric_state(self.samples[2:], self.target[2:]),
        ]
        actual = merge_metric_states(states)
        expected = legacy_metrics(self.samples, self.target)
        for key in expected:
            if isinstance(expected[key], (int, np.integer)):
                self.assertEqual(actual[key], expected[key])
            else:
                self.assertAlmostEqual(actual[key], float(expected[key]), places=6, msg=key)

    def test_cache_resumes_and_finalizes_only_when_complete(self):
        manifest = {"expected_parts": 2, "setting": "fixture"}
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = DurableMetricCache(tmpdir, manifest)
            cache.write_part(0, batch_metric_state(self.samples[:2], self.target[:2]))
            self.assertTrue(cache.has_part(0))
            self.assertEqual(cache.completed_parts(), 1)
            with self.assertRaises(RuntimeError):
                cache.finalize()

            resumed = DurableMetricCache(tmpdir, manifest)
            resumed.write_part(1, batch_metric_state(self.samples[2:], self.target[2:]))
            metrics = resumed.finalize()
            self.assertEqual(metrics["rows"], 5)
            with open(os.path.join(tmpdir, "metrics.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["rows"], 5)

    def test_manifest_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            DurableMetricCache(tmpdir, {"expected_parts": 1, "setting": "one"})
            with self.assertRaises(RuntimeError):
                DurableMetricCache(tmpdir, {"expected_parts": 1, "setting": "two"})


if __name__ == "__main__":
    unittest.main()
