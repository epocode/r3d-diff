import json
import os
import tempfile
import unittest

import numpy as np

from tools import run_nsdiff_matched_336_192 as adapter


class NsDiffMatchedAdapterTest(unittest.TestCase):
    def test_nsdiff_to_r3d_samples_transposes_bhcs_to_bshc(self):
        pred = np.arange(2 * 4 * 3 * 5, dtype=np.float32).reshape(2, 4, 3, 5)
        converted = adapter.nsdiff_to_r3d_samples(pred)
        self.assertEqual(converted.shape, (2, 5, 4, 3))
        self.assertEqual(float(converted[1, 2, 3, 0]), float(pred[1, 3, 0, 2]))

    def test_validate_raw_ensemble_rejects_wrong_sample_count(self):
        samples = np.zeros((2, 99, 192, 3), dtype=np.float32)
        target = np.zeros((2, 192, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "sample count mismatch"):
            adapter.validate_raw_ensemble(samples, target)

    def test_frozen_args_rejects_protocol_drift(self):
        class Args:
            seq_len = 168
            pred_len = 192
            features = "M"
            samples = 100
            diffusion_steps = 20

        with self.assertRaisesRegex(RuntimeError, "Frozen protocol mismatch"):
            adapter.ensure_frozen_args(Args())

    def test_stock_nsdiff_runner_test_calls_are_detected(self):
        calls = adapter.audit_stock_test_calls("/root/coding/NsDiff")
        self.assertTrue(calls)
        self.assertTrue(any(call["function"] == "run" for call in calls))

    def test_synthetic_validation_export_scores_same_raw_ensemble(self):
        with tempfile.TemporaryDirectory() as root:
            rc = adapter.main(
                [
                    "synthetic-validation-export",
                    "--output-root",
                    root,
                    "--rows",
                    "2",
                    "--channels",
                    "3",
                    "--seed",
                    "7",
                ]
            )
            self.assertEqual(rc, 0)
            manifest_path = os.path.join(root, "validation_smoke_manifest.json")
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.assertEqual(manifest["test_access"], "forbidden")
            self.assertEqual(manifest["shape"]["r3d_samples_bshc"], [2, 100, 192, 3])
            metrics = manifest["metrics_from_same_raw_ensemble"]
            for key in ("sample_mean_mse", "sample_mean_mae", "crps_sample", "crps_sum_quantile_d3u", "picp90"):
                self.assertIn(key, metrics)
                self.assertTrue(np.isfinite(metrics[key]), key)


if __name__ == "__main__":
    unittest.main()
