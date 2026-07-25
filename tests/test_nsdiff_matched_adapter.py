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

    def test_ettm1_split_matches_calendar_boundaries_without_test_object(self):
        ranges = adapter.split_ranges("ETTm1", 69680, window=336, horizon=1, steps=192)
        self.assertEqual(ranges["train"], [0, 34560])
        self.assertEqual(ranges["val"], [34224, 46080])
        self.assertEqual(ranges["test_boundary_only"], [45744, 57600])

    def test_loader_smoke_uses_local_data_and_forbids_test_loader(self):
        with tempfile.TemporaryDirectory() as root:
            rc = adapter.main(["loader-smoke", "--dataset", "ETTm1", "--batch-size", "2", "--output", os.path.join(root, "out.json")])
            self.assertEqual(rc, 0)
            with open(os.path.join(root, "out.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            row = payload["datasets"]["ETTm1"]
            self.assertEqual(row["test_access"], "forbidden")
            self.assertFalse(row["test_dataset_instantiated"])
            self.assertFalse(row["test_loader_instantiated"])
            self.assertEqual(row["train_batch_shapes"][0], [2, 336, 7])
            self.assertEqual(row["train_batch_shapes"][1], [2, 192, 7])
            self.assertEqual(row["val_batch_shapes"][0], [2, 336, 7])
            self.assertEqual(row["val_batch_shapes"][1], [2, 192, 7])
            self.assertEqual(row["scaler"]["fit_source"], "train_subset_only")

    def test_train_val_guard_does_not_start_training_or_touch_test(self):
        with tempfile.TemporaryDirectory() as root:
            output_root = os.path.join(root, "run")
            rc = adapter.main([
                "train-val",
                "--dataset",
                "ETTm1",
                "--batch-size",
                "2",
                "--output-root",
                output_root,
                "--output",
                os.path.join(root, "guard.json"),
            ])
            self.assertEqual(rc, 0)
            with open(os.path.join(root, "guard.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertFalse(payload["long_training_started"])
            self.assertFalse(payload["formal_execution_authorized_by_flag"])
            self.assertEqual(payload["test_access"], "forbidden")
            self.assertFalse(payload["test_dataset_instantiated"])
            self.assertFalse(payload["test_loader_instantiated"])
            self.assertEqual(payload["window_counts"]["train"], 34033)
            self.assertTrue(os.path.exists(os.path.join(output_root, "train_val_guard.json")))

    def test_no_test_forecast_blocks_test_method(self):
        cls = adapter.build_no_test_nsdiff_forecast_class("/root/coding/NsDiff")
        exp = cls()
        self.assertTrue(hasattr(exp, "run_train_val_no_test"))
        with self.assertRaisesRegex(RuntimeError, "forbids _test"):
            exp._test()

    def test_launch_protocol_train_command_uses_guarded_no_test_entrypoint(self):
        with tempfile.TemporaryDirectory() as root:
            output = os.path.join(root, "protocol.json")
            rc = adapter.main(["launch-protocol", "--dataset", "ETTm1", "--output", output])
            self.assertEqual(rc, 0)
            with open(output, encoding="utf-8") as handle:
                payload = json.load(handle)
            train_command = payload["commands"]["train_val"]
            self.assertIn("train-val", train_command)
            self.assertIn("--confirm-long-run", train_command)
            self.assertIn("--num-worker 0", train_command)
            self.assertIn("--device cuda:0", train_command)
            self.assertFalse(payload["formal_execution_authorized"])


if __name__ == "__main__":
    unittest.main()
