import json
import os
import tempfile
import unittest
from unittest import mock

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

    def test_cuda_device_request_supports_four_gpu_dataparallel_form(self):
        self.assertEqual(adapter.parse_cuda_device_ids("cuda:0,1,2,3"), [0, 1, 2, 3])
        self.assertEqual(adapter.primary_cuda_device("cuda:0,1,2,3"), "cuda:0")
        self.assertEqual(adapter.canonical_device_request("cuda:0,cuda:2"), "cuda:0,2")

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
            self.assertEqual(payload["training_request"]["device"], "cuda:0,1,2,3")
            self.assertEqual(payload["training_request"]["parallel_mode"], "torch.nn.DataParallel")
            self.assertEqual(payload["window_counts"]["train"], 34033)
            self.assertTrue(os.path.exists(os.path.join(output_root, "train_val_guard.json")))

    def test_test_loader_uses_train_scaler_and_expected_ettm1_count(self):
        built = adapter.build_test_loader_with_train_scaler("ETTm1", adapter.REPO_ROOT / "dataset", batch_size=2, num_workers=0)
        self.assertEqual(len(built["test_dataset"]), 11329)
        self.assertEqual(built["ranges"]["test_boundary_only"], [45744, 57600])
        batch = next(iter(built["test_loader"]))
        self.assertEqual(adapter.tensor_shape(batch[0]), [2, 336, 7])
        self.assertEqual(adapter.tensor_shape(batch[1]), [2, 192, 7])
        self.assertEqual(adapter.tensor_shape(built["scaler"].mean), [7])

    def test_write_sample_part_and_existing_part_rows_validate_shape(self):
        with tempfile.TemporaryDirectory() as root:
            part = os.path.join(root, "part_00000.npz")
            samples = np.zeros((2, 100, 192, 7), dtype=np.float32)
            target = np.zeros((2, 192, 7), dtype=np.float32)
            center = samples.mean(axis=1)
            adapter.write_sample_part(
                part,
                samples=samples,
                target=target,
                mu=center,
                prior_y=center,
                split_name="test",
                query_indices=np.arange(2),
                metadata={"test_access": "unit"},
            )
            self.assertEqual(adapter.existing_part_rows(part, 100, 192, 7), 2)
            self.assertIsNone(adapter.existing_part_rows(part, 99, 192, 7))

    def test_frozen_test_protocol_without_confirm_does_not_access_test(self):
        with tempfile.TemporaryDirectory() as root:
            freeze_path = os.path.join(root, "validation_freeze.json")
            ckpts = {
                "model": os.path.join(root, "model.pth"),
                "cond_pred_model": os.path.join(root, "cond_pred_model.pth"),
                "cond_pred_model_g": os.path.join(root, "cond_pred_model_g.pth"),
            }
            for path in ckpts.values():
                open(path, "wb").close()
            with open(freeze_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "status": "validation_freeze_complete",
                        "test_access": "forbidden",
                        "selection_metric": "val.crps",
                        "best_val_crps": 0.4,
                        "best_checkpoints": ckpts,
                    },
                    handle,
                )
            output = os.path.join(root, "protocol.json")
            rc = adapter.main(
                [
                    "frozen-test",
                    "--dataset",
                    "ETTm1",
                    "--validation-freeze",
                    freeze_path,
                    "--output-root",
                    os.path.join(root, "out"),
                    "--output",
                    output,
                ]
            )
            self.assertEqual(rc, 0)
            with open(output, encoding="utf-8") as handle:
                protocol = json.load(handle)
            self.assertFalse(protocol["test_access_authorized"])
            self.assertEqual(protocol["status"], "frozen_test_protocol_requires_confirmation")
            self.assertEqual(protocol["test_export"]["raw_samples_shape"], "(B,S,H,C)")

    def test_frozen_test_parser_supplies_train_object_defaults(self):
        parser_exit = adapter.main
        with tempfile.TemporaryDirectory() as root:
            freeze_path = os.path.join(root, "validation_freeze.json")
            ckpts = {
                "model": os.path.join(root, "model.pth"),
                "cond_pred_model": os.path.join(root, "cond_pred_model.pth"),
                "cond_pred_model_g": os.path.join(root, "cond_pred_model_g.pth"),
            }
            for path in ckpts.values():
                open(path, "wb").close()
            with open(freeze_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "status": "validation_freeze_complete",
                        "test_access": "forbidden",
                        "selection_metric": "val.crps",
                        "best_val_crps": 0.4,
                        "best_checkpoints": ckpts,
                    },
                    handle,
                )
            with mock.patch.object(adapter, "test_protocol") as mocked:
                mocked.return_value = 0
                rc = parser_exit(
                    [
                        "frozen-test",
                        "--dataset",
                        "ETTm1",
                        "--validation-freeze",
                        freeze_path,
                        "--output-root",
                        os.path.join(root, "out"),
                    ]
                )
            self.assertEqual(rc, 0)
            parsed_args = mocked.call_args.args[0]
            self.assertEqual(parsed_args.epochs, 50)
            self.assertEqual(parsed_args.patience, 10)

    def test_confirmed_frozen_test_initializes_experiment_before_loading(self):
        class FakeScaler:
            mean = np.zeros(7, dtype=np.float32)
            std = np.ones(7, dtype=np.float32)

        class FakeExp:
            def _setup_run(self, seed):
                raise RuntimeError(f"setup called {seed}")

        with tempfile.TemporaryDirectory() as root:
            freeze_path = os.path.join(root, "validation_freeze.json")
            ckpts = {
                "model": os.path.join(root, "model.pth"),
                "cond_pred_model": os.path.join(root, "cond_pred_model.pth"),
                "cond_pred_model_g": os.path.join(root, "cond_pred_model_g.pth"),
            }
            for path in ckpts.values():
                open(path, "wb").close()
            with open(freeze_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "status": "validation_freeze_complete",
                        "test_access": "forbidden",
                        "selection_metric": "val.crps",
                        "best_val_crps": 0.4,
                        "best_checkpoints": ckpts,
                    },
                    handle,
                )
            fake_built = {
                "scaler": FakeScaler(),
                "ranges": {"train": [0, 1], "val": [1, 2], "test_boundary_only": [2, 3]},
                "test_dataset": [0],
                "test_loader": [],
            }
            fake_csv = os.path.join(root, "fake.csv")
            with open(fake_csv, "wb") as handle:
                handle.write(b"date,a\n2020-01-01,1\n")

            class FakeDataset:
                file_path = fake_csv
                length = 10
                num_features = 7
                freq = "yt"

            fake_built["dataset"] = FakeDataset()
            with mock.patch.object(adapter, "assert_cuda_available_for_long_run"), \
                mock.patch.object(adapter, "nsdiff_identity", return_value={"status": "mock"}), \
                mock.patch.object(adapter, "build_test_loader_with_train_scaler", return_value=fake_built), \
                mock.patch.object(adapter, "build_train_val_forecast", return_value=FakeExp()):
                with self.assertRaisesRegex(RuntimeError, "setup called 2021"):
                    adapter.main(
                        [
                            "frozen-test",
                            "--dataset",
                            "ETTm1",
                            "--validation-freeze",
                            freeze_path,
                            "--output-root",
                            os.path.join(root, "out"),
                            "--confirm-test-access",
                        ]
                    )

    def test_no_test_forecast_blocks_test_method(self):
        cls = adapter.build_no_test_nsdiff_forecast_class("/root/coding/NsDiff")
        exp = cls()
        self.assertTrue(hasattr(exp, "run_train_val_no_test"))
        with self.assertRaisesRegex(RuntimeError, "forbids _test"):
            exp._test()

    def test_validation_context_unwraps_dataparallel_models_and_restores(self):
        class Wrapper:
            def __init__(self, module):
                self.module = module

        cls = adapter.build_no_test_nsdiff_forecast_class("/root/coding/NsDiff")
        exp = cls()
        model = object()
        cond = object()
        cond_g = object()
        wrapped = (Wrapper(model), Wrapper(cond), Wrapper(cond_g))
        exp.model, exp.cond_pred_model, exp.cond_pred_model_g = wrapped
        exp._matched_parallel = {"enabled": True, "mode": "torch.nn.DataParallel"}

        with exp._validation_models_unwrapped():
            self.assertIs(exp.model, model)
            self.assertIs(exp.cond_pred_model, cond)
            self.assertIs(exp.cond_pred_model_g, cond_g)

        self.assertIs(exp.model, wrapped[0])
        self.assertIs(exp.cond_pred_model, wrapped[1])
        self.assertIs(exp.cond_pred_model_g, wrapped[2])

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
            self.assertIn("--device cuda:0,1,2,3", train_command)
            self.assertEqual(payload["training"]["parallel_device_ids"], [0, 1, 2, 3])
            self.assertEqual(payload["training"]["parallel_mode"], "torch.nn.DataParallel")
            self.assertEqual(payload["training"]["validation_sampling_mode"], "primary_device_unwrapped")
            self.assertFalse(payload["formal_execution_authorized"])

    def test_run_train_val_normalizes_relative_output_root_before_chdir(self):
        class Args:
            seq_len = 336
            pred_len = 192
            features = "M"
            samples = 100
            diffusion_steps = 20
            device = "cuda:0"
            nsdiff_root = "/root/coding/NsDiff"
            output_root = "r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/unit"
            dataset = "ETTm1"
            seed = 2021
            epochs = 1
            patience = 1
            batch_size = 2
            horizon = 1
            num_worker = 0

        expected = os.path.abspath(Args.output_root)

        def stop_before_training(_args):
            self.assertEqual(_args.output_root, expected)
            raise RuntimeError("stop before training")

        with mock.patch.object(adapter, "assert_cuda_available_for_long_run"), \
            mock.patch.object(adapter, "nsdiff_identity", return_value={"status": "mock"}), \
            mock.patch.object(adapter, "build_train_val_forecast", side_effect=stop_before_training):
            with self.assertRaisesRegex(RuntimeError, "stop before training"):
                adapter.run_train_val(Args())


if __name__ == "__main__":
    unittest.main()
