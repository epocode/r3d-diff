import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.sample_r3ddiff_compact_test import _selection


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts/r3ddiff/run_traffic_no_retrieval_end_to_end.sh"
VALIDATION_RUNNER = (
    REPO_ROOT / "scripts/r3ddiff/sample_traffic_no_retrieval_validation.sh"
)
TRAIN_RUNNER = REPO_ROOT / "scripts/r3ddiff/train_traffic_standard_benchmark.sh"
PROTOCOL = REPO_ROOT / "r3ddiff_analysis/traffic_no_retrieval_end_to_end_protocol_v1.json"
PROTOCOL_SHA256 = "532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d"


class TrafficNoRetrievalEndToEndTest(unittest.TestCase):
    def test_protocol_identity_scope_and_budgets_are_frozen(self):
        self.assertEqual(hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), PROTOCOL_SHA256)
        value = json.loads(PROTOCOL.read_text())
        self.assertEqual(value["model"]["variant"], "no_retrieval")
        self.assertEqual(value["model"]["training_seed"], 2021)
        self.assertEqual(value["validation"]["queries"], 1565)
        self.assertEqual(value["validation"]["calibration_rows"], 56)
        self.assertEqual(value["test"]["queries"], 3317)
        self.assertEqual(value["test"]["samples_per_query"], 100)
        self.assertEqual(value["resources"]["hard_wall_time_hours"], 48)
        self.assertEqual(value["resources"]["hard_new_output_gib"], 400)
        self.assertIsNone(value["resources"]["numeric_gpu_temperature_ceiling"])
        self.assertFalse(value["resources"]["cpu_fallback"])

    def test_dry_run_is_non_mutating_and_describes_full_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "must_not_exist"
            result = subprocess.run(
                ["bash", str(RUNNER)],
                cwd=REPO_ROOT,
                env={"PATH": "/usr/bin:/bin", "OUTPUT_ROOT": str(output)},
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("validation_1565x100_and_56_scale_rows", result.stdout)
            self.assertIn("frozen_test_3317x100", result.stdout)
            self.assertIn("48h_total,400GiB_total", result.stdout)
            self.assertIn("no_numeric_temperature_cap", result.stdout)
            self.assertFalse(output.exists())

    def test_confirmation_failure_precedes_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "must_not_exist"
            result = subprocess.run(
                ["bash", str(RUNNER)],
                cwd=REPO_ROOT,
                env={
                    "PATH": "/usr/bin:/bin",
                    "MODE": "full",
                    "RUN_ID": "20260723T230000Z",
                    "OUTPUT_ROOT": str(output),
                },
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CONFIRM_LONG_TRAFFIC_NO_RETRIEVAL=1", result.stderr)
            self.assertFalse(output.exists())

    def test_validation_wrapper_has_single_placeholder_power_and_equal_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "must_not_exist"
            result = subprocess.run(
                ["bash", str(VALIDATION_RUNNER)],
                cwd=REPO_ROOT,
                env={
                    "PATH": "/usr/bin:/bin",
                    "OUTPUT_ROOT": str(output),
                    "CHECKPOINT": "synthetic.pt",
                    "EXPECTED_CHECKPOINT_SHA256": "a" * 64,
                    "EXPECTED_MODEL_SHA256": "b" * 64,
                },
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("powers=1.0", result.stdout)
            self.assertIn("--expected_prior_mode zero", result.stdout)
            self.assertIn("--expected_shrink_alpha 0.0", result.stdout)
            self.assertIn("--power_selection_mode not_applicable", result.stdout)
            self.assertNotIn("power_0p5", result.stdout)
            self.assertNotIn("power_2p0", result.stdout)
            self.assertFalse(output.exists())

    def test_test_access_occurs_only_after_immutable_freeze(self):
        source = RUNNER.read_text()
        freeze = source.index('"${OUTPUT_ROOT}/validation_freeze.json"')
        freeze_gate = source.index('validation freeze is absent; test access forbidden')
        test_sampler = source.index("run_phase frozen_test flock")
        self.assertLess(freeze, freeze_gate)
        self.assertLess(freeze_gate, test_sampler)
        self.assertIn("--expected_test_queries 3317", source)
        self.assertIn("--num_samples 100", source)
        self.assertIn("--async_part_writes --uncompressed_parts", source)

    def test_runtime_temperature_policy_records_but_only_stops_on_slowdown(self):
        source = RUNNER.read_text()
        self.assertIn("numeric_temperature_cap=none", source)
        self.assertIn('[ "${slow}" = "Not Active" ] || bad=1', source)
        self.assertNotIn('[ "${temp}" -lt "${MAX_TEMP', source)
        training = TRAIN_RUNNER.read_text()
        self.assertIn("DISABLE_NUMERIC_TEMP_CAP", training)
        self.assertIn('[ "${DISABLE_NUMERIC_TEMP_CAP}" = 0 ]', training)
        self.assertIn('[ "${thermal}" != "Not Active" ]', training)

    def test_no_retrieval_selection_schema_is_accepted_by_frozen_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation_selection.json"
            value = {
                "schema": "traffic_no_retrieval_validation_selection_v1",
                "dataset": "Traffic",
                "test_loaded": 0,
                "num_samples": 100,
                "protocol_sha256": PROTOCOL_SHA256,
                "selected_power": 1.0,
                "raw_row_retained": {"sum_scale": 1.0, "residual_scale": 1.0},
                "metric_specific_calibration": [
                    {
                        "metric": "crps",
                        "metric_key": "val_crps_sample",
                        "best_sum_scale": 2.0,
                        "best_residual_scale": 0.5,
                    },
                    {
                        "metric": "crps_sum",
                        "metric_key": "val_crps_sum_quantile_d3u",
                        "best_sum_scale": 1.5,
                        "best_residual_scale": 0.75,
                    },
                ],
            }
            path.write_text(json.dumps(value))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            selected = _selection(
                path,
                digest,
                PROTOCOL_SHA256,
                expected_schema="traffic_no_retrieval_validation_selection_v1",
                expected_selected_power=1.0,
                expected_crps_scales=(2.0, 0.5),
                expected_crps_sum_scales=(1.5, 0.75),
                expected_dataset="Traffic",
            )
            self.assertEqual(selected["selected_power"], 1.0)


if __name__ == "__main__":
    unittest.main()
