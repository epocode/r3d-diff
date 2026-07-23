import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.sample_r3ddiff_compact_validation import indexed_seed, reject_test_path
from tools.select_r3ddiff_single_seed_validation import select_power, select_scale


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts/r3ddiff/sample_traffic_single_seed_validation.sh"


class TrafficSingleSeedValidationTest(unittest.TestCase):
    def test_test_paths_are_rejected(self):
        for value in ("x/test/cache", "foo_test_parts", "test.npz"):
            with self.assertRaises(ValueError):
                reject_test_path(value, "fixture")
        reject_test_path("traffic_standard/validation", "fixture")

    def test_common_random_seed_does_not_depend_on_power(self):
        self.assertEqual(indexed_seed(2021, 7), indexed_seed(2021, 7))
        self.assertNotEqual(indexed_seed(2021, 7), indexed_seed(2021, 8))

    def test_power_selection_applies_gate_and_tie_order(self):
        rows = [
            {"power": 0.5, "point_gate_pass": False, "crps_sample": 0.1, "crps_sum_quantile_d3u": 0.1, "mse_degradation": 0.02, "mae_degradation": 0.0},
            {"power": 1.0, "point_gate_pass": True, "crps_sample": 0.2, "crps_sum_quantile_d3u": 0.3, "mse_degradation": 0.0, "mae_degradation": 0.0},
            {"power": 2.0, "point_gate_pass": True, "crps_sample": 0.2 + 5e-7, "crps_sum_quantile_d3u": 0.2, "mse_degradation": 0.0, "mae_degradation": 0.0},
        ]
        self.assertEqual(select_power(rows)["power"], 2.0)

    def test_metric_specific_scale_tie_order(self):
        rows = [
            {"sum_scale": 1.0, "residual_scale": 1.0, "val_crps_sample": 0.2, "val_crps_sum_quantile_d3u": 0.3},
            {"sum_scale": 2.0, "residual_scale": 0.5, "val_crps_sample": 0.2 + 5e-7, "val_crps_sum_quantile_d3u": 0.2},
        ]
        self.assertEqual(select_scale(rows, "crps")["sum_scale"], 2.0)
        self.assertEqual(select_scale(rows, "crps_sum")["sum_scale"], 2.0)

    def test_default_dry_run_is_non_mutating_and_test_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "validation"
            result = subprocess.run(
                ["bash", str(RUNNER)],
                cwd=REPO_ROOT,
                env={"PATH": "/usr/bin:/bin", "OUTPUT_ROOT": str(output)},
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("Dry run only", result.stdout)
            self.assertIn("test_access=forbidden", result.stdout)
            self.assertFalse(output.exists())

    def test_weather_dry_run_is_non_mutating_and_uses_weather_identity(self):
        runner = REPO_ROOT / "scripts/r3ddiff/sample_weather_single_seed_validation.sh"
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "validation"
            result = subprocess.run(
                ["bash", str(runner)],
                cwd=REPO_ROOT,
                env={"PATH": "/usr/bin:/bin", "OUTPUT_ROOT": str(output)},
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("Weather single-seed validation runner", result.stdout)
            self.assertIn("--dataset Weather", result.stdout)
            self.assertIn("--max_queries 5079", result.stdout)
            self.assertIn("--async_part_writes", result.stdout)
            self.assertIn("--uncompressed_parts", result.stdout)
            self.assertIn("test_access=forbidden", result.stdout)
            self.assertFalse(output.exists())

    def test_protocol_declares_diagnostic_scope(self):
        value = json.loads((REPO_ROOT / "r3ddiff_analysis/traffic_single_seed_diagnostic_validation_protocol_v1.json").read_text())
        self.assertTrue(value["scope"]["single_seed_only"])
        self.assertTrue(value["scope"]["standard_test_not_authorized_in_this_stage"])
        self.assertFalse(value["scope"]["formal_three_seed_protocol_superseded"])
        self.assertEqual(value["sampling"]["num_samples"], 100)

    def test_runner_monitors_thermal_reason_not_idle_bitmask(self):
        source = RUNNER.read_text()
        self.assertIn("clocks_throttle_reasons.sw_thermal_slowdown", source)
        self.assertNotIn("clocks_throttle_reasons.active", source)

    def test_runner_retries_output_measurement_during_atomic_part_rename(self):
        source = RUNNER.read_text()
        self.assertIn("measure_output_kib()", source)
        self.assertIn("for _attempt in 1 2 3 4 5", source)
        self.assertIn("if ! output=$(measure_output_kib)", source)


if __name__ == "__main__":
    unittest.main()
