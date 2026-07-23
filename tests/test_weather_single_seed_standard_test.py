import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.r3ddiff_compact_test_cache import file_sha256
from tools.sample_r3ddiff_compact_test import _selection


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts/r3ddiff/eval_weather_single_seed_standard_test.sh"
PROTOCOL = REPO_ROOT / "r3ddiff_analysis/weather_single_seed_standard_test_protocol_v1.json"
SELECTION = (
    REPO_ROOT
    / "r3ddiff_analysis/weather_standard_benchmark/single_seed_validation/"
    "seed_2021/20260722T154003Z/validation_selection.json"
)


class WeatherStandardTestPreparationTest(unittest.TestCase):
    def test_validation_selection_is_exactly_frozen(self):
        value = _selection(
            SELECTION,
            "51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3",
            "415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e",
            expected_schema="weather_single_seed_validation_selection_v1",
            expected_selected_power=0.5,
            expected_crps_scales=(3.0, 0.5),
            expected_crps_sum_scales=(1.5, 0.75),
            expected_dataset="Weather",
        )
        self.assertEqual(value["test_loaded"], 0)
        self.assertEqual(value["selected_power"], 0.5)
        self.assertEqual(
            [(row["best_sum_scale"], row["best_residual_scale"]) for row in value["metric_specific_calibration"]],
            [(3.0, 0.5), (1.5, 0.75)],
        )

    def test_protocol_freezes_train_only_retrieval_and_resources(self):
        value = json.loads(PROTOCOL.read_text())
        self.assertEqual(value["scope"]["standard_test_queries"], 10348)
        self.assertTrue(value["scope"]["validation_reselection_forbidden"])
        self.assertEqual(value["data"]["retrieval"]["memory_split"], "train_only")
        self.assertEqual(value["data"]["retrieval"]["standardization_source"], "train.x_only")
        self.assertFalse(value["data"]["retrieval"]["test_future_used_for_retrieval"])
        self.assertEqual(value["sampling"]["expected_parts"], 2587)
        self.assertEqual(value["execution"]["maximum_wall_seconds"], 28800)
        self.assertEqual(value["execution"]["maximum_output_gib"], 32)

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
            self.assertIn("power=0.5", result.stdout)
            self.assertIn("CRPS scales=(3.0,0.5)", result.stdout)
            self.assertFalse(output.exists())

    def test_amended_temperature_policy_dry_run_has_no_numeric_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "test_output"
            result = subprocess.run(
                ["bash", str(RUNNER)],
                cwd=REPO_ROOT,
                env={
                    "PATH": "/usr/bin:/bin",
                    "OUTPUT_ROOT": str(output),
                    "DISABLE_NUMERIC_TEMP_CAP": "1",
                },
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("no numeric runtime cap", result.stdout)
            self.assertFalse(output.exists())

    def test_full_mode_requires_confirmation_before_output_or_test_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "test_output"
            result = subprocess.run(
                ["bash", str(RUNNER)],
                cwd=REPO_ROOT,
                env={
                    "PATH": "/usr/bin:/bin",
                    "MODE": "full",
                    "RUN_ID": "20260723T120000Z",
                    "OUTPUT_ROOT": str(output),
                },
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CONFIRM_LONG_WEATHER_TEST", result.stderr)
            self.assertFalse(output.exists())

    def test_runner_locks_code_identities_and_has_no_cpu_fallback(self):
        source = RUNNER.read_text()
        values = {}
        for line in source.splitlines():
            if line.startswith("EXPECTED_") and "_SHA256=" in line:
                key, value = line.split("=", 1)
                values[key] = value
        self.assertEqual(values["EXPECTED_SAMPLER_SHA256"], file_sha256(REPO_ROOT / "tools/sample_r3ddiff_compact_test.py"))
        self.assertEqual(values["EXPECTED_SCORER_SHA256"], file_sha256(REPO_ROOT / "tools/score_r3ddiff_frozen_test.py"))
        self.assertEqual(
            values["EXPECTED_TEST_CACHE_BUILDER_SHA256"],
            file_sha256(REPO_ROOT / "tools/r3ddiff_compact_test_cache.py"),
        )
        self.assertIn("measure_output_kib", source)
        self.assertIn("gpu_count", source)
        self.assertIn('ATTEMPT_ID=${ATTEMPT_ID:-${RUN_ID}}', source)
        self.assertIn('test_${ATTEMPT_ID}.log', source)
        self.assertIn('mv "${tmp_pid}" "${PID_FILE}"', source)
        self.assertNotIn('die "PID file exists"', source)
        self.assertIn('MAX_WALL_SECONDS=${MAX_WALL_SECONDS:-28800}', source)
        self.assertNotIn("--device cpu", source)


if __name__ == "__main__":
    unittest.main()
