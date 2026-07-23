import hashlib
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from tools.sample_r3ddiff_compact_test import _selection


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts/r3ddiff/run_weather_no_retrieval_end_to_end.sh"
VALIDATION_RUNNER = REPO_ROOT / "scripts/r3ddiff/sample_weather_no_retrieval_validation.sh"
PROTOCOL = REPO_ROOT / "r3ddiff_analysis/weather_no_retrieval_end_to_end_protocol_v1.json"
PROTOCOL_SHA256 = "2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5"
TEMPERATURE_AMENDMENT = (
    REPO_ROOT
    / "r3ddiff_analysis/weather_no_retrieval_temperature_policy_amendment_2026-07-23.json"
)
TEMPERATURE_AMENDMENT_SHA256 = (
    "29b0ccbb27888d3821017a8f6c8d439627f0b33f951078626db0fb4b787e815f"
)


class WeatherNoRetrievalEndToEndTest(unittest.TestCase):
    def test_protocol_identity_and_budget_are_frozen(self):
        self.assertEqual(hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), PROTOCOL_SHA256)
        value = json.loads(PROTOCOL.read_text())
        self.assertEqual(value["model"]["variant"], "no_retrieval")
        self.assertEqual(value["model"]["training_seed"], 2021)
        self.assertEqual(value["validation"]["calibration_rows"], 56)
        self.assertEqual(value["test"]["samples_per_query"], 100)
        self.assertEqual(value["resources"]["hard_wall_time_hours"], 12)
        self.assertEqual(value["resources"]["hard_new_output_gib"], 40)
        self.assertFalse(value["resources"]["cpu_fallback"])

    def test_user_temperature_policy_amendment_is_narrow_and_bound(self):
        self.assertEqual(
            hashlib.sha256(TEMPERATURE_AMENDMENT.read_bytes()).hexdigest(),
            TEMPERATURE_AMENDMENT_SHA256,
        )
        value = json.loads(TEMPERATURE_AMENDMENT.read_text())
        self.assertEqual(value["amends_protocol_sha256"], PROTOCOL_SHA256)
        self.assertIsNone(
            value["effective_policy"]["numeric_gpu_temperature_cap_c"]
        )
        self.assertEqual(value["effective_policy"]["phase_start_idle_gate_c"], 45)
        self.assertTrue(
            value["effective_policy"]["hardware_thermal_slowdown_remains_fail_closed"]
        )
        self.assertEqual(value["unchanged"]["maximum_total_wall_seconds"], 43200)
        self.assertEqual(value["unchanged"]["maximum_new_output_gib"], 40)
        self.assertFalse(value["unchanged"]["cpu_fallback"])

    def test_end_to_end_dry_run_is_non_mutating(self):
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
            self.assertIn("training -> validation_5079x100", result.stdout)
            self.assertIn("frozen_test_10348x100", result.stdout)
            self.assertIn("12h_total,40GiB_total", result.stdout)
            self.assertIn("verified_completed_training_may_be_skipped", result.stdout)
            self.assertIn("wait up to 900s", result.stdout)
            self.assertFalse(output.exists())

    def test_recovery_and_phase_transition_guards_are_present(self):
        source = RUNNER.read_text()
        self.assertIn('started_epoch=$(stat -c %Y "${MANIFEST}")', source)
        self.assertIn("verify_completed_training()", source)
        self.assertIn('statuses.append(path)', source)
        self.assertIn(
            "c7658d6390fc3c9c8ee2290996075d675f1573a472d9856ac18a9ecbce2177d4",
            source,
        )
        self.assertIn("wait_for_idle_gpus validation", source)
        self.assertIn("wait_for_idle_gpus frozen_test", source)
        self.assertLess(
            source.index("wait_for_idle_gpus validation"),
            source.index("run_phase validation"),
        )
        self.assertLess(
            source.index("wait_for_idle_gpus frozen_test"),
            source.index("run_phase frozen_test"),
        )

    def test_outer_monitor_handles_atomic_part_renames(self):
        source = RUNNER.read_text()
        self.assertIn("measure_output_kib()", source)
        self.assertIn("du -sk --exclude='*.tmp.*'", source)
        self.assertEqual(source.count("du -sk --exclude='*.tmp.*'"), 1)
        self.assertNotIn('output=$(du -sk "${OUTPUT_ROOT}"', source)
        self.assertGreaterEqual(source.count("output=$(measure_output_kib)"), 2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stopped = threading.Event()

            def atomic_writer():
                index = 0
                while not stopped.is_set():
                    temporary = root / f"part_{index:05d}.npz.tmp.concurrent.npz"
                    final = root / f"part_{index:05d}.npz"
                    temporary.write_bytes(b"x" * 4096)
                    os.replace(temporary, final)
                    index = (index + 1) % 32

            writer = threading.Thread(target=atomic_writer)
            writer.start()
            try:
                for _ in range(30):
                    result = subprocess.run(
                        [
                            "du",
                            "-sk",
                            "--exclude=*.tmp.*",
                            str(root),
                        ],
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertRegex(result.stdout.split()[0], r"^\d+$")
            finally:
                stopped.set()
                writer.join()

    def test_outer_signal_exit_status_is_not_reported_as_success(self):
        outer_source = RUNNER.read_text()
        self.assertIn("trap 'exit 143' TERM INT HUP", outer_source)

    def test_numeric_runtime_temperature_cap_can_be_explicitly_amended(self):
        outer_source = RUNNER.read_text()
        test_source = (
            REPO_ROOT / "scripts/r3ddiff/eval_weather_single_seed_standard_test.sh"
        ).read_text()
        for source in (outer_source, test_source):
            self.assertIn("DISABLE_NUMERIC_TEMP_CAP", source)
            self.assertIn("ACK_NO_NUMERIC_GPU_TEMP_CAP", source)
            self.assertIn(TEMPERATURE_AMENDMENT_SHA256, source)
            self.assertIn(
                'if [ "${DISABLE_NUMERIC_TEMP_CAP}" = 0 ]; then',
                source,
            )
            self.assertIn('[ "${slow}" = "Not Active" ] || bad=1', source)
        result = subprocess.run(
            ["bash", str(RUNNER)],
            cwd=REPO_ROOT,
            env={
                "PATH": "/usr/bin:/bin",
                "DISABLE_NUMERIC_TEMP_CAP": "1",
            },
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("numeric_temp_cap=none", result.stdout)

    def test_confirmation_failure_precedes_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "must_not_exist"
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
            self.assertIn("CONFIRM_LONG_WEATHER_NO_RETRIEVAL=1", result.stderr)
            self.assertFalse(output.exists())

    def test_validation_dry_run_has_one_placeholder_power_and_zero_retrieval_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "must_not_exist"
            env = {
                "PATH": "/usr/bin:/bin",
                "OUTPUT_ROOT": str(output),
                "CHECKPOINT": "synthetic_best.pt",
                "EXPECTED_CHECKPOINT_SHA256": "a" * 64,
                "EXPECTED_MODEL_SHA256": "b" * 64,
            }
            result = subprocess.run(
                ["bash", str(VALIDATION_RUNNER)],
                cwd=REPO_ROOT,
                env=env,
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

    def test_test_selection_accepts_frozen_no_retrieval_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation_selection.json"
            value = {
                "schema": "weather_no_retrieval_validation_selection_v1",
                "dataset": "Weather",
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
                expected_schema="weather_no_retrieval_validation_selection_v1",
                expected_selected_power=1.0,
                expected_crps_scales=(2.0, 0.5),
                expected_crps_sum_scales=(1.5, 0.75),
                expected_dataset="Weather",
            )
            self.assertEqual(selected["selected_power"], 1.0)


if __name__ == "__main__":
    unittest.main()
