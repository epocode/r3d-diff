import os
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts" / "r3ddiff" / "train_weather_standard_benchmark.sh"


class WeatherStandardRunnerTest(unittest.TestCase):
    def run_runner(self, output_root, **values):
        env = os.environ.copy()
        env.update({key: str(value) for key, value in values.items()})
        env["OUTPUT_ROOT"] = str(output_root)
        return subprocess.run(
            ["bash", str(RUNNER)],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=20,
            check=False,
        )

    def test_full_dry_run_freezes_weather_shape_and_single_seed(self):
        with tempfile.TemporaryDirectory() as root:
            output_root = Path(root) / "must_not_exist"
            result = self.run_runner(
                output_root,
                MODE="full-dry-run",
                TRAIN_SEED=2021,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            for value in (
                "Weather-336-192",
                "--dataset Weather",
                "--channels 21",
                "--train_rows 36360",
                "--val_rows 5079",
                "--batch_size 64",
                "--max_train_queries 0",
                "--max_val_queries 0",
            ):
                self.assertIn(value, result.stdout)
            self.assertFalse(output_root.exists())

            rejected = self.run_runner(
                output_root,
                MODE="full-dry-run",
                TRAIN_SEED=2022,
            )
            # Dry-run intentionally prints commands without touching hardware;
            # the mutation gate itself is exercised below in full mode.
            self.assertEqual(rejected.returncode, 0, rejected.stdout)
            self.assertFalse(output_root.exists())

    def test_full_mode_requires_weather_confirmation_and_seed_2021_without_writes(self):
        with tempfile.TemporaryDirectory() as root:
            missing_confirmation = Path(root) / "missing_confirmation"
            result = self.run_runner(
                missing_confirmation,
                MODE="full",
                RUN_ID="20260722T120000Z",
                TRAIN_SEED=2021,
                ACK_TEST_FREE_SELECTION=1,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CONFIRM_LONG_WEATHER_TRAIN=1", result.stdout)
            self.assertFalse(missing_confirmation.exists())

            rejected_seed = Path(root) / "rejected_seed"
            result = self.run_runner(
                rejected_seed,
                MODE="full",
                RUN_ID="20260722T120000Z",
                TRAIN_SEED=2022,
                CONFIRM_LONG_WEATHER_TRAIN=1,
                ACK_TEST_FREE_SELECTION=1,
                ACK_FROZEN_PROTOCOL_SHA256=(
                    "415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e"
                ),
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("TRAIN_SEED must be one of 2021", result.stdout)
            self.assertFalse(rejected_seed.exists())

    def test_profile_has_no_test_archive_reference(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertNotIn("test.npz", source)
        for required in (
            "DATASET_NAME=Weather",
            "CHANNELS=21",
            "TRAIN_ROWS=36360",
            "VAL_ROWS=5079",
            "ALLOWED_TRAIN_SEEDS=2021",
            "LONG_CONFIRMATION_VAR=CONFIRM_LONG_WEATHER_TRAIN",
            "PREFLIGHT_BATCH_SIZE=64",
            "FULL_BATCH_SIZE=64",
        ):
            self.assertIn(required, source)


if __name__ == "__main__":
    unittest.main()
