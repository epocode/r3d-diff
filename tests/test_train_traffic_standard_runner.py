import os
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts" / "r3ddiff" / "train_traffic_standard_benchmark.sh"


class TrafficStandardRunnerTest(unittest.TestCase):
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

    def test_bash_syntax(self):
        result = subprocess.run(
            ["bash", "-n", str(RUNNER)],
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=20,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_default_dry_run_creates_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            output_root = Path(root) / "must_not_exist"
            result = self.run_runner(output_root)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("Dry run only", result.stdout)
            self.assertIn("allowed_splits=train,val", result.stdout)
            self.assertIn("--cache_shard_size", result.stdout)
            self.assertIn("--retrieval_chunk_size", result.stdout)
            self.assertIn("--stop_after_epoch 1", result.stdout)
            self.assertIn("--resume", result.stdout)
            self.assertFalse(output_root.exists())

    def test_preflight_requires_both_confirmations_without_writes(self):
        with tempfile.TemporaryDirectory() as root:
            first = Path(root) / "missing_first"
            result = self.run_runner(
                first,
                MODE="preflight",
                RUN_ID="20260718T120000Z",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CONFIRM_BOUNDED_PREFLIGHT=1", result.stdout)
            self.assertFalse(first.exists())

            second = Path(root) / "missing_second"
            result = self.run_runner(
                second,
                MODE="preflight",
                RUN_ID="20260718T120000Z",
                CONFIRM_BOUNDED_PREFLIGHT="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ACK_TEST_FREE_SELECTION=1", result.stdout)
            self.assertFalse(second.exists())

    def test_full_dry_run_expands_frozen_long_command_without_writes(self):
        with tempfile.TemporaryDirectory() as root:
            output_root = Path(root) / "full_dry_run"
            result = self.run_runner(
                output_root,
                MODE="full-dry-run",
                VARIANT="full_r3d",
                TRAIN_SEED="2022",
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("target_mode=full", result.stdout)
            self.assertIn("--max_train_queries 0", result.stdout)
            self.assertIn("--max_val_queries 0", result.stdout)
            self.assertIn("--seed 2022", result.stdout)
            self.assertNotIn("--preflight_only", result.stdout)
            self.assertFalse(output_root.exists())

    def test_full_requires_long_confirmation_without_writes(self):
        with tempfile.TemporaryDirectory() as root:
            output_root = Path(root) / "full_gate"
            result = self.run_runner(
                output_root,
                MODE="full",
                RUN_ID="20260718T120000Z",
                ACK_TEST_FREE_SELECTION="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CONFIRM_LONG_TRAFFIC_TRAIN=1", result.stdout)
            self.assertFalse(output_root.exists())

            protocol_gate = Path(root) / "protocol_gate"
            result = self.run_runner(
                protocol_gate,
                MODE="full",
                RUN_ID="20260718T120000Z",
                CONFIRM_LONG_TRAFFIC_TRAIN="1",
                ACK_TEST_FREE_SELECTION="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ACK_FROZEN_PROTOCOL_SHA256", result.stdout)
            self.assertFalse(protocol_gate.exists())

    def test_strict_run_id_rejects_impossible_date_before_writes(self):
        with tempfile.TemporaryDirectory() as root:
            output_root = Path(root) / "bad_id"
            result = self.run_runner(
                output_root,
                MODE="preflight",
                RUN_ID="20260230T120000Z",
                CONFIRM_BOUNDED_PREFLIGHT="1",
                ACK_TEST_FREE_SELECTION="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("invalid UTC RUN_ID", result.stdout)
            self.assertFalse(output_root.exists())

    def test_source_has_no_forbidden_archive_reference_and_freezes_guards(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertNotIn("test.npz", source)
        for required in (
            "MONITOR_INTERVAL=${MONITOR_INTERVAL:-5}",
            "PREFLIGHT_TIMEOUT_SECONDS=${PREFLIGHT_TIMEOUT_SECONDS:-1800}",
            "timeout --signal=TERM --kill-after=30s",
            "flock -n",
            "--max_train_queries",
            "--max_val_queries",
            "--cache_shard_size",
            "--retrieval_chunk_size",
            "--preflight_only",
            "--stop_after_epoch",
            "--resume",
            "CUBLAS_WORKSPACE_CONFIG=:4096:8",
            "PYTHONHASHSEED=\"${TRAIN_SEED}\"",
            "--expected_train_sha256",
            "--expected_val_sha256",
            "MAX_PREFLIGHT_OUTPUT_KIB=${MAX_PREFLIGHT_OUTPUT_KIB:-2097152}",
            "RUNNER_PID=${BASHPID}",
            "printf '%s\\n' \"${RUNNER_PID}\" > \"${PID_FILE}\"",
        ):
            self.assertIn(required, source)


if __name__ == "__main__":
    unittest.main()
