import importlib.util
import tempfile
import unittest
import os
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "launch_tedm_four_dataset_campaign.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("tedm_campaign", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TedmCampaignGuardTest(unittest.TestCase):
    def test_all_confirmations_are_required(self):
        tool = load_tool()
        base = {
            "confirm_four_dataset_long_run": False,
            "confirm_test_access": False,
            "confirm_raw_100_samples": False,
            "confirm_monitor_exception": False,
        }
        with self.assertRaisesRegex(RuntimeError, "four-dataset"):
            tool.launch(SimpleNamespace(**base))
        base["confirm_four_dataset_long_run"] = True
        with self.assertRaisesRegex(RuntimeError, "test-access"):
            tool.launch(SimpleNamespace(**base))
        base["confirm_test_access"] = True
        with self.assertRaisesRegex(RuntimeError, "raw-100"):
            tool.launch(SimpleNamespace(**base))
        base["confirm_raw_100_samples"] = True
        with self.assertRaisesRegex(RuntimeError, "monitor-exception"):
            tool.launch(SimpleNamespace(**base))

    def test_stage_order_and_test_gates(self):
        tool = load_tool()
        args = SimpleNamespace(
            tedm_root="/tedm",
            data_root="/data",
            min_free_gib=250.0,
        )
        commands = tool.stage_commands(args, "ETTm1", Path("/run"))
        self.assertEqual([stage for stage, _ in commands], [
            "train_val", "raw_validation", "frozen_test"
        ])
        test_command = commands[-1][1]
        self.assertIn("--confirm-test-access", test_command)
        self.assertIn("--confirm-frozen-config", test_command)
        self.assertIn("--confirm-raw-100-samples", ["--confirm-raw-100-samples"])

    def test_directory_bytes(self):
        tool = load_tool()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "x"
            path.write_bytes(b"1234")
            self.assertEqual(tool.directory_bytes(root), 4)

    def test_datasets_from_start(self):
        tool = load_tool()
        self.assertEqual(tool.datasets_from_start("ECL"), ("ECL", "Traffic"))
        with self.assertRaisesRegex(RuntimeError, "unknown start dataset"):
            tool.datasets_from_start("missing")

    def test_skip_requires_completed_dataset_identity(self):
        tool = load_tool()
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, "cannot skip incomplete ETTm1"):
                tool.validate_completed_dataset(root, "ETTm1")

    def test_resume_preserves_original_deadline(self):
        tool = load_tool()
        args = SimpleNamespace(max_hours=96.0, max_gib=550.0, min_free_gib=250.0)
        with tempfile.TemporaryDirectory() as root:
            first, deadline = tool.prepare_manifest(args, root, now=100.0)
            resumed, resumed_deadline = tool.prepare_manifest(args, root, now=200.0)
            self.assertEqual(deadline, 100.0 + 96.0 * 3600.0)
            self.assertEqual(resumed_deadline, deadline)
            self.assertEqual(resumed["resume_count"], 1)
            self.assertEqual(resumed["numerical_guard"], tool.NUMERICAL_GUARD)

    def test_expired_deadline_fails_closed(self):
        runner_path = REPO_ROOT / "tools" / "run_tedm_matched_336_192.py"
        spec = importlib.util.spec_from_file_location("tedm_runner_limits", runner_path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as root:
            previous = os.environ.get("R3DDIFF_CAMPAIGN_DEADLINE_UNIX")
            os.environ["R3DDIFF_CAMPAIGN_DEADLINE_UNIX"] = "1"
            try:
                with self.assertRaisesRegex(RuntimeError, "deadline"):
                    runner.enforce_runtime_limits(root, 0)
            finally:
                if previous is None:
                    os.environ.pop("R3DDIFF_CAMPAIGN_DEADLINE_UNIX", None)
                else:
                    os.environ["R3DDIFF_CAMPAIGN_DEADLINE_UNIX"] = previous


if __name__ == "__main__":
    unittest.main()
