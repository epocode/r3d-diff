import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_PATH = REPO_ROOT / "tools" / "launch_saraf_matched_campaign.py"


def load_launcher():
    spec = importlib.util.spec_from_file_location("saraf_campaign_launcher", LAUNCHER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SarafCampaignLauncherTest(unittest.TestCase):
    def test_launch_requires_both_confirmations_before_preflight(self):
        launcher = load_launcher()
        args = SimpleNamespace(confirm_resources=False, confirm_test_access=True)
        with mock.patch.object(launcher, "build_preflight") as preflight:
            with self.assertRaisesRegex(RuntimeError, "confirm-resources"):
                launcher.launch(args)
        preflight.assert_not_called()

    def test_phase_commands_preserve_validation_then_test_boundary(self):
        launcher = load_launcher()
        args = SimpleNamespace(
            python_bin="python",
            data_root="/data",
            saraf_root="/saraf",
        )
        train = launcher.phase_command(args, "Traffic", Path("/run"), "train-val")
        test = launcher.phase_command(args, "Traffic", Path("/run"), "frozen-test")
        self.assertIn("train-val", train)
        self.assertIn("--dataset", train)
        self.assertNotIn("--confirm-test-access", train)
        self.assertIn("frozen-test", test)
        self.assertNotIn("--dataset", test)
        self.assertIn("--confirm-test-access", test)
        self.assertEqual(train[train.index("--candidate-block") + 1], "256")

    def test_preflight_fails_closed_when_monitor_is_unavailable(self):
        launcher = load_launcher()
        args = SimpleNamespace(monitor_bin="/missing-monitor", monitor_disabled=False)
        with mock.patch.object(launcher, "gpu_snapshot", return_value={"index": 0}), \
                mock.patch.object(launcher, "runner_preflight", return_value={"status": "pass"}):
            payload = launcher.build_preflight(args)
        self.assertEqual(payload["status"], "fail")
        self.assertTrue(any(error.startswith("monitor:") for error in payload["errors"]))
        self.assertFalse(payload["launch_authorized"])
        self.assertFalse(payload["test_accessed"])

    def test_explicit_server_monitor_exception_is_recorded(self):
        launcher = load_launcher()
        args = SimpleNamespace(monitor_bin="/missing-monitor", monitor_disabled=True)
        with mock.patch.object(launcher, "gpu_snapshot", return_value={"index": 0}), \
                mock.patch.object(launcher, "runner_preflight", return_value={"status": "pass"}):
            payload = launcher.build_preflight(args)
        self.assertEqual(payload["status"], "pass")
        self.assertEqual(
            payload["facts"]["monitor"]["status"],
            "disabled_by_explicit_user_instruction_for_this_server",
        )

    def test_progress_reports_current_structured_child_progress(self):
        launcher = load_launcher()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            child = root / "progress.json"
            launcher.atomic_json(child, {"stage": "train", "batch_complete": 7, "batch_total": 10})
            launcher.atomic_json(root / "campaign_status.json", {
                "status": "running",
                "dataset": "ETTm1",
                "phase": "train-val",
                "progress_file": str(child),
            })
            payload = launcher.progress(SimpleNamespace(campaign_dir=str(root)))
        self.assertEqual(payload["progress"]["batch_complete"], 7)
        self.assertEqual(payload["progress"]["batch_total"], 10)


if __name__ == "__main__":
    unittest.main()
