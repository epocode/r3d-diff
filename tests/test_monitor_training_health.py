import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(__file__).parents[1] / "tools" / "monitor_training_health.py"
SPEC = importlib.util.spec_from_file_location("monitor_training_health", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class MonitorTrainingHealthTest(unittest.TestCase):
    def test_parse_nvidia_smi(self):
        rows = MODULE.parse_nvidia_smi(
            "0, GPU-a, NVIDIA GeForce RTX 2080 Ti, 31, 42, 1024, 9986, Not Active\n"
        )
        self.assertEqual(rows[0]["index"], 0)
        self.assertEqual(rows[0]["temperature_c"], 31)
        self.assertEqual(rows[0]["thermal_slowdown"], "Not Active")

    def test_parse_env_file_supports_quotes_without_expansion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alert.env"
            path.write_text(
                "export MONITOR_QQ_GROUP_ID='123456'\n"
                'MONITOR_WEBHOOK_BEARER_TOKEN="literal-$TOKEN"\n',
                encoding="utf-8",
            )
            values = MODULE.parse_env_file(path)
        self.assertEqual(values["MONITOR_QQ_GROUP_ID"], "123456")
        self.assertEqual(values["MONITOR_WEBHOOK_BEARER_TOKEN"], "literal-$TOKEN")

    def test_status_outcome_prefers_completion_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = root / "run.status"
            complete = root / "COMPLETE"
            status.write_text("exit_code=70\nreason=failed_closed\n", encoding="utf-8")
            complete.write_text("done\n", encoding="utf-8")
            outcome, _message = MODULE.status_outcome(status, complete)
        self.assertEqual(outcome, "complete")

    def test_failed_status_is_not_normal_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            status = Path(directory) / "run.status"
            status.write_text("exit_code=70\nreason=failed_closed\n", encoding="utf-8")
            outcome, message = MODULE.status_outcome(status, None)
        self.assertEqual(outcome, "failed")
        self.assertIn("failed_closed", message)

    def test_notifier_targets_webhook_and_onebot_group(self):
        with tempfile.TemporaryDirectory() as directory:
            event_log = MODULE.EventLog(Path(directory) / "events.jsonl", "unit-test")
            notifier = MODULE.Notifier(
                {
                    "MONITOR_WEBHOOK_URL": "http://webhook.invalid/notify",
                    "MONITOR_ONEBOT_BASE_URL": "http://onebot.invalid",
                    "MONITOR_QQ_GROUP_ID": "123456",
                },
                event_log,
            )
            notifier._post_json = mock.Mock(return_value={"retcode": 0})
            success = notifier.send("nvml_unavailable", "critical", "NVML failed", {})
        self.assertTrue(success)
        self.assertEqual(notifier._post_json.call_count, 2)
        onebot_call = notifier._post_json.call_args_list[1]
        self.assertEqual(onebot_call.args[0], "http://onebot.invalid/send_group_msg")
        self.assertEqual(onebot_call.args[1]["group_id"], 123456)


if __name__ == "__main__":
    unittest.main()
