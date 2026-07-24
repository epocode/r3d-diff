import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.sample_r3ddiff_compact_test import _selection


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts/r3ddiff/eval_traffic_no_retrieval_raw_test.sh"
PROTOCOL = REPO_ROOT / "r3ddiff_analysis/traffic_no_retrieval_raw_test_protocol_v1.json"
CONTRACT = (
    REPO_ROOT
    / "r3ddiff_analysis/traffic_no_retrieval_raw_evaluation_contract_v1.json"
)
PROTOCOL_SHA256 = "ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c"
CONTRACT_SHA256 = "5055e561e6065b9c46be1c98b0f11ddf38af51ea118f5595709f46cac124c44b"


class TrafficNoRetrievalRawTest(unittest.TestCase):
    def test_protocol_identity_scope_and_budgets_are_frozen(self):
        self.assertEqual(hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), PROTOCOL_SHA256)
        value = json.loads(PROTOCOL.read_text())
        self.assertEqual(value["model"]["checkpoint_sha256"], "3d19a48e" + "bf6e15ae1600050cae824dd2250dcab4e824933d3b9d054092637003")
        self.assertEqual(value["model"]["model_sha256"], "b674ea53e0145a81fc4a748194c78ca978b7876c391fcb849e9dad28fe0d754d")
        self.assertEqual(value["evaluation"]["validation_calibration"], "disabled")
        self.assertEqual(value["evaluation"]["sum_scale"], 1.0)
        self.assertEqual(value["evaluation"]["residual_scale"], 1.0)
        self.assertEqual(value["evaluation"]["ordered_test_queries"], 3317)
        self.assertEqual(value["evaluation"]["samples_per_query"], 100)
        self.assertEqual(value["resources"]["hard_wall_time_hours"], 24)
        self.assertEqual(value["resources"]["hard_new_output_gib"], 240)
        self.assertFalse(value["resources"]["cpu_fallback"])

    def test_raw_contract_has_no_validation_value_or_sweep(self):
        self.assertEqual(hashlib.sha256(CONTRACT.read_bytes()).hexdigest(), CONTRACT_SHA256)
        value = _selection(
            CONTRACT,
            CONTRACT_SHA256,
            PROTOCOL_SHA256,
            expected_schema="traffic_no_retrieval_raw_evaluation_contract_v1",
            expected_selected_power=1.0,
            expected_crps_scales=(1.0, 1.0),
            expected_crps_sum_scales=(1.0, 1.0),
            expected_dataset="Traffic",
        )
        self.assertEqual(value["validation_selection"], "disabled")
        self.assertEqual(value["validation_queries_used_for_metric_selection"], 0)
        self.assertEqual(value["calibration_sweep"], [])
        self.assertTrue(
            all(row["validation_value"] is None for row in value["metric_specific_calibration"])
        )

    def test_dry_run_is_non_mutating_and_describes_raw_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "must_not_exist"
            env = os.environ.copy()
            env.update({"MODE": "dry-run", "OUTPUT_ROOT": str(output)})
            result = subprocess.run(
                ["bash", str(RUNNER)],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("validation_selection=disabled", result.stdout)
            self.assertIn("raw_scales=1.0,1.0", result.stdout)
            self.assertIn("queries=3317", result.stdout)
            self.assertIn("hard=24h/240GiB", result.stdout)
            self.assertIn("no_CPU_fallback", result.stdout)
            self.assertFalse(output.exists())

    def test_confirmation_failure_precedes_output_and_test_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "must_not_exist"
            env = os.environ.copy()
            env.update(
                {
                    "MODE": "full",
                    "RUN_ID": "20260724T120000Z",
                    "OUTPUT_ROOT": str(output),
                }
            )
            result = subprocess.run(
                ["bash", str(RUNNER)],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CONFIRM_LONG_TRAFFIC_RAW_TEST=1", result.stderr)
            self.assertFalse(output.exists())

    def test_runner_binds_raw_only_identity_and_fail_closed_limits(self):
        source = RUNNER.read_text()
        self.assertIn("--expected_prior_mode zero", source)
        self.assertIn("--expected_shrink_alpha 0.0", source)
        self.assertIn("--expected_joint_uncert_weight 0.0", source)
        self.assertIn("--selection_schema traffic_no_retrieval_raw_evaluation_contract_v1", source)
        self.assertIn("--crps_sum_scale 1.0 --crps_residual_scale 1.0", source)
        self.assertIn("--async_part_writes --uncompressed_parts", source)
        self.assertIn("MAX_WALL_SECONDS=86400", source)
        self.assertIn("MAX_OUTPUT_GIB=240", source)
        self.assertIn('[ "${temp}" -lt "${MAX_TEMP_C}" ]', source)
        self.assertIn('validation_selection=disabled', source)
        self.assertIn('MANIFEST_GIT_HEAD=$(awk -F=', source)


if __name__ == "__main__":
    unittest.main()
