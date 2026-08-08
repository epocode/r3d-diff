import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "run_tedm_sde_ode_validation_diagnostic.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("tedm_sde_ode_diagnostic", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TedmSdeOdeValidationDiagnosticTest(unittest.TestCase):
    def test_parser_has_no_split_or_test_option(self):
        tool = load_tool()
        parser = tool.build_parser()
        args = parser.parse_args([
            "--dataset", "ETTm1",
            "--formal-run-dir", "/formal",
            "--output-dir", "/diagnostic",
        ])
        self.assertFalse(hasattr(args, "split"))
        with self.assertRaises(SystemExit):
            parser.parse_args([
                "--dataset", "ECL",
                "--formal-run-dir", "/formal",
                "--output-dir", "/diagnostic",
            ])

    def test_uniform_selection_is_stable_and_includes_endpoints(self):
        tool = load_tool()
        indices = tool.uniform_query_indices(np, 11329, 512)
        self.assertEqual(len(indices), 512)
        self.assertEqual(int(indices[0]), 0)
        self.assertEqual(int(indices[-1]), 11328)
        self.assertEqual(len(np.unique(indices)), 512)

    def test_metrics_match_reference(self):
        tool = load_tool()
        rng = np.random.default_rng(4)
        samples = rng.normal(size=(1, 100, 4, 3)).astype(np.float32)
        target = rng.normal(size=(1, 4, 3)).astype(np.float32)
        accumulator = tool.MetricAccumulator()
        accumulator.update_ensemble(np, samples, target)
        actual = accumulator.ensemble_metrics()
        expected = tool.runtime_tool.score_ensemble(np, samples, target)
        for key in ("mse", "mae", "sample_crps", "crps_sum_quantile_d3u"):
            self.assertAlmostEqual(actual[key], expected[key], places=6)

    def test_ode_part_is_identity_checked_and_resumable(self):
        tool = load_tool()
        runtime = SimpleNamespace(np=np)
        prediction = np.ones((1, 192, 7), dtype=np.float32)
        target = np.zeros((1, 192, 7), dtype=np.float32)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "part.npz"
            tool.write_ode_part(path, runtime, prediction, target, 17, "c" * 64, "p" * 64)
            loaded = tool.load_ode_part(path, runtime, target, 17, "c" * 64, "p" * 64)
            np.testing.assert_array_equal(loaded, prediction)
            with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
                tool.load_ode_part(path, runtime, target, 18, "c" * 64, "p" * 64)

    def test_confirmation_gate_precedes_access(self):
        tool = load_tool()
        with self.assertRaisesRegex(RuntimeError, "confirm-bounded"):
            tool.run(SimpleNamespace(confirm_bounded_validation_diagnostic=False))


if __name__ == "__main__":
    unittest.main()
