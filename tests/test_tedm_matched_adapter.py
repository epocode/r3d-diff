import importlib.util
import inspect
import json
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "run_tedm_matched_336_192.py"
PROTOCOL_PATH = REPO_ROOT / "r3ddiff_analysis" / "tedm_matched_336_192_preflight_protocol_v1.json"


def load_tool():
    spec = importlib.util.spec_from_file_location("tedm_matched_adapter", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TedmProtocolGuardTest(unittest.TestCase):
    def test_protocol_freezes_shape_and_forbids_test(self):
        protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(protocol["frozen_shape"]["seq_len"], 336)
        self.assertEqual(protocol["frozen_shape"]["pred_len"], 192)
        self.assertEqual(protocol["frozen_shape"]["samples"], 100)
        self.assertFalse(protocol["access_policy"]["test_access"])
        self.assertFalse(protocol["access_policy"]["cpu_fallback"])
        self.assertEqual(protocol["conditioning"]["target_steps_used_as_input"], 0)
        self.assertIn("sklearn_train_only_scaler_hashes", protocol["dataset_smokes"]["ETTm1"])

    def test_formal_checkpoint_uses_formal_protocol_identity(self):
        tool = load_tool()
        source = inspect.getsource(tool.checkpoint_payload)
        self.assertIn("FORMAL_PROTOCOL_PATH", source)
        self.assertNotEqual(
            tool.sha256_file(tool.PROTOCOL_PATH),
            tool.sha256_file(tool.FORMAL_PROTOCOL_PATH),
        )

    def test_smoke_requires_explicit_confirmation(self):
        tool = load_tool()
        with self.assertRaisesRegex(RuntimeError, "confirm-bounded-preflight"):
            tool.smoke(SimpleNamespace(confirm_bounded_preflight=False))

    def test_formal_commands_require_gates(self):
        tool = load_tool()
        with self.assertRaisesRegex(RuntimeError, "confirm-long-run"):
            tool.train_val(SimpleNamespace(confirm_long_run=False))
        with self.assertRaisesRegex(RuntimeError, "confirm-long-run"):
            tool.sample_split(SimpleNamespace(confirm_long_run=False))
        with self.assertRaisesRegex(RuntimeError, "confirm-test-access"):
            tool.sample_split(SimpleNamespace(
                confirm_long_run=True,
                split="test",
                confirm_test_access=False,
                confirm_frozen_config=False,
                protocol_smoke=False,
            ))

    def test_deterministic_batcher_resumes_exactly(self):
        tool = load_tool()
        first = tool.DeterministicBatcher(17, 5, 2021)
        rows = [first.next_indices(np).tolist() for _ in range(4)]
        state = first.state_dict()
        expected = first.next_indices(np).tolist()
        resumed = tool.DeterministicBatcher(17, 5, 2021, **state)
        self.assertEqual(resumed.next_indices(np).tolist(), expected)
        self.assertEqual(len(rows), 4)

    def test_runtime_limit_accepts_new_run_directory(self):
        tool = load_tool()
        with tempfile.TemporaryDirectory() as root:
            run_dir = Path(root) / "new" / "nested" / "run"
            tool.enforce_runtime_limits(run_dir, 0)
            self.assertFalse(run_dir.exists())

    def test_exact_zero_scale_guard_is_neutral_and_nonzero_exact(self):
        tool = load_tool()

        class Schedule:
            scale_min = 1.2
            scale_max = 3.0

            @staticmethod
            def _mean(y):
                count = torch.arange(1, y.shape[-1] + 1, dtype=y.dtype)
                return torch.cumsum(y, dim=-1) / count

        schedule = Schedule()

        def official_scale(y, from_data=False):
            if not from_data:
                return torch.ones_like(y)
            mean = schedule._mean(y)
            return torch.clamp(
                mean / mean[..., :1], min=schedule.scale_min, max=schedule.scale_max
            )

        schedule.scale = partial(official_scale, from_data=True)
        ordinary = torch.tensor([[[2.0, 4.0, 8.0]]])
        expected = schedule.scale(ordinary)
        tool.install_exact_zero_scale_guard(schedule)
        self.assertTrue(torch.equal(schedule.scale(ordinary), expected))
        guarded = schedule.scale(torch.tensor([[[0.0, 2.0, 4.0]]]))
        self.assertTrue(torch.isfinite(guarded).all())
        self.assertTrue(torch.equal(guarded, torch.full_like(guarded, 1.2)))

    def test_parser_has_no_test_split(self):
        tool = load_tool()
        parser = tool.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([
                "smoke", "--dataset", "ETTm1", "--split", "test",
                "--run-dir", "/tmp/x", "--confirm-bounded-preflight",
            ])

    def test_sample_parser_accepts_external_parts_directory(self):
        tool = load_tool()
        args = tool.build_parser().parse_args([
            "sample-split", "--dataset", "Traffic", "--split", "test",
            "--run-dir", "/canonical/run", "--parts-dir", "/external/parts",
            "--confirm-long-run", "--confirm-test-access", "--confirm-frozen-config",
        ])
        self.assertEqual(args.run_dir, "/canonical/run")
        self.assertEqual(args.parts_dir, "/external/parts")

    def test_preflight_does_not_mark_execution_or_test_access(self):
        tool = load_tool()
        args = SimpleNamespace(data_root="/data", tedm_root="/tedm", output=None)
        protocol = {
            "protocol_version": "test",
            "source": {"expected_commit": "commit", "repository": "remote"},
        }
        manifest = {"datasets": {name: {} for name in tool.DATASET_MODEL}}
        source = {"commit": "commit", "status_short": "", "remote": "remote"}
        checked = {name: {"dataset": name, "errors": [], "status": "pass"} for name in tool.DATASET_MODEL}
        with patch.object(tool, "load_json", side_effect=[protocol, manifest]), \
             patch.object(tool, "git_identity", return_value=source), \
             patch.object(tool, "check_dataset", side_effect=lambda root, name, spec: checked[name]), \
             patch.object(tool, "sha256_file", return_value="sha"):
            payload = tool.build_preflight(args)
        self.assertEqual(payload["status"], "pass")
        self.assertFalse(payload["execution_authorized"])
        self.assertFalse(payload["test_accessed"])

    def test_context_padding_does_not_use_target(self):
        tool = load_tool()
        normalized = np.arange(700 * 2, dtype=np.float32).reshape(700, 2)
        runtime = SimpleNamespace(np=np)

        class TorchStub:
            @staticmethod
            def from_numpy(value):
                return value

        runtime.torch = TorchStub()
        padded, target = tool.context_target(runtime, normalized, (10, 600), 0)
        self.assertEqual(padded.shape, (1, 337, 2))
        self.assertEqual(target.shape, (1, 192, 2))
        np.testing.assert_array_equal(padded[0, 0], normalized[10])
        np.testing.assert_array_equal(padded[0, 1:], normalized[10:346])
        np.testing.assert_array_equal(target[0], normalized[346:538])

        padded8, target8 = tool.context_target(runtime, normalized, (10, 600), 0, past_k=8)
        self.assertEqual(padded8.shape, (1, 345, 2))
        np.testing.assert_array_equal(padded8[0, :9], np.repeat(normalized[10:11], 9, axis=0))
        np.testing.assert_array_equal(padded8[0, 9:], normalized[10:346])
        np.testing.assert_array_equal(target8, target)

    def test_stream_metric_matches_reference(self):
        tool = load_tool()
        rng = np.random.default_rng(9)
        samples = rng.normal(size=(2, 100, 4, 3)).astype(np.float32)
        target = rng.normal(size=(2, 4, 3)).astype(np.float32)
        metrics = tool.score_ensemble(np, samples, target)
        term1 = np.abs(samples - target[:, None]).mean()
        pairwise = np.abs(samples[:, :, None] - samples[:, None, :]).mean()
        expected = float(term1 - 0.5 * pairwise)
        self.assertAlmostEqual(metrics["sample_crps"], expected, places=6)
        self.assertTrue(np.isfinite(list(metrics.values())).all())

    def test_runtime_source_path_is_promoted(self):
        tool = load_tool()
        fake_root = "/tmp/official-tedm"
        original = list(tool.sys.path)
        tool.sys.path.extend([fake_root])
        fake_modules = {
            "models.loss": SimpleNamespace(Model=object()),
            "training.sampler": SimpleNamespace(TEDM=object()),
            "utils": SimpleNamespace(instantiate_from_config=object()),
        }
        try:
            with patch.dict(tool.sys.modules, fake_modules), \
                 patch.dict(tool.sys.modules, {
                     "numpy": SimpleNamespace(),
                     "pandas": SimpleNamespace(),
                     "torch": SimpleNamespace(),
                     "omegaconf": SimpleNamespace(OmegaConf=object()),
                     "sklearn.preprocessing": SimpleNamespace(StandardScaler=object()),
                     "ema_pytorch": SimpleNamespace(EMA=object()),
                 }):
                runtime = tool.import_runtime(fake_root)
            self.assertEqual(tool.sys.path[0], fake_root)
            self.assertIsNotNone(runtime.Model)
        finally:
            tool.sys.path[:] = original

    def test_part_is_atomic_and_round_trips(self):
        tool = load_tool()
        runtime = SimpleNamespace(np=np)
        samples = np.zeros((1, 100, 192, 3), dtype=np.float32)
        target = np.zeros((1, 192, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "part_00000.npz"
            result = tool.write_part(path, runtime, samples, target, 4)
            self.assertTrue(path.is_file())
            self.assertGreater(result["bytes"], 0)
            self.assertFalse(result["reused"])
            with np.load(path, allow_pickle=False) as loaded:
                self.assertEqual(loaded["samples"].shape, samples.shape)
                self.assertEqual(loaded["query_indices"].tolist(), [4])
            reused = tool.write_part(path, runtime, samples, target, 4)
            self.assertTrue(reused["reused"])
            loaded = tool.load_reusable_part(path, runtime, target, 4)
            np.testing.assert_array_equal(loaded, samples)

            formal = Path(root) / "formal.npz"
            tool.write_part(formal, runtime, samples, target, 4, checkpoint_sha256="abc")
            loaded = tool.load_reusable_part(
                formal, runtime, target, 4, checkpoint_sha256="abc"
            )
            np.testing.assert_array_equal(loaded, samples)
            with self.assertRaisesRegex(RuntimeError, "checkpoint identity"):
                tool.load_reusable_part(formal, runtime, target, 4, checkpoint_sha256="other")


if __name__ == "__main__":
    unittest.main()
