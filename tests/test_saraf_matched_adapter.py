import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "run_saraf_matched_336_192.py"
PROTOCOL_PATH = REPO_ROOT / "r3ddiff_analysis" / "saraf_matched_336_192_protocol_v1.json"


def load_tool():
    spec = importlib.util.spec_from_file_location("saraf_matched_adapter", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SarafProtocolGuardTest(unittest.TestCase):
    def test_protocol_is_point_only_and_test_gated(self):
        protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(protocol["comparison_role"], "point-only supplementary baseline")
        self.assertEqual(protocol["frozen_comparison_protocol"]["seq_len"], 336)
        self.assertEqual(protocol["frozen_comparison_protocol"]["pred_len"], 192)
        self.assertEqual(protocol["frozen_comparison_protocol"]["seed"], 2021)
        self.assertIn("excluded", protocol["frozen_comparison_protocol"]["probability_metrics"])
        self.assertFalse(protocol["retrieval_implementation"]["approximate_nearest_neighbors"])

    def test_long_entrypoints_fail_before_preflight_without_confirmation(self):
        tool = load_tool()
        train_args = SimpleNamespace(confirm_long_run=False)
        with self.assertRaisesRegex(RuntimeError, "confirm-long-run"):
            tool.train_val(train_args)
        test_args = SimpleNamespace(confirm_long_run=True, confirm_test_access=False)
        with self.assertRaisesRegex(RuntimeError, "confirm-test-access"):
            tool.frozen_test(test_args)

    def test_train_val_preflight_does_not_require_output_argument(self):
        tool = load_tool()
        args = SimpleNamespace(data_root="/data", saraf_root="/saraf")
        protocol = {
            "protocol_version": "test",
            "paper": {
                "local_pdf": "papers/SARAF_KDD2026_2606.04135.pdf",
                "local_pdf_sha256": "sha",
            },
            "source": {"expected_commit": "commit", "repository": "remote"},
        }
        manifest = {"datasets": {}}
        source = {"commit": "commit", "status_short": "", "remote": "remote"}
        with patch.object(tool, "load_json", side_effect=[protocol, manifest]), \
             patch.object(tool, "git_identity", return_value=source), \
             patch.object(tool, "sha256_file", return_value="sha"):
            payload = tool.build_preflight(args)
        self.assertEqual(payload["status"], "pass")


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch runtime is unavailable")
class SarafRetrievalEquivalenceTest(unittest.TestCase):
    def test_chunked_cache_matches_official_retrieval(self):
        import numpy as np
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA is required by the formal retrieval path")

        tool = load_tool()
        original_frozen = dict(tool.FROZEN)
        original_hparams = dict(tool.METHOD_HPARAMS["ETTm1"])
        tool.FROZEN.update({"seq_len": 12, "pred_len": 4, "periods": [1], "candidate_pool": 10})
        tool.METHOD_HPARAMS["ETTm1"] = {
            "learning_rate": 1e-3, "time_aware_weight": 0.3, "topm": 3,
        }
        try:
            runtime = tool.import_runtime("/home/epoc/coding/SARAF")
            rng = np.random.default_rng(7)
            data = rng.normal(size=(80, 3)).astype("float32")
            marks = np.tile(np.array([[2024, 1, 1, 0, 0]], dtype="float32"), (80, 1))

            class Dataset(torch.utils.data.Dataset):
                pred_len = 4
                label_len = 0

                def __init__(self, values):
                    self.data = values
                    self.marks = marks

                def __len__(self):
                    return len(self.data) - 12 - 4 + 1

                def __getitem__(self, index):
                    x = self.data[index:index + 12]
                    y = self.data[index + 12:index + 16]
                    mark_x = self.marks[index:index + 12]
                    mark_y = self.marks[index + 12:index + 16]
                    return index, x, y, mark_x, mark_y

            dataset = Dataset(data)
            retrieval_path = Path("/home/epoc/coding/SARAF/layers/Retrieval.py")
            retrieval_spec = importlib.util.spec_from_file_location("_official_saraf_retrieval", retrieval_path)
            retrieval_module = importlib.util.module_from_spec(retrieval_spec)
            retrieval_spec.loader.exec_module(retrieval_module)
            RetrievalTool = retrieval_module.RetrievalTool

            official = RetrievalTool(
                seq_len=12,
                pred_len=4,
                channels=3,
                n_period=1,
                topm=3,
                time_aware_weight=0.3,
                mmr_candidate_pool=10,
            )
            official.prepare_dataset(dataset)
            query_ids = torch.arange(5, dtype=torch.int64, device="cuda:0")
            query = torch.from_numpy(np.stack([dataset.data[i:i + 12] for i in range(5)])).cuda()
            query_marks = torch.from_numpy(np.stack([dataset.marks[i:i + 12] for i in range(5)])).cuda()
            torch.manual_seed(2021)
            expected = official.retrieve(query, query_ids, train=True, x_mark=query_marks).cpu()

            args = SimpleNamespace(
                device="cuda:0",
                candidate_block=7,
                query_block=3,
            )
            with tempfile.TemporaryDirectory() as root:
                root = Path(root)
                tool.precompute_retrieval(
                    runtime,
                    args,
                    "ETTm1",
                    "train",
                    dataset,
                    dataset,
                    root / "cache",
                    root / "progress.json",
                    max_queries=5,
                )
                store = tool.RetrievalStore(runtime, root / "cache", data, 5, 3)
                actual = store[:, torch.arange(5)]
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        finally:
            tool.FROZEN.clear()
            tool.FROZEN.update(original_frozen)
            tool.METHOD_HPARAMS["ETTm1"] = original_hparams


if __name__ == "__main__":
    unittest.main()
