import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "run_raft_matched_336_192.py"
PROTOCOL_PATH = REPO_ROOT / "r3ddiff_analysis" / "raft_matched_336_192_protocol_v1.json"


def load_tool():
    spec = importlib.util.spec_from_file_location("raft_matched_adapter", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RaftProtocolGuardTest(unittest.TestCase):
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
        args = SimpleNamespace(data_root="/data", raft_root="/raft")
        protocol = {
            "protocol_version": "test",
            "paper": {
                "local_pdf": "papers/RAFT_ICML2025_2505.04163.pdf",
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
class RaftRetrievalEquivalenceTest(unittest.TestCase):
    def test_chunked_cache_matches_official_retrieval(self):
        import numpy as np
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA is required by the formal retrieval path")

        tool = load_tool()
        original_frozen = dict(tool.FROZEN)
        original_hparams = dict(tool.PAPER_HPARAMS["ETTm1"])
        tool.FROZEN.update({"seq_len": 8, "pred_len": 4, "periods": [4, 2, 1]})
        tool.PAPER_HPARAMS["ETTm1"] = {"learning_rate": 1e-3, "topm": 2}
        try:
            runtime = tool.import_runtime("/home/epoc/coding/RAFT")
            rng = np.random.default_rng(7)
            data = rng.normal(size=(44, 3)).astype("float32")

            class Dataset(torch.utils.data.Dataset):
                pred_len = 4
                label_len = 0

                def __init__(self, values):
                    self.data = values

                def __len__(self):
                    return len(self.data) - 8 - 4 + 1

                def __getitem__(self, index):
                    x = self.data[index:index + 8]
                    y = self.data[index + 8:index + 12]
                    mark_x = np.zeros((8, 1), dtype="float32")
                    mark_y = np.zeros((4, 1), dtype="float32")
                    return index, x, y, mark_x, mark_y

            dataset = Dataset(data)
            retrieval_path = Path("/home/epoc/coding/RAFT/layers/Retrieval.py")
            retrieval_spec = importlib.util.spec_from_file_location("_official_raft_retrieval", retrieval_path)
            retrieval_module = importlib.util.module_from_spec(retrieval_spec)
            retrieval_spec.loader.exec_module(retrieval_module)
            RetrievalTool = retrieval_module.RetrievalTool

            official = RetrievalTool(
                seq_len=8,
                pred_len=4,
                channels=3,
                n_period=3,
                temperature=0.1,
                topm=2,
            )
            official.prepare_dataset(dataset)
            query_ids = torch.arange(5, dtype=torch.int64, device="cuda:0")
            query = torch.from_numpy(np.stack([dataset.data[i:i + 8] for i in range(5)])).cuda()
            expected = official.retrieve(query, query_ids, train=True).cpu()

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
                store = tool.RetrievalStore(runtime, root / "cache", data, 5, 2)
                actual = store[:, torch.arange(5)]
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        finally:
            tool.FROZEN.clear()
            tool.FROZEN.update(original_frozen)
            tool.PAPER_HPARAMS["ETTm1"] = original_hparams


if __name__ == "__main__":
    unittest.main()
