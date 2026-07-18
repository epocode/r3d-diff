import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from tools.train_r3ddiff_standard import (
    CONTROLLED_STOP_RC,
    assert_no_forbidden_test_metrics,
    canonical_model_state,
    parse_device_ids,
    retrieval_condition_torch,
    run_training,
    ShardGroupedRandomSampler,
    state_dict_sha256,
)


class TinyCompactDataset(Dataset):
    def __init__(self, rows=8, seed=11):
        rng = np.random.default_rng(seed)
        self.values = []
        for _ in range(rows):
            residual = rng.normal(size=(2, 2)).astype(np.float32)
            retrieved = rng.normal(size=(2, 2, 2)).astype(np.float32)
            self.values.append(
                {
                    "query_mu": rng.normal(size=(2, 2)).astype(np.float32),
                    "query_residual": residual,
                    "retrieved_residual": retrieved,
                    "top_scores": np.asarray([0.8, 0.3], dtype=np.float32),
                    "query_index": np.asarray(len(self.values), dtype=np.int64),
                }
            )

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]

    @property
    def shard_ranges(self):
        midpoint = len(self.values) // 2
        return ((0, midpoint), (midpoint, len(self.values)))


def tiny_args(output_dir, resume=False, stop_after_epoch=0):
    return argparse.Namespace(
        output_dir=str(output_dir),
        seed=2021,
        pred_len=2,
        channels=2,
        hidden=4,
        layers=1,
        heads=1,
        dropout=0.0,
        diffusion_steps=4,
        diffusion_mode="ddpm",
        bridge_noise_scale=1.0,
        bridge_objective="delta",
        prior_mode="similarity",
        softmax_temperature=0.5,
        shrink_alpha=0.5,
        prior_shrink_mode="element_adaptive",
        prior_shrink_tau=1.0,
        common_noise_train=0.0,
        joint_uncert_weight=0.0,
        common_head_scale=0.0,
        consistency_weight=0.0,
        consistency_tau=0.5,
        consistency_temperature=0.1,
        consistency_min_weight=0.0,
        x0_loss_weight=0.0,
        low_t_loss_weight=0.0,
        low_t_x0_weight=0.0,
        low_t_max=2,
        batch_size=4,
        epochs=2,
        min_epochs=1,
        patience=3,
        min_delta=0.0,
        lr=1e-3,
        weight_decay=1e-4,
        grad_clip=1.0,
        max_train_batches=2,
        max_val_batches=1,
        device_ids="",
        resume=resume,
        stop_after_epoch=stop_after_epoch,
        preflight_only=True,
    )


class StandardTrainerTest(unittest.TestCase):
    def test_retrieval_condition_has_expected_shapes(self):
        retrieved = torch.tensor(
            [[[[1.0, 2.0]], [[3.0, 4.0]]]], dtype=torch.float32
        )
        scores = torch.tensor([[2.0, 1.0]], dtype=torch.float32)
        prior, uncertainty = retrieval_condition_torch(
            retrieved,
            scores,
            "similarity",
            1.0,
            0.5,
            "element_adaptive",
            1.0,
        )
        self.assertEqual(tuple(prior.shape), (1, 1, 2))
        self.assertEqual(tuple(uncertainty.shape), (1, 1, 2))
        self.assertTrue(torch.isfinite(prior).all())

    def test_canonical_dataparallel_state_has_no_module_prefix(self):
        class Holder(nn.Module):
            def __init__(self):
                super().__init__()
                self.denoiser = nn.DataParallel(nn.Linear(3, 2))

        state = canonical_model_state(Holder())
        self.assertFalse(any(key.startswith("denoiser.module.") for key in state))
        self.assertEqual(len(state_dict_sha256(state)), 64)

    def test_forbidden_test_metric_key_is_rejected(self):
        assert_no_forbidden_test_metrics({"test_loaded": 0, "test_access": "forbidden"})
        with self.assertRaisesRegex(RuntimeError, "forbidden test metric"):
            assert_no_forbidden_test_metrics({"test_mse": 1.0})

    def test_device_id_parser_rejects_duplicates(self):
        self.assertEqual(parse_device_ids("0,1,2,3"), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            parse_device_ids("0,1,1,3")

    def test_shard_sampler_randomizes_without_cross_shard_thrash(self):
        dataset = TinyCompactDataset(rows=8)
        generator = torch.Generator().manual_seed(9)
        order = list(ShardGroupedRandomSampler(dataset, generator))
        self.assertEqual(sorted(order), list(range(8)))
        shard_labels = [0 if index < 4 else 1 for index in order]
        self.assertIn(shard_labels, ([0] * 4 + [1] * 4, [1] * 4 + [0] * 4))

    def test_epoch_boundary_resume_matches_uninterrupted_model_hash(self):
        train = TinyCompactDataset(rows=8, seed=1)
        val = TinyCompactDataset(rows=4, seed=2)
        mean = np.zeros((2,), dtype=np.float32)
        std = np.ones((2,), dtype=np.float32)
        manifest_identity = "a" * 64

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            full_args = tiny_args(root / "full")
            rc_full, full_summary = run_training(
                train, val, mean, std, full_args, manifest_identity, torch.device("cpu")
            )
            self.assertEqual(rc_full, 0)

            interrupted_args = tiny_args(root / "resumed", stop_after_epoch=1)
            rc_stop, stop_summary = run_training(
                train,
                val,
                mean,
                std,
                interrupted_args,
                manifest_identity,
                torch.device("cpu"),
            )
            self.assertEqual(rc_stop, CONTROLLED_STOP_RC)
            self.assertEqual(stop_summary["stop_reason"], "controlled_stop_after_atomic_epoch")

            stale_metrics = json.loads((root / "resumed" / "training_metrics.json").read_text())
            stale_metrics["history"] = []
            stale_metrics["total_train_batches"] = 0
            (root / "resumed" / "training_metrics.json").write_text(json.dumps(stale_metrics))

            resume_args = tiny_args(root / "resumed", resume=True)
            rc_resume, resume_summary = run_training(
                train, val, mean, std, resume_args, manifest_identity, torch.device("cpu")
            )
            self.assertEqual(rc_resume, 0)
            self.assertEqual(full_summary["best_epoch"], resume_summary["best_epoch"])
            self.assertEqual(full_summary["best_model_sha256"], resume_summary["best_model_sha256"])
            self.assertEqual(full_summary["best_val_loss"], resume_summary["best_val_loss"])
            self.assertEqual(resume_summary["total_train_batches"], 4)

            metrics = json.loads((root / "resumed" / "training_metrics.json").read_text())
            self.assertEqual(metrics["test_loaded"], 0)
            self.assertEqual(metrics["test_access"], "forbidden")
            checkpoint = torch.load(root / "resumed" / "best.pt", map_location="cpu", weights_only=False)
            self.assertIn("optimizer", checkpoint["best_snapshot"])
            self.assertIn("rng", checkpoint["best_snapshot"])
            self.assertEqual(checkpoint["best_snapshot"]["epoch"], checkpoint["best_epoch"])
            self.assertFalse(any(key.startswith("module.") for key in checkpoint["model"]))
            self.assertFalse(any(key.startswith("denoiser.module.") for key in checkpoint["model"]))


if __name__ == "__main__":
    unittest.main()
