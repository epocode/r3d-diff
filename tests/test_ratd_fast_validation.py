import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch


RUNNER_PATH = Path(__file__).resolve().parents[1] / "tools" / "run_ratd_matched_336_192.py"
SPEC = importlib.util.spec_from_file_location("run_ratd_matched_336_192", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(RUNNER)


class RatdFastValidationTest(unittest.TestCase):
    def test_balanced_proxy_timestep_covers_all_steps_once_per_block(self):
        steps = [RUNNER.balanced_proxy_timestep(batch_no, 50) for batch_no in range(1, 51)]
        self.assertEqual(sorted(steps), list(range(50)))

    def test_single_timestep_validation_forwards_requested_step(self):
        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.num_steps = 50
                self.last_timestep = None

            def process_data(self, batch):
                observed = batch["observed_data"]
                mask = torch.ones_like(observed)
                timepoints = torch.zeros(observed.shape[0], observed.shape[2])
                return observed, mask, timepoints, mask, None, None, batch["reference"]

            def get_side_info(self, _timepoints, mask):
                return torch.zeros(mask.shape[0], 1, mask.shape[1], mask.shape[2])

            def calc_loss(
                self,
                observed_data,
                _cond_mask,
                _observed_mask,
                _side_info,
                is_train,
                reference,
                set_t=-1,
            ):
                del is_train, reference
                self.last_timestep = set_t
                return observed_data.mean() * 0 + float(set_t)

        model = FakeModel()
        task = RUNNER.RatdTaskModule(model)
        batch = {
            "observed_data": torch.ones(2, 3, 4),
            "reference": torch.ones(2, 3, 4),
        }
        loss = task(batch, mode="val_loss_t", validation_timestep=17)
        self.assertEqual(float(loss), 17.0)
        self.assertEqual(model.last_timestep, 17)

    def test_atomic_torch_save_replaces_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "state.pth"
            RUNNER.atomic_torch_save({"value": torch.tensor([3])}, target)
            self.assertEqual(torch.load(target)["value"].item(), 3)
            self.assertFalse(target.with_name(target.name + ".tmp").exists())

    def test_fixed_query_dataset_maps_local_to_actual_index(self):
        values = np.arange(700, dtype=np.float32).reshape(-1, 1)
        dataset = RUNNER.RatdForecastDataset(
            values=values,
            split="val",
            split_start=0,
            split_end=len(values),
            train_window_count=100,
            query_indices=np.asarray([2, 17], dtype=np.int64),
        )
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.actual_query_index(0), 2)
        self.assertEqual(dataset.actual_query_index(1), 17)
        self.assertEqual(float(dataset[1]["observed_data"][0, 0]), 17.0)

    def test_fixed_query_file_binds_indices_hash(self):
        indices = np.asarray([19, 57, 95], dtype=np.int64)
        payload = {
            "schema": "r3ddiff_fixed_query_set_v1",
            "dataset": "ECL",
            "split": "validation",
            "full_query_count": 2441,
            "selection_method": "test_fixture",
            "indices": indices.tolist(),
            "indices_int64_sha256": RUNNER.sha256_int64_array(indices),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queries.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded, identity = RUNNER.load_fixed_query_indices(str(path), "ECL", "validation")
        np.testing.assert_array_equal(loaded, indices)
        self.assertEqual(identity["indices_int64_sha256"], payload["indices_int64_sha256"])

    def test_existing_part_resume_binds_actual_query_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            part = Path(directory) / "part_00000.npz"
            RUNNER.write_sample_part(
                part,
                samples=np.zeros((2, 3, 4, 1), dtype=np.float32),
                target=np.zeros((2, 4, 1), dtype=np.float32),
                mu=np.zeros((2, 4, 1), dtype=np.float32),
                prior_y=np.zeros((2, 4, 1), dtype=np.float32),
                split_name="val",
                query_indices=np.asarray([19, 57], dtype=np.int64),
            )
            matching = RUNNER.existing_part_rows(
                part, 3, 4, 1, expected_query_indices=np.asarray([19, 57], dtype=np.int64)
            )
            mismatched = RUNNER.existing_part_rows(
                part, 3, 4, 1, expected_query_indices=np.asarray([0, 1], dtype=np.int64)
            )
        self.assertEqual(matching, 2)
        self.assertIsNone(mismatched)


if __name__ == "__main__":
    unittest.main()
