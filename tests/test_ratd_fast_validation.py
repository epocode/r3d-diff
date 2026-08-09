import importlib.util
import copy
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
    def test_evenly_spaced_query_indices_bind_endpoints(self):
        indices = RUNNER.evenly_spaced_query_indices(17, 5)
        np.testing.assert_array_equal(indices, np.asarray([0, 4, 8, 12, 16]))

    def test_chunked_rma_matches_full_attention_and_gradients(self):
        class ReferenceModulatedCrossAttention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.heads = 2
                self.scale = 2**-0.5
                self.norm = torch.nn.Identity()
                self.context_norm = torch.nn.Identity()
                self.dropout = torch.nn.Identity()
                self.context_dropout = torch.nn.Identity()
                self.talking_heads = torch.nn.Identity()
                self.context_talking_heads = torch.nn.Identity()
                self.y_to_q = torch.nn.Linear(4, 4, bias=False)
                self.cond_to_k = torch.nn.Linear(12, 4, bias=False)
                self.ref_to_v = torch.nn.Linear(8, 4, bias=False)
                self.to_out = torch.nn.Linear(4, 4)

            def forward(self, x, cond_info, reference, return_attn=False):
                del return_attn
                batch, hidden_channels, features, width = x.shape
                reference = reference[:, None].expand(-1, hidden_channels, -1, -1).reshape(
                    batch * hidden_channels, features, width
                )
                x = x.reshape(batch * hidden_channels, features, width)
                cond_info = cond_info.reshape(batch * hidden_channels, features, width)
                q_y = self.y_to_q(x)
                cond = self.cond_to_k(torch.cat((x, cond_info, reference), dim=-1))
                ref = self.ref_to_v(torch.cat((x, reference), dim=-1))

                def split_heads(tensor):
                    return tensor.reshape(tensor.shape[0], features, 2, 2).permute(0, 2, 1, 3)

                q_y, cond, ref = map(split_heads, (q_y, cond, ref))
                sim = torch.einsum("bhid,bhjd->bhij", cond, ref) * self.scale
                out = torch.einsum("bhij,bhjd->bhid", sim.softmax(dim=-1), ref)
                out = out.permute(0, 2, 1, 3).reshape(batch * hidden_channels, features, 4)
                # The stock implementation computes context_out but discards it.
                _context_out = torch.einsum("bhij,bhid->bhjd", sim.softmax(dim=-2), cond)
                return self.to_out(out)

        torch.manual_seed(7)
        full = ReferenceModulatedCrossAttention()
        chunked = copy.deepcopy(full)
        inputs = [torch.randn(1, 3, 5, 4, requires_grad=True) for _ in range(2)]
        reference = torch.randn(1, 5, 4, requires_grad=True)
        full_output = full(*inputs, reference)
        self.assertEqual(RUNNER.enable_chunked_rma(chunked, 2), 1)
        chunk_inputs = [item.detach().clone().requires_grad_() for item in inputs]
        chunk_reference = reference.detach().clone().requires_grad_()
        chunk_output = chunked(*chunk_inputs, chunk_reference)
        torch.testing.assert_close(chunk_output, full_output, rtol=1e-5, atol=1e-6)
        full_output.sum().backward()
        chunk_output.sum().backward()
        for expected, actual in zip(inputs + [reference], chunk_inputs + [chunk_reference]):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-5, atol=2e-6)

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
