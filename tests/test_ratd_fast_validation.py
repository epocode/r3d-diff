import importlib.util
from pathlib import Path
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
