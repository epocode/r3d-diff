import os
import sys
import unittest

import torch
from torch import nn


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D3U_ROOT = os.path.join(REPO_ROOT, "third_party", "D3U")
if D3U_ROOT not in sys.path:
    sys.path.insert(0, D3U_ROOT)

from utils.tools import adapt_state_dict_for_model  # noqa: E402
from models.samplers.dpm_sampler import DPMSolverSampler  # noqa: E402


class D3UMultiGpuStateTest(unittest.TestCase):
    def test_strips_dataparallel_prefix_for_single_model(self):
        source = nn.DataParallel(nn.Linear(3, 2)).state_dict()
        target = nn.Linear(3, 2)
        adapted = adapt_state_dict_for_model(source, target)
        self.assertEqual(set(adapted), set(target.state_dict()))
        target.load_state_dict(adapted)

    def test_adds_dataparallel_prefix_for_wrapped_model(self):
        source = nn.Linear(3, 2).state_dict()
        target = nn.DataParallel(nn.Linear(3, 2))
        adapted = adapt_state_dict_for_model(source, target)
        self.assertEqual(set(adapted), set(target.state_dict()))
        target.load_state_dict(adapted)

    def test_sampler_reads_schedule_from_underlying_model(self):
        forward_model = nn.Linear(3, 2)
        diffusion_model = nn.Module()
        diffusion_model.register_buffer("alphas_cumprod", torch.tensor([0.9, 0.8]))

        sampler = DPMSolverSampler(
            forward_model,
            torch.device("cpu"),
            "x_start",
            diffusion_model=diffusion_model,
        )

        torch.testing.assert_close(sampler.alphas_cumprod, diffusion_model.alphas_cumprod)


if __name__ == "__main__":
    unittest.main()
