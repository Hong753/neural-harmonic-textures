"""Regression tests for resizing the NHT Gaussian bank after a training update."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_population import resize_population


class TestPopulation(unittest.TestCase):
    def setUp(self):
        self.means = torch.nn.Parameter(torch.arange(18.0).view(6, 3), requires_grad=False)
        self.opacity = torch.nn.Parameter(torch.arange(6.0))
        splats = torch.nn.ParameterDict({"means": self.means, "opacities": self.opacity})
        opts = {key: torch.optim.Adam([p], lr=0.001, amsgrad=True)
                for key, p in splats.items()}
        self.runner = SimpleNamespace(splats=splats, optimizers=opts)
        self.opt = opts["opacities"]
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.opt, 0.5)
        self.opacity.grad = torch.arange(1.0, 7.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.scheduler.step()

    def test_prune_and_clone_preserves_rows_optimizer_and_frozen_state(self):
        original = self.opacity.detach().clone()
        state = self.opt.state[self.opacity]
        keep = torch.tensor([False, True, True, False, True, True])
        parent = torch.tensor([4, 1])
        child_xyz = torch.tensor([[30., 31., 32.], [40., 41., 42.]])
        resize_population(self.runner, keep, parent, child_values={"means": child_xyz},
                          parent_values={"opacities": torch.tensor([-2.0, -3.0])})
        means, opacity = self.runner.splats["means"], self.runner.splats["opacities"]
        torch.testing.assert_close(means[:4], self.means[keep])
        torch.testing.assert_close(means[4:], child_xyz)
        self.assertFalse(means.requires_grad)
        self.assertEqual(len(self.runner.optimizers["means"].state), 0)
        torch.testing.assert_close(opacity[:4], torch.tensor([-3.0, original[2], -2.0, original[5]]))
        torch.testing.assert_close(opacity[4:], original[parent])
        self.assertIs(self.opt.param_groups[0]["params"][0], opacity)
        self.assertNotIn(self.opacity, self.opt.state)
        next_state = self.opt.state[opacity]
        self.assertIs(next_state["step"], state["step"])
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            expected = torch.zeros(6)
            expected[[1, 3]] = state[key][[2, 5]]
            torch.testing.assert_close(next_state[key], expected)
        opacity.sum().backward()
        self.opt.step()
        self.scheduler.step()
        self.assertEqual(next_state["step"].item(), 2)
        self.assertEqual(self.opt.param_groups[0]["lr"], 0.00025)

    def test_invalid_parent_or_no_change_preserves_existing_bindings(self):
        keep = torch.ones(6, dtype=torch.bool)
        resize_population(self.runner, keep, torch.empty(0, dtype=torch.long))
        self.assertIs(self.runner.splats["opacities"], self.opacity)
        keep[0] = False
        with self.assertRaisesRegex(ValueError, "surviving rows"):
            resize_population(self.runner, keep, torch.tensor([0]))
        self.assertIs(self.runner.splats["means"], self.means)
        self.assertIs(self.opt.param_groups[0]["params"][0], self.opacity)

    def test_prune_only(self):
        keep = torch.tensor([True, False, True, False, True, False])
        old_moment = self.opt.state[self.opacity]["exp_avg"]
        resize_population(self.runner, keep, torch.empty(0, dtype=torch.long))
        opacity = self.runner.splats["opacities"]
        torch.testing.assert_close(opacity, self.opacity[keep])
        torch.testing.assert_close(self.opt.state[opacity]["exp_avg"], old_moment[keep])


if __name__ == "__main__":
    unittest.main()
