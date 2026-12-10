"""CPU checks for the paired native-LiDAR densification experiments."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_discrete_lidar import LidarSplitGrowth
from nht_position_policy import PositionPolicy


class TestLidarGrowth(unittest.TestCase):
    def make_runner(self, mode, count=8):
        xyz = torch.zeros(count, 3)
        xyz[:, 0] = torch.arange(count) * 0.1
        splats = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(xyz.clone(), requires_grad=(mode == "continuous")),
            "quats": torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]]).repeat(count, 1)),
            "scales": torch.nn.Parameter(torch.tensor([[-0.3, -0.7, -1.]]).repeat(count, 1)),
            "opacities": torch.nn.Parameter(torch.full((count,), 0.5)),
            "features": torch.nn.Parameter(torch.arange(float(count))[:, None]),
        })
        opts = {name: torch.optim.Adam([p], lr=0.) for name, p in splats.items()}
        for name, p in splats.items():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
                opts[name].step()
                opts[name].zero_grad(set_to_none=True)
        return SimpleNamespace(splats=splats, optimizers=opts), xyz.numpy()

    def test_discrete_prune_only_then_recycle_previous_vacancies(self):
        runner, xyz = self.make_runner("discrete")
        growth = LidarSplitGrowth(xyz, mode="discrete", fraction=0.5)
        opacity = runner.splats["opacities"]
        with torch.no_grad():
            opacity[[0, 6, 7]] = -20
        self.assertEqual(growth.grow(runner, step=8000), 0)
        self.assertEqual(growth.verify(runner), 5)
        np.testing.assert_array_equal(growth.active_ids, [1, 2, 3, 4, 5])
        opacity = runner.splats["opacities"]
        with torch.no_grad():
            opacity[0] = -20  # native row 1 becomes eligible only at a later event
        score = runner.optimizers["opacities"].state[opacity]["exp_avg_sq"]
        score.zero_()
        score[1:3] = torch.tensor([8., 10.])
        self.assertEqual(growth.grow(runner, step=10000), 2)
        ids = growth.active_ids
        self.assertEqual(len(np.unique(ids)), 6)
        self.assertTrue(set(ids[-2:]).issubset({0, 6, 7}))
        self.assertNotIn(1, ids)
        self.assertEqual(growth.verify(runner), 6)
        # Feature rows encode original ancestry. The two highest demand parents were cloned.
        self.assertEqual(set(runner.splats["features"][-2:, 0].tolist()), {2., 3.})
        with torch.no_grad():
            runner.splats["means"][0, 1] += 0.1
        with self.assertRaisesRegex(RuntimeError, "moved away"):
            growth.verify(runner)

    def test_center_warmup_with_numpy_scene_scale(self):
        runner, _ = self.make_runner("continuous")
        runner.cfg = SimpleNamespace(max_steps=120000, color_refine_steps=12000)
        base_lr = np.float64(2.25508152226093) * 3.2e-6
        runner.optimizers["means"].param_groups[0]["initial_lr"] = base_lr
        policy = PositionPolicy("warmup", freeze_steps=7000, ramp_steps=2000)
        for step, expected_lr in [(6999, 0.), (7000, base_lr / 2000),
                                  (8999, base_lr), (108000, 0.)]:
            with self.subTest(step=step):
                lr = policy.before_step(runner, step)
                self.assertIs(type(lr), float)
                self.assertEqual(lr, expected_lr)
                self.assertEqual(runner.splats["means"].requires_grad, lr > 0.)

    def test_continuous_clones_can_grow_past_native_population(self):
        runner, xyz = self.make_runner("continuous")
        growth = LidarSplitGrowth(xyz, mode="continuous", fraction=0.5)
        self.assertEqual(growth.grow(runner), 0)
        self.assertEqual(len(runner.splats["means"]), 8)
        opacity = runner.splats["opacities"]
        runner.optimizers["opacities"].state[opacity]["exp_avg_sq"].copy_(torch.arange(8.))
        with torch.no_grad():
            runner.splats["means"][:, 1] += 2  # mobile parents no longer on the scan
        self.assertEqual(growth.grow(runner), 4)
        ids = growth.active_ids[-4:]
        np.testing.assert_array_equal(ids, [7, 6, 5, 4])
        parent = runner.splats["means"][ids.astype(np.int64)]
        child = runner.splats["means"][-4:]
        torch.testing.assert_close((child - parent)[:, 0].abs(), 0.5 * torch.exp(torch.full((4,), -0.3)))
        torch.testing.assert_close(child[:, 1:], parent[:, 1:])
        branches = runner.splats["opacities"][-4:].sigmoid()
        torch.testing.assert_close(1 - (1 - branches).square(), opacity[-4:].sigmoid())
        (child[:, 0].sum()).backward()
        self.assertIsNotNone(runner.splats["means"].grad)

    def test_zero_demand_and_no_vacancies_create_no_discrete_rows(self):
        runner, xyz = self.make_runner("discrete")
        growth = LidarSplitGrowth(xyz, mode="discrete", fraction=0.5)
        self.assertEqual(growth.grow(runner), 0)
        self.assertEqual(growth.grow(runner), 0)
        with torch.no_grad():
            runner.splats["opacities"][:3] = -20
        self.assertEqual(growth.grow(runner), 0)
        opacity = runner.splats["opacities"]
        runner.optimizers["opacities"].state[opacity]["exp_avg_sq"].zero_()
        self.assertEqual(growth.grow(runner), 0)
        self.assertEqual(growth.verify(runner), 5)


if __name__ == "__main__":
    unittest.main()
