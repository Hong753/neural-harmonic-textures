"""Exercise fitted LiDAR planes, splat initialization and continuous population changes on CPU."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_discrete_lidar import LidarSplitGrowth
from nht_lidar_planes import fit_lidar_planes
from nht_plane_geometry import PlanarGeometry


class TestPlanarContinuous(unittest.TestCase):
    def test_fit_initialize_prune_clone_and_geometry_schedule(self):
        grid = np.linspace(-.1, .1, 41)
        x, y = np.meshgrid(grid, grid)
        sheet = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        points = np.vstack([sheet, [.5, .5, .5]]).astype(np.float32)
        fit = fit_lidar_planes(points, scene_scale=1., workers=1)
        self.assertEqual(len(fit["planes"]), 1)
        self.assertEqual(fit["labels"][-1], -1)  # Isolated scanner return.
        parent = int(np.argmax(fit["confidence"]))
        self.assertGreater(float(fit["confidence"][parent]), .95)
        outlier = len(points) - 1
        prune = (parent + 1) % len(sheet)
        prior = PlanarGeometry(fit, device="cpu", native_points=points)
        original = torch.from_numpy(points)
        n = len(points)

        def run_growth(use_planes):
            splats = torch.nn.ParameterDict({
                "means": torch.nn.Parameter(original.clone()),
                "quats": torch.nn.Parameter(torch.tensor([1., .3, -.1, .2]).repeat(n, 1)),
                "scales": torch.nn.Parameter(torch.full((n, 3), -5.)),
                "opacities": torch.nn.Parameter(torch.zeros(n)),
            })
            opts = {k: torch.optim.Adam([v], lr=0.) for k, v in splats.items()}
            runner = SimpleNamespace(splats=splats, optimizers=opts)
            growth = LidarSplitGrowth(points, mode="continuous", fraction=1.)
            if use_planes:
                runner.planar_geometry = prior
                self.assertGreater(prior.initialize_splats(splats), 0)
                torch.testing.assert_close(splats["means"], original, rtol=0, atol=0)
                stats = prior.diagnostics(splats, growth.active_ids)
                self.assertLess(stats["short_axis_normal_degrees_p50_for_thin_splats"], .1)
                self.assertTrue(torch.all(splats["scales"][-1] == -5.))
            # Deliberately tip the selected parents' longest axes out of the plane.
            with torch.no_grad():
                splats["quats"][[parent, outlier]] = torch.tensor([.9238795, 0., .3826834, 0.])
                splats["scales"][[parent, outlier], 0] = -4.9
                splats["opacities"][prune] = -20.
            opacity = splats["opacities"]
            opacity.grad = torch.zeros_like(opacity)
            opacity.grad[[parent, outlier]] = torch.tensor([2., 1.])
            opts["opacities"].step()
            self.assertEqual(growth.grow(runner), 0)
            np.testing.assert_array_equal(growth.active_ids, np.delete(np.arange(n), prune))
            self.assertEqual(growth.grow(runner), 2)
            np.testing.assert_array_equal(growth.active_ids[-2:], [parent, outlier])
            return splats, growth.active_ids

        base, _ = run_growth(False)
        splats, ancestors = run_growth(True)
        self.assertGreater(base["means"][-2, 2].abs().item(), .002)
        self.assertLess(splats["means"][-2, 2].abs().item(), .0002)
        torch.testing.assert_close(splats["means"][-2, :2], base["means"][-2, :2])
        torch.testing.assert_close(splats["means"][-1], base["means"][-1])
        with torch.no_grad():
            splats["means"][-2, 2] = fit["tolerance"]
        prior.loss(splats, ancestors, 3000, 7000, 108000).backward()
        self.assertIsNone(splats["means"].grad)
        splats.zero_grad()
        prior.loss(splats, ancestors, 7000, 7000, 108000).backward()
        grad = splats["means"].grad
        self.assertGreater(grad[-2, 2].item(), 0.)
        torch.testing.assert_close(grad[-1], torch.zeros(3))
        self.assertIsNone(splats["opacities"].grad)
        self.assertIsNone(prior.loss(splats, ancestors, 108000, 7000, 108000))


if __name__ == "__main__":
    unittest.main()
