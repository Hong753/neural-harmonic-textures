"""Camera-guided surface placement and safe population changes, on CPU."""

from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_discrete_lidar import LidarSplitGrowth
from nht_surface_growth import Proposals, SurfaceGrowth, _birth_values, coverage_deficit


def camera(name):
    depth = np.full((24, 32), 2., np.float32)
    normals = np.zeros((*depth.shape, 3), np.float32)
    normals[..., 2] = -1
    return SimpleNamespace(name=name, depth=depth, normal=normals, weight=np.ones_like(depth),
                           plane_id=np.ones_like(depth, np.int32), lidar_depth=np.zeros_like(depth),
                           K=np.array([[50., 0., 16.], [0., 50., 12.], [0., 0., 1.]], np.float32),
                           c2w=np.eye(4, dtype=np.float32))


def make_runner():
    src = torch.tensor([[0., 0., 4.], [1., 0., 4.], [1., 1., 4.]])
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in
                                     dict(means=src.clone(), quats=torch.tensor([[1., 0., 0., 0.]] * 3),
                                          scales=torch.zeros(3, 3), features=torch.zeros(3, 4),
                                          opacities=torch.zeros(3)).items()})
    opts = {n: torch.optim.Adam([p], lr=0., fused=True) for n, p in params.items()}
    for name, p in params.items():
        p.grad = torch.ones_like(p)
        opts[name].step()
        opts[name].zero_grad(set_to_none=True)
    cfg = SimpleNamespace(deferred_features_init_min=-1.57, deferred_features_init_max=1.57)
    return SimpleNamespace(splats=params, cfg=cfg, optimizers=opts,
                           lidar_growth=LidarSplitGrowth(src.numpy(), mode="continuous", fraction=.5))


class TestSurfaceGrowth(unittest.TestCase):
    def test_locally_consistent_nonplanar_target_only_densifies_after_bootstrap(self):
        runner = make_runner()
        view = camera("chair")
        view.plane_id.fill(0)
        z = torch.zeros_like(torch.from_numpy(view.depth))
        view.weight.fill(.52)  # only one agreeing neighbor
        self.assertFalse(coverage_deficit(view, z, z, include_nonplanar=True).any())
        view.weight.fill(.64)  # two agreeing neighbors, no contradictions
        view.depth[14] = 3.
        deficit = coverage_deficit(view, z, z, include_nonplanar=True)
        self.assertTrue((deficit[13:16] == 0).all())
        self.assertTrue((deficit[8, 3:-3] > 0).all())
        self.assertFalse(coverage_deficit(view, z, z).any())
        targets = SimpleNamespace(views={3: view})
        with tempfile.TemporaryDirectory() as tmp, patch("nht_surface_growth.render_prior_depth", return_value=(z,z)):
            growth = SurfaceGrowth(targets, scene_scale=2., near_plane=.01, far_plane=20.,
                                   max_initial=3, max_births=3, stats_dir=tmp)
            self.assertEqual(growth.initialize(runner), 0)
            growth.observe(7050, view, z, z)
            self.assertEqual(growth.refine(runner, 9000), 3)
            events = [json.loads(line) for line in (Path(tmp) / "surface_growth.jsonl").read_text().splitlines()]
        self.assertEqual([e["nonplanar_births"] for e in events], [0, 3])
        self.assertEqual(events[1]["population"], 6)
        self.assertEqual(events[1]["selected_camera_ids"], [3])
        self.assertEqual(events[1]["candidate_camera_ids"], [3])

    def test_finite_trusted_surface_and_occlusion(self):
        view = camera("one")
        rendered = np.zeros_like(view.depth)
        alpha = np.zeros_like(view.depth)
        rendered[5:10] = 1.
        alpha[5:10] = .5
        view.lidar_depth[11] = 1.
        rendered[12] = 3. # trusted high-opacity background behind the missing wall
        alpha[12] = .99
        rendered[13] = 2.
        alpha[13] = .99
        view.weight[14] = 0
        view.plane_id[:, 28:] = 2 # fitted corner with a shared region boundary
        deficit = coverage_deficit(view, rendered, alpha)
        self.assertTrue(np.all(deficit[5:10] == 0))
        self.assertTrue(np.all(deficit[11] == 0))
        self.assertGreater(deficit[12, 10], 0)
        self.assertTrue(np.all(deficit[13:15] == 0))
        self.assertTrue(np.all(deficit[:, 27:29] == 0))
        self.assertGreater(deficit[4, 10], 0)

    def test_only_one_actual_birth_across_views_and_refinements(self):
        runner = make_runner()
        a, b = camera("one"), camera("two")
        for view in (a, b):
            view.weight.fill(0)
            view.weight[11, 15] = 1.
        targets = SimpleNamespace(views={4: a, 8: b})
        growth = SurfaceGrowth(targets, scene_scale=2., near_plane=.01, far_plane=20., max_initial=8,
                               max_births=3, refine_views=2)
        rt = torch.zeros((24, 32))
        with patch("nht_surface_growth.render_prior_depth", return_value=(rt, rt)) as render:
            self.assertEqual(growth.initialize(runner), 1)
            self.assertEqual(render.call_count, 2)
            for view in (a, b):
                growth.observe(7001, view, rt, rt)
            self.assertEqual(growth.refine(runner, 9000), 0)
            self.assertEqual(render.call_count, 4)
        np.testing.assert_array_equal(runner.lidar_growth.active_ids, [0, 1, 2, -1])
        self.assertEqual(runner.lidar_growth.verify(runner), 4)
        self.assertEqual(growth.metadata()["events"][0]["rendered_views"], 2)
        for name, p in runner.splats.items():
            opt = runner.optimizers[name]
            self.assertIs(opt.param_groups[0]["params"][0], p)
            moment = opt.state[p]["exp_avg"]
            self.assertTrue(torch.all(moment[:3] > 0))
            self.assertTrue(torch.all(moment[3:] == 0))
            self.assertEqual(opt.state[p]["step"], 1)
        xyz = runner.splats["means"][-1]
        torch.testing.assert_close(xyz, torch.tensor([-.02, -.02, 2.]))
        self.assertLess(runner.splats["scales"][-1, 2], runner.splats["scales"][-1, 0])
        self.assertEqual(growth.metadata()["events"][-1]["born"], 0)
        # After camera observation, a nearer opaque foreground may appear; re-render vetoes births.
        a.weight.fill(1)
        growth.observe(10001, a, rt, rt)
        with patch("nht_surface_growth.render_prior_depth", return_value=(rt + 1., rt + 1.)):
            self.assertEqual(growth.refine(runner, 11000), 0)
        self.assertEqual(growth.metadata()["events"][-1]["deficit_pixels"], 0)
        # Mobile descendants inherit negative seed ancestry safely and are never snapped to native XYZ.
        self.assertEqual(runner.lidar_growth.grow(runner), 0)
        opacity = runner.splats["opacities"]
        with torch.no_grad():
            opacity[0] = -20.
            runner.optimizers["opacities"].state[opacity]["exp_avg_sq"].copy_(torch.tensor([0., 0., 0., 1.]))
        self.assertEqual(runner.lidar_growth.grow(runner), 1)
        np.testing.assert_array_equal(runner.lidar_growth.active_ids, [1, 2, -1, -1])
        self.assertAlmostEqual(float(runner.splats["means"][-1, 2].detach()), 2., places=6)
        for name, p in runner.splats.items():
            self.assertEqual(runner.optimizers[name].state[p]["exp_avg"].shape, p.shape)
            p.grad = torch.ones_like(p)
            runner.optimizers[name].step()
            self.assertEqual(runner.optimizers[name].state[p]["step"], 2)

    def test_orientation_and_local_appearance(self):
        runner = make_runner()
        normal = np.array([[.6, 0., -.8]], np.float32)
        group = Proposals(np.array([[.01, 0., 4.]], np.float32), normal, np.array([.1], np.float32),
                          np.array([1.], np.float32), np.array([True]))
        with torch.no_grad():
            runner.splats["features"][0].fill_(.7)
        vals = _birth_values(runner, group, np.array([0]), np.array([.01]), np.random.default_rng(4))
        torch.testing.assert_close(vals["features"], torch.full((1, 4), .7))
        q = vals["quats"][0]
        z = torch.tensor([0., 0., 1.])
        rotated = z + 2 * torch.cross(q[1:], torch.cross(q[1:], z, dim=0) + q[0] * z, dim=0)
        self.assertAlmostEqual(abs(float(rotated @ torch.from_numpy(normal[0]))), 1., places=5)


if __name__ == "__main__":
    unittest.main()
