"""Dense camera supervision, patch coplanarity, measured coverage and population handoff."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_surface_training import SurfaceSupervision, surface_geometry_loss


class TestSurfaceTraining(unittest.TestCase):
    def setUp(self):
        h, w = 18, 24
        K = torch.tensor([[18., 0., 11.2], [0., 23., 7.7], [0., 0., 1.]])
        v, u = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        x, y = (u + .5 - K[0, 2]) / K[0, 0], (v + .5 - K[1, 2]) / K[1, 1]
        left = u < 12
        self.target = torch.where(left, 2. / (1 + .15 * x - .11 * y), 2.7 / (1 - .3 * x + .2 * y))
        normals = torch.where(left[..., None], torch.tensor([.15, -.11, 1.]), torch.tensor([-.3, .2, 1.]))
        self.view = SimpleNamespace(name="first.png", K=K, c2w=torch.eye(4), depth=self.target,
                                    normal=torch.nn.functional.normalize(normals, dim=-1),
                                    weight=torch.ones(h, w), plane_id=torch.where(left, 3, 1007))
        self.alpha = torch.ones_like(self.target)

    def loss(self, z, **weights):
        return surface_geometry_loss(z, self.alpha, self.view, self.view.K, **weights)

    def test_two_nonparallel_planes_sharing_a_boundary(self):
        z = self.target.clone().requires_grad_()
        loss, stats = self.loss(z)
        self.assertLess(loss.item(), 1e-7)
        self.assertEqual(stats["coplanarity_pixels"], z.numel())
        self.assertEqual(stats["normal_pixels"], 16 * 20)
        self.assertEqual(stats["plane_at_target_depth_pixels"], z.numel())
        self.assertEqual(stats["plane_coverage_fraction"].item(), 1.)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_rendered_patch_fit_pushes_bump_down_but_has_no_plane_scale_penalty(self):
        smooth = 1.09 * self.target
        plane_only = dict(depth_weight=0., normal_weight=0., plane_weight=1.)
        loss, _ = self.loss(smooth, **plane_only)
        self.assertLess(loss.item(), 1e-8)
        z = smooth.clone()
        z[6:8, 4:6] *= 1.07
        z.requires_grad_()
        loss, stats = self.loss(z, **plane_only)
        self.assertGreater(stats["coplanarity_loss"].item(), 1e-5)
        loss.backward()
        self.assertTrue((z.grad[6:8, 4:6] > 0).all())
        self.assertLess(z.grad[:, 12:].abs().max().item(), 1e-6)

    def test_target_confidence_full_interior_and_distinct_coverage_failures(self):
        z = (self.target * 1.15).requires_grad_()
        args = dict(depth_weight=1., normal_weight=0., plane_weight=0.)
        self.view.plane_id[7, 7] = 0
        loss, _ = self.loss(z, **args)
        self.view.weight *= .4
        reduced, _ = self.loss(z, **args)
        self.assertAlmostEqual(reduced.item(), .4 * loss.item(), places=6)
        self.alpha[:3] = 0.1      # visible plane but little accumulated alpha
        z = self.target.clone()
        z[3:5] *= .55            # opaque foreground
        z[5, 0] = float("nan")
        z[5, 1] *= 1.4           # opaque but behind the surface
        z[8, 8] *= 1.04          # supported non-edge interior
        z.requires_grad_()
        loss, stats = self.loss(z, **args)
        loss.backward()
        self.assertEqual(stats["plane_front_occluded_pixels"].item(), 48)
        self.assertEqual(stats["plane_undercovered_pixels"].item(), 74)
        self.assertEqual(stats["trusted_plane_pixels"].item(), z.numel() - 1)
        self.assertEqual(stats["nonplanar_pixels"].item(), 1)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[:5].abs().sum().item(), 0)
        self.assertGreater(z.grad[8, 8].item(), 0)

    def test_tiny_and_line_like_segments_have_no_coplanarity_gradients(self):
        self.view.plane_id.zero_()
        self.view.plane_id[:, 0] = 1
        self.view.plane_id[2:4, 4:6] = 8
        result, stats = self.loss(self.target, depth_weight=0., normal_weight=0., min_pixels=8)
        self.assertIsNone(result)
        self.assertEqual(stats["coplanarity_pixels"], 0)

    def test_visible_lidar_return_corroborated_by_multiview_corrects_floaters(self):
        lidar = self.target.clone()
        lidar[:, 12:] *= 1.5
        self.view.lidar_depth = lidar
        z = (.7 * self.target).requires_grad_()
        loss, stats = self.loss(z, depth_weight=0., normal_weight=0., plane_weight=0., lidar_weight=1.)
        self.assertEqual(stats["lidar_pixels"].item(), 18 * 12)
        self.assertEqual(stats["plane_front_occluded_pixels"].item(), z.numel())
        loss.backward()
        self.assertTrue((z.grad[:, :12] < 0).all())
        self.assertEqual(z.grad[:, 12:].abs().sum().item(), 0.)

    def test_training_gate_and_detached_observations_even_on_empty_renders(self):
        views = SimpleNamespace(views={3: self.view})
        splats = {"means": torch.nn.Parameter(torch.tensor([[0., 0., 2.]]))}
        with tempfile.TemporaryDirectory() as tmp:
            growth = Mock()
            supervision = SurfaceSupervision(views, directory=tmp, near_plane=.01, far_plane=100,
                                             geometry_stop=7, start=1, every=2, ramp=1, growth=growth)
            def render(splats, *args, **kwargs):
                return self.target + .01 * splats["means"][0, 2], self.alpha
            with patch("nht_surface_training.render_prior_depth", side_effect=render) as raster:
                self.assertIsNone(supervision.loss(0, splats))
                loss = supervision.loss(1, splats)
                loss.backward()
                self.assertGreater(splats["means"].grad[0, 2].item(), 0)
                args = growth.observe.call_args.args
                self.assertEqual(args[:2], (1, self.view))
                self.assertFalse(args[2].requires_grad)
                self.alpha.zero_()
                self.assertIsNone(supervision.loss(3, splats))
                self.assertIsNone(supervision.loss(7, splats))
                self.assertEqual(raster.call_count, 2)
                self.assertEqual(growth.observe.call_count, 2)
            records = [json.loads(line) for line in (Path(tmp) / "stats/surface_updates.jsonl").read_text().splitlines()]
            self.assertEqual([row["update"] for row in records], [2, 4])
            self.assertEqual(records[-1]["weighted_loss"], None)
            self.assertEqual(supervision.metadata()["applied_updates"], 1)


if __name__ == "__main__":
    unittest.main()
