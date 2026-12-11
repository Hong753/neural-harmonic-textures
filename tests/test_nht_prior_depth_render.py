"""Verify calibrated depth, gradient routing, culling and the optional CUDA raster on an A100."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_prior_depth_render import _frustum_rows, depth_normals, render_prior_depth


class TestPriorDepth(unittest.TestCase):
    def setUp(self):
        self.K = torch.tensor([[20., 0., 8.], [0., 20., 6.], [0., 0., 1.]])
        self.pose = torch.eye(4)

    def splats(self, device="cpu"):
        # Two overlapping, rotated anisotropic ellipsoids, one wholly off screen.
        means = torch.tensor([[-.04, -.03, 1.7], [.11, .04, 2.], [40., 0., 1.]], device=device)
        quats = torch.tensor([[1., .14, .28, .12], [1., -.24, .13, -.1], [1., 0., 0., 0.]], device=device)
        scales = torch.tensor([[.22,.15,.10], [.18,.12,.25], [.04,.04,.02]], device=device).log()
        alpha = torch.tensor([.4, .7, .6], device=device).logit()
        return {k: v.requires_grad_() for k, v in
                (("means", means), ("quats", quats), ("scales", scales), ("opacities", alpha))}

    def test_expected_hit_distance_to_camera_z(self):
        def raster(**args):
            self.assertIsNone(args["colors"])
            self.assertEqual(args["render_mode"], "Ed")
            self.assertTrue(args["with_ut"] and args["with_eval3d"])
            self.assertEqual(len(args["means"]), 2)
            self.assertEqual(args["scales"].shape, (2, 3))
            self.assertTrue((args["scales"] > 0).all())
            torch.testing.assert_close(args["viewmats"][0], torch.linalg.inv(self.pose))
            z = args["means"][:, 2].mean()
            return z.expand(1, 12, 16, 1), torch.ones(1, 12, 16, 1), {}
        s = self.splats()
        with patch.dict(sys.modules, {"gsplat.rendering": SimpleNamespace(rasterization=raster)}):
            depth, alpha = render_prior_depth(s, self.pose[None], self.K[None], width=16, height=12)
        self.assertEqual(depth.shape, alpha.shape)
        offaxis_ray = torch.tensor([(.5 - 8) / 20, (.5 - 6) / 20, 1.])
        torch.testing.assert_close(depth[0, 0], torch.tensor(1.85) / offaxis_ray.norm())
        depth.sum().backward()
        self.assertGreater(s["means"].grad[0, 2].item(), 0.)
        self.assertEqual(s["means"].grad[-1].abs().sum().item(), 0.)

    def test_culling_bounds_large_splat_and_camera_rotation(self):
        points = torch.tensor([[0., 0., 2.], [.98,0.,2.], [2.,0.,2.], [0.,0.,-3.]])
        scales = torch.tensor([[.01]*3, [.1]*3, [.01]*3, [.01]*3]).log()
        view = torch.tensor([[0., 0., 1., -1.], [0., 1., 0., -.3], [-1., 0., 0., 2.], [0.,0.,0.,1.]])
        world = (points - view[:3, 3]) @ view[:3, :3]
        rows = _frustum_rows(world, scales, view, self.K, 16, 12, chunk_size=2)
        self.assertEqual(rows.tolist(), [0, 1])

    def test_slanted_camera_surface_and_partial_stencil(self):
        y, x = torch.meshgrid(torch.arange(12) + .5, torch.arange(16) + .5, indexing="ij")
        normal = torch.tensor([.4, -.23, -1.])
        shape = -(normal[0] * (x-8) / 20 + normal[1] * (y-6) / 20 + normal[2])
        depth = (2.3 / shape).requires_grad_()
        depth_masked = depth.clone()
        depth_masked[4, 9] = float("nan")
        normals, valid = depth_normals(depth_masked, self.K)
        self.assertFalse(valid[[3,4,4,4,5], [9,8,9,10,9]].any().item())
        self.assertFalse(valid[0].any().item())
        self.assertTrue(normals.isfinite().all().item())
        torch.testing.assert_close(normals[valid], (normal/normal.norm()).expand_as(normals[valid]),
                                   atol=1e-5, rtol=1e-5)
        normals[valid, :].sum().backward()
        self.assertTrue(depth.grad.isfinite().all().item())
        self.assertGreater(depth.grad.abs().max().item(), 0.)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA gsplat built from the fork")
    def test_cuda_expected_depth_autograd(self):
        s = self.splats("cuda")
        z, alpha = render_prior_depth(s, self.pose.cuda(), self.K.cuda(), width=16, height=12)
        self.assertTrue(z.isfinite().all() and alpha.isfinite().all())
        mask = alpha.detach() > .1
        self.assertGreater(mask.sum().item(), 10)
        self.assertTrue(((z[mask] > 1.1) & (z[mask] < 2.6)).all())
        z[mask].mean().backward()
        for name in ("means", "quats", "scales", "opacities"):
            grad = s[name].grad
            self.assertTrue(grad.isfinite().all().item(), name)
            self.assertGreater(grad[:2].abs().max().item(), 0., name)
            self.assertEqual(grad[-1].abs().max().item(), 0., name)


if __name__ == "__main__":
    unittest.main()
