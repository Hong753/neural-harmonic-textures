"""Synthetic pinhole regressions for direct MoGe-3 supervision, without model weights."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_moge_loss import geometry_ramp, moge_geometry_loss


class TestMogeLoss(unittest.TestCase):
    def setUp(self):
        h, w = 12, 16
        self.K = torch.tensor([[23., 0., 6.25], [0., 13., 7.5], [0., 0., 1.]])
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        rx = (x + .5 - self.K[0, 2]) / self.K[0, 0]
        ry = (y + .5 - self.K[1, 2]) / self.K[1, 1]
        self.z = 1.8 / (1 - .35 * rx + .18 * ry)
        signed = torch.tensor([.35, -.18, -1.])
        self.n = (signed / signed.norm()).expand(h, w, 3)
        self.mask = torch.ones((h, w), dtype=torch.bool)
        self.a = torch.ones_like(self.z)

    def test_matching_tilted_plane_is_zero_with_either_normal_sign(self):
        for n in (self.n, -self.n):
            z = self.z.clone().requires_grad_()
            loss, stats = moge_geometry_loss(z[None, ..., None], self.a[None, ..., None],
                                             self.z, n, self.mask, self.K)
            self.assertLess(loss.detach().item(), 1e-7)
            self.assertEqual(stats["normal_pixels"].item(), (z.shape[0] - 2) * (z.shape[1] - 2))

    def test_depth_corrects_scale_and_normal_corrects_tilt(self):
        z = (self.z * 1.4).requires_grad_()
        alpha = self.a.clone().requires_grad_()
        normal = self.n.clone().requires_grad_()
        loss, stats = moge_geometry_loss(z, alpha, self.z, normal, self.mask, self.K, normal_weight=0)
        loss.backward()
        self.assertGreater(stats["depth_loss"].item(), .25)
        self.assertTrue((z.grad > 0).all())
        self.assertIsNone(alpha.grad)
        self.assertIsNone(normal.grad)

        z = torch.ones_like(self.z, requires_grad=True)
        loss, stats = moge_geometry_loss(z, alpha, self.z, normal, self.mask, self.K, depth_weight=0)
        loss.backward()
        self.assertGreater(stats["normal_loss"].item(), .05)
        self.assertGreater(z.grad.abs().max().item(), 1e-6)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertIsNone(alpha.grad)
        self.assertIsNone(normal.grad)

    def test_both_depth_discontinuities_and_partial_coverage_exclude_normals(self):
        z = torch.ones_like(self.z)
        ref = z.clone()
        z[:, 4:] = 2.
        ref[:, 8:] = 2.
        self.a[:, 12] = .1
        loss, stats = moge_geometry_loss(z, self.a, ref, self.n, self.mask, self.K, min_pixels=1)
        self.assertIsNotNone(loss)
        good_x = (z.shape[1] - 2) - 2 - 2 - 3
        self.assertEqual(stats["normal_pixels"].item(), (z.shape[0] - 2) * good_x)

    def test_nonfinite_and_unsupported_rows_abstain_cleanly(self):
        z = self.z.clone()
        z[3, 6] = float("nan")
        z.requires_grad_()
        ref = self.z.clone()
        ref[7, 4] = 0.
        normals = self.n.clone()
        normals[2, 5] = float("nan")
        loss, stats = moge_geometry_loss(z, self.a, ref, normals, self.mask, self.K)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[3, 6].item(), 0.)
        self.assertEqual(stats["depth_pixels"].item(), z.numel() - 2)
        loss, stats = moge_geometry_loss(z, self.a * .02, ref, normals, self.mask, self.K)
        self.assertIsNone(loss)
        self.assertEqual(stats["depth_pixels"].item(), 0)

    def test_warmup_and_geometry_stop(self):
        self.assertEqual(geometry_ramp(4, 5, 2, 12), 0)
        self.assertEqual(geometry_ramp(5, 5, 2, 12), .5)
        self.assertEqual(geometry_ramp(6, 5, 2, 12), 1)
        self.assertEqual(geometry_ramp(12, 5, 2, 12), 0)
        self.assertEqual(geometry_ramp(5, 5, 0, 12), 1)


if __name__ == "__main__":
    unittest.main()
