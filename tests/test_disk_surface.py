"""First-hit surface tests. TRITON_INTERPRET=1 exercises the kernel on CPU."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nht_disk_surface as surface


class TestDiskSurface(unittest.TestCase):
    def setUp(self):
        self.K = torch.tensor([[4., 0., 2.5], [0., 4., 2.5], [0., 0., 1.]])
        self.pose = torch.eye(4)
        self.tri = torch.tensor([[-1., -1., 2.], [1., -1., 2.], [0., 1., 2.]])
        self.face = torch.tensor([[0, 1, 2]])

    def render(self, vertices, faces):
        return surface.render_surface(vertices, faces, self.K, self.pose, 5, 5)

    def test_nearest_and_backward(self):
        vertices = torch.cat((self.tri * 2, self.tri)).requires_grad_()
        faces = torch.tensor([[0, 1, 2], [5, 4, 3], [5, 4, 3]])
        z, normals, ids = self.render(vertices, faces)
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(ids[2, 2].item(), 1)  # deterministic tie
        self.assertEqual(z[2, 2].item(), 2.)
        torch.testing.assert_close(normals[2, 2], torch.tensor([0., 0., -1.]))
        self.assertEqual(ids[-1, 0].item(), -1)
        self.assertTrue((normals[ids < 0] == 0).all())
        self.assertTrue((z[ids < 0] == 0).all())
        z[2, 2].backward()
        self.assertTrue((vertices.grad[:3] == 0).all())  # occluded
        torch.testing.assert_close(vertices.grad[3:, 2], torch.tensor([.25, .25, .5]))

    def test_depth_and_normal_gradcheck(self):
        vertices = self.tri.double()
        vertices[:, 2] += torch.tensor([-.11, .12, .21])
        vertices.requires_grad_()

        def center(v):
            z, normals, _ = self.render(v, self.face)
            return z[2, 2], normals[2, 2]

        self.assertTrue(torch.autograd.gradcheck(center, (vertices,)))

    def test_pose_skew_and_perspective(self):
        self.K[0, 1] = .7
        self.pose[:3, :3] = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        self.pose[:3, 3] = torch.tensor([.8, -1., 3.])
        camera = self.tri * 2
        camera[:, 2] = 2 + .25 * camera[:, 0]
        vertices = camera @ self.pose[:3, :3].T + self.pose[:3, 3]
        z, normals, ids = self.render(vertices, self.face)
        mask = ids >= 0
        self.assertGreater(int(mask.sum()), 5)
        row, col = mask.nonzero(as_tuple=True)
        ray_x = (col - 2 - .7 * (row - 2) / 4) / 4
        torch.testing.assert_close(z[mask], 2 / (1 - .25 * ray_x))
        n = torch.tensor([.25, 0., -1.])
        torch.testing.assert_close(normals[mask], (n / n.norm()).expand(len(row), 3))

    def test_clipping_and_background(self):
        crossing = self.tri.clone()
        crossing[2, 2] = -.5
        z, _, ids = self.render(crossing, self.face)
        self.assertEqual(ids[2, 2].item(), 0)
        self.assertAlmostEqual(z[2, 2].item(), .75, places=6)
        for vertices, faces in [
            (self.tri * .001, self.face), (-self.tri, self.face),
            (self.tri, torch.tensor([[0, 0, 0]])), (self.tri, self.face[:0])
        ]:
            v = vertices.detach().requires_grad_()
            z, normals, ids = self.render(v, faces)
            self.assertTrue((ids == -1).all())
            (z.sum() + normals.sum()).backward()
            self.assertTrue((v.grad == 0).all())

    @unittest.skipUnless(torch.cuda.is_available() or
                         (surface.triton and os.getenv("TRITON_INTERPRET") == "1"),
                         "requires CUDA or TRITON_INTERPRET=1")
    def test_kernel_matches_reference(self):
        # Include off-screen and near-plane-crossing faces, with enough
        # pixels that large faces need several iterations of the warp loop.
        K = torch.tensor([[13., .2, 9.3], [0., 15., 7.1], [0., 0., 1.]])
        v = torch.randn((96, 3), generator=torch.Generator().manual_seed(82))
        v[:, 2] += 1.
        f = torch.arange(len(v)).reshape(-1, 3)

        def render(vertices):
            vertices = vertices.requires_grad_()
            z, n, ids = surface.render_surface(vertices, f.to(vertices.device), K, self.pose, 19, 14)
            (z.sum() + n.sum()).backward()
            return [a.detach().cpu() for a in (ids, z, n, vertices.grad)]

        expected = render(v.clone())
        if torch.cuda.is_available():
            actual = render(v.cuda())
        else:
            with patch.object(surface, "_visibility_cpu",
                              lambda tri, plane, x, y: surface._visibility_gpu(tri, plane, K, 19, 14)):
                actual = render(v.clone())
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=5e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
