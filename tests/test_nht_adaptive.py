"""Metric, visibility and tile seam tests for native adaptive reconstruction."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_adaptive import AdaptiveVolume, native


@unittest.skipUnless(importlib.util.find_spec("pybind11") and importlib.util.find_spec("open3d"),
                     "adaptive mesh tests need pybind11 and Open3D")
class AdaptiveIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.pitch = .005
        self.K = np.array([[270., 0., 80.], [0., 270., 80.], [0., 0., 1.]])
        self.depth = np.ones((160, 160), np.float32)
        self.normal = np.zeros((*self.depth.shape, 3), np.float32)
        self.normal[..., 2] = -1.
        self.color = np.full(self.normal.shape, 150, np.uint8)

    def check_topology(self, mesh, components, euler):
        self.assertTrue(mesh.is_edge_manifold())
        self.assertTrue(mesh.is_vertex_manifold())
        self.assertEqual(len(mesh.cluster_connected_triangles()[1]), components)
        self.assertEqual(mesh.euler_poincare_characteristic(), euler)
        self.assertTrue(np.isfinite(np.asarray(mesh.vertices)).all())

    def test_two_sided_panel_across_tile_seams(self):
        # A 15 mm sheet has overlapping 10 mm support radii. Its red front
        # and blue back must remain distinct across the 640 mm tile planes.
        thickness = .015
        R = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        for offset in (0., -.643, .639):
            with self.subTest(offset=offset):
                center = np.array([offset, .035, -.64])
                volume = AdaptiveVolume(self.work, self.pitch)
                for sign in (1, -1):
                    pose = np.eye(4)
                    pose[:3, :3] = R @ np.diag([sign, 1., sign])
                    pose[:3, 3] = center - sign * R[:, 2] * (1. + thickness / 2)
                    self.color[:] = [255, 0, 0] if sign == 1 else [0, 0, 255]
                    # Vary normal polarity because the camera defines the visible side.
                    volume.integrate(self.depth, sign * self.normal, self.color,
                                     self.depth > 0, self.K, pose)
                mesh = volume.extract_triangle_mesh()
                self.assertFalse(volume.path.exists())
                report = volume.report
                json.dumps(report, allow_nan=False)
                self.assertGreater(report["tile_count"], 1)
                self.assertGreater(report["two_directions_with_halo"], 0)
                self.assertEqual(report["observations"], report["measured_observations"])
                self.assertEqual(report["cell_sizes_m"], [.005, .01, .02])
                self.assertEqual(report["support_radii_m"], [.01, .02, .04])
                self.check_topology(mesh, 2, 2)
                local = np.asarray(mesh.vertices) - center
                x = local[:, 0]
                np.testing.assert_allclose(np.abs(x), thickness / 2, atol=.0001)
                np.testing.assert_allclose((local.min(axis=0) + local.max(axis=0))/2, 0., atol=.003)
                self.assertAlmostEqual(mesh.get_surface_area(), 2 * (160 / 270)**2, delta=.05)
                colors = np.asarray(mesh.vertex_colors)
                np.testing.assert_allclose(colors[:, 0], (x < 0).astype(float), atol=1.e-5)
                np.testing.assert_allclose(colors[:, 2], (x > 0).astype(float), atol=1.e-5)
                mesh.compute_triangle_normals()
                signs = np.sign(x[np.asarray(mesh.triangles)[:, 0]])
                self.assertTrue((np.asarray(mesh.triangle_normals)[:, 0] * signs > .99).all())

    def test_mixed_levels_replay_and_surface_gap(self):
        import open3d as o3d
        # Foreground scan patch occludes a learned background. The resulting
        # disk and punctured plane have total Euler characteristic 1.
        self.depth[40:90, 45:100] = .7
        pose = np.eye(4)
        pose[2, 3] = -1.
        path = self.work / "mixed.bin"
        v = native().Volume(str(path), self.pitch, 2.)
        v.integrate(self.depth, self.normal, self.color, self.depth < 1., self.K, pose)
        tiles = v.seal()
        self.assertGreater(tiles, 1)
        self.assertEqual(v.seal(), tiles)
        self.assertEqual(path.stat().st_size, v.stats()["scratch_bytes"])
        self.assertGreater(path.stat().st_size, 0)
        with self.assertRaises(RuntimeError):
            v.finish()
        with self.assertRaises(RuntimeError):
            v.integrate(self.depth, self.normal, self.color, self.depth < 1., self.K, pose)
        for _ in range(tiles):
            v.process()
        with self.assertRaises(RuntimeError):
            v.process()
        stats = v.stats()
        self.assertTrue(all(n > 0 for n in stats["levels_fine_to_coarse"]))
        self.assertGreater(stats["measured_observations"], 0)
        self.assertLess(stats["measured_observations"], stats["observations"])
        xyz, rgb, tri = v.finish()
        with self.assertRaises(RuntimeError):
            v.finish()
        self.check_topology(o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(xyz),
                                                       o3d.utility.Vector3iVector(tri)), 2, 1)
        np.testing.assert_allclose(rgb, 150 / 255, atol=1.e-5)
        z = xyz[:, 2]
        self.assertLess(np.max(np.minimum(np.abs(z), np.abs(z+.3))), .0001)
        self.assertLess(np.max(np.ptp(z[tri], axis=1)), .0001)

    def test_invalid_pitch_and_mismatched_maps(self):
        path = str(self.work / "invalid.bin")
        for pitch in (0., -.005, .2, np.nan, np.inf):
            with self.subTest(pitch=pitch), self.assertRaises(ValueError):
                native().Volume(path, pitch, 2.)
        v = native().Volume(path, self.pitch, 2.)
        with self.assertRaises(ValueError):
            v.integrate(self.depth, self.normal[:-1], self.color, self.depth > 0, self.K, np.eye(4))
        bad = self.K.copy()
        bad[0, 0] = 0
        with self.assertRaises(ValueError):
            v.integrate(self.depth, self.normal, self.color, self.depth > 0, bad, np.eye(4))
        self.assertEqual(v.seal(), 0)
        with self.assertRaises(RuntimeError):
            v.finish()


if __name__ == "__main__":
    unittest.main()
