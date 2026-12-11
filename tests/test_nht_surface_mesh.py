"""Surface fusion checks using metric planes, actual TSDF integration and no trained checkpoint."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_nht_surface_mesh import (finish_mesh, fuse_depth, integrate, lidar_test_rays, neighbor_indices,
                                      new_volume, prior_grid, render_support, scene_depth_limit, similarity)


class SurfaceFusionTest(unittest.TestCase):
    def test_depth_limit_uses_supported_training_cameras_in_source_units(self):
        metadata = {"coverage": {str(i): {"confirmed_p995_depth_training": z}
                                  for i, z in enumerate([10000, 80, 80])}}
        self.assertAlmostEqual(scene_depth_limit(metadata, [1, 2], 4.), 22.)
        self.assertEqual(scene_depth_limit(metadata, [1, 2], 20.), 12.)
        self.assertEqual(scene_depth_limit({}, [1, 2], 4.), 12.)

    def test_fusion_uses_full_verified_plane_and_respects_front_layers(self):
        shape = (4, 6)
        z = np.zeros(shape, np.float32)
        alpha = np.zeros_like(z)
        prior = np.full_like(z, 2.)
        weight = np.full_like(z, .8)
        lidar = np.zeros_like(z)
        support = np.zeros(shape, bool)
        z[0, 0], alpha[0, 0] = 1., .4  # semitransparent foreground
        z[0, 1], alpha[0, 1] = 3., .98  # opaque but contradicts
        z[1, 2], alpha[1, 2], lidar[1, 2] = 2.02, .95, 1.99
        lidar[3, 5] = 1.  # nearer scan occludes an inferred background wall
        z[3, 0], alpha[3, 0], weight[3, 0] = 2., .99, 0.
        mesh_z, photo, stats = fuse_depth(z, alpha, support, prior, weight, lidar, .02, 12.)
        self.assertTrue(np.all(mesh_z[0, :2] == 0))
        self.assertEqual(mesh_z[3, 5], 0)
        self.assertEqual(mesh_z[3, 0], 0)  # a single unsupported render can abstain
        self.assertAlmostEqual(mesh_z[1, 2], 1.99, places=5)
        self.assertFalse(photo[1, 2])
        self.assertEqual(mesh_z[2, 4], 2.)
        self.assertTrue(photo[2, 4])
        self.assertEqual(stats["measured"], 1)

    def test_cross_view_rejects_free_space_ignores_occluders(self):
        z = np.full((12, 12), 2., np.float32)
        K = np.array([[12., 0, 6], [0, 12, 6], [0, 0, 1.]])
        same = np.eye(4)
        neighbor = same.copy()
        neighbor[0, 3] += .2
        close = (z - 1, K, neighbor)
        far = (z + 1, K, neighbor)
        hit = (z, K, neighbor)
        self.assertTrue(render_support(z, K, same, [hit, close], .02)[6, 6])
        self.assertFalse(render_support(z, K, same, [hit, far], .02)[6, 6])
        self.assertFalse(render_support(z, K, same, [close], .02)[6, 6])
        self.assertFalse(render_support(z, K, same, [hit], .02)[6, 0])
        inferred = np.zeros_like(z)
        supported = render_support(z, K, same, [hit], .02)
        fused, _, _ = fuse_depth(inferred, inferred, supported, inferred, inferred, z, .02, 12., supported)
        self.assertAlmostEqual(fused[6, 6], 2)
        partial_occluder = np.ones_like(z)
        blocked, _, _ = fuse_depth(partial_occluder, .4 * partial_occluder, supported, inferred, inferred, z,
                                   .02, 12., supported)
        self.assertFalse(blocked.any())

    def test_neighbors_exclude_heldout_and_same_station(self):
        poses = np.repeat(np.eye(4)[None], 5, axis=0)
        poses[:, 0, 3] = [0, .001, .16, .25, .4]
        poses[4, :3, :3] = np.diag([-1., 1., -1.])
        neighbors = neighbor_indices(poses, [0, 1, 3, 4], .06, 3.)
        self.assertEqual(neighbors[0], [3])
        self.assertNotIn(2, neighbors)

    def test_plane_resampling_uses_correct_pixel_centers_and_measured_density(self):
        K = np.array([[8., 0, 4.], [0, 8., 4.], [0, 0, 1.]])
        y, x = np.indices((8, 8))
        slope = .3
        z = 2 / (1 - slope * (x + .5 - K[0, 2]) / K[0, 0])
        n = np.broadcast_to(np.array([slope, 0, -1.]), (8, 8, 3))
        lidar = np.zeros_like(z)
        lidar[4, 2] = 2.
        pose = np.eye(4)
        view = SimpleNamespace(depth=z, K=K, c2w=pose, normal=n, weight=np.ones_like(z),
                               plane_id=np.ones_like(z, int), lidar_depth=lidar)
        native_K = K.copy()
        native_K[:2] *= 2
        depth, weight, measured = prior_grid(view, 16, 16, native_K, pose, 1.)
        yy, xx = np.indices((16, 16))
        expected = 2 / (1 - slope * (xx + .5 - native_K[0, 2]) / native_K[0, 0])
        np.testing.assert_allclose(depth, expected, atol=1e-5)
        self.assertTrue(np.all(weight == 1))
        self.assertEqual(np.count_nonzero(measured), 1)

    def test_colored_tsdf_mesh_in_original_frame(self):
        try:
            import open3d as o3d
        except ImportError:
            self.skipTest("Install open3d-cpu==0.19.0 to exercise Marching Cubes")
        angle = .6
        R = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        T = np.eye(4)
        T[:3, :3] = 2.4 * R
        T[:3, 3] = [2.4, 4.8, -7.2]
        scale, inverse = similarity(T)
        self.assertAlmostEqual(scale, 2.4)
        volume = new_volume(o3d, .035)
        depth = np.full((64, 64), 1.5, np.float32)
        color = np.broadcast_to(np.array([30, 90, 200], np.uint8), (64, 64, 3)).copy()
        K = np.array([[58., 0, 32], [0, 58., 32], [0, 0, 1.]])
        for dx in (-.05, 0, .05):
            pose = np.eye(4)
            pose[0, 3] = dx
            integrate(o3d, volume, color, depth, K, pose, 4.)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            manual_return = np.zeros_like(depth)
            manual_return[16:-16, 16:-16] = depth[16:-16, 16:-16]
            pose = np.eye(4)
            rays, gt = lidar_test_rays(manual_return, K, pose, 4., 50, np.random.default_rng(42))
            # Add one measured ray outside the observed floorplan to verify the denominator includes holes.
            rays = np.vstack([rays, [99., 0, 0, 0, 0, 1.]]).astype(np.float32)
            gt = np.r_[gt, np.float32(1.5)]
            stats = finish_mesh(o3d, volume, inverse, out, .01, qc_samples=[(rays, gt)], voxel_size=.035)
            qc = stats["lidar_first_hit_consistency"]
            self.assertEqual(qc["queries"], 51)
            self.assertEqual(qc["mesh_hits"], 50)
            self.assertLess(qc["p90_abs_z"], .01)
            self.assertAlmostEqual(qc["within_band_per_measured_ray"], 50 / 51)
            self.assertGreater(stats["triangles"], 50)
            mesh = o3d.io.read_triangle_mesh(str(out / "mesh.ply"))
            vertices = np.asarray(mesh.vertices)
            restored = (vertices @ T[:3, :3].T + T[:3, 3]) / scale
            self.assertLess(abs(restored[:, 2] - 1.5).max(), .01)
            rgb = np.asarray(mesh.vertex_colors)
            np.testing.assert_allclose(np.median(rgb, axis=0), np.array([30, 90, 200]) / 255., atol=.01)


if __name__ == "__main__":
    unittest.main()
