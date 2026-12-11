"""Plane support remains local when LiDAR sampling density differs across a scene."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_lidar_planes import _connected_patches, fit_lidar_planes


class TestLidarPlaneFitting(unittest.TestCase):
    def test_sparse_wall_and_dense_floor(self):
        grid = np.arange(25)
        x, y = np.meshgrid(.005 * grid, .005 * grid)
        floor = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        y, z = np.meshgrid(.021 * grid, .021 * grid)
        wall = np.column_stack((np.ones(y.size), y.ravel(), z.ravel()))
        result = fit_lidar_planes(np.vstack((floor, wall)), scene_scale=1., workers=1)

        self.assertEqual(len(result["planes"]), 2)
        for mask, normal in ((slice(None, len(floor)), [0, 0, 1]),
                             (slice(len(floor), None), [1, 0, 0])):
            ids = result["labels"][mask]
            self.assertGreater(np.mean(ids >= 0), .95)
            self.assertEqual(len(np.unique(ids[ids >= 0])), 1)
            plane = result["planes"][ids[ids >= 0][0]]
            self.assertGreater(abs(plane[:3] @ normal), .999)
        json.dumps(result["fit_diagnostics"])

    def test_spacing_bound_and_fixed_residual_tolerance(self):
        # A sparse wall may take a wider tangent neighborhood. It must not
        # bridge an actual gap, inflate the thickness limit or accept scanner lines.
        yg, zg = np.meshgrid(np.arange(12) * .021, np.arange(12) * .021)
        n = yg.size
        wall = np.column_stack((np.ones(n), yg.ravel(), zg.ravel()))
        patches = np.vstack((wall, wall + [0., .6, 0.]))
        line = np.column_stack((np.zeros(60), np.arange(60) * .021, np.full(60, 2.)))
        outlier = wall[n // 2 + 7] + [.005, 0., 0.]
        result = fit_lidar_planes(np.vstack((patches, line, outlier)), scene_scale=1., workers=1)
        self.assertEqual(len(result["planes"]), 2)
        self.assertTrue(np.all(result["labels"][2 * n:] == -1))

    def test_long_wall_with_biased_local_normals(self):
        x, y = np.meshgrid(.006 * np.arange(100), .006 * np.arange(10))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        tilt = np.deg2rad(1.5)
        normals = np.tile([np.sin(tilt), 0., np.cos(tilt)], (len(points), 1))
        ids, planes, _, stats = _connected_patches(
            points, normals, np.ones(len(points)), np.full(len(points), .006), .0012, 24, 1)
        self.assertEqual(stats["spatial_seed_used"], 1)
        self.assertEqual(len(planes), 1)
        self.assertTrue(np.all(ids == 0))


if __name__ == "__main__":
    unittest.main()
