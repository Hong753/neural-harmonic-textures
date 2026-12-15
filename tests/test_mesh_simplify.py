"""Independent checks for the endpoint-preserving planar simplifier."""

import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_mesh_simplify import simplify


def grid(n=32, thickness=None):
    import open3d as o3d
    y, x = np.mgrid[:n, :n]
    points = np.stack((x.ravel()*.01, y.ravel()*.01, np.zeros(n*n)), axis=1)
    a = (y*n+x)[:-1, :-1].ravel()
    faces = np.concatenate([np.stack(tri, axis=1) for tri in
                            ((a, a+1, a+n+1), (a, a+n+1, a+n))])
    if thickness is not None:
        points = np.vstack((points, points + [0., 0., thickness]))
        faces = np.vstack((faces, faces[:, ::-1]+n*n))
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(points)
    m.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    m.vertex_colors = o3d.utility.Vector3dVector(points)
    m.compute_vertex_normals()
    return m


@unittest.skipUnless(importlib.util.find_spec("open3d") and importlib.util.find_spec("pybind11"),
                     "mesh simplification needs Open3D and pybind11")
class TestMeshSimplify(unittest.TestCase):
    def test_coplanar_collapse_preserves_boundary_and_color(self):
        src = grid()
        out, stats = simplify(src, tolerance=.001, target_ratio=.25)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(stats["input_triangles"], 2*31**2)
        self.assertLessEqual(stats["retained_fraction"], .3)
        self.assertGreaterEqual(stats["retained_fraction"], .25)
        self.assertEqual(stats["max_original_plane_residual"], 0.)
        self.assertTrue(out.is_edge_manifold())
        self.assertTrue(out.is_vertex_manifold())
        self.assertTrue((np.asarray(out.triangle_normals)[:, 2] > .9999).all())
        np.testing.assert_array_equal(np.asarray(out.vertices), np.asarray(out.vertex_colors))
        pts = np.asarray(out.vertices)
        self.assertEqual(np.sum(np.any((pts[:, :2]==0) | (pts[:, :2]==.31), axis=1)), 4*31)
        self.assertAlmostEqual(out.get_surface_area(), src.get_surface_area())

    def test_thin_panel_has_two_layers(self):
        src = grid(thickness=.001)
        out, stats = simplify(src, tolerance=.0025, target_ratio=.3)
        self.assertLess(stats["retained_fraction"], .4)
        z = np.asarray(out.vertices)[:, 2]
        self.assertEqual(set(z), {0., .001})
        self.assertTrue((np.ptp(z[np.asarray(out.triangles)], axis=1)==0).all())
        self.assertEqual(len(out.cluster_connected_triangles()[1]), 2)
        self.assertAlmostEqual(out.get_surface_area(), src.get_surface_area())

    def test_preserve_crease_and_respect_budget(self):
        src = grid(n=33)
        v = np.asarray(src.vertices)
        v[:, 2] = np.maximum(v[:, 0]-.16, 0) + .25*v[:, 1]**2
        tmp, _ = simplify(src, tolerance=1e-9, target_ratio=.25)
        out, stats = simplify(src, tolerance=.0001, target_ratio=.25)
        self.assertLessEqual(len(out.triangles), len(tmp.triangles))
        self.assertLessEqual(stats["max_original_plane_residual"], .0001)
        self.assertGreater(stats["max_original_plane_residual"], 0.)
        self.assertEqual(np.sum(np.asarray(out.vertices)[:, 0] == .16), 33)
        self.assertTrue(out.is_vertex_manifold())

    def test_invalid_and_disabled(self):
        src = grid(n=3)
        out, stats = simplify(src, tolerance=.002, target_ratio=1.)
        self.assertIs(out, src)
        self.assertEqual(stats["retained_fraction"], 1.)
        with self.assertRaises(ValueError):
            simplify(src, tolerance=-.001, target_ratio=.5)
        np.asarray(src.triangles)[0, 0] = 512
        with self.assertRaises(ValueError):
            simplify(src, tolerance=.002, target_ratio=.5)


if __name__ == "__main__":
    unittest.main()
