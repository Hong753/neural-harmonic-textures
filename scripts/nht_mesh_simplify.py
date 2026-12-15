"""Simplify smooth mesh interiors using topology-checked endpoint collapses."""

import math

import numpy as np


def simplify(mesh, *, tolerance, target_ratio, max_planar_angle=12.):
    """Return a simplified TriangleMesh and JSON-safe diagnostics.

    The target fraction is approximate. Topology, face orientation, sharp
    edges and open boundaries take priority. Tolerance is the maximum
    vertex-to-original-plane residual during contraction, in mesh units.
    It does not certify a bidirectional Hausdorff bound.
    """
    from nht_adaptive import native

    if not (0. < target_ratio <= 1. and 0. < max_planar_angle < 90.
            and math.isfinite(tolerance) and tolerance >= 0.):
        raise ValueError("Expected target ratio in (0, 1], angle in (0, 90), and nonnegative tolerance")
    n = len(mesh.triangles)
    if not n:
        raise ValueError("Cannot simplify an empty mesh")
    goal = math.ceil(n * target_ratio)
    passes, peak, result = 0, 0., mesh
    if n - goal >= 2:
        import open3d as o3d

        ids, triangles, passes, peak = native().simplify_planar(
            np.asarray(mesh.vertices), np.asarray(mesh.triangles), tolerance, goal, max_planar_angle)
        if passes:
            result = o3d.geometry.TriangleMesh()
            result.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices)[ids])
            result.triangles = o3d.utility.Vector3iVector(triangles)
            if mesh.has_vertex_colors():
                result.vertex_colors = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_colors)[ids])
            result.compute_vertex_normals()
    return result, dict(method="planar endpoint collapse", tolerance=float(tolerance),
                        max_planar_angle_degrees=float(max_planar_angle),
                        max_original_plane_residual=peak, passes=passes,
                        input_triangles=n, target_triangles=goal, triangles=len(result.triangles),
                        retained_fraction=len(result.triangles) / n)
