"""Metric carrier mesh for training. All persisted PLYs use raw COLMAP space.

The LiDAR path is a conservative open-surface reconstruction. Unsupported holes
can remain, and features closer than the effective grid spacing may merge.
The optional PLY path uses the bounded streaming proxy and inherits its limits.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import cKDTree

from nht_mesh_lidar import _POINT, _U64, _read_xyz
from nht_mesh_proxy import build_proxy


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _validate(xyz, faces, rgb):
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or
            not np.isfinite(xyz).all() or rgb.shape != xyz.shape or not np.isfinite(rgb).all()):
        raise ValueError("Expected finite XYZ and RGB per vertex")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(xyz)):
        raise ValueError("Expected a nonempty mesh with valid triangle indices")


def export_mesh(path, vertices, faces, colors, center):
    """Atomically publish a binary PLY with area-weighted normals and RGB."""
    path = Path(path)
    xyz = np.asarray(vertices, dtype=np.float64) + np.asarray(center, dtype=np.float64)
    faces = np.asarray(faces)
    rgb = np.asarray(colors, dtype=np.float64)
    _validate(xyz, faces, rgb)
    obj = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(xyz),
                                    o3d.utility.Vector3iVector(faces.astype(np.int32)))
    obj.vertex_colors = o3d.utility.Vector3dVector(rgb.clip(0, 1))
    obj.compute_vertex_normals()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "world.ply"
        if not o3d.io.write_triangle_mesh(str(temp), obj):
            raise OSError(f"Failed to write {path}")
        os.replace(temp, path)


def _color_batches(path, n, batch):
    """Use the fixed record fast path or step over already validated tracks."""
    if path.stat().st_size == 8 + n * _POINT.itemsize:
        rows = np.memmap(path, mode="r", offset=8, dtype=_POINT)
        for start in range(0, n, batch):
            yield start, rows["rgb"][start:start+batch]
    else:
        raw = np.memmap(path, mode="r", dtype=np.uint8)
        offset = 8
        channels = _POINT.fields["rgb"][1] + np.arange(3)
        for start in range(0, n, batch):
            offsets = np.empty(min(n - start, batch), dtype=np.int64)
            for i in range(len(offsets)):
                offsets[i] = offset
                tracks, = _U64.unpack_from(raw, offset + _POINT.fields["tracks"][1])
                offset += _POINT.itemsize + tracks * 8
            yield start, raw[offsets[:, None] + channels]


def _grid(path, center, voxel, limit, work_dir):
    # Disk-backed XYZ preserves sub-centimetre offsets at large survey coordinates.
    xyz = _read_xyz(path, work_dir)
    xyz -= center
    if len(xyz) < 3:
        raise ValueError("Need at least three LiDAR points")
    print(f"LiDAR grid: {len(xyz):,} raw returns", flush=True)
    # Store one integer key per return. Keep voxel sums on the final grid only.
    origin = xyz.min(axis=0)
    extent = xyz.max(axis=0) - origin
    keys = np.empty(len(xyz), np.int64)
    batch = 262144
    for _ in range(24):
        shape = np.floor(extent / voxel) + 1
        if shape.prod() >= 2**63:
            raise ValueError("LiDAR extent too large for grid. Check metric units and outliers.")
        for i in range(0, len(xyz), batch):
            cell = np.floor((xyz[i:i+batch] - origin) / voxel).astype(np.int64)
            keys[i:i+batch] = (cell[:, 0] * int(shape[1]) + cell[:, 1]) * int(shape[2]) + cell[:, 2]
        cells = np.unique(keys)
        if len(cells) <= limit:
            break
        # Locally surface-like samples scale approximately with the inverse area.
        voxel *= np.clip(np.sqrt(len(cells) / limit), 1.02, 2.)
    else:
        raise ValueError("Cannot reduce cloud. Check for extreme LiDAR outliers.")
    xyz_sum = np.zeros((len(cells), 3))
    rgb_sum = np.zeros_like(xyz_sum)
    count = np.zeros(len(cells))
    for i, colors in _color_batches(path, len(xyz), batch):
        sl = slice(i, i+len(colors))
        idx = np.searchsorted(cells, keys[sl])
        np.add.at(xyz_sum, idx, xyz[sl])
        np.add.at(count, idx, 1)
        np.add.at(rgb_sum, idx, colors)
    rgb = rgb_sum / (255 * count[:, None])
    return xyz_sum / count[:, None], rgb, voxel


def _orient(cloud, pitch):
    """Locally consistent signs without a global 3D Delaunay triangulation."""
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3*pitch, max_nn=20))
    xyz, norms = np.asarray(cloud.points), np.asarray(cloud.normals)
    n = len(xyz)
    dist, idx = cKDTree(xyz).query(xyz, k=min(n, 9))
    spacing = dist[:, 1:min(n, 5)].mean(axis=1)
    ii, jj = np.nonzero((dist > 0) & (dist <= 3*pitch))
    nbr = idx[ii, jj]
    dot = np.einsum("ij,ij->i", norms[ii], norms[nbr])
    cost = 1 - np.abs(dot).clip(0, 1) + .05 * dist[ii, jj] / pitch
    # Connect one virtual root to every vertex at higher cost so isolated
    # components need just one traversal, even in highly fragmented scans.
    graph = coo_matrix((np.r_[cost, np.full(n, 2.)],
                        (np.r_[ii, np.full(n, n)], np.r_[nbr, np.arange(n)])),
                       shape=(n+1, n+1))
    tree = csgraph.minimum_spanning_tree(graph.tocsr())
    order, parent = csgraph.breadth_first_order(tree, n, directed=False)
    child = order[1:]
    ancestors = parent[child]
    each = np.vstack([norms, np.zeros(3)])
    dots = np.einsum("ij,ij->i", norms[child], each[ancestors])
    sign = np.ones(n+1, np.int8)
    sign[child[dots < 0]] = -1
    for c, p in zip(child, ancestors):
        sign[c] *= sign[p]
    norms *= sign[:n, None]
    return spacing


def _pivot(cloud, pitch):
    """Bound the cost of ball pivoting in clutter. Keep only tiles' own faces."""
    points, normals = np.asarray(cloud.points), np.asarray(cloud.normals)
    width = 40*pitch
    origin = points.min(axis=0)
    cells, owner = np.unique(np.floor((points-origin)/width), axis=0, return_inverse=True)
    owner = owner.reshape(-1)
    tree = cKDTree(points)
    # Exact scanner grids have co-circular ties. A tiny deterministic perturbation
    # for the triangulator alone breaks ties consistently across overlapping tiles.
    jitter = np.random.default_rng(0).normal(0., pitch*1.e-5, points.shape)
    radii = o3d.utility.DoubleVector([.85*pitch, 1.35*pitch, 2*pitch])
    pieces = []
    for i, cell in enumerate(cells):
        # Halo exceeds two diameters of the largest ball.
        ids = np.sort(tree.query_ball_point(origin + (cell+.5)*width, width*.5 + 9*pitch, p=np.inf))
        if len(ids) < 3:
            continue
        subset = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[ids] + jitter[ids]))
        subset.normals = o3d.utility.Vector3dVector(normals[ids])
        patch = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(subset, radii)
        faces = ids[np.asarray(patch.triangles)]
        pieces.append(faces[owner[faces.min(axis=1)] == i])
        if (i+1) % 100 == 0:
            print(f"Ball pivoting: {i+1:,}/{len(cells):,} tiles", flush=True)
    if not pieces:
        raise ValueError("No local surface support. Check LiDAR scale or supply a mesh.")
    obj = o3d.geometry.TriangleMesh(cloud.points, o3d.utility.Vector3iVector(np.concatenate(pieces)))
    obj.vertex_colors = cloud.colors
    return obj


def _native(path, center, voxel, max_faces, work_dir):
    # Regular surfaces have roughly two triangles per sample. Pre-budget
    # vertices to avoid irregular long edges from collapsing planar faces.
    points, colors, pitch = _grid(path, center, voxel, max(16, max_faces//2), work_dir)
    if len(points) < 3:
        raise ValueError("Fewer than three occupied cells. Reduce --voxel.")
    print(f"Ball pivoting: {len(points):,} centroids, {pitch*1000:.2f} mm grid", flush=True)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(colors)
    spacing = _orient(cloud, pitch)
    obj = _pivot(cloud, pitch)
    # Reject long bridges, slivers and faces cutting across local tangent planes.
    obj.compute_triangle_normals()
    faces = np.asarray(obj.triangles)
    normal = np.asarray(obj.triangle_normals)
    normals = np.asarray(cloud.normals)
    good = np.ones(len(faces), bool)
    for i in range(3):
        a, b = faces[:, i], faces[:, (i+1)%3]
        length = np.linalg.norm(points[a] - points[b], axis=1)
        good &= length <= np.minimum(3.25*pitch, 2.65*np.maximum(spacing[a], spacing[b]))
        good &= np.abs(np.einsum("ij,ij->i", normal, normals[a])) > .35
    obj.remove_triangles_by_mask(~good)
    return obj, pitch


def _clean(obj, max_faces):
    obj.remove_duplicated_triangles().remove_degenerate_triangles().remove_unreferenced_vertices()
    obj.remove_non_manifold_edges()
    if len(obj.triangles) > max_faces:
        print(f"Decimating {len(obj.triangles):,} triangles to {max_faces:,}", flush=True)
        obj = obj.simplify_quadric_decimation(max_faces)
    faces = np.asarray(obj.triangles)
    if not len(faces):
        raise ValueError("No supported triangles. Check LiDAR scale or supply a world-space mesh.")
    a, b, c = np.asarray(obj.vertices)[faces].transpose(1, 0, 2)
    area2 = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    max_side2 = np.maximum.reduce([np.sum(e*e, axis=1) for e in (b-a, c-a, c-b)])
    keep = area2 > np.maximum(1e-12, .015*max_side2)
    if keep.sum() > max_faces:  # QEM may stop early on nonmanifold data.
        ids = np.flatnonzero(keep)
        keep[ids[np.argpartition(area2[ids], -max_faces)[:-max_faces]]] = False
    obj.remove_triangles_by_mask(~keep)
    obj.remove_unreferenced_vertices()
    return obj


def _arrays(obj):
    vertices = np.asarray(obj.vertices).astype(np.float32)
    faces = np.asarray(obj.triangles).astype(np.int64)
    colors = (np.asarray(obj.vertex_colors).astype(np.float32)
              if obj.has_vertex_colors() else np.full_like(vertices, .5))
    _validate(vertices, faces, colors)
    return vertices, faces, colors


def _read(path, center):
    obj = o3d.io.read_triangle_mesh(str(path))
    obj.translate(-center)
    return obj


def initial_mesh(data, output: Path, *, mesh: Path | None = None, max_faces=600000, voxel=.025):
    """Return centered float32 XYZ, int64 triangles and float32 RGB in [0, 1]."""
    center = np.asarray(data.center, np.float64)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Expected a finite scene center in metres")
    if type(max_faces) is not int or not 1 <= max_faces <= 20_000_000 or not 0 < voxel < np.inf:
        raise ValueError("Expected 1..20,000,000 faces and a finite positive grid spacing")
    if mesh is None:
        sparse = Path(data.source) / "sparse"
        source = (sparse / "0" if (sparse / "0").is_dir() else sparse) / "points3D.bin"
    else:
        source = Path(mesh).expanduser()
    source = source.resolve(strict=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target, meta = output / "initial_mesh.ply", output / "initial_mesh.json"
    if source in (target.resolve(), meta.resolve()):
        raise ValueError("Use a separate output folder to preserve the input mesh")
    st = source.stat()
    print(f"Checking initial mesh input: {source} ({st.st_size / 2**30:.2f} GiB)", flush=True)
    config = dict(version=2, source=str(source), source_size=st.st_size, mtime_ns=st.st_mtime_ns,
                  input_kind="ply" if mesh is not None else "lidar", source_sha256=_digest(source),
                  max_faces=max_faces, voxel=float(voxel), center=center.tolist())
    if meta.is_file() and target.is_file():
        try:
            cached = json.loads(meta.read_text())
            if (isinstance(cached, dict) and cached.get("config") == config and
                    cached.get("sha256") == _digest(target)):
                arrays = _arrays(_read(target, center))
                if len(arrays[1]) <= max_faces:
                    print(f"Reusing {len(arrays[1]):,} triangles from {target}", flush=True)
                    return arrays
        except (ValueError, OSError, RuntimeError):
            pass
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        if mesh is None:
            obj, pitch = _native(source, center, voxel, max_faces, tmp)
        else:
            proxy = Path(tmp) / "proxy.ply"
            pitch = build_proxy(source, proxy, max_faces)["cell_size_m"]
            obj = _read(proxy, center)
        vertices, faces, colors = _arrays(_clean(obj, max_faces))
        if source.stat().st_mtime_ns != st.st_mtime_ns:
            raise ValueError("Input changed during mesh preparation")
        # Quantize once so cold starts and cache hits train on identical colors.
        colors = np.floor(colors.clip(0, 1)*255 + .5) / 255
        export_mesh(target, vertices, faces, colors, center)
        record = dict(config=config, sha256=_digest(target), effective_voxel_m=float(pitch),
                      vertices=len(vertices), faces=len(faces))
        manifest = Path(tmp) / "initial_mesh.json"
        manifest.write_text(json.dumps(record, indent=2) + "\n")
        os.replace(manifest, meta)
    print(f"Initial mesh: {len(faces):,} triangles in {target}", flush=True)
    return vertices, faces, colors
