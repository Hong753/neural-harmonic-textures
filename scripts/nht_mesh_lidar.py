"""Z-buffer all native COLMAP LiDAR returns in undistorted OpenCV cameras."""

import mmap
from pathlib import Path
import struct
import tempfile

import numpy as np
from scipy.spatial import cKDTree


_POINT = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3),
                   ("error", "<f8"), ("tracks", "<u8")])
_U64 = struct.Struct("<Q")
_XYZ = struct.Struct("<3d")
_CHUNK = 131072


def _storage(shape, work_dir):
    if work_dir is None:
        return np.empty(shape, dtype=np.float64)
    # An open mapping keeps the temporary file alive; the OS cleans it up even on interrupt.
    with tempfile.TemporaryFile(dir=work_dir) as f:
        return np.memmap(f, mode="w+", dtype=np.float64, shape=shape)


def _read_xyz(path, work_dir):
    with path.open("rb") as f:
        header = f.read(8)
        if len(header) != 8:
            raise ValueError(f"Missing point count in {path}")
        count, = _U64.unpack(header)
        size = f.seek(0, 2)
        if count == 0 or size < 8 + count * _POINT.itemsize:
            raise ValueError(f"Empty or truncated native COLMAP point cloud: {path}")
        xyz = _storage((count, 3), work_dir)
        if size == 8 + count * _POINT.itemsize:
            # Untracked scanner returns have fixed-length records, even for millions of rows.
            rows = np.memmap(f, mode="r", dtype=_POINT, offset=8, shape=(count,))
            for start in range(0, count, _CHUNK):
                chunk = rows[start:start + _CHUNK]
                if np.any(chunk["tracks"]):
                    raise ValueError(f"Truncated COLMAP point tracks in {path}")
                xyz[start:start + len(chunk)] = chunk["xyz"]
        else:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
                offset = 8
                for i in range(count):
                    xyz[i] = _XYZ.unpack_from(raw, offset + 8)
                    tracks, = _U64.unpack_from(raw, offset + _POINT.fields["tracks"][1])
                    offset += _POINT.itemsize + tracks * 8
                    if offset + (count - i - 1) * _POINT.itemsize > size:
                        raise ValueError(f"Truncated COLMAP track for row {i} in {path}")
                if offset != size:
                    raise ValueError(f"Unexpected trailing bytes in {path}")
    for start in range(0, count, _CHUNK):
        if not np.isfinite(xyz[start:start + _CHUNK]).all():
            raise ValueError(f"Nonfinite native COLMAP point in {path}")
    return xyz


class MeshLiDAR:
    """A spatially ordered raw-world cloud with conservative per-block frustum culling."""

    def __init__(self, source_path, points, centers, radii, block_size):
        self.source_path = source_path
        self.count = len(points)
        self._points = points
        self._centers = centers
        self._radii = radii
        self._block_size = block_size

    @classmethod
    def from_colmap(cls, source_scene, work_dir=None, *, block_size=1024):
        """Load every native XYZ once. An optional directory disk-backs the XYZ arrays."""
        source = Path(source_scene)
        if source.is_file():
            path = source
        else:
            model = source / "sparse" / "0"
            if not model.is_dir():
                model = source / "sparse"
            path = model / "points3D.bin"
        if not isinstance(block_size, (int, np.integer)) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if work_dir is not None:
            Path(work_dir).mkdir(exist_ok=True, parents=True)
        xyz = _read_xyz(path, work_dir)
        tree = cKDTree(xyz, leafsize=block_size, compact_nodes=False, balanced_tree=True)
        # Exact block bounds allow the depth traversal to skip every disjoint block.
        order = tree.indices
        points = _storage(xyz.shape, work_dir)
        for start in range(0, len(points), _CHUNK):
            points[start:start + _CHUNK] = xyz[order[start:start + _CHUNK]]
        del xyz, tree, order
        starts = np.arange(0, len(points), block_size)
        lo = np.minimum.reduceat(points, starts, axis=0)
        hi = np.maximum.reduceat(points, starts, axis=0)
        centers = lo + (hi - lo) * .5
        # Include at least one outward ULP. Centers at large survey coordinates can round.
        radii = np.maximum(hi - centers, centers - lo) + np.abs(np.spacing(centers))
        return cls(path.resolve(), points, centers, radii, block_size)

    def depth(self, K, c2w_raw, height, width, depth_max=np.inf):
        """Nearest positive camera z per pixel, in original COLMAP units; missing pixels are zero."""
        K = np.asarray(K, dtype=np.float64)
        pose = np.asarray(c2w_raw, dtype=np.float64)
        if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
                or not np.allclose(K[2], [0, 0, 1]) or not np.isclose(K[1, 0], 0)):
            raise ValueError("Expected undistorted pinhole intrinsics")
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=2e-5)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=2e-5)):
            raise ValueError("Expected a rigid camera-to-world transform in native COLMAP units")
        if (any(not isinstance(v, (int, np.integer)) or v < 1 for v in (height, width))
                or not depth_max > 0):
            raise ValueError("Image size and maximum depth must be positive")
        rotation, position = pose[:3, :3], pose[:3, 3]
        fx, skew, cx = K[0]
        _, fy, cy = K[1]
        # Keep an AABB if its furthest corner lies inside each clip half-space.
        camera_planes = np.array([[fx, skew, cx], [-fx, -skew, width - cx], [0, fy, cy],
                                  [0, -fy, height - cy], [0, 0, 1], [0, 0, -1]])
        world_planes = camera_planes @ rotation.T
        extent = np.einsum("ij,kj->ik", self._radii, np.abs(world_planes))
        margin = np.einsum("ij,kj->ik", self._centers - position, world_planes) + extent
        margin[:, -1] += depth_max
        # Roundoff at a frustum boundary only affects culling. Per-return projection is exact.
        visible = np.flatnonzero(np.all(margin >= -1e-9 * np.maximum(1., extent), axis=1))
        output = np.full(height * width, np.inf, dtype=np.float32)
        chunk_blocks = max(1, _CHUNK // self._block_size)
        offsets = np.arange(self._block_size)
        for start in range(0, len(visible), chunk_blocks):
            blocks = visible[start:start + chunk_blocks]
            ids = (blocks[:, None] * self._block_size + offsets).ravel()
            points = self._points[ids[ids < self.count]]
            camera = np.einsum("ij,jk->ik", points - position, rotation)
            xyz = camera[(camera[:, 2] > 0) & (camera[:, 2] <= depth_max)]
            z = xyz[:, 2]
            with np.errstate(over="ignore", divide="ignore"):
                u = (fx * xyz[:, 0] + skew * xyz[:, 1]) / z + cx
                v = fy * xyz[:, 1] / z + cy
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            pixel = v[inside].astype(np.intp) * width + u[inside].astype(np.intp)
            np.minimum.at(output, pixel, z[inside].astype(np.float32))
        output[np.isinf(output)] = 0.
        return output.reshape(height, width)
