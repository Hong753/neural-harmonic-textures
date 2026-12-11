"""Check native LiDAR visibility against a direct per-return pinhole projection."""

from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_mesh_lidar import MeshLiDAR


def write_native(path, cloud, tracks):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(cloud)))
        for i, (point, count) in enumerate(zip(cloud, tracks)):
            f.write(struct.pack("<Q3d3BdQ", 10 + 2 * i, *point, 234, 172, 187, .75, count))
            for j in range(count):
                f.write(struct.pack("<ii", j + 1, 100 + i))


def brute_force(world, pose, K, h, w, limit):
    result = np.zeros((h, w), np.float32)
    for point in world:
        x, y, z = pose[:3, :3].T @ (point - pose[:3, 3])
        if not 0 < z <= limit:
            continue
        px, py, _ = K @ [x / z, y / z, 1.]
        if 0 <= px < w and 0 <= py < h:
            u, v = int(px), int(py)
            if not result[v, u] or z < result[v, u]:
                result[v, u] = z
    return result


class NativeLiDARTests(unittest.TestCase):
    def test_occluding_returns_and_empty_pixel_on_untracked_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            path = scene / "sparse" / "0" / "points3D.bin"
            xyz = [[0., .1, 2.5], [0., 0., 1.], [0, 0, -2],
                   [1.6, 0., 2.], [0., 1.4, 1.], [0., -.6, 1.]]
            write_native(path, xyz, [0] * len(xyz))
            scan = MeshLiDAR.from_colmap(scene, work_dir=scene / "scratch", block_size=2)
            K = np.array([[2., 0, 3.], [0, 2., 2.], [0, 0, 1.]])
            expected = np.zeros((4, 6), np.float32)
            expected[2, 3], expected[2, 4], expected[0, 3] = 1., 2., 1.
            np.testing.assert_array_equal(scan.depth(K, np.eye(4), 4, 6), expected)
            expected[2, 4] = 0.
            np.testing.assert_array_equal(scan.depth(K, np.eye(4), 4, 6, depth_max=1.), expected)
            self.assertEqual(scan.count, len(xyz))
            self.assertEqual(scan.source_path, path.resolve())

    def test_rotated_georeferenced_camera_matches_brute_force_with_variable_tracks(self):
        rng = np.random.default_rng(112)
        world = rng.normal(size=(2500, 3)) * [8., 4., 4.] + [9e7, -1.3e8, 3e7]
        K = np.array([[80., 4., 56.], [0., 65., 36.], [0., 0., 1.]])
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "sparse" / "points3D.bin"
            write_native(src, world, rng.integers(0, 4, len(world)))
            scan = MeshLiDAR.from_colmap(Path(tmp), block_size=11)
            for theta in [.15, -.85, 2.1]:
                pose = np.eye(4)
                c, s = np.cos(theta), np.sin(theta)
                pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
                pose[:3, 3] = [9e7 + .01, -1.3e8 + .03, 3e7 - 2.]
                expected = brute_force(world, pose, K, 72, 112, 8.)
                self.assertGreater(np.count_nonzero(expected), 40)
                np.testing.assert_array_equal(scan.depth(K, pose, 72, 112, 8.), expected)

    def test_corrupt_track_length_or_padding_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points3D.bin"
            write_native(path, [[1, 2, 3]], [1])
            contents = path.read_bytes()
            for bad in (contents[:-1], contents[:-8], contents + b"x"):
                path.write_bytes(bad)
                with self.assertRaisesRegex(ValueError, "COLMAP|trailing"):
                    MeshLiDAR.from_colmap(path)
            write_native(path, [[1, 2, np.nan]], [0])
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                MeshLiDAR.from_colmap(path)


if __name__ == "__main__":
    unittest.main()
