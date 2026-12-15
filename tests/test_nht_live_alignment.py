"""Pose registration checks for saved Graphdeco Gaussian previews."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_live_alignment import align_cameras


class TestLiveAlignment(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "cameras.json"
        rng = np.random.default_rng(123)
        poses = np.repeat(np.eye(4)[None], 60, axis=0)
        poses[:, :3, :3] = Rotation.random(60, random_state=rng).as_matrix()
        poses[:, :3, 3] = rng.normal(size=(60, 3))
        self.cameras = SimpleNamespace(names=[f"images/{i:05d}.JPG" for i in range(60)], camtoworlds=poses)
        self.r = Rotation.from_rotvec([.4, -.8, .6]).as_matrix()
        self.expected = np.eye(4)
        self.expected[:3, :3] = 7.5 * self.r
        self.expected[:3, 3] = [6e4, -2e5, -20.]

    def rows(self):
        return [dict(img_name=f"{i:05d}" + (".jpg" if i % 2 else ""),
                     position=(self.expected @ pose)[:3, 3].tolist(),
                     rotation=(self.r @ pose[:3, :3]).tolist(), width=1600, height=1200)
                for i, pose in enumerate(self.cameras.camtoworlds) if i % 3 == 0][::-1]

    def solve(self, rows):
        self.path.write_text(json.dumps(rows))
        return align_cameras(self.cameras, self.path)

    def test_partial_capture_outliers_and_unmatched_names(self):
        rows = self.rows()
        rows[0]["img_name"] = "missing"
        rows[1]["position"] = [1e7, -4e5, 30.]
        rows[2]["rotation"] = np.eye(3).tolist()
        rows[3]["img_name"] = "images\\00048.JPG"
        result = self.solve(rows)
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, self.expected, atol=1e-9)

    def test_linear_track_can_be_aligned_but_stationary_cannot(self):
        self.cameras.camtoworlds[:, :3, 3] = 0.
        self.cameras.camtoworlds[:, 2, 3] = np.arange(60) * .01
        np.testing.assert_allclose(self.solve(self.rows()), self.expected, atol=1e-9)
        self.cameras.camtoworlds[:, 2, 3] = 0.
        with self.assertRaisesRegex(ValueError, "motion"):
            self.solve(self.rows())

    def test_wrong_track_or_wrong_rotation_is_rejected(self):
        for field in ("position", "rotation"):
            rows = self.rows()
            for row, other in zip(rows, self.rows()[::-1]):
                row[field] = other[field]
            with self.assertRaisesRegex(ValueError, "disagree"):
                self.solve(rows)

    def test_ambiguous_basenames_and_duplicates(self):
        rows = self.rows()
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            self.solve(rows + rows)
        self.cameras.names += [name.replace("images/", "other/") for name in self.cameras.names]
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            self.solve(rows)
        for row in rows:
            row["img_name"] = "images/" + row["img_name"]
        np.testing.assert_allclose(self.solve(rows), self.expected, atol=1e-9)

    def test_bad_poses(self):
        for rows in ([{}], [], self.rows()[:2], [dict(row, position=[1., 2.]) for row in self.rows()],
                     [dict(row, position=[np.nan, 0., 0.]) for row in self.rows()]):
            with self.assertRaises(ValueError):
                self.solve(rows)


if __name__ == "__main__":
    unittest.main()
