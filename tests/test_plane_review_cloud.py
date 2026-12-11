"""Round-trip sampled plane geometry into the offline interactive point viewer."""

import base64
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_plane_preview import save_plane_preview
from plane_review_cloud import write_cloud


class TestPlaneReviewCloud(unittest.TestCase):
    def test_joint_sort_color_and_precision(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            xyz = np.array([[1e7, 3, 5], [1e7 + .001, 3, 5], [1e7 + .002, 3, 5]])
            prior = {"labels": np.array([4, -1, 4], dtype=np.int32),
                     "confidence": np.array([1., 0., .75])}
            ply = root / "plane_preview.ply"
            save_plane_preview(ply, xyz, prior, np.eye(4))
            page = root / write_cloud(ply, root)
            html = page.read_text()
            meta = json.loads(re.search(r'id="cloud-metadata"[^>]*>([^<]+)', html).group(1))
            self.assertEqual(meta["groups"], [[-1, 1], [4, 2]])
            raw = base64.b64decode(re.search(r'id="cloud-points"[^>]*>([^<]*)', html).group(1))
            records = np.frombuffer(raw, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3), ("pad", "u1")])
            np.testing.assert_allclose(records["xyz"][:, 0], [0., -1., 1.], atol=1e-5)
            np.testing.assert_array_equal(records["rgb"][0], [132,132,132])
            self.assertFalse(np.array_equal(records["rgb"][1], records["rgb"][2]))
            with ply.open("rb+") as stream:
                stream.truncate(ply.stat().st_size - 1)
            with self.assertRaisesRegex(ValueError, "Truncated"):
                write_cloud(ply, root)

    def test_empty_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prior = {"labels": np.array([], dtype=np.int32), "confidence": np.array([])}
            ply = root / "plane_preview.ply"
            save_plane_preview(ply, np.empty((0,3)), prior, np.eye(4))
            page = root / write_cloud(ply, root)
            self.assertIn('"groups":[]', page.read_text())


if __name__ == "__main__":
    unittest.main()
