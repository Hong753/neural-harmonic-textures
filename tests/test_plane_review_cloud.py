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
from plane_review_cloud import LiveCloud, cloud_html, latest_preview, live_page, write_cloud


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

    def test_live_fit_without_gallery_and_final_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cloud = LiveCloud(root)
            self.assertFalse(cloud.status()["ready"])
            self.assertIn(b"/pixelwise-3d/", live_page())
            with self.assertRaises(FileNotFoundError):
                cloud.page()
            xyz = np.array([[1., 2., 3.], [2., 2., 3.]])
            prior = {"labels": np.array([1, -1], dtype=np.int32), "confidence": np.array([1., 0.])}
            live = root / "prior.live/plane_preview.ply"
            live.parent.mkdir()
            save_plane_preview(live, xyz, prior, np.eye(4), fit_stage="lidar", source_scene=root)
            first = cloud.status()
            self.assertEqual(latest_preview(root).source_scene, str(root))
            self.assertEqual(first["stage"], "lidar")
            self.assertFalse(first["final"])
            self.assertIn(b'"groups":[[-1,1],[1,1]]', cloud.page())
            self.assertIs(cloud.page(), cloud.page())
            prior["labels"] = np.array([2, 2], dtype=np.int32)
            save_plane_preview(live, xyz, prior, np.eye(4), fit_stage="discovered", source_scene=root)
            self.assertNotEqual(cloud.status()["version"], first["version"])
            self.assertEqual(cloud.status()["stage"], "discovered")
            self.assertIn(b'"groups":[[2,2]]', cloud.page())
            final = root / "prior/plane_preview.ply"
            final.parent.mkdir()
            save_plane_preview(final, xyz, prior, np.eye(4))
            self.assertTrue(cloud.status()["final"])
            self.assertEqual(latest_preview(root).path, final)
            self.assertFalse((root / "review").exists())

    def test_existing_job_and_copied_gallery(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = root / ".nht-plane-fit-abc/prior/plane_preview.ply"
            old.parent.mkdir(parents=True)
            prior = {"labels": np.array([0, 1], dtype=np.int32), "confidence": np.ones(2)}
            save_plane_preview(old, np.zeros((2,3)), prior, np.eye(4))
            cloud = LiveCloud(root)
            self.assertEqual(cloud.status()["stage"], "staged")
            self.assertIn(b'"groups":[[0,1],[1,1]]', cloud.page())
            old.unlink()
            gallery = root / "review"
            gallery.mkdir()
            (gallery / "cloud.html").write_bytes(b"archived viewer")
            self.assertEqual(cloud.status()["stage"], "gallery")
            self.assertEqual(cloud.page(), b"archived viewer")

    def test_in_memory_camera_cloud(self):
        xyz = np.array([[1., 2., 3.], [2., 2., 3.]])
        original = xyz.copy()
        html = cloud_html(xyz, np.zeros((2,3), np.uint8), np.array([-1, 1]), camera_local=True)
        self.assertIn("Single-camera PixelwisePlanarity planes", html)
        self.assertIn('"cameraLocal":true', html)
        self.assertNotIn("Fitted LiDAR", html)
        np.testing.assert_array_equal(xyz, original)


if __name__ == "__main__":
    unittest.main()
