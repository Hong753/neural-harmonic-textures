import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plane_review_camera3d import backproject, camera_cloud, camera_inventory
from plane_review_layers import LayerStore


class CameraDepthTests(unittest.TestCase):
    def test_native_intrinsics_invalid_pixels_and_local_ids(self):
        z = np.full((2, 4), 2., np.float32)
        valid = np.ones_like(z, dtype=bool)
        valid[1, :] = False
        z[0, 1:3] = [np.nan, -1]
        segments = np.array([[0, 1, 1, 11]] * 2, np.int32)
        rgb = np.zeros((*z.shape, 3), np.uint8)
        K = np.array([[4., 0, 4.], [0, 2., 2.], [0, 0, 1.]])
        xyz, color, ids = backproject(z, valid, segments, rgb, K, (8, 4))
        np.testing.assert_allclose(xyz, [[-1.5, 2., 1.], [1.5, 2., 1.]])
        np.testing.assert_array_equal(ids, [-1, 11])
        self.assertTrue(np.any(color[1] != color[0]))

    def test_bounded_on_tall_and_wide_views(self):
        for width, height in ((1, 137), (222, 1), (197, 213)):
            z = np.ones((height, width), np.float32)
            rgb = np.zeros((height, width, 3), np.uint8)
            xyz, _, _ = backproject(z, z > 0, z.astype(np.uint16), rgb, np.eye(3), (width, height), limit=100)
            self.assertTrue(0 < len(xyz) <= 100)

    def test_incremental_native_camera_map_without_final_gallery(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene = root / "scene"
            raw = scene / "images"
            model = scene / "sparse/0"
            cache = root / "cache"
            out = cache / "pixelwise"
            for folder in (model, raw, out):
                folder.mkdir(parents=True)
            (model / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 8, 4, 4., 2., 4., 2.))
            names = ["a.png", "b.png"]
            with (model / "images.bin").open("wb") as f:
                f.write(struct.pack("<Q", 2))
                for i, name in enumerate(names):
                    f.write(struct.pack("<i7di", i, 1., 0., 0., 0., 0., 0., 0., 1))
                    f.write(name.encode() + b"\x00" + struct.pack("<Q", 0))
                    Image.new("RGB", (8, 4), "gray").save(raw / name)
            spec = {"version": 1, "test_every": 8, "source_scene": str(scene), "max_side": 4,
                    "backend": "pixelwise-planarity", "camera_convention": "opencv",
                    "depth_convention": "camera_z_metres", "images": ["b.png"]}
            (out / ".config.json").write_text(json.dumps(spec))
            layers = LayerStore(cache, cache / "review")
            self.assertEqual(camera_inventory(layers)["items"], [])
            z = np.ones((2, 4), np.float32)
            np.savez_compressed(out / "b.png.npz", depth=z, segments=z.astype(np.int32), valid=z > 0)
            listing = camera_inventory(layers)
            self.assertFalse(listing["complete"])
            self.assertEqual([item["name"] for item in listing["items"]], ["b.png"])
            rendered = camera_cloud(layers, listing["items"][0]["id"])
            self.assertIn(b"cloud-points", rendered)
            self.assertIn(b"[[1,8]]", rendered)
            with self.assertRaises(FileNotFoundError):
                camera_cloud(layers, "absent")
