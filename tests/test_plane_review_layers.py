from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plane_review_layers import LayerStore
from nht_plane_preview import save_plane_preview
from inspect_nht_planes import _load_preview


class TestPlaneReviewLayers(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.scene = root / "native"
        self.cache = root / "priors"
        self.review = self.cache / "review"
        self.store = LayerStore(self.cache, self.review)
        self.names = ["rig/photo A.png", "north.png"]
        for name in self.names:
            path = self.scene / "images" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 24), (100, 100, 100)).save(path)

    def configuration(self, backend, names=None):
        folder = self.cache / backend
        folder.mkdir(parents=True, exist_ok=True)
        data = dict(version=1, test_every=8, source_scene=str(self.scene), max_side=16,
                    images=self.names if names is None else names,
                    backend="pixelwise-planarity" if backend == "pixelwise" else backend)
        if backend == "sam3":
            data["prompts"] = ["wall", "table"]
        (folder / ".config.json").write_text(json.dumps(data))
        return folder

    def put_map(self, folder, name, **arrays):
        path = folder / (name + ".npz")
        path.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(path, **arrays)
        return path

    def decoded(self, layer, key, kind="prior"):
        raw, mime = self.store.asset(layer, key, kind)
        with Image.open(BytesIO(raw)) as image:
            self.assertEqual(mime, "image/jpeg" if image.format == "JPEG" else "image/png")
            return np.array(image)

    def test_masks_arrive_separately_and_preserve_manifest_order(self):
        self.assertEqual(self.store.inventory("sam3")["items"], [])
        folder = self.configuration("sam3")
        arrays = dict(segments=np.ones((12, 16), np.int32), segment_prompt_ids=np.array([0, 2]))
        self.put_map(folder, "extra.png", **arrays)
        self.put_map(folder, self.names[1], **arrays)
        first = self.store.inventory("sam3")
        self.assertEqual(first["total"], 2)
        self.assertFalse(first["complete"])
        self.assertEqual(first["items"][0]["name"], self.names[1])
        key = first["items"][0]["id"]
        np.testing.assert_array_equal(self.decoded("sam3", key, "rgb")[3, 3], [100, 100, 100])
        color = np.array(first["prompts"][1]["color"])
        np.testing.assert_allclose(self.decoded("sam3", key)[3, 3], .45 * 100 + .55 * color, atol=3)
        self.put_map(folder, self.names[0], **arrays)
        (folder / ".config.json").rename(folder / "manifest.json")
        new = self.store.inventory("sam3")
        self.assertEqual(self.names, [item["name"] for item in new["items"]])
        self.assertEqual(key, new["items"][1]["id"])
        self.assertTrue(new["complete"])
        self.assertFalse(self.review.exists())
        with self.assertRaises(FileNotFoundError):
            self.store.asset("sam3", self.names[0], "rgb")

    def test_other_maps_visible_before_sam_or_combined_gallery(self):
        folder = self.configuration("pixelwise")
        self.put_map(folder, self.names[0], segments=np.ones((12, 16), np.int32))
        key = self.store.inventory("pixelwise")["items"][0]["id"]
        self.assertEqual(self.decoded("pixelwise", key).shape, (12, 16, 3))
        folder = self.configuration("moge3")
        depth = np.arange(1, 193, dtype=np.float32).reshape(12, 16)
        normal = np.zeros((12, 16, 3), np.float32)
        normal[..., 0] = 1
        valid = np.ones((12, 16), bool)
        valid[0, 0] = False
        self.put_map(folder, self.names[0], valid=valid, depth=depth, normal=normal)
        self.assertEqual(self.store.inventory("depth")["items"], self.store.inventory("normals")["items"])
        self.assertEqual(self.decoded("depth", key)[-1, -1], 255)
        self.assertEqual(self.decoded("depth", key)[0, 0], 0)
        np.testing.assert_array_equal(self.decoded("normals", key)[1, 0], [255, 128, 128])
        np.testing.assert_array_equal(self.decoded("normals", key)[0, 0], [0, 0, 0])

    def test_lidar_from_published_frame_and_replaced_index(self):
        frames = self.review / "frames"
        frames.mkdir(parents=True)
        Image.new("RGB", (9, 5), "blue").save(frames / "rgb.jpg")
        Image.new("RGB", (9, 5), "green").save(frames / "planes.jpg")
        frame = {"name": self.names[1], "rgb": "frames/rgb.jpg", "projection": None}
        dst = self.review / "review-data.js"

        def publish():
            incoming = dst.with_suffix(".tmp")
            incoming.write_text("window.PLANE_REVIEW=" + json.dumps({"frames": [frame]}) + ";\n")
            incoming.replace(dst)

        publish()
        self.assertEqual(self.store.inventory("lidar")["items"], [])
        frame["projection"] = "frames/planes.jpg"
        publish()
        result = self.store.inventory("lidar")
        self.assertTrue(result["complete"])
        key = result["items"][0]["id"]
        self.assertEqual(self.decoded("lidar", key).shape, (5, 9, 3))
        frame["projection"] = "../outside.png"
        publish()
        with self.assertRaises(ValueError):
            self.store.asset("lidar", key, "prior")

    def test_model_config_and_generated_maps_cannot_escape(self):
        folder = self.configuration("sam3", ["../other.png"])
        with self.assertRaises(ValueError):
            self.store.inventory("sam3")
        folder = self.configuration("sam3")
        path = folder / (self.names[1] + ".npz")
        path.symlink_to(self.scene / "images" / self.names[1])
        self.assertEqual(self.store.inventory("sam3")["items"], [])
        for layer in ("../private", "unlisted"):
            with self.assertRaises(FileNotFoundError):
                self.store.inventory(layer)

    def test_project_current_sample_on_demand_and_refresh_for_same_camera(self):
        model = self.scene / "sparse/0"
        model.mkdir(parents=True)
        (model / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 3, 1, 32, 24, 20, 20, 16, 12))
        names = ["0-held-out.png", *self.names]
        with (model / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(names)))
            for i, name in enumerate(names):
                f.write(struct.pack("<i7di", i + 1, 1, 0, 0, 0, 0, 0, 0, 3))
                f.write(name.encode() + b"\0" + struct.pack("<Q", 0))
        live = self.cache / "prior.live"
        live.mkdir(parents=True)
        patch_data = dict(labels=np.array([0], dtype=np.int32), confidence=np.ones(1, np.float32))
        xyz = np.array([[0., 0., 2.]])
        def save(stage):
            save_plane_preview(live / "plane_preview.ply", xyz, patch_data, np.eye(4),
                               fit_stage=stage, source_scene=self.scene)
        save("lidar")
        with patch("plane_review_projections._load_preview", wraps=_load_preview) as sample_loader:
            first = self.store.inventory("lidar")
            self.assertEqual(first["stage"], "lidar")
            self.assertEqual([v["name"] for v in first["items"]], sorted(self.names))
            self.assertFalse(first["complete"])
            sample_loader.assert_not_called()
            view = first["items"][0]["id"]
            photo = self.decoded("lidar", view, "rgb")
            colored = self.decoded("lidar", view)
            self.assertGreater(np.abs(photo.astype(float) - colored).max(), 25)
            self.decoded("lidar", first["items"][1]["id"])
            sample_loader.assert_called_once()
            patch_data["labels"][:] = 1
            save("discovered")
            second = self.store.inventory("lidar")
            self.assertEqual(first["items"], second["items"])
            self.assertNotEqual(first["revision"], second["revision"])
            self.assertGreater(np.abs(colored.astype(float) - self.decoded("lidar", view)).max(), 25)
            self.assertEqual(sample_loader.call_count, 2)
            prior = self.cache / "prior"
            prior.mkdir()
            (prior / "prior_manifest.json").write_text(json.dumps({"source": {"source_scene": str(self.scene)}}))
            save_plane_preview(prior / "plane_preview.ply", xyz, patch_data, np.eye(4))
            final = self.store.inventory("lidar")
            self.assertTrue(final["complete"])
            self.assertEqual(final["stage"], "final")
        self.assertFalse(self.review.exists())
        self.assertFalse((model / "points3D.bin").exists())

    def test_standalone_inspection_pair_before_gallery(self):
        output = self.cache / "projections" / (self.names[0] + ".plane-overlay.jpg")
        output.parent.mkdir(parents=True)
        pair = Image.new("RGB", (64, 24), "red")
        pair.paste("blue", (32, 0, 64, 24))
        pair.save(output)
        result = self.store.inventory("lidar")
        self.assertEqual(result["stage"], "projected")
        key = result["items"][0]["id"]
        for kind, expected in (("rgb", [255, 0, 0]), ("prior", [0, 0, 255])):
            image = self.decoded("lidar", key, kind)
            self.assertEqual(image.shape, (24, 32, 3))
            np.testing.assert_allclose(image[12, 8], expected, atol=4)
