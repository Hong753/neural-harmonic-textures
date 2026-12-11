from pathlib import Path
import hashlib
import json
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_plane_review import build_review
from nht_plane_preview import save_plane_preview
from prepare_nht_plane_evidence import select_inputs


class TestReviewExport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        scene = self.scene = root / "office"
        self.cache = root / "cache"
        self.px = root / "external-pixelwise"
        self.sam = self.cache / "sam3"
        self.model = scene / "sparse" / "0"
        self.model.mkdir(parents=True)
        self.sam.mkdir(parents=True)
        (scene / "images" / "nested").mkdir(parents=True)
        (self.model / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 32, 16, 20., 20., 16., 8.))
        with (self.model / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", 4))
            for i in range(4):
                name = f"nested/{i}.png"
                Image.new("RGB", (32, 16), (110, 120, 130)).save(scene / "images" / name)
                f.write(struct.pack("<i7di", i+1, 1, 0, 0, 0, 0, 0, 0, 1))
                f.write(name.encode() + b"\x00" + struct.pack("<Q", 0))
        self.prompts = ["wall", "table"]
        self.spec = self.store(self.sam, "sam3", 3)
        for i, name in enumerate(self.spec["images"]):
            labels = np.zeros((8, 16), dtype=np.int32)
            labels[1:3, 1:3] = 1
            labels[3:6, 1:10] = 2
            path = self.sam / (name + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, segments=labels, segment_prompt_ids=np.array([0, 1, 1 + i % 2]))

    def store(self, root, backend, count):
        inputs, digest = select_inputs(self.scene, count)
        spec = dict(version=1, backend=backend, test_every=8, source_scene=str(self.scene),
                    max_side=16, images=[n for n, _, _ in inputs], inputs_sha256=digest)
        if backend == "sam3":
            spec["prompts"] = self.prompts
        root.mkdir(exist_ok=True, parents=True)
        (root / "manifest.json").write_text(json.dumps(spec))
        return spec

    def data(self, output):
        js = (output / "review-data.js").read_text()
        return json.loads(js.removeprefix("window.PLANE_REVIEW=").strip().removesuffix(";"))

    def test_partial_and_complete_gallery(self):
        photo = self.scene / "images" / self.spec["images"][0]
        external = Path(self.tmp.name) / "linked-camera-frame.png"
        photo.rename(external)
        photo.symlink_to(external)
        out = build_review(self.cache)
        original = self.data(out)
        self.assertIsNone(original["cloud"])
        self.assertEqual(original["frames"][1]["hits"], [1, 1])
        self.assertEqual(original["frames"][2]["hits"], [2, 0])
        self.assertEqual(self.spec["images"], [f["name"] for f in original["frames"]])
        with Image.open(out / original["frames"][1]["mask"]) as mask:
            self.assertEqual(mask.mode, "L")
            self.assertEqual(mask.size, (16, 8))
            self.assertEqual(set(np.unique(mask)), {0, 1, 2})
        px_spec = self.store(self.px, "pixelwise-planarity", 1)
        px_path = self.px / (px_spec["images"][0] + ".npz")
        px_path.parent.mkdir(parents=True)
        np.savez(px_path, segments=np.ones((8, 16), np.int32))
        prior = self.cache / "prior"
        prior.mkdir()
        native_points = self.model / "points3D.bin"
        native_points.touch()
        summary = dict(source_points=str(native_points), evidence_provenance=[
            dict(backend="sam3", manifest_sha256=hashlib.sha256((self.sam / "manifest.json").read_bytes()).hexdigest())])
        (prior / "planar_summary.json").write_text(json.dumps(summary))
        save_plane_preview(prior / "plane_preview.ply", np.array([[0., 0., 3.]]),
                           dict(labels=np.array([0], dtype=np.int32), confidence=np.ones(1)), np.eye(4))
        build_review(self.cache, pixelwise=self.px)
        current = self.data(out)
        self.assertTrue((out / current["cloud"]).is_file())
        self.assertEqual(current["projectionLabel"], "Fitted LiDAR planes")
        for i, frame in enumerate(current["frames"]):
            self.assertTrue((out / frame["projection"]).is_file())
            if i == 0:
                self.assertTrue((out / frame["pixelwise"]).is_file())
            else:
                self.assertIsNone(frame["pixelwise"])
        summary["evidence_provenance"][0]["manifest_sha256"] = "old digest"
        (prior / "planar_summary.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "different SAM"):
            build_review(self.cache)
        self.assertEqual(self.data(out), current)

    def test_frame_escape_changed_calibration_and_foreign_output(self):
        output = self.cache / "review"
        output.mkdir()
        useful = output / "keep"
        useful.write_text("user content")
        with self.assertRaisesRegex(FileExistsError, "non-gallery"):
            build_review(self.cache)
        self.assertEqual(useful.read_text(), "user content")
        frame = self.sam / (self.spec["images"][0] + ".npz")
        moved = self.cache / "external.npz"
        frame.rename(moved)
        frame.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, "escapes"):
            build_review(self.cache, self.cache / "alternate")
        frame.unlink()
        moved.rename(frame)
        self.spec["inputs_sha256"] = "changed"
        (self.sam / "manifest.json").write_text(json.dumps(self.spec))
        with self.assertRaisesRegex(ValueError, "intrinsics"):
            build_review(self.cache)


if __name__ == "__main__":
    unittest.main()
