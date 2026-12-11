"""Synthetic calibrated train cameras and a foreground occluding a measured wall."""

import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
import weakref

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_moge_targets import MoGeTargets
from prepare_nht_plane_evidence import select_inputs


class TestMoGeTargets(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.cache = root / "moge3"
        self.cache.mkdir()
        scene = root / "scene"
        sparse = scene / "sparse" / "0"
        sparse.mkdir(parents=True)
        (scene / "images").mkdir()
        w, h = self.size = (80, 64)
        self.K = np.array([[64., 0, 40.], [0, 64., 32.], [0, 0, 1.]])
        (sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, w, h, 64., 64., 40., 32.))
        self.names = [f"{i:02d}.png" for i in range(4)]
        with (sparse / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(self.names)))
            for i, name in enumerate(self.names):
                Image.new("RGB", self.size, (5, i, 13)).save(scene / "images" / name)
                f.write(struct.pack("<i7di", i+1, 1, 0, 0, 0, 0, 0, 0, 1))
                f.write(name.encode() + b"\x00" + struct.pack("<Q", 0))

        # Render camera rays at known wall depth 3; both background and foreground LiDAR
        # hit the same pixels in the occluding patch. Leave a large hole with no returns.
        y, x = np.mgrid[0:h:2, 0:w:2]
        rays = np.stack(((x + .5 - 40) / 64., (y + .5 - 32) / 64., np.ones_like(x)), -1)
        measured_wall = rays[(x < 56) | (y < 36)] * 3.
        foreground = rays[(x >= 32) & (x < 44) & (y >= 24) & (y < 36)] * 1.2
        r = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        t = np.array([.7, .4, -1.])
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = r, t
        points = np.concatenate([measured_wall, foreground]) @ r.T + t
        self.parser = SimpleNamespace(data_dir=str(scene), points=points, test_every=8, image_names=self.names,
                                      camtoworlds=np.repeat(c2w[None, :, :], len(self.names), axis=0),
                                      camera_ids=[1]*len(self.names), imsize_dict={1: self.size},
                                      params_dict={1: []}, Ks_dict={1: self.K.copy()})
        selected, digest = select_inputs(scene, 3)
        self.manifest = dict(version=1, backend="moge3", model="microsoft/moge-3-vitg", source_scene=str(scene),
                             camera_convention="opencv", depth_convention="camera_z_metres", test_every=8,
                             max_side=w, images=[s[0] for s in selected], inputs_sha256=digest)
        self.write_manifest()
        self.depth = np.ones((h, w), np.float32) * 6.  # geometric scale from MoGe metres to normalized scene is .5
        self.valid = np.ones_like(self.depth, dtype=bool)
        self.valid[2:5, 2:5] = False
        self.normal = np.zeros((h, w, 3), np.float16)
        self.normal[..., 2] = -1
        for name in self.names[1:]:
            self.write_maps(name, self.depth)

    def write_manifest(self):
        (self.cache / "manifest.json").write_text(json.dumps(self.manifest))

    def write_maps(self, name, depth):
        np.savez(self.cache / (name + ".npz"), normal=self.normal, depth=depth, valid=self.valid)

    def load(self, ids=(1, 2, 3), max_side=80):
        return MoGeTargets(self.parser, ids, self.cache, max_side=max_side)

    def test_visible_metric_scale_dense_local_support_and_occlusion(self):
        prediction = self.depth.copy()
        prediction[12:19, 50:59] *= 2
        self.write_maps(self.names[1], prediction)
        targets = self.load([1, 3])
        self.assertEqual(set(targets.views), {1, 3})
        v = targets.views[1]
        self.assertAlmostEqual(float(v.depth[11, 11]), 3.)  # unmeasured 1px gap within the wall
        self.assertTrue(v.valid[11, 11])
        self.assertFalse(v.valid[63, 79])  # beyond spatial support
        self.assertFalse(v.valid[27, 37])  # nearest return comes from a foreground object
        self.assertFalse(v.valid[12, 52])  # discontinuity in MoGe prediction
        self.assertFalse(v.valid[4, 4])  # invalid network prediction
        self.assertTrue(np.all(v.depth[~v.valid] == 0))
        np.testing.assert_array_equal(v.normal[11, 11], [0., 0., -1.])
        np.testing.assert_allclose(v.c2w, self.parser.camtoworlds[1])
        self.assertAlmostEqual(targets.metadata()["per_view"][self.names[1]]["scale_to_training_units"], .5)
        json.dumps(targets.metadata(), allow_nan=False)

    def test_native_calibration_and_view_rejection(self):
        self.write_maps(self.names[2], np.zeros_like(self.depth))
        targets = self.load(max_side=40)
        self.assertEqual(set(targets.views), {1, 3})
        self.assertEqual(targets.metadata()["rejected_views"], 1)
        view = targets.views[1]
        self.assertEqual(view.depth.shape, (32, 40))
        np.testing.assert_allclose(view.K[:2], .5*self.K[:2])
        with self.assertRaisesRegex(ValueError, "passed LiDAR"):
            self.load(ids=[2])
        self.parser.Ks_dict[1][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "calibration"):
            self.load()

    def test_run_directory_targets_preserve_every_accepted_view_and_release_dense_arrays(self):
        self.write_maps(self.names[2], np.zeros_like(self.depth))
        reference = self.load(max_side=40)
        with tempfile.TemporaryDirectory() as run:
            targets = MoGeTargets(self.parser, [1, 2, 3], self.cache, max_side=40, work_dir=run)
            self.assertEqual(targets.metadata()["target_storage"], "run_directory_temporary_file")
            self.assertEqual(targets.metadata()["per_view"], reference.metadata()["per_view"])
            self.assertEqual(list(targets.views), [1, 3])
            for i in (3, 1, 3):
                expected, actual = reference.views[i], targets.views[i]
                self.assertEqual(actual.name, expected.name)
                for field in ("depth", "normal", "valid", "K", "c2w"):
                    np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
            dense = weakref.ref(actual.depth)
            del actual
            self.assertIsNone(dense())
            with self.assertRaises(KeyError):
                targets.views[2]

    def test_reject_wrong_backend_heldout_input_and_changed_photo(self):
        with self.assertRaisesRegex(ValueError, "training split"):
            self.load(ids=[0, 1])
        self.manifest["backend"] = "pixelwise-planarity"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "MoGe-3 geometry cache"):
            self.load()
        self.manifest["backend"] = "moge3"
        self.write_manifest()
        Image.new("RGB", self.size, (60, 0, 0)).save(Path(self.parser.data_dir) / "images" / self.names[2])
        with self.assertRaisesRegex(ValueError, "photos or camera calibration changed"):
            self.load()


if __name__ == "__main__":
    unittest.main()
