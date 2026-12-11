"""Multiview image masks introduce only geometrically corroborated native planes."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_plane_discovery import discover_from_images


class TestPlaneDiscovery(unittest.TestCase):
    def scene(self, root, same_station=False):
        # A semantic "wall" mask covers two adjoining surfaces meeting at 39°.
        # Their image IDs deliberately differ across cameras. A third coplanar
        # patch outside the field of view has no RGB support.
        x, y = np.meshgrid(np.linspace(-1.2, 1.2, 121), np.linspace(-.7, .7, 71))
        x, y = x.ravel(), y.ravel()
        z = 2. + .8 * np.maximum(x, 0)
        data = np.column_stack((x, y, z))
        outside = np.array([[8., 0., 2.], [-9., .4, 2.], [0., .1, -.4]])
        points = np.vstack([data, outside]).astype(np.float32)
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        if not same_station:
            poses[2, 0, 3] = -.25
            poses[3, 0, 3] = .25
        parser = SimpleNamespace(data_dir=root, test_every=8,
                                 image_names=[f"frame{i}.jpg" for i in range(4)], camtoworlds=poses,
                                 camera_ids=[1] * 4, params_dict={1: []}, imsize_dict={1: (160, 100)},
                                 Ks_dict={1: np.array([[112, 0, 80], [0, 112., 50], [0, 0, 1]])},
                                 points=points)
        cache = root / "sam"
        cache.mkdir()
        (cache / "manifest.json").write_text(json.dumps(dict(version=1, test_every=8, backend="sam3",
                images=parser.image_names[1:], source_scene=str(root), camera_convention="opencv")))
        for i, name in enumerate(parser.image_names[1:], 1):
            np.savez(cache / (name + ".npz"), segments=np.full((100, 160), i + 40, np.int32))
        prior = dict(labels=np.full(len(points), -1, np.int32), confidence=np.zeros(len(points), np.float16),
                     planes=np.empty((0, 4), dtype=np.float32), support_voxels=np.array([], np.int32),
                     tolerance=.004, voxel_size=.017)
        return parser, cache, prior

    def test_multi_surface_semantic_mask_and_finite_support(self):
        with tempfile.TemporaryDirectory() as work:
            parser, cache, prior = self.scene(Path(work))
            result = discover_from_images(prior, parser, [1, 2, 3], evidence_dir=cache)
            self.assertEqual(result["image_discovery"]["new_planes"], 2)
            self.assertGreater(result["image_discovery"]["newly_labeled_rows"], .66 * len(prior["labels"]))
            self.assertTrue(np.all(result["labels"][-3:] == -1))
            self.assertTrue(np.all(prior["labels"] == -1))
            left = result["labels"][parser.points[:, 0] < -.3]
            right = result["labels"][parser.points[:, 0] > .3]
            left_id = int(np.bincount(left[left >= 0]).argmax())
            right_id = int(np.bincount(right[right >= 0]).argmax())
            self.assertNotEqual(left_id, right_id)
            self.assertAlmostEqual(abs(result["planes"][left_id, 2]), 1., places=3)

    def test_extends_existing_plane_and_keeps_measured_assignments(self):
        with tempfile.TemporaryDirectory() as work:
            parser, cache, prior = self.scene(Path(work))
            known = (parser.points[:, 0] < -.7) & (np.abs(parser.points[:, 0]) < 2)
            prior["labels"][known] = 0
            prior["confidence"][known] = .6
            prior["planes"] = np.array([[0., 0., 1., -2.]], np.float32)
            prior["support_voxels"] = np.array([35], np.int32)
            result = discover_from_images(prior, parser, [1, 2, 3], evidence_dir=[cache])
            self.assertEqual(result["image_discovery"]["extended_planes"], 1)
            self.assertEqual(result["image_discovery"]["new_planes"], 1)
            self.assertGreater(np.sum(result["labels"] == 0), known.sum())
            np.testing.assert_array_equal(result["confidence"][known], prior["confidence"][known])
            self.assertEqual(len(result["support_voxels"]), 2)

    def test_mask_interiors_do_not_extend_into_unobserved_coplanar_rows(self):
        with tempfile.TemporaryDirectory() as work:
            parser, cache, prior = self.scene(Path(work))
            for i, name in enumerate(parser.image_names[1:], 1):
                segments = np.zeros((100, 160), np.int32)
                segments[50:] = i
                np.savez(cache / (name + ".npz"), segments=segments)
            result = discover_from_images(prior, parser, [1, 2, 3], evidence_dir=cache)
            self.assertGreater(result["image_discovery"]["newly_labeled_rows"], 100)
            self.assertTrue(np.all(result["labels"][parser.points[:, 1] < -.1] == -1))

    def test_one_station_or_view_does_not_add_support(self):
        with tempfile.TemporaryDirectory() as work:
            parser, cache, prior = self.scene(Path(work), same_station=True)
            for views in ([1], [1, 2, 3]):
                result = discover_from_images(prior, parser, views, evidence_dir=cache)
                self.assertEqual(result["image_discovery"]["newly_labeled_rows"], 0)
                self.assertTrue(np.all(result["labels"] == -1))
            with self.assertRaisesRegex(ValueError, "training split"):
                discover_from_images(prior, parser, [0, 1], evidence_dir=cache)


if __name__ == "__main__":
    unittest.main()
