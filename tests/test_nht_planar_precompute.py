"""Exercise reusable planar priors independently of the CUDA trainer or model weights."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_planar_precompute import build_prior, load_precomputed, precompute
from nht_planar_precompute import _hash_evidence_maps


class TestPrecomputedPlanarPrior(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = self.root / "scene"
        self.model = source / "sparse" / "0"
        self.model.mkdir(parents=True)
        for k in ("points3D", "cameras", "images"):
            (self.model / (k + ".bin")).write_bytes(k.encode())
        images = source / "images"
        images.mkdir()
        names = ["0.jpg", "1.jpg", "2.jpg"]
        for name in names:
            (images / name).write_bytes(name.encode())
        coords = np.linspace(0, .2, 41)
        x, y = np.meshgrid(coords, coords)
        self.parser = SimpleNamespace(data_dir=str(source), test_every=8, image_names=names,
                                      points=np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))),
                                      transform=np.eye(4), Ks_dict={1: np.eye(3)}, imsize_dict={1: (40, 40)},
                                      params_dict={1: np.empty(0)})
        self.out = self.root / "prior"
        self.fit = {"voxel_fraction": .006, "tolerance_fraction": .0012}

    def load(self, **kwargs):
        return load_precomputed(self.out, self.parser, kwargs.pop("indices", [1, 2]), 1.,
                                **{**self.fit, **kwargs})

    def make(self, **kwargs):
        precompute(self.out, self.parser, [1, 2], 1., **self.fit,
                   **{"discover": False, "evidence_dirs": [], **kwargs})

    def cache(self, name, arrays):
        path = self.root / name
        path.mkdir()
        spec = dict(images=["1.jpg", "2.jpg"], backend=name, model="weights")
        (path / "manifest.json").write_text(json.dumps(spec))
        for im in spec["images"]:
            np.savez(path / (im + ".npz"), **arrays)
        return path

    def test_native_prior_summary_and_reuse(self):
        self.make()
        prior = self.load()
        summary = json.loads((self.out / "planar_summary.json").read_text())
        self.assertEqual(summary["plane_count"], 1)
        self.assertEqual(summary["labeled_points"], sum(summary["point_counts_by_plane_id"]))
        self.assertGreater(summary["labeled_points"], 1500)
        self.assertEqual(len(prior["labels"]), len(self.parser.points))
        self.assertIn("plane_id", (self.out / "plane_preview.ply").read_bytes().split(b"end_header")[0].decode())
        with self.assertRaises(FileExistsError):
            self.make()
        with self.assertRaisesRegex(ValueError, "different scale or fit"):
            self.load(tolerance_fraction=.001)
        with self.assertRaisesRegex(ValueError, "split"):
            self.load(indices=[2])
        self.parser.transform[0, 3] = 1
        with self.assertRaisesRegex(ValueError, "transform"):
            self.load()
        self.parser.transform[0, 3] = 0
        self.parser.points = self.parser.points[::-1]
        with self.assertRaisesRegex(ValueError, "point ordering"):
            self.load()
        self.parser.points = self.parser.points[::-1]
        (self.model / "points3D.bin").write_bytes(b"new geometry")
        with self.assertRaisesRegex(ValueError, "COLMAP model"):
            self.load()

    def test_sam_discovery_before_geometry_checks_and_rgb_identity(self):
        masks = self.cache("sam3", {"segments": np.ones((2, 2), np.int32)})
        geometry = self.cache("moge3", {"depth": np.ones((2, 2)), "normal": np.ones((2, 2, 3))})
        stages = []

        def read_snapshot(stage):
            snapshot = self.root / "prior.live" / "plane_preview.ply"
            header = snapshot.read_bytes().split(b"end_header\n", 1)[0]
            self.assertIn(f"comment nht_fit_stage {stage}\n".encode(), header)
            self.assertIn(f"comment nht_source_scene_json {json.dumps(self.parser.data_dir)}\n".encode(), header)

        def fingerprint(caches):
            read_snapshot("lidar")
            self.assertFalse(self.out.exists())
            _hash_evidence_maps(caches)

        def discover(prior, parser, ids, *, evidence_dir, all_evidence_views):
            self.assertEqual(evidence_dir, [masks, geometry])
            self.assertTrue(all_evidence_views)
            stages.append("discover")
            return {**prior, "image_discovery": {"added": 3}}

        def verify(prior, parser, ids, *, evidence_dir, all_evidence_views):
            read_snapshot("discovered")
            self.assertFalse(self.out.exists())
            self.assertEqual(evidence_dir, [geometry])
            self.assertTrue(all_evidence_views)
            self.assertEqual(prior["image_discovery"]["added"], 3)
            stages.append("verify")
            return {**prior, "image_evidence": {"voting_views": 2}}

        module = SimpleNamespace(discover_from_images=discover)
        with patch.dict(sys.modules, {"nht_plane_discovery": module}), patch(
                "nht_planar_precompute._hash_evidence_maps", side_effect=fingerprint), patch(
                "nht_planar_precompute.refine_with_images", side_effect=verify):
            self.make(discover=True, evidence_dirs=[masks, geometry], all_evidence_views=True)
        read_snapshot("verified")
        published = (self.out / "plane_preview.ply").read_bytes()
        self.assertNotIn(b"nht_fit_stage", published.split(b"end_header\n", 1)[0])
        self.assertEqual(stages, ["discover", "verify"])
        prior = self.load()
        self.assertEqual(prior["image_evidence"]["voting_views"], 2)
        self.assertEqual(len(prior["evidence_provenance"]), 2)
        # Match the compatibility symlink made when old priors move to 3dgs_outputs.
        moved = self.root / "new-sam3"
        masks.rename(moved)
        masks.symlink_to(moved, target_is_directory=True)
        with patch("nht_planar_precompute.build_prior", side_effect=AssertionError("should reuse the fit")):
            self.make(reuse=True, discover=True, evidence_dirs=[moved, geometry], all_evidence_views=True)
        with self.assertRaisesRegex(ValueError, "evidence view selection"):
            self.make(reuse=True, discover=True, evidence_dirs=[moved, geometry])
        with self.assertRaisesRegex(ValueError, "plane discovery setting"):
            self.make(reuse=True, discover=False, evidence_dirs=[moved, geometry])
        with self.assertRaisesRegex(ValueError, "different evidence"):
            self.make(reuse=True, discover=True, evidence_dirs=[moved], all_evidence_views=True)
        np.savez(moved / "1.jpg.npz", segments=np.zeros((2, 2), np.int32))
        with self.assertRaisesRegex(ValueError, "different evidence"):
            self.make(reuse=True, discover=True, evidence_dirs=[moved, geometry], all_evidence_views=True)
        (Path(self.parser.data_dir) / "images" / "1.jpg").write_bytes(b"new RGB")
        with self.assertRaisesRegex(ValueError, "Training images"):
            self.load()

    def test_without_usable_masks_fails_before_writing(self):
        with self.assertRaisesRegex(ValueError, "segments"):
            self.make(discover=True)
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "training split"):
            build_prior(self.parser, [0, 1], 1., **self.fit, evidence_dirs=[], discover=False)
        masks = self.cache("sam3", {"segments": np.ones((2, 2), np.int32)})
        with self.assertRaisesRegex(ValueError, "masks-only"):
            self.make(evidence_dirs=[masks])
        self.assertFalse(self.out.exists())
        manifest = masks / "manifest.json"
        spec = json.loads(manifest.read_text())
        spec["images"].pop()
        manifest.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "all 2 training images; found 1"):
            self.make(discover=True, evidence_dirs=[masks], all_evidence_views=True)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
