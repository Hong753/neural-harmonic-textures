"""Paired comparison of joint geometry under different context selection policies."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_nht_geometry as cmp


class CompareGroupsTest(unittest.TestCase):
    def setUp(self):
        self.z = np.full((96, 128), 2., dtype=np.float32)
        self.z[:, 53:] = 4.
        self.K = np.array([[86., 0, 64], [0, 84., 48], [0, 0, 1.]])
        self.n = np.zeros((*self.z.shape, 3), dtype=np.float32)
        self.n[..., 2] = 1.

    def test_disjoint_scale_and_depth_step(self):
        base, other = self.z.copy() / 2, self.z.copy() / 4
        fit = cmp.masks(self.z.shape)
        base[~fit] += .125
        tilted = self.n.copy()
        tilted[..., 0] = 1.
        row = cmp.paired(self.z, (base, other), exported=(1., 4.), normals=(tilted, -self.n), K=self.K)
        self.assertGreater(row["normal_samples"], 32)
        self.assertEqual(row["baseline"]["median_cm"], 25.)
        self.assertEqual(row["baseline"]["edge_median_cm"], 25.)
        self.assertAlmostEqual(row["baseline"]["normal_median_deg"], 45.)
        self.assertAlmostEqual(row["candidate"]["normal_median_deg"], 0.)
        self.assertGreater(row["scan_consistency"]["baseline"]["median_cm"], 50.)
        self.assertEqual(row["scan_consistency"]["candidate"]["median_cm"], 0.)

    def test_sparse_normal_support(self):
        sparse = self.z.copy()
        sparse[::2, :] = np.inf
        sparse[:, ::2] = np.inf
        sparse[:, 1::4] = np.inf
        row = cmp.paired(sparse, (self.z, self.z), exported=(1., 1.), normals=(self.n, self.n), K=self.K)
        self.assertIsNone(row["baseline"]["normal_median_deg"])
        self.assertIsNone(row["candidate"]["normal_median_deg"])
        self.assertEqual(row["normal_samples"], 0)
        self.assertEqual(row["candidate"]["within_5cm_pct"], 100.)

    def test_group_exports_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "orange4f"
            (scene / "images").mkdir(parents=True)
            for size, label in [(8, "worldmirror_all"), (32, "worldmirror_covis32")]:
                folder = scene / "nht/priors" / label
                folder.mkdir(parents=True)
                spec = dict(source_scene=str(scene), model="wm", backend="worldmirror",
                            group_size=size, grouping=label, max_side=128, revision="test")
                (folder / "manifest.json").write_text(json.dumps(spec))
                scale = 3. if size == 8 else 2.
                np.savez(folder / "example.npz", depth=self.z * scale / 2, group_scale=scale,
                         valid=self.z > 0, normal=self.n)

            def camera(source, cache, spec):
                return {1: dict(size=(128, 96), path=cache / "example.npz", name="example",
                                K=self.K, c2w=np.eye(4))}, np.eye(4), 2
            args = SimpleNamespace(root=root, scene="orange4f", source=scene, compare_groups=True, device="cpu")
            with patch.object(cmp, "read_cameras", side_effect=camera), \
                    patch.object(cmp, "_read_xyz", return_value=np.ones((1, 3))), \
                    patch.object(cmp, "project_scan", return_value=self.z):
                result = cmp.compare(args)
                self.assertEqual(result["summary"]["baseline"]["median_cm"], 0.)
                self.assertEqual(result["summary"]["candidate"]["median_cm"], 0.)
                self.assertEqual(result["scan_consistency"]["candidate"]["median_cm"], 0.)
                self.assertGreater(result["scan_consistency"]["baseline"]["median_cm"], 0.)
                self.assertEqual(result["groups"]["candidate"]["group_size"], 32)
                self.assertEqual(result["normal_views"], 1)
                self.assertEqual(json.loads((scene / "nht/geometry_groups_comparison.json").read_text()), result)
                self.assertFalse((scene / "nht/geometry_comparison.json").exists())
                args.baseline_cache = scene / "nht/priors/worldmirror_covis32"
                with self.assertRaisesRegex(ValueError, "different WorldMirror"):
                    cmp.compare(args)
                args.joint_cache = scene / "nht/priors/worldmirror_all"
                result = cmp.compare(args)
                self.assertEqual(result["groups"]["baseline"]["group_size"], 32)
                self.assertEqual(result["scan_consistency"]["baseline"]["median_cm"], 0.)


if __name__ == "__main__":
    unittest.main()
