import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_moge_targets import MoGeView
from nht_moge_training import MoGeSupervision, resolve_moge_cache


class TestMoGeTraining(unittest.TestCase):
    def test_accumulates_geometry_with_rgb_before_step_and_stops_for_color(self):
        h, w = 12, 16
        K = np.array([[8., 0, 8], [0, 8, 6], [0, 0, 1]], dtype=np.float32)
        normal = np.zeros((h, w, 3), dtype=np.float32)
        normal[..., 2] = -1
        views = {i: MoGeView(f"{i}.jpg", np.full((h, w), 2., np.float32), normal,
                             np.ones((h, w), bool), K, np.eye(4, dtype=np.float32)) for i in (3, 7)}
        splats = {"means": torch.nn.Parameter(torch.tensor([[0., 0., 2.4]]))}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "stats").mkdir()
            moge = MoGeSupervision(SimpleNamespace(views=views), directory=path, near_plane=.01, far_plane=20.,
                                   geometry_stop=7, every=2, start=1, ramp=1)
            def render(splats, c2w, K, *, width, height, **kwargs):
                return splats["means"][0, 2].expand(height, width), torch.ones(height, width)
            with patch("nht_moge_training.render_prior_depth", side_effect=render) as raster:
                self.assertIsNone(moge.loss(0, splats))
                rgb = .5 * splats["means"][0, 2]
                rgb.backward()
                term = moge.loss(1, splats)
                self.assertGreater(term.item(), 0)
                term.backward()
                self.assertGreater(splats["means"].grad[0, 2].item(), .5)
                self.assertIsNone(moge.loss(2, splats))
                self.assertIsNotNone(moge.loss(3, splats))
                self.assertIsNone(moge.loss(7, splats))
                self.assertEqual(raster.call_count, 2)
            records = [json.loads(line) for line in (path / "stats/moge_updates.jsonl").read_text().splitlines()]
            self.assertEqual({r["image"] for r in records}, {"3.jpg", "7.jpg"})
            self.assertEqual([r["update"] for r in records], [2, 4])
            self.assertTrue(all(r["applied"] and r["depth_pixels"] and r["normal_pixels"] for r in records))
            self.assertEqual(moge.metadata()["applied_updates"], 2)

    def test_resolves_direct_cache_from_prior(self):
        entries = [dict(backend="pixelwise-planarity", directory="/pixelwise"), dict(backend="moge3", directory="/actual")]
        self.assertEqual(resolve_moge_cache(None, entries), Path("/actual"))
        self.assertEqual(resolve_moge_cache(Path("/override"), entries), Path("/override"))
        with self.assertRaisesRegex(ValueError, "MOGE_CACHE"):
            resolve_moge_cache(None, entries[:1])
