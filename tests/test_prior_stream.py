"""All-camera overview coverage, cache invalidation and coordinate checks."""

import base64
import gzip
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nht_prior_stream as stream
import test_prior_cloud as fixture


def points(result):
    return np.frombuffer(base64.b64decode(result["points"]), dtype=stream.POINT)


class TestPriorStream(unittest.TestCase):
    def setUp(self):
        self.base = fixture.TestPriorCloud()
        self.base.setUp()
        self.addCleanup(self.base.doCleanups)
        self.base.publish(1)
        self.base.publish(3)
        self.preview = self.base.preview

    def test_input_validation(self):
        for index, batch in ((0, []), (0, [1]), (1, [0]), (0, [0, 0]), (True, [0]),
                             (0, [False]), (0, [0.]), (0, [[0]]), (0, None), (-1, [0]),
                             (0, [7]), (0, "0"), (0, [0] * 33)):
            with self.assertRaises(ValueError):
                stream.overview(self.preview, index, batch)

    def test_inspector_stream_scan_and_detail(self):
        def request(kind, **kwargs):
            mime, data, headers = self.preview.render(dict(index=2, cloud=kind, **kwargs))
            self.assertEqual((mime, headers["Content-Encoding"]), ("application/json", "gzip"))
            return json.loads(gzip.decompress(data))
        sample = request("all", indices=[0, 2])
        self.assertEqual([v["index"] for v in sample["views"]], [0, 2])
        self.assertIsNone(request("scan")["scan"])
        self.preview.points = torch.tensor([[.2, 0., 2.], [1., 2., 3.]])
        xyz = np.frombuffer(base64.b64decode(request("scan")["scan"]), stream.POINT)["xyz"]
        origin = self.preview.cams[3]["c2w"][:3, 3]
        np.testing.assert_allclose(xyz, self.preview.points.numpy() - origin, atol=1e-6)
        local = request("detail", indices=[0, 2], center=[0., 0., 2.], radius=.5)
        self.assertEqual(len(np.frombuffer(base64.b64decode(local["scan"]), stream.POINT)), 1)
        self.assertTrue(len(points(local)))
        with self.assertRaises(ValueError):
            request("all", indices=[1])
        self.preview.world = False
        with self.assertRaises(ValueError):
            request("scan")

    def test_sparse_valid_and_empty_views(self):
        for key in (1, 3):
            path = self.base.cache / f"{key}.png.npz"
            with np.load(path) as data:
                arrays = dict(data)
            arrays["valid"][:] = False
            arrays["valid"][2, 1] = key == 3
            np.savez(path, **arrays)
        with patch.object(stream, "MAX_POINTS", 7):
            result = stream.overview(self.preview, 0, [2, 0])
        self.assertEqual(result["budget"], 1)
        self.assertEqual([(v["index"], v["start"], v["count"]) for v in result["views"]],
                         [(2, 0, 1), (0, 1, 0)])
        np.testing.assert_allclose(points(result)["xyz"][0],
                                   [.094 + (1.5 - 47)*2/86, (2.5 - 36)*2/86, 2.], atol=1.e-6)

    def test_cached_samples_follow_reference_and_file_changes(self):
        self.preview.cams[3]["c2w"][:3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        with patch.object(stream, "_read_local", wraps=stream._read_local) as load:
            first = stream.overview(self.preview, 2, [2, 0])
            second = stream.overview(self.preview, 0, [2])
            self.assertEqual(load.call_count, 2)
            self.assertLessEqual(len(points(first)), 2*4096)
            self.assertEqual(points(first)["view"][0], 0)
            self.assertNotEqual(points(second)["view"][0], 0)
            np.testing.assert_array_equal(points(second)["normal"][0], [0, 128, 128])
            np.testing.assert_allclose(points(second)["xyz"][0, 0], 2.094, atol=1.e-6)
            cam = self.preview.cams[3]
            Image.new("RGB", cam["size"], (11, 79, 130)).save(cam["photo"])
            second = stream.overview(self.preview, 0, [2])
            np.testing.assert_array_equal(points(second)["rgb"][0], [11, 79, 130])
            self.assertEqual(load.call_count, 3)
            with np.load(cam["path"]) as data:
                arrays = dict(data)
            arrays["depth"] += .5
            np.savez_compressed(cam["path"], **arrays)
            third = stream.overview(self.preview, 0, [2])
            np.testing.assert_allclose(points(third)["xyz"][0, 0], 2.594, atol=1.e-6)
            self.assertEqual(load.call_count, 4)

    def test_many_cameras_keep_true_indices_and_stable_colors(self):
        cam = self.preview.cams[1]
        self.preview.ids = list(range(1, 3097))
        self.preview.cams = {i: dict(cam, name=f"{i}.png") for i in self.preview.ids}
        self.preview.status["available"] = list(range(3096))
        with self.assertRaises(ValueError):
            stream.overview(self.preview, 0, list(range(33)))
        sample = stream.overview(self.preview, 3095, [0, 256, 3095, 3001])
        self.assertEqual(sample["budget"], 3_200_000 // 3096)
        self.assertEqual([v["index"] for v in sample["views"]], [0, 256, 3095, 3001])
        self.assertTrue(all(0 < v["count"] <= sample["budget"] for v in sample["views"]))
        colors = points(sample)["view"][[v["start"] for v in sample["views"]]]
        self.assertEqual(colors[2], 0)
        self.assertTrue((colors[[0, 1, 3]] > 0).all())
        alone = stream.overview(self.preview, 3095, [3001])
        self.assertEqual(colors[3], points(alone)["view"][0])


if __name__ == "__main__":
    unittest.main()
