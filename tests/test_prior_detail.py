"""Local WorldMirror samples use raw prediction pixels and nearest scan coordinates."""

import base64
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nht_prior_detail as local
import test_prior_cloud as fixture


def unpack(encoded):
    return np.frombuffer(base64.b64decode(encoded), local.POINT)


class TestPriorDetail(unittest.TestCase):
    def setUp(self):
        base = fixture.TestPriorCloud()
        base.setUp()
        self.addCleanup(base.doCleanups)
        for i in (1, 3, 7):
            base.publish(i)
        self.preview = base.preview

    def test_full_density_and_view_ids(self):
        result = local.detail(self.preview, 2, [6, 2, 0], [0, 0, 2], .14)
        points = unpack(result["points"])
        self.assertIsNone(result["scan"])
        self.assertEqual([v["index"] for v in result["views"]], [6, 2, 0])
        self.assertEqual([v["ordinal"] for v in result["views"]], [1, 0, 3])
        y, x = np.indices((72, 96))
        for meta in result["views"]:
            xx = (x+.5-47.)/43 + (meta["index"] - 2)*.047
            yy = (y+.5-36.)/43
            inside = xx*xx + yy*yy <= .14**2
            part = points[meta["start"]:meta["start"] + meta["count"]]
            self.assertEqual(len(part), inside.sum())
            self.assertEqual(len(part), meta["available"])
            np.testing.assert_allclose(part["xyz"][:, 0], xx[inside], atol=1.e-6)
            np.testing.assert_allclose(part["xyz"][:, 1], yy[inside], atol=1.e-6)
            np.testing.assert_array_equal(part["view"], meta["ordinal"])
            self.assertTrue(np.all(part["normal"] == [128, 128, 0]))
        self.assertEqual(len(points), sum(v["count"] for v in result["views"]))

    def test_reference_outside_request_and_lidar(self):
        ref = self.preview.cams[3]["c2w"]
        ref[:3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        scan = np.array([[-2., .02, 0.], [-2., .4, 0.], [-2., 0., -.1]])
        self.preview.points = torch.tensor(scan @ ref[:3, :3].T + ref[:3, 3], dtype=torch.float32)
        result = local.detail(self.preview, 2, [0, 6], [-2., 0., 0.], .16)
        samples = unpack(result["points"])
        self.assertEqual(set(samples["view"]), {1, 2})
        np.testing.assert_allclose(samples["xyz"][:, 0], -2.)
        self.assertTrue((samples["normal"] == [255, 128, 128]).all())
        np.testing.assert_allclose(unpack(result["scan"])["xyz"], scan[[0, 2]], atol=1.e-6)
        result = local.detail(self.preview, 2, [0], [3., 3., 3.], .1)
        self.assertEqual(result["points"], "")
        self.assertEqual(result["views"][0]["count"], 0)
        self.assertIsNone(result["scan"])

    def test_budgets_and_empty_views(self):
        self.preview.cams[1]["c2w"][1, 3] += 20
        self.preview.points = torch.tensor([[0., 0., 2.]] * 17)
        with patch.object(local, "MAX_POINTS", 41), patch.object(local, "MAX_SCAN", 5):
            def request():
                return local.detail(self.preview, 2, [0, 2, 6], [0., 0., 2.], 1.)
            result = request()
            self.assertEqual(result, request())
            self.assertEqual([v["count"] for v in result["views"]], [0, 20, 21])
            self.assertEqual([v["start"] for v in result["views"]], [0, 0, 20])
            self.assertEqual(len(unpack(result["scan"])), 5)
            self.assertEqual(len(unpack(result["points"])), 41)

    def test_reject_invalid_queries(self):
        params = dict(index=0, indices=[2], center=[0., 0., 2.], radius=.5)
        for name, values in dict(
            index=[False, -1, 1, 0., 7],
            indices=[[], [False], [2, 2], [0, 1], [1.], [7], "0", list(range(25))],
            center=[None, [2, 2], [True, 0, 0], [np.inf, 0., 0.], [np.nan, 0, 0], [0, 0, 1.e6]],
            radius=[None, .09, 5.01, np.nan, np.inf, True],
        ).items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    local.detail(self.preview, **dict(params, **{name: value}))


if __name__ == "__main__":
    unittest.main()
