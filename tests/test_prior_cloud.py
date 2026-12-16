"""WorldMirror samples, live readiness and camera-frame geometry."""

import base64
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nht_prior_cloud as prior
import test_inspect_moge as fixture


class TestPriorCloud(unittest.TestCase):
    def setUp(self):
        self.base = fixture.InspectorTest()
        self.base.setUp()
        self.addCleanup(self.base.doCleanups)
        self.cache = self.base.world_cache()
        self.preview = self.base.preview
        self.preview.load()

    def publish(self, key, ids=(3, 7, 1)):
        filename = f"{key}.png.npz"
        with np.load(self.base.t.cache / filename) as frame:
            arrays = dict(frame)
        arrays["valid"][0, 0] = False
        np.savez(self.cache / filename, **arrays, group_scale=2., scale_strict_views=2, scale_fallback_views=0,
                 depth_confidence=np.arange(72*96).reshape(72, 96) + 1.,
                 joint_camera_indices=ids)
        self.preview.refresh()

    def test_inspector_2d_and_cloud_requests_are_independent(self):
        import gzip
        self.publish(3)
        self.publish(1)
        def request(**params):
            mime, data, headers = self.preview.render(dict(index=2, **params))
            self.assertEqual(headers["Content-Encoding"], "gzip")
            self.assertEqual(mime, "application/json")
            return json.loads(gzip.decompress(data))
        frame = request()
        self.assertEqual(frame["K"][0], [86., 0., 47.])
        self.assertEqual(len(base64.b64decode(frame["confidence"])), 96*72)
        self.assertEqual([v["index"] for v in request(cloud="group")["views"]], [2, 0])
        self.assertEqual(request(), frame)
        with self.assertRaisesRegex(ValueError, "scope"):
            request(cloud="bad")

    def test_group_plan_separates_targets_from_other_group_maps(self):
        encoded = (json.dumps(self.preview.spec, indent=2) + "\n").encode()
        groups = [dict(inputs=[1, 3, 4, 7], targets=[1, 3]),
                  dict(inputs=[4, 7, 1], targets=[4, 7]),
                  dict(inputs=[2, 5, 6], targets=[2, 5, 6])]
        plan = dict(config_sha256=hashlib.sha256(encoded).hexdigest(), groups=groups)
        (self.cache / "groups.json").write_text(json.dumps(plan))
        self.publish(1, groups[0]["inputs"])
        self.publish(4, groups[1]["inputs"])
        self.assertEqual(self.preview.status["groups"][0], dict(inputs=[0, 2, 3, 6], targets=[0, 2]))
        self.assertEqual(len(prior.cloud(self.preview, 0, "pass")["views"]), 1)
        self.publish(3, groups[0]["inputs"])
        strict = prior.cloud(self.preview, 0, "pass")
        self.assertEqual([v["index"] for v in strict["views"]], [0, 2])
        self.assertEqual([v["index"] for v in strict["inputs"]], [0, 2, 3, 6])
        self.assertEqual([v["same_group"] for v in strict["inputs"]], [True, True, False, False])
        expanded = prior.cloud(self.preview, 0, "group")
        self.assertEqual([v["index"] for v in expanded["views"]], [0, 2, 3])
        self.assertFalse(expanded["views"][-1]["same_group"])
        self.assertEqual(expanded["same_group"], 2)
        self.assertEqual(expanded["pending"], 1)
        self.publish(3, [3, 1, 4, 7])
        self.assertEqual(len(prior.cloud(self.preview, 0, "pass")["views"]), 1)
        with self.assertRaisesRegex(ValueError, "order"):
            prior.cloud(self.preview, 2, "pass")

    def test_partial_group_and_rigid_transform(self):
        self.publish(7)
        self.publish(3)
        self.preview.cams[3]["c2w"][:3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        result = prior.cloud(self.preview, 6, "group")
        self.assertEqual(result["pending"], 1)
        a, b = result["views"]
        self.assertEqual((a["index"], b["index"]), (6, 2))
        self.assertEqual(a["count"], 72 * 96 - 1)
        self.assertEqual(b["start"], a["count"])
        self.assertEqual((a["name"], b["name"]), ("7.png", "3.png"))
        raw = base64.b64decode(result["points"])
        self.assertEqual(len(raw), 20 * (a["count"] + b["count"]))
        data = np.frombuffer(raw, prior.POINT)
        x = (1.5 - 47.) * 2 / 86
        y = (.5 - 36.) * 2 / 86
        np.testing.assert_allclose(data[0]["xyz"], [x, y, 2.], atol=1.e-6)
        np.testing.assert_allclose(data[b["start"]]["xyz"], [2.-.047*4, y, -x], atol=1.e-6)
        np.testing.assert_array_equal(data[-1]["normal"], [0, 128, 128])
        np.testing.assert_array_equal(data[-1]["rgb"], [25, 175, 50])
        self.assertEqual((data[0]["view"], data[-1]["view"]), (0, 1))
        self.assertEqual((data[0]["confidence"], data[-1]["confidence"]), (0, 255))
        self.publish(1)
        self.assertEqual(prior.cloud(self.preview, 6, "group")["pending"], 0)

    def test_scope_budget_and_inputs(self):
        self.publish(4, [0, 4])
        for index, scope in ((3, "group"), (3, "invalid"), (5, "neighbors"), (False, "scene")):
            with self.assertRaises(ValueError):
                prior.cloud(self.preview, index, scope)
        for i in (1, 2, 3, 5, 6, 7):
            self.publish(i)
        with patch.object(prior, "MAX_POINTS", 300):
            scene = prior.cloud(self.preview, 2, "scene")
            self.assertEqual([v["index"] for v in scene["views"]], [2, 0, 1, 3, 4, 5, 6])
            self.assertLessEqual(len(base64.b64decode(scene["points"])), 300 * 20)
            neighbors = prior.cloud(self.preview, 2, "neighbors")
            self.assertEqual(len(neighbors["views"]), 6)
            self.assertEqual(neighbors["views"][0]["index"], 2)

    def test_confidence(self):
        valid = np.array([[True, True, True, False, True, True]])
        scores = np.array([[1., 2., 2., 3., np.nan, 0.]])
        expected = np.array([[85, 255, 255, 0, 0, 0]], dtype="u1")
        np.testing.assert_array_equal(prior.confidence_u8(scores, valid), expected)
        np.testing.assert_array_equal(prior.confidence_u8(None, valid), valid * 255)
        with self.assertRaises(ValueError):
            prior.confidence_u8(scores.T, valid)


if __name__ == "__main__":
    unittest.main()
