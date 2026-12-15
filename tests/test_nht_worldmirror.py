"""Test joint geometry inference without a GPU, model download or HY-World checkout."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nht_worldmirror as wm


class TestWorldMirror(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        model_dir = root / wm.SUBFOLDER
        model_dir.mkdir()
        for name in ("config.json", "model.safetensors"):
            (model_dir / name).touch()
        shape = (1, 2, 28, 42)
        self.pred = {
            "depth": torch.full((*shape, 1), 1.5),
            "normals": torch.tensor([0, 3., -4.]).expand(*shape, 3).clone(),
            "depth_conf": torch.full(shape, 3.25),
            "depth_mask": torch.ones(shape),
        }
        self.network = Mock(return_value=self.pred)
        with patch.object(wm, "_load_model", return_value=self.network) as load:
            self.model = wm.WorldMirror("cpu", root)
            load.assert_called_once_with(model_dir, torch.device("cpu"))
        self.rgb = np.zeros((*shape[1:], 3), dtype=np.uint8)
        self.rgb[1, :, :, :] = [255, 0, 64]
        self.K = np.stack([np.array([[31., 0, 21.], [0, 32., 14.], [0, 0, 1.]])] * 2)
        self.K[1, 0, 2] = 19.25
        pose = np.array([[0., -1, 0, 1e7], [1., 0, 0, 2e7], [0., 0, 1, -5.], [0., 0, 0, 1]])
        self.relative = np.array([[1., 0, 0, .125], [0, 0, -1., 0], [0, 1., 0, 0], [0, 0, 0, 1.]])
        self.poses = np.stack([pose, pose @ self.relative])

    def test_deduplicated_rotary_buffers_and_missing_parameter(self):
        model = torch.nn.Linear(1, 1)
        model.rope = torch.nn.Module()
        model.rope.register_buffer("periods", torch.ones(4))
        model.shared = model.rope
        state = dict(model.state_dict())
        del state["shared.periods"]
        state["rope.periods"] = torch.full((4,), 3.)
        weights = Mock()
        weights.keys.side_effect = state.keys
        weights.get_tensor.side_effect = state.__getitem__
        wm._load_weights(model, weights)
        self.assertTrue((model.shared.periods == 3.).all())
        del state["weight"]
        with self.assertRaisesRegex(ValueError, "weight"):
            wm._load_weights(model, weights)

    def test_joint_rgb_and_camera_priors(self):
        result = self.model(self.rgb, self.K, self.poses)
        self.network.assert_called_once()
        kwargs = self.network.call_args.kwargs
        self.assertEqual(kwargs["cond_flags"], [1, 0, 1])
        self.assertTrue(kwargs["is_inference"])
        views = kwargs["views"]
        self.assertEqual(set(views), {"img", "camera_poses", "camera_intrs"})
        self.assertEqual(views["img"].shape, (1, 2, 3, 28, 42))
        np.testing.assert_allclose(views["img"][0, 1, :, 0, 0], [1, 0, 64 / 255])
        np.testing.assert_allclose(views["camera_poses"][0], [np.eye(4), self.relative])
        np.testing.assert_allclose(views["camera_intrs"][0], self.K)
        for key in ("depth", "normal", "confidence"):
            self.assertEqual(result[key].dtype, np.float32)
            self.assertEqual(result[key].shape, self.rgb.shape if key == "normal" else self.rgb.shape[:3])
        np.testing.assert_allclose(result["depth"], 1.5)
        np.testing.assert_allclose(result["normal"][1, 0, 0], [0, .6, -.8])
        np.testing.assert_allclose(result["confidence"], 3.25)

    def test_bad_outputs_excluded_from_calibration(self):
        self.pred["depth"][0, 0, 0, 0] = float("nan")
        self.pred["normals"][0, 0, 0, 1] = 0
        self.pred["depth_conf"][0, 0, 0, 2] = float("inf")
        self.pred["depth_mask"][0, 0, 0, 3] = .2
        for field in self.model(self.rgb, self.K, self.poses).values():
            np.testing.assert_array_equal(field[0, 0, :4], 0)
            self.assertTrue(np.isfinite(field).all())

    def test_invalid_inputs_never_reach_model(self):
        for args in ((self.rgb[:1], self.K[:1], self.poses[:1]),
                     (self.rgb[:, 1:], self.K, self.poses),
                     (self.rgb, self.K[0], self.poses),
                     (self.rgb, self.K, self.poses[:, :3])):
            with self.assertRaises(ValueError):
                self.model(*args)
        self.network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
