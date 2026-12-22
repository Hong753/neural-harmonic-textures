"""Geometry refinement dots follow the checkpoint, mesh visibility and camera."""
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_joint_view import joint, save
import view_milo_nht as view


def test_refinement_mode_is_snapshot_specific(tmp_path, monkeypatch):
    scene = view.MiloScene("orange4f", tmp_path)
    preview = view.MiloPreview(scene, 0)
    obj = joint(tmp_path)
    save(tmp_path / "initial.pt", obj)
    assert not any("refinement" in m for m in preview.catalog()["models"])

    def publish(step, latest, pairs):
        state = dict(obj["model"], lidar_pairs=pairs, lidar_latest=latest)
        save(tmp_path / "checkpoint.pt", dict(obj, step=step, mesh_ready=True, model=state))
        preview.next_scan = 0
        return preview.catalog()

    def depth(K, c2w, w, h):
        z = K.new_full((h, w), 2.)
        z[:, 91:] = 1.
        return z, torch.ones_like(z)

    def restore(item):
        # Left: occluding triangle. Middle: measured points at a mesh hole.
        # Right: a foreground Gaussian occludes one more measurement.
        v = torch.tensor([[-.8, -.6, 1.], [0., -.6, 1.], [0., .6, 1.]])
        state = view._load(item.path, item.stamp)["model"]
        return view.Snapshot(SimpleNamespace(depth=depth, mesh=lambda: (v, torch.tensor([[0, 1, 2]])),
                                             lidar_pairs=state["lidar_pairs"],
                                             lidar_latest=state["lidar_latest"]), "cpu")

    monkeypatch.setattr(preview, "_restore", restore)
    pairs = torch.tensor([[x, 0., 2., 0., 0., -1., .01, .05] for x in [-.4, .2, .4, .8]])
    assert not any("refinement" in m for m in publish(45000, 0, pairs[:0])["models"])
    catalog = publish(57000, 2, pairs)
    items = [m for m in catalog["models"] if "refinement" in m]
    assert len(items) == 1 and items[0]["kind"] == "latest/lidar_refinement"
    assert items[0]["refinement"] == dict(total=4, recent=2)
    assert view.LIDAR_LEGEND in catalog["notices"]

    def draw(x=0.):
        key = next(m["id"] for m in preview.catalog()["models"] if "refinement" in m)
        _, image, _ = preview.render(dict(ids=[key], index=0, width=128, yaw=0., pitch=0.,
                                          offset=[x, 0., 0.], lossless=True))
        return np.asarray(Image.open(io.BytesIO(image)))

    gray = draw()
    assert 0 < gray[48, 46, 0] < 255 and np.ptp(gray[48, 46]) == 0
    np.testing.assert_array_equal(gray[48, 73], [193, 144, 255])
    np.testing.assert_array_equal(gray[48, 82], [113, 255, 131])
    assert not gray[48, 100].any()
    np.testing.assert_array_equal(draw(.2)[48, 73], [113, 255, 131])
    publish(69000, 0, pairs)
    np.testing.assert_array_equal(draw()[48, 82], [193, 144, 255])
    assert len(preview.cache) == 1
    bad = publish(81000, 5, pairs)
    assert any("Invalid LiDAR refinement count" in s for s in bad["notices"])
    assert not any("refinement" in m for m in bad["models"])
