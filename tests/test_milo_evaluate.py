"""Small calibrated MILo validation and world-coordinate PLY checks."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import milo_evaluate as ev


class Data:
    device = torch.device("cpu")
    source = Path("/synthetic")
    center = np.array([6_000_000.04, -2_000_000.1, 4.5])
    names = [f"{i}.jpg" for i in range(137)]
    train = [i for i in range(137) if i % 8]
    val = list(range(0, 137, 8))

    def __init__(self):
        self.calls = []
        self.points = torch.tensor([[0., 0., 2.], [.55, 0., 1.], [-.55, 0., 2.], [0., -1., 4.]])

    def scan(self):
        return self.points, None

    def frame(self, i, supervision):
        self.calls.append(i)
        if i in self.val:
            assert not supervision
        color = [.2, .3, .4] if i in self.val else [1., .5, 0.]
        return dict(rgb=torch.tensor(color).expand(24, 24, 3),
                    K=torch.tensor([[16., 0., 12.], [0., 16., 12.], [0., 0., 1.]]), c2w=torch.eye(4))


class Model(torch.nn.Module):
    count = 9

    def __init__(self):
        super().__init__()
        self.mesh_calls = self.splat_calls = 0
        self.vertices = torch.tensor([[-.9375, -.9375, 2.], [.9375, -.9375, 2.],
                                      [.9375, .9375, 2.], [-.9375, .9375, 2.]])
        self.vertices = torch.cat([self.vertices, -self.vertices[:3]])
        self.faces = torch.tensor([[0, 1, 2], [0, 2, 3], [4, 5, 6]])

    def mesh(self):
        self.mesh_calls += 1
        assert not torch.is_grad_enabled()
        return self.vertices, self.faces

    def splats(self):
        self.splat_calls += 1
        return {"sample": True}

    def rgb(self, K, pose, w, h, raw):
        assert not self.training and raw["sample"]
        return torch.tensor([.3, .4, .5]).expand(h, w, 3), torch.ones(h, w)

    def depth(self, K, pose, w, h, raw):
        assert not self.training and raw["sample"]
        alpha = torch.ones(h, w)
        alpha[12, 12] = .1
        return torch.full_like(alpha, 2.), alpha


def args(tmp_path):
    return SimpleNamespace(scene="toy", output=tmp_path, steps=10, no_lpips=True, paint_views=3)


def test_subset_matches_initial_and_counts_scan_holes(tmp_path):
    a, data, model = args(tmp_path), Data(), Model()
    stats = ev.evaluate(a, data, model, 0)
    assert model.training and model.mesh_calls == model.splat_calls == 1
    assert len(data.calls) == stats["views"] == 16
    assert set(data.calls).issubset(data.val)
    assert stats == json.loads((tmp_path/"stats/val_initial.json").read_text())
    assert stats["psnr"] == pytest.approx(20.)
    assert "lpips" not in stats and stats["num_GS"] == model.count
    assert stats["mesh_scan"]["projected_returns"] == 64
    assert stats["mesh_scan"]["within_3cm"] == .5
    assert stats["mesh_scan"]["in_front_over_10cm"] == .25
    assert stats["mesh_scan"]["overlap"] == .75
    assert stats["mesh_scan"]["gap_fraction"] == .25
    assert stats["gs_scan"]["within_5cm"] == .25
    assert stats["gs_scan"]["gap_fraction"] == .5
    with Image.open(tmp_path/"renders/000000/000000.jpg") as image:
        assert image.size == (96, 24)
        r, g, b = image.getpixel((3*24+20, 12))
        assert r > 170 and g < 100 and b < 100
    data.points = data.points[:0]
    model.eval()
    again = ev.evaluate(a, data, model, 5)
    assert data.calls[:16] == data.calls[16:] and not model.training
    assert again["mesh_scan"]["gap_fraction"] is None
    assert (tmp_path/"stats/val_subset_step4.json").exists()


def test_full_validation_and_per_camera_metrics(tmp_path, monkeypatch):
    a, data, model = args(tmp_path), Data(), Model()
    a.no_lpips = False

    def metric(rgb, gt):
        assert rgb.shape == gt.shape == (1, 3, 24, 24)
        return (rgb-gt).abs().mean()

    monkeypatch.setattr(ev, "_lpips", lambda device: metric)
    stats = ev.evaluate(a, data, model, a.steps)
    assert data.calls == data.val
    assert stats["lpips_net"] == "vgg" and stats["lpips"] == pytest.approx(.1)
    assert stats == json.loads((tmp_path/"stats/val_step9.json").read_text())
    rows = json.loads((tmp_path/"stats/val_step9_cameras.json").read_text())
    assert [x["index"] for x in rows] == data.val
    assert all(row["filename"] == data.names[row["index"]] for row in rows)
    assert all(row["mesh_scan"]["projected_returns"] == 4 for row in rows)
    assert model.mesh_calls == model.splat_calls == 1


@pytest.mark.parametrize("paint_views", [0, 3])
def test_ply_uses_training_colors_and_preserves_world_origin(tmp_path, paint_views):
    o3d = pytest.importorskip("open3d")
    a, data, model = args(tmp_path), Data(), Model()
    a.paint_views = paint_views
    report = ev.export(a, data, model)
    assert model.mesh_calls == 1 and not model.splat_calls
    assert data.calls == (data.train if not paint_views else [1, 68, 135])
    assert report == json.loads((tmp_path/"report.json").read_text())
    assert report["paint_views"] == len(data.calls)
    assert report["painted_fraction"] == pytest.approx(4/7)
    mesh = o3d.io.read_triangle_mesh(str(tmp_path/"mesh.ply"))
    np.testing.assert_allclose(np.asarray(mesh.vertices)-data.center, model.vertices.numpy(), atol=1e-8)
    np.testing.assert_allclose(np.asarray(mesh.vertex_colors)[:4], np.tile([1., .5, 0.], (4, 1)), atol=.003)
    np.testing.assert_allclose(np.asarray(mesh.vertex_colors)[4:], .5, atol=.003)
