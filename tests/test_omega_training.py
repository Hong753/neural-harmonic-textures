"""CPU integration with a stand-in shader. The training entry point always uses gsplat."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_omega as train
import omega_model
import view_disk_nht as view
from test_omega_lidar import capture
from test_omega_transfer import write_run


class Shader(torch.nn.Linear):
    ray_dir_scale = 3.

    def __init__(self):
        super().__init__(27, 3)

    def forward(self, pixels):
        return super().forward(pixels).sigmoid(), None


def test_schedule():
    s = train.Schedule(120000)
    assert s.smooth_start == 4000 and s.normal_start == 12000
    edits = {i: s.edit(i) for i in range(1, 120001) if s.edit(i)}
    assert min(edits) == 2400 and max(edits) == 59600
    assert [k for k in edits if edits[k] == "mesh"] == list(range(14000, 60000, 2000))
    assert s.prune_start == 20000 and s.reset_interval == 12000


def test_scan_masks_and_gradients():
    z = torch.tensor([[1.02, 2., 4., 1.01]], requires_grad=True)
    n = torch.tensor([[[.1, 0., -.99]] * 4], requires_grad=True)
    ids = torch.tensor([[0, 1, 2, -1]])
    ref = dict(lidar=torch.tensor([[1., 0., 1., 1.]]),
               normal=torch.tensor([[[0., 0., -1.]] * 4]))
    depth, focal = train.scan_losses((z, n, ids), ref)
    assert depth.item() == pytest.approx(.01, abs=1e-6)
    (depth + focal).backward()
    assert z.grad[0, 0] > 0 and n.grad[0, 0, 0] > 0
    assert not z.grad[0, 1:].any() and not n.grad[0, 1:].any()
    ref["lidar"].zero_()
    assert sum(train.scan_losses((z, n, ids), ref)) == 0


def test_binding_and_input():
    v = torch.tensor([[[0., 0., 1.], [3., 0., 1.], [0., 4., 1.]]])
    s = torch.zeros((1, 6))
    s[0, 4] = 1.
    p, u, w = omega_model.transform(v, s)
    torch.testing.assert_close(p, torch.tensor([[.75, 1., 1.]]))
    torch.testing.assert_close(u, torch.tensor([[.8, 0., 0.]]))
    torch.testing.assert_close(w, torch.tensor([[0., .8, 0.]]))
    K = torch.tensor([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
    result = omega_model.shader_input(torch.arange(24.).view(1, 1, 24), torch.eye(4),
                                      K, torch.eye(3), 3.)
    assert result.shape == (1, 1, 1, 27)
    assert result.flatten()[:4].tolist() == [0., 12., 1., 13.]
    assert result.flatten()[-3:].tolist() == [.5, .5, 2.]


def test_train_restart_export_and_preview(tmp_path, monkeypatch):
    pytest.importorskip("open3d")
    torch.manual_seed(99)
    src, cache = capture(tmp_path)
    data = train.LidarData(src, cache, "cpu", max_side=24)
    points = data.scan()[0]
    T = np.eye(4)
    T[:3, 3] = -data.center
    meta = dict(source_scene=str(src), dataset_view=str(src), initialization="colmap_points3D",
                position_policy="warmup-split", lidar=dict(path=str(data.scan_path),
                source_vertex_count=len(points), sampled_vertex_count=len(points),
                colmap_to_training=T.tolist()), train_views=7, original_train_views=7,
                final_validation_views=2, validation_all_images=["0.png", "8.png"],
                stop_step=120000, schedule_max_steps=120000)
    n = len(points)
    splats = dict(means=points, features=torch.randn(n, 48).half(),
                  opacities=torch.ones(n), scales=torch.full((n, 3), -2.5),
                  quats=torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1))
    state = dict(step=119999, splats=splats, deferred_module=Shader().state_dict(),
                 deferred_module_config=dict(feature_dim=48, primitive_type="3dgs",
                                             enable_view_encoding=True, view_encoding_type="sh"))
    path = write_run(tmp_path/"nht/continuous", meta, state)
    output = tmp_path / "new"
    a = train.arguments(["orange4f", "--source", str(src), "--output", str(output), "--no-lpips",
                         "--continuous", str(path), "--steps", "10", "--init-faces", "200",
                         "--max-faces", "260", "--max-disks", "320", "--save-every", "3"])
    monkeypatch.setattr(train, "create_shader", lambda *args: Shader())
    train.run(a, data)
    assert (output / "mesh.ply").stat().st_size > 0
    assert json.loads((output / "stats/val_step9.json").read_text())["views"] == 2
    assert (output / "stats/mesh_step9.json").is_file()
    assert (output / "renders/000000/000000.jpg").exists()
    assert json.loads((output / "transfer.json").read_text())["matched"] > 0
    scene = view.DiskScene("orange4f", output)
    models, errors = scene.scan()
    assert not errors and {m.update for m in models.values()} == {0, 9, 10}

    def read():
        return torch.load(output/"final.pt", map_location="cpu", weights_only=True)
    old = read()
    trained = omega_model.OmegaModel.restore(old["model"], "cpu", {}, shader=Shader())
    K, pose, h, w = data.camera(2)
    for name, _ in view.MODES:
        assert view.DiskFrame(trained.eval(), name).render(pose, K, w, h).shape == (h, w, 3)
    with pytest.raises(FileExistsError):
        train.run(a, data)
    # A rolling snapshot must be sufficient for resumption without the source teacher.
    (output / "final.pt").unlink()
    path.unlink()
    a.continuous = None
    a.resume = True
    train.run(a, data)
    new = read()
    torch.testing.assert_close(old["model"], new["model"])
    torch.testing.assert_close(old["ema"], new["ema"])
    (output / "final.pt").unlink()
    (output / "checkpoint.pt").unlink()
    train.run(a, data)
    torch.testing.assert_close(old["model"], read()["model"])
    a.voxel *= 2
    with pytest.raises(ValueError, match="differ"):
        train.run(a, data)
