"""Native capture, two coordinate frames and a small complete MILo training loop.

Only the CUDA gsplat shader and rasterizers are stubbed on CPU. Real LiDAR,
fusion, Delaunay, marching tetrahedra, ray intersections and gradients are used.
"""
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_omega_lidar import capture
from test_omega_transfer import write_run
import milo_model as mm
import train_milo as trainer
from milo_model import MiloModel
from milo_surface import pivots


def test_surface_preflight():
    trainer.check_surface(torch.tensor([[20., 0., 8.], [0., 20., 8.], [0., 0., 1.]]), "auto")


class Shader(torch.nn.Module):
    ray_dir_scale = 3.
    mlp_hidden_dim = 128
    mlp_num_layers = 3

    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Module()
        self.backbone.params = torch.nn.Parameter(torch.ones(1))


def dataset(tmp_path):
    src, cache = capture(tmp_path)
    poses = src/"sparse/0/images.bin"
    # Place the two held-out cameras back in the synthetic room.
    poses.write_bytes(poses.read_bytes().replace(struct.pack("<d", -6000100.), struct.pack("<d", -6000000.)))
    data = trainer.LidarData(src, cache, "cpu", max_side=24)
    R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, :3] = .3*R
    T[:3, 3] = [1., 2., 3.] - T[:3, :3] @ data.center
    scan = data.scan()[0]
    nscan = len(scan)
    meta = dict(source_scene=str(src), dataset_view=str(src), initialization="colmap_points3D",
                position_policy="warmup-split", lidar=dict(path=str(data.scan_path),
                source_vertex_count=nscan, sampled_vertex_count=nscan, colmap_to_training=T.tolist()),
                train_views=7, original_train_views=7, final_validation_views=2,
                validation_indices=[0, 1], validation_images=["0.png", "8.png"],
                train_sample_images=["1.png", "7.png"], stop_step=120000, schedule_max_steps=120000)
    torch.manual_seed(7)
    means = scan[3:].view(24, 40, 3)[2::5, 2::5].reshape(-1,3)
    n = len(means)
    means = means + .001 * torch.randn_like(means)
    sigmas = (.013 + torch.rand_like(means)*.009)
    splats = dict(means=.3*means @ torch.tensor(R.T, dtype=torch.float32) + torch.tensor([1., 2., 3.]),
                  features=torch.randn(n, 48).half(), opacities=torch.ones(n),
                  scales=(.3*sigmas).log(), quats=torch.tensor([[.7071068, 0., 0., .7071068]]).repeat(n,1))
    state = dict(step=119999, splats=splats, deferred_module=Shader().state_dict(),
                 deferred_ema={"backbone.params": torch.full((1,), 2.)},
                 deferred_module_config=dict(feature_dim=48, primitive_type="3dgs",
                                             enable_view_encoding=True, view_encoding_type="sh"))
    path = write_run(tmp_path/"nht/continuous_retry1", meta, state)
    return data, path, splats, means, sigmas


@pytest.fixture
def gpu_stubs(monkeypatch):
    monkeypatch.setattr(mm, "create_shader", lambda *_: Shader())

    def camera_z(means, view):
        return ((means @ view[2, :3]) + view[2, 3]).mean()

    def nht(*, means, viewmat, width, height, features, quats, scales, mlp_params, **kwargs):
        assert len(means) == len(features) and features.dtype == torch.float16
        assert not mlp_params.requires_grad and mlp_params.item() == 2.
        z = camera_z(means, viewmat)
        c = torch.stack((z, quats.mean(), scales.mean())).sigmoid()
        return c.expand(height, width, 3), z.new_ones((height, width))

    def depth(*, means, viewmats, Ks, width, height, **kwargs):
        z = camera_z(means, viewmats[0])
        K = Ks[0]
        x = (torch.arange(width)+.5-K[0,2])/K[0,0]
        y = (torch.arange(height)+.5-K[1,2])/K[1,1]
        result = (z * (1+x**2+y[:,None]**2).sqrt())[None,:,:,None]
        return result, torch.ones_like(result), {}
    monkeypatch.setitem(sys.modules, "gsplat.nht", SimpleNamespace(nht_fused_render=nht))
    monkeypatch.setitem(sys.modules, "gsplat.rendering", SimpleNamespace(rasterization=depth))


def test_preserve_continuous_and_metric_frames(tmp_path, gpu_stubs):
    data, path, raw, means, scales = dataset(tmp_path)
    model, _ = mm.read_continuous(path, data)
    active = torch.arange(0, len(means), 2)
    model.attach(active)
    for k in raw:
        assert torch.equal(model.splats()[k], raw[k])
    m, s, q = model.metric()
    torch.testing.assert_close(m, means, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(s, scales)
    # q and -q encode the same rotation. Compare transformed corners.
    identity = torch.tensor([[1.,0.,0.,0.]]).expand_as(q)
    torch.testing.assert_close(pivots(m, s, q), pivots(means, scales, identity))
    positions, _ = model.sites()
    torch.testing.assert_close(positions[8::9], means[active])
    K, pose, h, w = data.camera(2)
    normalized = model.camera(pose)
    x = (means - pose[:3,3]) @ pose[:3,:3]
    y = (raw["means"] - normalized[:3,3]) @ normalized[:3,:3]
    torch.testing.assert_close(x*.3, y)
    rgb, _ = model.rgb(K, pose, w, h)
    z, _ = model.depth(K, pose, w, h)
    assert z.mean().item() == pytest.approx(2., abs=.002)
    (rgb.mean()+z.mean()+positions.mean()).backward()
    for p in (model.spin, model.log_stretch, model.displacement):
        assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    with torch.no_grad():
        model.displacement.fill_(10.)
        model.log_stretch.fill_(10.)
        model.spin.fill_(10.)
    model.constrain()
    assert model.displacement.norm(dim=1).max() <= .02001
    assert model.log_stretch.exp().max() <= 1.25001
    for k, v in model.splats().items():
        assert torch.equal(v[1::2], raw[k][1::2])


def test_full_training_resume_and_export(tmp_path, gpu_stubs):
    pytest.importorskip("open3d")
    data, path, raw, means, _ = dataset(tmp_path)
    run = tmp_path/"milo"
    a = trainer.arguments(["orange4f", "--source", str(data.source), "--output", str(run),
                           "--continuous", str(path), "--pivot-gaussians", "32", "--steps", "6",
                           "--warmup", "2", "--save-every", "4", "--rebuild-every", "4",
                           "--refresh-every", "4", "--refresh-views", "3", "--no-lpips",
                           "--paint-views", "3", "--triangulator", "scipy"])
    trainer.run(a, data)
    def load(file="final.pt"):
        return torch.load(run/file, map_location="cpu", weights_only=True)
    init = load("initial.pt")
    end = load()
    assert end["step"] == 6 and init["step"] == 0
    assert len(end["model"]["field"]) == 9*32
    for k in raw:
        assert torch.equal(end["model"]["base_"+k], raw[k])
    assert end["model"]["displacement"].abs().max() > 0
    assert not torch.equal(init["model"]["field"], end["model"]["field"])
    assert (run/"mesh.ply").stat().st_size > 0
    metrics = json.loads((run/"stats/val_step5.json").read_text())
    assert metrics["views"] == 2 and metrics["num_GS"] == len(means)
    assert metrics["mesh_scan"]["projected_returns"] > 0
    with pytest.raises(FileExistsError):
        trainer.run(a, data)
    (run/"final.pt").unlink()
    a.resume = True
    trainer.run(a, data)
    torch.testing.assert_close(end["model"], load()["model"])
    # After a triangulation failure the fused seed alone is sufficient.
    for name in ("initial.pt","checkpoint.pt","final.pt","training.jsonl"):
        (run/name).unlink()
    initial_model, _, _, step = trainer.setup(a, data)
    assert step == 0
    torch.testing.assert_close(init["model"], initial_model.state_dict())
    # After an atomic checkpoint, resumption is independent of teacher storage.
    path.unlink()
    a.continuous = None
    trainer.run(a, data)
    torch.testing.assert_close(end["model"], load()["model"])
    a.seed += 1
    with pytest.raises(ValueError, match="seed"):
        trainer.run(a, data)
