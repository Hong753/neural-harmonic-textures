"""CPU checks for scratch NHT setup without tiny-cuda-nn or a checkpoint."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import joint_init
from milo_model import MiloModel
from nht_population import resize_population
from omega_lidar import LidarData
from test_omega_lidar import capture


def test_full_scan_and_camera_roundtrip(tmp_path):
    data = LidarData(*capture(tmp_path), "cpu")
    xyz = data.scan()[0].clone()
    raw, config, frame, scene_scale = joint_init.initialize(data, 73)
    assert config == dict(feature_dim=48, enable_view_encoding=True, view_encoding_type="sh",
                          mlp_hidden_dim=128, mlp_num_layers=3, sh_degree=3, sh_scale=3.,
                          fourier_num_freqs=4, primitive_type="3dgs", center_ray_encoding=False,
                          auxiliary_output_dim=0)
    n = len(xyz)
    assert {k: tuple(x.shape) for k, x in raw.items()} == dict(
        means=(n, 3), scales=(n, 3), quats=(n, 4), opacities=(n,), features=(n, 48))
    for x in raw.values():
        assert x.is_contiguous() and x.dtype == torch.float32 and torch.isfinite(x).all()
        assert not x.requires_grad
    assert torch.all(raw["opacities"].sigmoid() == .5)
    assert raw["features"].abs().max() <= math.pi / 2
    assert raw["features"].std() > .85
    # Held-out cameras lie 100 m away, training views within 9 cm of the median.
    assert frame["scale"] == pytest.approx(1. / .06)
    assert scene_scale == pytest.approx(.099 / .06)
    model = MiloModel(raw, nn.Linear(1, 1), config, frame)
    means, sigma, quat = model.metric()
    torch.testing.assert_close(means, xyz)
    torch.testing.assert_close(quat.norm(dim=-1), torch.ones(n))
    ref = torch.cdist(xyz.double(), xyz.double()).topk(4, largest=False).values[:, 1:]
    rms = ref.square().mean(1).sqrt().float()
    torch.testing.assert_close(sigma, .1 * rms[:, None].expand(-1, 3))
    for i in data.train + data.val:
        pose = data.camera(i)[1]
        p = model.camera(pose)
        camera_space = (xyz - pose[:3, 3]) @ pose[:3, :3]
        torch.testing.assert_close((raw["means"] - p[:3, 3]) @ p[:3, :3],
                                   model.unit * camera_space)
    raw["means"].zero_()
    torch.testing.assert_close(data.scan()[0], xyz)


def test_seed_and_coincident_returns(tmp_path):
    data = LidarData(*capture(tmp_path), "cpu")
    xyz = data.scan()[0]
    xyz[:4] = xyz[0].clone()
    a = joint_init.initialize(data, 42)[0]
    b = joint_init.initialize(data, 42)[0]
    c = joint_init.initialize(data, 43)[0]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert all(not torch.equal(a[k], c[k]) for k in ("features", "quats"))
    assert len(a["means"]) == len(xyz) and torch.isfinite(a["scales"]).all()
    xyz.zero_()
    with pytest.raises(ValueError, match="coincident"):
        joint_init.initialize(data, 42)


def test_adam_rates_and_population_replacement(tmp_path):
    data = LidarData(*capture(tmp_path), "cpu")
    raw, _, _, scale = joint_init.initialize(data, 42)
    splats = nn.ParameterDict(raw)
    shader = nn.Linear(48, 3)
    opts, decoder = joint_init.make_optimizers(splats, shader, scale)
    rates = dict(means=1.6e-4 * scale / 50, features=.015, opacities=.05, quats=.001,
                 scales=.005, shader=.00068)
    for name, opt in {**opts, "shader": decoder}.items():
        group, = opt.param_groups
        assert group["name"] == name and group["lr"] == group["initial_lr"]
        assert group["lr"] == pytest.approx(rates[name])
        for p in group["params"]:
            p.grad = torch.ones_like(p)
        opt.step()
    # The first topology update must carry learned moments through pruning
    # and initialize fresh moments only for new rows.
    keep = torch.ones(len(raw["means"]), dtype=torch.bool)
    keep[0] = False
    resize_population(SimpleNamespace(splats=splats, optimizers=opts), keep, torch.tensor([1]))
    for name, p in splats.items():
        group, = opts[name].param_groups
        assert group["params"][0] is p
        assert group["initial_lr"] == pytest.approx(rates[name])
        moments = opts[name].state[p]["exp_avg_sq"]
        assert (moments[:-1] > 0).all() and not moments[-1].any()
