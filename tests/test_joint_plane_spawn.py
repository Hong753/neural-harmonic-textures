"""Structural birth checks use the actual JointModel and Adam population resize."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_init import make_optimizers
from joint_model import JointModel
import joint_plane_spawn as spawn


def _target(h, w):
    weight = torch.ones(h, w)
    normal = torch.tensor([0., 0., -1.]).expand(h, w, 3).clone()
    return dict(normal=normal, depth=weight*2., weight=weight,
                class_id=weight.int()*2, plane_id=weight.int()*7,
                wm_normal=normal.clone(), wm_weight=weight.clone())


def test_deficit_requires_normal_consensus_and_missing_gaussian_coverage():
    target = _target(9, 17)
    ref = target["depth"]
    empty, solid = torch.zeros_like(ref), torch.ones_like(ref)
    # A mesh gap without missing Gaussian coverage is handled by MILo separately.
    assert not spawn._deficit(target, empty, ref, solid, empty).any()
    assert spawn._deficit(target, empty, ref+1., solid, empty)[3, 3] > 0
    assert spawn._deficit(target, empty, empty, empty, ref)[3, 3] > 0
    for sensor in ("lidar", "mesh_z", "z"):
        args = dict(lidar=empty, z=empty, mesh_z=empty)
        args[sensor] = ref-.5
        assert not spawn._deficit(target, **args, alpha=empty).any()
    target["wm_normal"][3, 2] = torch.tensor([1., 0., 0.])
    target["wm_normal"][3, 7] *= -1
    target["wm_weight"][3, 3] = 0
    target["weight"][3, 5] = 0
    target["plane_id"][:, 9:] = 8
    target["class_id"][3, 12] = 4
    target["depth"][3, 15] = float("nan")
    score = spawn._deficit(target, empty, empty, empty)
    assert score[3].nonzero().flatten().tolist() == [1, 10]
    assert score[6, 1:-1].count_nonzero() == 13


def _setup():
    # Camera looks down world -Y, with a nonzero origin. The floor is at y=1.
    pose = torch.tensor([[1., 0., 0., 1.], [0., 0., -1., 3.],
                         [0., 1., 0., 0.], [0., 0., 0., 1.]])
    K = torch.tensor([[200., 0., 5.5], [0., 200., 5.5], [0., 0., 1.]])
    xyz = torch.tensor([[1., 1., 0.]])
    data = SimpleNamespace(train=[1, 2], scan=lambda: (xyz, None),
                           camera=lambda i: (K, pose, 11, 11))
    target = _target(11, 11)
    # Two sparse holes, one already has an opaque center at the exact site.
    target["wm_weight"].zero_()
    target["wm_weight"][5, [5, 8]] = 1.
    layout = SimpleNamespace(targets=lambda i, frame: target)
    frame = dict(rotation=torch.eye(3).tolist(), inverse_quat=[1., 0., 0., 0.],
                 scale=.25, shift=[.5, .7, 1.])
    base = dict(means=xyz*.25 + torch.tensor(frame["shift"]), scales=torch.full((1, 3), -4.),
                quats=torch.tensor([[1., 0., 0., 0.]]), opacities=torch.zeros(1),
                features=torch.full((1, 48), .735))
    model = JointModel(base, torch.nn.Linear(2, 1), {}, frame)
    opts, _ = make_optimizers(model.gaussians, model.shader, 1.)
    for key, p in model.gaussians.items():
        opt = opts[key]
        opt.param_groups[0]["lr"] = 0.
        p.grad = torch.ones_like(p)
        opt.step()
        opt.zero_grad(set_to_none=True)
    model.depth = lambda K, pose, w, h: (torch.zeros(h, w), torch.zeros(h, w))
    return SimpleNamespace(model=model, opts=opts), data, layout


@pytest.mark.parametrize("attached", [False, True])
def test_metric_xyz_harmonic_transfer_and_adam_survive_deduplication(monkeypatch, attached):
    run, data, layout = _setup()
    m = run.model
    mesh_calls, renders = [], []
    if attached:
        m.attach(torch.tensor([0]))
        before = m.sites()[0].detach().clone()
        m.mesh = lambda: (mesh_calls.append(1), None)
        monkeypatch.setattr(spawn, "render_surface",
                            lambda a, b, K, pose, w, h: (torch.zeros(h, w), renders.append(1)))
    original = {k: p.detach().clone() for k, p in m.gaussians.items()}
    rows, stats, planes = spawn.spawn(run, data, layout, [1, 2], 10, seed=3)
    assert stats == json.loads(json.dumps(stats))
    assert stats["too_close"] == 2 and stats["born"] == 1 and stats["proposed"] == 4
    assert stats["by_class"] == {"wall": 0, "floor": 1, "ceiling": 0}
    assert rows.tolist() == [1] and rows.dtype == torch.long
    assert len(mesh_calls) == int(attached) and len(renders) == 2*int(attached)
    if attached:
        torch.testing.assert_close(m.sites()[0], before)
    torch.testing.assert_close(planes, torch.tensor([[1.03, 1., 0., 0., 1., 0.]]))
    xyz, scales, quats = m.metric()
    torch.testing.assert_close(xyz[rows], planes[:, :3])
    torch.testing.assert_close(scales[1], torch.tensor([.02, .02, .003]), atol=5.e-6, rtol=.001)
    torch.testing.assert_close(quats[1], torch.tensor([.5**.5, -.5**.5, 0., 0.]))
    torch.testing.assert_close(m.base_features[1], original["features"][0])
    for k, p in m.gaussians.items():
        torch.testing.assert_close(p[:1], original[k])
        opt = run.opts[k]
        assert opt.param_groups[0]["params"][0] is p
        for key in ("exp_avg", "exp_avg_sq"):
            assert opt.state[p][key][0].gt(0).all() and not opt.state[p][key][1].any()
    rows, stats, planes = spawn.spawn(run, data, layout, [1, 2], 10, seed=3)
    assert not len(rows) and planes.shape == (0, 6) and stats["too_close"] == 4


def test_training_only_and_memory_skip(monkeypatch):
    run, data, layout = _setup()
    with pytest.raises(ValueError, match="training-only"):
        spawn.spawn(run, data, layout, [0], 10, seed=0)
    monkeypatch.setattr(spawn, "_room", lambda *args: False)
    before = run.model.base_means
    rows, stats, planes = spawn.spawn(run, data, layout, [1], 10, seed=0)
    assert before is run.model.base_means and not len(rows) and planes.shape == (0, 6)
    assert "memory" in stats["skipped"] and stats["born"] == 0


def test_staggered_sampling_is_bounded_and_reproducible():
    def probe(seed):
        return spawn._sample(torch.ones(90, 180), 512, np.random.default_rng(seed))[0]
    assert np.array_equal(probe(3), probe(3)) and not np.array_equal(probe(3), probe(4))
    assert len(np.unique(probe(3))) == 512


def test_downscaled_skew_and_class_counts():
    run, data, layout = _setup()
    K = torch.tensor([[1000., 100., 768.], [0., 1000., 32.], [0., 0., 1.]])
    data.camera = lambda i: (K, torch.eye(4), 64, 1536)

    def targets(i, frame):
        assert frame["lidar"].shape == (32, 768)
        torch.testing.assert_close(frame["K"][:2], K[:2]/2)
        t = _target(32, 768)
        t["wm_weight"].zero_()
        for k, u in enumerate((100, 384, 600), 1):
            t["class_id"][:, u-5:u+5] = k
            t["wm_weight"][20, u] = 1.
        return t

    layout.targets = targets
    _, stats, planes = spawn.spawn(run, data, layout, [1], 3, seed=0)
    assert stats["by_class"] == {"wall": 1, "floor": 1, "ceiling": 1}
    points = planes[:, :3] @ K.T
    uv = points[:, :2]/points[:, 2:]
    torch.testing.assert_close(uv[:, 0].sort().values, torch.tensor([201., 769., 1201.]))
    torch.testing.assert_close(uv[:, 1], torch.full((3,), 41.))
