"""Synthetic pivot sampling on centered LiDAR and Gaussian geometry."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import milo_sampling as sampling


class Scene:
    def __init__(self, scan, with_normals=True):
        self.xyz = scan
        self.normals = torch.zeros_like(scan).half()
        if with_normals:
            self.normals[:, 2] = -1
        self.train = [1, 2]
        self.requested = []

    def scan(self):
        return self.xyz, self.normals

    def camera(self, index):
        assert index in self.train
        self.requested.append(index)
        return torch.tensor([[80., 0., 32.], [0., 80., 24.], [0., 0., 1.]]), torch.eye(4), 48, 64


def arrays(xyz):
    return (xyz, torch.tensor([[.03, .02, .002]]).repeat(len(xyz), 1),
            torch.tensor([[1., 0., 0., 0.]]).repeat(len(xyz), 1), torch.ones(len(xyz)))


def test_visibility_occlusion_and_held_out():
    # Both are exact scanner matches but only the nearer one is visible.
    xyz = torch.tensor([[0., 0., 2.5], [0., 0., 2.]])
    scene = Scene(xyz)
    scene.train = [i for i in range(100) if i % 8]
    result = sampling.select(*arrays(xyz), scene, 1)
    assert result.tolist() == [1]
    assert len(set(scene.requested)) == 32


def test_alignment_visibility_and_distance():
    scan = torch.tensor([[0., 0., 2.]])
    scene = Scene(scan)
    xyz, scales, quats, opacity = arrays(scan.repeat(4, 1))
    xyz[0, 2] -= .35  # Translucent foreground return without LiDAR support.
    quats[1] = torch.tensor([1., 1., 0., 0.])  # Incorrect tangent direction.
    opacity[2] = .1
    opacity[3] = .9
    assert sampling.select(xyz, scales, quats, opacity, scene, 1).item() == 3
    scene.normals *= -1
    quats *= -1
    assert sampling.select(xyz, scales, quats, opacity, scene, 1).item() == 3


def test_sparse_tabletop_kept_alongside_dense_wall():
    wall = torch.zeros(500, 3)
    wall[:, 0] = torch.linspace(-.45, .45, len(wall))
    wall[:, 2] = 3.
    table = torch.tensor([[-.15, .25, 2.], [.15, .25, 2.]])
    xyz = torch.cat((wall, table))
    scene = Scene(xyz, with_normals=False)
    xyz, scales, quats, opacity = arrays(xyz)
    opacity[-2:] = .06
    result = sampling.select(xyz, scales, quats, opacity, scene, 16)
    assert result[-2:].tolist() == [500, 501]
    assert len(result) == len(result.unique()) == 16


def test_deterministic_chunking_and_no_side_effects(monkeypatch):
    xyz = torch.rand((1024, 3), generator=torch.Generator().manual_seed(17))
    xyz[:, 2] += 2.
    scene = Scene(xyz[:400])
    inputs = arrays(xyz)
    copies = [p.clone() for p in inputs]
    for p in inputs:
        p.requires_grad_()
    rng = torch.get_rng_state()
    selected = sampling.select(*inputs, scene, 141)
    monkeypatch.setattr(sampling, "_CHUNK", 75)
    repeated = sampling.select(*inputs, scene, 141)
    alternate = sampling.select(*inputs, scene, 141, seed=51)
    assert selected.dtype == torch.long and selected.device == xyz.device
    assert torch.equal(selected, repeated)
    assert not torch.equal(selected, alternate)
    assert len(selected) == len(selected.unique()) == 141
    assert (selected[1:] > selected[:-1]).all()
    assert torch.equal(rng, torch.get_rng_state())
    for p, q in zip(inputs, copies):
        assert torch.equal(p, q) and p.grad is None


def test_zero_opacity_and_no_matches():
    xyz, scales, quats, alpha = arrays(torch.tensor([[0., 0., 2.], [.1, 0., 2.], [.2, 0., 2.]]))
    scene = Scene(torch.full((1, 3), 123.))
    alpha[1] = 0.
    assert sampling.select(xyz, scales, quats, alpha, scene, 99).tolist() == [0, 2]
    assert sampling.select(xyz, scales, quats, alpha, scene, 1).item() in (0, 2)
    with pytest.raises(ValueError):
        sampling.select(xyz, scales, quats, alpha*0., scene, 1)
    with pytest.raises(ValueError):
        sampling.select(xyz, scales, quats, alpha, scene, 0)
    with pytest.raises(ValueError):
        sampling.select(xyz, scales, quats, alpha*2., scene, 1)


def test_real_loader(tmp_path):
    from test_omega_lidar import capture
    from omega_lidar import LidarData
    data = LidarData(*capture(tmp_path), "cpu")
    xyz, _ = data.scan()
    ids = sampling.select(*arrays(xyz), data, 64)
    assert len(ids.unique()) == 64
