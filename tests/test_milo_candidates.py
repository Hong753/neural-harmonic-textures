"""Adaptive MILo selection with projected scans and real CPU mesh first hits."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import milo_candidates as mc


class Data:
    def __init__(self, points):
        self.points = points
        self.normals = torch.zeros_like(points)
        self.normals[:, 2] = 1
        self.train = [i for i in range(80) if i % 8]
        self.val = list(range(0, 80, 8))
        self.requested = []
        self.K = torch.tensor([[24., 0., 16.5], [0., 24., 12.5], [0., 0., 1.]])

    def scan(self):
        return self.points, self.normals

    def camera(self, i):
        assert i in self.train
        self.requested.append(i)
        pose = torch.eye(4)
        pose[0, 3] = .002 * (i % 5)
        return self.K, pose, 24, 32


class Model:
    def __init__(self, xyz, selected=(), alpha=0.):
        self.selected = torch.tensor(selected, dtype=torch.long)
        self.xyz = xyz
        self.count = len(xyz)
        self.base_opacities = torch.ones(len(xyz))
        self.alpha = alpha
        self.calls = 0

    def metric(self):
        return self.xyz, torch.full_like(self.xyz, .01), None

    def mesh(self):
        self.calls += 1
        assert not torch.is_grad_enabled()
        return (torch.tensor([[-2., -2., 2.], [2., -2., 2.], [0., 2., 2.]]),
                torch.tensor([[0, 1, 2]]))

    def splats(self):
        return self.xyz

    def depth(self, K, pose, w, h, raw):
        assert raw is self.xyz and max(w, h) <= 800
        return torch.ones(h, w), torch.full((h, w), self.alpha)


def test_gap_skips_background_and_previous_owners():
    # A wall rendered behind the tabletop must not conceal the foreground gap.
    xyz = torch.tensor([[0., 0., 1.], [0., 0., 2.], [.25, 0., 1.], [.06, 0., 1.]])
    model, data = Model(xyz, [2]), Data(xyz)
    model.base_opacities[3] = -20
    selected = mc.choose(model, data, limit=10, views=5, seed=10)
    assert selected.tolist() == [0]
    assert model.selected.tolist() == [2] and model.calls == 1
    assert len(set(data.requested)) == 5
    assert data.requested == mc._cameras(data, 5, 10)
    assert data.requested != mc._cameras(data, 5, 11)
    assert mc._cameras(data, 0, 10) == data.train
    data.train.append(8)
    with pytest.raises(ValueError):
        mc.choose(model, data, 1, 4, 10)


def test_flat_surface_skipped_and_tilt_or_depth_error_selected():
    xyz = torch.tensor([[0., 0., 2.], [-.25, 0., 2.]])
    model, data = Model(xyz), Data(xyz)
    assert not len(mc.choose(model, data, 2, 8, 4))
    data.normals[1] = torch.tensor([.8, 0., .6])
    assert mc.choose(model, data, 2, 8, 4).tolist() == [1]
    xyz[0, 2] = 1.97
    assert mc.choose(model, data, 2, 8, 4).tolist() == [0, 1]


def test_sparse_scan_fallback_requires_repeated_opaque_hits():
    xyz = torch.tensor([[0., 0., 1.], [0., 0., 2.]])
    data = Data(torch.tensor([[0., 0., -1.]]))
    model = Model(xyz, alpha=.75)
    assert not len(mc.choose(model, data, 1, 4, 0))
    model.alpha = .95
    assert not len(mc.choose(model, data, 1, 1, 0))
    assert mc.choose(model, data, 2, 2, 0).tolist() == [0]
    # A sparse measurement behind a nearer opaque layer gets no vote.
    data = Data(xyz[1:])
    assert not len(mc.choose(model, data, 2, 3, 0))


def test_discontinuity_focuses_near_side_and_filters_occlusion():
    # x coordinates project onto consecutive pixels. The far side is hidden.
    xyz = torch.tensor([[0., 0., 2.], [.125, 0., 3.]])
    model, data = Model(xyz), Data(xyz)
    assert not len(mc.choose(model, data, 2, 3, 0))
    depth = torch.tensor([[2., 3.]])
    normal = torch.tensor([[[0., 0., -1.], [0., 0., -1.]]])
    evidence = mc._evidence((depth, normal, torch.zeros_like(depth)),
                            (depth, torch.ones_like(depth)), depth, normal)
    assert evidence[0, 2] > 0 and evidence[1, 2] == 0


def test_bounded_stratified_growth_and_chunk_parity(monkeypatch):
    # One low-opacity gap away from the dense cluster should survive.
    xyz = torch.zeros(100, 3)
    xyz[:, 2] = 1.
    xyz[:, 0] = torch.linspace(-.1, -.097, len(xyz))
    xyz[-1, 0] = .35
    data, model = Data(xyz), Model(xyz)
    model.base_opacities[-1] = -2.
    selected = mc.choose(model, data, 6, 4, 21)
    assert len(selected.unique()) == len(selected) == 6
    assert selected[-1] == 99
    monkeypatch.setattr(mc, "_CHUNK", 11)
    assert torch.equal(selected, mc.choose(model, data, 6, 4, 21))
    assert torch.equal(data.K.diag(), torch.tensor([24., 24., 1.]))


def test_measured_gap_first_and_votes_must_repeat():
    xyz = torch.tensor([[0., 0., 1.], [.25, 0., 1.]])
    model, data = Model(xyz, alpha=.95), Data(xyz[1:])
    assert mc.choose(model, data, 1, 3, 4).tolist() == [1]
    # Only one of the training poses faces the supported candidates.
    original = data.camera
    def away(i):
        k, pose, h, w = original(i)
        if i != 1:
            pose[0, 0] = pose[2, 2] = -1.
        return k, pose, h, w
    data.train = [1, 2, 3]
    data.camera = away
    assert not len(mc.choose(model, data, 2, 0, 4))
