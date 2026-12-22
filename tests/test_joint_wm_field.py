"""Validate hole coverage and sensor precedence with live MILo pivot boxes."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_model import JointModel
from joint_wm_field import prioritize, register, supplement
import milo_fusion
import milo_growth


def fixture(n=30):
    # Non-identity normalization: anchors are always in centered metric space.
    xyz = torch.zeros(n, 3)
    xyz[:, 0] = torch.arange(n) * .15
    xyz[:, 2] = 2.
    frame = dict(shift=[.1, .3, -.2], rotation=torch.eye(3).tolist(),
                 scale=.2, inverse_quat=[1., 0., 0., 0.])
    base = dict(means=xyz*.2+torch.tensor(frame["shift"]),
                scales=(.2*torch.tensor([[.010, .010, .002]])).log().repeat(n, 1),
                quats=torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1),
                features=torch.zeros(n, 48), opacities=torch.zeros(n))
    model = JointModel(base, torch.nn.Linear(1, 1), {}, frame)
    planes = torch.cat((xyz, torch.tensor([[0., 0., -1.]]).repeat(n, 1)), 1)
    return model, planes


def test_append_and_restore():
    model, planes = fixture(24)
    register(model, torch.arange(20, 24), planes[20:])
    with pytest.raises(ValueError, match="suffix"):
        register(model, torch.arange(20, 24), planes[20:])
    # Simulate a second append. No need to resize the other tensors here.
    bigger, more = fixture()
    model.gaussians = bigger.gaussians
    register(model, torch.arange(24, 30), more[24:])
    torch.testing.assert_close(model.plane_anchors, more[20:])
    register(bigger, torch.arange(20, 30), model.plane_anchors)
    assert bigger._plane_start == 20
    assert "plane_anchors" not in bigger.state_dict()
    bad, planes = fixture()
    with pytest.raises(ValueError, match="suffix"):
        register(bad, torch.tensor([29, 28]), planes[-2:])
    with pytest.raises(ValueError, match="unit normals"):
        register(bad, torch.tensor([29]), planes[-1:]*0.)


@torch.no_grad()
def test_quota_and_live_filter():
    model, planes = fixture()
    original = torch.arange(10)
    assert torch.equal(prioritize(model, original, 10, initial=True), original)
    register(model, torch.arange(20, 30), planes[20:])
    picks = prioritize(model, original, 10, initial=True)
    assert len(picks.unique()) == 10 and (picks >= 20).sum() == 2
    assert picks[0] == 0 and picks[7] == 9
    model.attach(torch.arange(20, 25))
    model.base_opacities[25] = -15.
    model.base_means[26, 2] += .02*model.unit
    model.base_means[27, 1] += .06*model.unit
    model.base_scales[28] = 0.
    assert prioritize(model, original[:0], 9).tolist() == [29]
    assert prioritize(model, original[:1], 1).tolist() == [29]
    # A conventional candidate may itself have been spawned.
    overlap = torch.tensor([0, 5, 8, 29])
    assert prioritize(model, overlap, 4).tolist() == [0, 5, 8, 29]
    assert not len(prioritize(model, original, 0))


@torch.no_grad()
def test_signed_fill_on_unseen_sites_only():
    model, planes = fixture()
    register(model, torch.arange(20, 30), planes[20:])
    rows = torch.tensor([23, 3, 25, 29])
    sites = model.candidate_sites(rows, 1.)
    target, weight = torch.full((36,), -1.), torch.zeros(36)
    target[8], weight[8] = .05, .8          # measured near the plane
    target[26], weight[26] = 1., .9         # free space where the wall would be
    target[35] = .025                      # disagreement, not a missing value
    values, conf = supplement(model, SimpleNamespace(scene_scale=5.), rows, sites, target, weight)
    assert values[8] == .05 and conf[8] == .8
    assert torch.all(conf[:8] == .1)
    torch.testing.assert_close(values[:8], (2. - sites[0][:8, 2])/.03)
    assert (values[:8] > 0).sum() == (values[:8] < 0).sum() == 4
    assert not conf[9:26].any()
    assert values[26] == 1. and conf[26] == .9
    assert values[35] == .025 and not conf[35]


@torch.no_grad()
def test_no_extrapolation_outside_verified_patch():
    model, planes = fixture()
    register(model, torch.arange(20, 30), planes[20:])
    model.base_means[21, 0] += .06*model.unit
    model.base_means[22, 2] += .01*model.unit  # whole pivot box behind plane
    model.base_scales[23, 0] = 0.             # oversize box
    rows = torch.tensor([21, 22, 23])
    sites = model.candidate_sites(rows, 1.)
    values, conf = supplement(model, SimpleNamespace(scene_scale=5.), rows, sites,
                              torch.full((27,), -1.), torch.zeros(27))
    assert not conf.any() and (values == -1.).all()


def test_mesh_can_grow_into_an_unobserved_plane_gap(monkeypatch):
    model, planes = fixture()
    model.attach(torch.arange(10))
    register(model, torch.arange(20, 30), planes[20:])
    data = SimpleNamespace(scene_scale=5.)
    args = SimpleNamespace(seed=1, grow_count=6, max_pivot_gaussians=20,
                           growth_views=1, fusion_views=1)
    # No conventional candidates and no depth fusion at the new positions.
    monkeypatch.setattr(milo_growth, "choose", lambda *_: torch.empty(0, dtype=torch.long))
    monkeypatch.setattr(milo_fusion, "fuse",
                        lambda xyz, *_, **kw: (xyz.new_full((len(xyz),), -1.), xyz.new_zeros(len(xyz))))
    added = milo_growth.grow(model, model.field_optimizer(), data, args, 57000)
    assert added == 2 and (model.selected[-2:] >= 20).all()
    values = model.sdf()[-18:].reshape(2, 9)
    assert (values.min(1).values < 0.).all() and (values.max(1).values > 0.).all()
    # A partial refresh missing this room cannot override previous measurements.
    with torch.no_grad():
        model.target[-1] = .9
        model.confidence[-1] = .8
    partial = torch.full_like(model.target, -1.), torch.zeros_like(model.confidence)
    partial[1][0] = 1.
    monkeypatch.setattr(milo_fusion, "fuse", lambda *args, **kw: partial)
    model.fuse(data, views=1)
    assert model.target[-1] == .9 and model.confidence[-1] == .8


@torch.no_grad()
def test_distant_floor_disks_retain_local_field_support():
    from joint_wm_field import site_factors
    model, planes = fixture()
    register(model, torch.arange(20, 30), planes[20:])
    model.base_scales[28, :2] = torch.tensor(.048 * model.unit).log()
    rows = torch.tensor([3, 28])
    factors = site_factors(model, rows, 2.)
    sites = model.candidate_sites(rows, factors)
    assert factors[0, 0] == 2.
    assert sites[1][-1].item() == pytest.approx(.09)
    _, weights = supplement(model, SimpleNamespace(scene_scale=5.), rows, sites,
                            torch.full((18,), -1.), torch.zeros(18))
    assert not weights[:9].any() and weights[9:].gt(0).all()
