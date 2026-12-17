"""CPU checks for conforming adaptive edits and optimizer migration."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from omega_model import OmegaModel, transform
from omega_refine import _children, refine


def _model():
    verts = torch.tensor([[0., 0., 1.], [.1, 0., 1.], [.1, .1, 1.], [0., .1, 1.]])
    faces = torch.tensor([[0, 1, 2], [2, 3, 0]])
    shader = torch.nn.Linear(27, 3)
    m = OmegaModel(verts, faces, torch.full_like(verts, .3), shader)
    with torch.no_grad():
        m.opacity.fill_(1.5)
        # Give both faces a known affine texture, identical on the shared edge.
        p, u, v = transform(m.vertices[m.faces], m.shape)
        xyz = torch.stack((p, p + u, p + v), 1)
        m.phases.copy_((xyz[:, :, :1] + 2*xyz[:, :, 1:2]).expand_as(m.phases))
    opt = m.optimizer()
    for group in opt.param_groups:
        for param in group["params"]:
            opt.state[param] = dict(step=torch.tensor(1.), exp_avg=torch.ones_like(param),
                                    exp_avg_sq=torch.full_like(param, 2.))
    return m, opt


def _edit(m, opt, mesh=True, max_faces=20, max_disks=40, scene_scale=1., **stats):
    d = dict(score=torch.tensor([1., 0.]), conflict=torch.zeros(2), support=torch.zeros(2),
             grad=torch.zeros(len(m.owner)), seen=torch.ones(len(m.owner)))
    d.update(stats)
    report = refine(m, opt, d, mesh=mesh, max_faces=max_faces, max_disks=max_disks,
                    scene_scale=scene_scale, prune_mesh=True)
    assert len(m.faces) <= max_faces and len(m.owner) <= max_disks
    assert torch.equal(m.faces.unique(), torch.arange(len(m.vertices)))
    assert torch.equal(m.owner.unique(), torch.arange(len(m.faces)))
    for group in opt.param_groups:
        for param in group["params"]:
            assert opt.state[param]["exp_avg"].shape == param.shape
            assert opt.state[param]["exp_avg_sq"].shape == param.shape
    return report


def _check_texture(m):
    p, u, v = transform(m.vertices[m.faces[m.owner]], m.shape)
    xyz = torch.stack((p, p + u, p + v), 1)
    expected = (xyz[:, :, :1] + 2*xyz[:, :, 1:2]).expand_as(m.phases)
    torch.testing.assert_close(m.phases, expected)


def test_subdivide_and_reseed_on_both_sides():
    m, opt = _model()
    m.mesh_terms = object()
    stats = _edit(m, opt)
    assert stats["split_faces"] == 2 and stats["added_faces"] == 4
    assert len(m.vertices) == 7 and len(m.faces) == 6
    assert m.mesh_terms is None
    assert opt.state[m.vertices]["exp_avg"][:4].eq(1).all()
    assert opt.state[m.vertices]["exp_avg"][4:].eq(0).all()
    assert opt.state[m.phases]["exp_avg"].eq(0).all()
    assert m.opacity.eq(1.5).all()
    _check_texture(m)
    # The original diagonal is gone, both halves have two incident triangles.
    edges = torch.stack((m.faces, m.faces.roll(-1, 1)), -1).reshape(-1, 2).sort(1).values
    mid = int((m.vertices == torch.tensor([.05, .05, 1.])).all(1).nonzero()[0, 0])
    assert not (edges == torch.tensor([0, 2])).all(1).any()
    for i in (0, 2):
        assert (edges == torch.tensor([i, mid])).all(1).sum() == 2
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    opt.step()


@pytest.mark.parametrize("bits", range(1, 8))
def test_all_midpoint_masks_preserve_area_and_winding(bits):
    v = torch.tensor([[0.,0.,0.], [1.,0.,0.], [.3,1.,0.]])
    v = torch.cat([v, .5*(v + v.roll(-1, 0))])
    mids = torch.tensor([[j + 3 if bits & (1 << j) else -1 for j in range(3)]])
    child = _children(torch.tensor([[0,1,2]]), mids, v)[0]
    child = child[child[:, 0] >= 0]
    assert len(child) == 1 + bits.bit_count()
    a, b, c = v[child].unbind(1)
    area = torch.linalg.cross(b-a, c-a)[:, 2]
    assert (area > 0).all()
    torch.testing.assert_close(area.sum(), torch.tensor(1.))


def test_caps_and_no_splitting_without_eligible_edges():
    m, opt = _model()
    assert not any(_edit(m, opt, max_faces=2).values())
    assert not any(_edit(m, opt, max_disks=2).values())
    assert not any(_edit(m, opt, score=torch.zeros(2)).values())
    with torch.no_grad():
        m.vertices.mul_(.05)
    assert not any(_edit(m, opt).values())


@pytest.mark.parametrize("cap", [3, 4, 5, 6])
def test_partial_budget_never_cracks_an_interior_edge(cap):
    m, opt = _model()
    _edit(m, opt, max_faces=cap, max_disks=cap)
    e = torch.stack((m.faces, m.faces.roll(-1, 1)), -1).reshape(-1, 2).sort(1).values
    unique, counts = torch.unique(e, dim=0, return_counts=True)
    assert counts.max() == 2
    boundary = m.vertices[unique[counts == 1], :2]
    assert ((boundary == 0.).all(1) | (boundary == .1).all(1)).any(1).all()
    _check_texture(m)


def test_only_remove_transparent_conflicted_unsupported_faces():
    m, opt = _model()
    bad = torch.tensor([8., 0.])
    zero = torch.zeros(2)
    assert not any(_edit(m, opt, conflict=bad, score=zero).values())
    with torch.no_grad():
        m.opacity.fill_(-8.)
    assert not any(_edit(m, opt, conflict=bad, support=bad, score=zero).values())
    assert not any(_edit(m, opt, conflict=bad * .25, score=zero).values())
    report = _edit(m, opt, conflict=bad, score=zero)
    assert report["removed_faces"] == 1 and len(m.vertices) == 3
    assert len(m.owner) == 1 and m.owner[0] == 0
    assert opt.state[m.phases]["exp_avg"].eq(1).all()


def test_split_duplicate_and_prune():
    m, opt = _model()
    m.mesh_terms = object()
    m.screen = object()
    grow = torch.tensor([.002, .0001])
    report = _edit(m, opt, mesh=False, grad=grow)
    assert report["split_disks"] == 1 and len(m.owner) == 3
    assert m.mesh_terms is not None
    assert m.screen is None
    _check_texture(m)
    torch.testing.assert_close(m.shape[1:, 2:4].sigmoid(), torch.full((2,2), .5/1.6))
    assert opt.state[m.shape]["exp_avg"][0].eq(1).all()
    assert opt.state[m.shape]["exp_avg"][1:].eq(0).all()
    with torch.no_grad():
        m.opacity.fill_(-5.)
    report = _edit(m, opt, mesh=False)
    assert report["pruned_disks"] == 1 and len(m.owner) == 2
    with torch.no_grad():
        m.opacity.zero_()
    report = _edit(m, opt, mesh=False, scene_scale=10., grad=grow)
    assert report["duplicated_disks"] == 1 and len(m.owner) == 3
    torch.testing.assert_close(m.shape[0], m.shape[-1])
    _check_texture(m)
    # Exercise the multi-disk parent path.
    report = _edit(m, opt)
    assert report["seeded_disks"] == 6
    _check_texture(m)
