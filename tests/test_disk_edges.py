"""Conforming mesh repairs, including sparse observations and patch boundaries."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_edges import plan
from nht_disk_model import DiskModel, transform
from nht_disk_refine import Evidence, refine


def square(size=.02):
    v = torch.tensor([[0., 0., 0.], [size, 0., 0.], [0., size, 0.], [size, size, 0.]])
    v[:, 2] += 2.
    f = torch.tensor([[0, 1, 2], [1, 3, 2]])
    model = DiskModel(v, f, torch.full_like(v, .25))
    with torch.no_grad():
        model.shape[:, :3] = torch.tensor([[.2, .7, .1], [.2, .3, .5]]).log()
        model.shape[:, 5:] = torch.tensor([.42, -.25])
    optimizer = model.optimizer()
    evidence = Evidence(model)
    # Only the first face is observed. The second shares its longest edge.
    for _ in range(2):
        evidence.add({"evidence": torch.tensor([7., 0.]), "geometry": torch.tensor([5., 0.])})
    return model, optimizer, evidence


def carriers(model):
    return transform(model.vertices[model.faces[model.owner]], model.shape)


def test_shared_diagonal_reuses_one_vertex_and_transports_disks_and_adam():
    m, opt, ev = square()
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    opt.zero_grad(set_to_none=True)
    initial = m.vertices.detach().clone()
    phases = m.phases.detach().clone()
    old = carriers(m)
    counts = refine(m, opt, ev, 4, 4, repair=True)
    assert counts["split_faces"] == 2 and len(m.faces) == len(m.owner) == 4
    assert len(m.vertices) == 5
    torch.testing.assert_close(m.vertices[4], initial[[1, 2]].mean(0))
    assert ((m.faces == 4).sum(dim=1) == 1).all()
    assert not ((m.faces == 1).any(1) & (m.faces == 2).any(1)).any()
    a, b, c = m.vertices[m.faces].unbind(1)
    assert (torch.linalg.cross(b-a, c-a)[:, 2] > 0).all()
    assert m.owner.bincount().tolist() == [1, 1, 1, 1]
    for expected, actual in zip(old, carriers(m)):
        torch.testing.assert_close(actual[:2], expected, atol=2.e-6, rtol=1.e-6)
    torch.testing.assert_close(m.phases[:2], phases)
    for name, count in (("vertices", 4), ("shape", 0), ("phases", 2), ("opacity", 2)):
        for key in ("exp_avg", "exp_avg_sq"):
            state = opt.state[getattr(m, name)][key]
            assert (state[:count] > 0).all() and not state[count:].any()


@pytest.mark.parametrize("faces,disks,size", [(3, 4, .02), (4, 4, .005)])
def test_never_split_half_an_edge_or_refine_below_resolution(faces, disks, size):
    m, opt, ev = square(size)
    assert not any(refine(m, opt, ev, faces, disks, repair=True).values())
    assert len(m.faces) == 2


def test_weld_patch_boundary_and_drop_collapsed_faces():
    m, opt, ev = square()
    # A third triangle shares the outer edge (1, 3). Another one collapses
    # after both of its first two corners snap to vertex 1.
    v = torch.tensor([[.02, 0., 2.], [.02, .02, 2.], [.04, 0., 2.], [.02, .001, 2.]])
    gaps = (v, torch.tensor([[0, 2, 1], [0, 2, 3]]), torch.ones_like(v), torch.tensor([1, 3, -1, 1]))
    counts = refine(m, opt, ev, 5, 5, repair=True, gaps=gaps)
    assert counts["gap_faces"] == 1 and counts["split_faces"] == 2
    assert len(m.vertices) == 6
    assert m.faces[-1].tolist() == [1, 5, 3]
    assert ((m.faces == 1).any(1) & (m.faces == 3).any(1)).sum() == 2
    assert len(m.faces) == len(m.owner) == 5


def test_defer_an_edge_if_either_incident_face_would_be_split_twice():
    # Neighbors claim different edges of the same unobserved triangle.
    # Pad with untouched faces to test more than one proposal per round.
    xyz = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                        [.5, -.4, 0.], [-.4, .5, 0.]])
    faces = torch.tensor([[0, 1, 2], [0, 3, 1], [0, 2, 4]] + [[1, 2, 3]]*197)
    keep = torch.ones(len(faces), dtype=torch.bool)
    eligible = torch.zeros_like(keep)
    eligible[1:3] = True
    error = torch.zeros(len(faces))
    error[1:3] = torch.tensor([.7, .8])
    ids, old, side, mid = plan(xyz, faces, keep, eligible, error, 12, None)
    assert ids.tolist() == [0, 2]
    assert old.tolist() == [[0, 2]]
    assert mid.tolist() == [0, 0]
