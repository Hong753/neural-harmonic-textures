"""MILo shape, differentiability, watertightness and topology refresh checks."""
from itertools import permutations
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import milo_surface as ms


def test_pivots_geometry():
    center = torch.tensor([[2., 1., .5], [-3., 4., -6.]], dtype=torch.double)
    scales = torch.tensor([[1., 2., 3.], [2., 3., 5.]], dtype=torch.double)
    quat = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 1.]], dtype=torch.double)
    xyz, r = ms.pivots(center, scales, quat, factor=2.)
    assert xyz.shape == (18, 3) and r.shape == (18,)
    torch.testing.assert_close(xyz[8::9], center)
    torch.testing.assert_close(r, (6*scales.max(dim=1).values).repeat_interleave(9))
    box = xyz.view(-1, 9, 3)[:, :8] - center[:, None]
    torch.testing.assert_close(box[0].abs(), 6*scales[0].expand(8, 3))
    torch.testing.assert_close(box[1].abs(), 6*scales[1, [1, 0, 2]].expand(8, 3))
    torch.testing.assert_close(box[1, 0], center.new_tensor([18., -12., -30.]))


@pytest.mark.parametrize("code", range(16))
def test_all_cases_and_independence_of_tetrahedron_order(code):
    p = torch.cat((torch.zeros(1, 3), torch.eye(3)))
    f = torch.tensor([-1. if code & (1 << i) else 1. for i in range(4)])
    v, tri = ms.extract(p, torch.arange(4)[None], f)
    assert len(tri) == [0, 1, 2, 1, 0][int((f < 0).sum())]
    if len(tri):
        a, b, c = v[tri].unbind(1)
        assert ((torch.linalg.cross(b-a, c-a) * (f[1:] - f[0])).sum(1) > 0).all()
        assert ((v @ (f[1:] - f[0]) + f[0]).abs() < 1.e-6).all()
    for order in permutations(range(4)):
        alt = ms.extract(p, torch.tensor([order], dtype=torch.int32), f)
        torch.testing.assert_close(alt, (v, tri))


def test_filter_and_weld():
    p = torch.cat((torch.zeros(1, 3), torch.eye(3)))
    f = torch.tensor([-1., 1., 1., 1.])
    cell = torch.arange(4)[None]
    v, tri = ms.extract(p, cell, f, torch.full((4,), .5))
    assert len(tri) == 1 and len(v) == 3
    v, tri = ms.extract(p, cell, f, torch.tensor([.5, .49, .5, .5]))
    assert tri.shape == (0, 3) and v.shape == (0, 3)
    # Two crossings meet at the same pivot. The zero-area half quad is removed.
    v, tri = ms.extract(p, cell, torch.tensor([0., -1., -1., 1.]))
    assert len(tri) == 1 and len(v) == 3
    assert (v == 0).all(-1).sum() == 1


def test_differentiable_geometry():
    center = torch.tensor([[.2, .1, -.1]], dtype=torch.double, requires_grad=True)
    scales = torch.tensor([[.3, .7, .6]], dtype=torch.double, requires_grad=True)
    quat = torch.tensor([[1., -.3, .1, .2]], dtype=torch.double, requires_grad=True)
    sdf = torch.tensor([1., 1., -1., .4, .2, .3, .1, .6, -.5], dtype=torch.double,
                       requires_grad=True)
    topology = ms.prepare(torch.tensor([[0, 1, 2, 8], [2, 8, 1, 7]]), 9)

    def fn(c, s, q, d):
        return ms.extract(ms.pivots(c, s, q)[0], topology, d)[0]

    assert torch.autograd.gradcheck(fn, (center, scales, quat, sdf))
    fn(center, scales, quat, sdf).square().sum().backward()
    for param in (center, scales, quat, sdf):
        assert param.grad.abs().sum() > 0 and param.grad.isfinite().all()


@pytest.mark.parametrize("backend", ["scipy", "tetgenpy"])
def test_closed_sphere_updates(backend, monkeypatch):
    if backend == "tetgenpy":
        pytest.importorskip("tetgenpy")
    gen = torch.Generator().manual_seed(32)
    p = torch.rand(500, 3, generator=gen) * 2 - 1
    cells = ms.triangulate(p, backend=backend)
    assert cells.dtype == torch.int32 and cells.device == p.device
    complete = ms.prepare(cells, len(p))
    monkeypatch.setattr(ms, "_BLOCK", 203)
    topo = ms.prepare(cells, len(p))
    torch.testing.assert_close(complete.cell_edges, topo.cell_edges)
    torch.testing.assert_close(complete.edges, topo.edges)
    counts = []
    for radius in (.4, .65):
        sdf = p.norm(dim=-1) - radius
        v, tri = ms.extract(p, topo, sdf)
        counts.append(len(tri))
        assert len(v) and len(tri)
        edges = torch.cat((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
        edge_keys = (edges[:, 0]*len(v) + edges[:, 1]).sort().values
        opposite = (edges[:, 1]*len(v) + edges[:, 0]).sort().values
        torch.testing.assert_close(edge_keys, opposite)
        assert torch.unique(edge_keys).numel() == len(edges)
        assert len(v) - len(edges)//2 + len(tri) == 2
        a, b, c = v[tri].unbind(1)
        assert (a * torch.linalg.cross(b, c)).sum() > 0
    assert counts[0] != counts[1]


def test_empty_or_invalid():
    p = torch.randn(6, 3)
    v, tri = ms.extract(p, torch.empty((0, 4), dtype=torch.int32), p[:, 0])
    assert v.shape == tri.shape == (0, 3)
    with pytest.raises(ValueError, match="index"):
        ms.prepare(torch.tensor([[0, 1, 2, -1]]), len(p))
    with pytest.raises(ValueError, match="Nonfinite"):
        ms.triangulate(p * torch.nan)
