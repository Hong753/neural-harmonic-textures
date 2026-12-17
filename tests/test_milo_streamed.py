"""Parity tests for surface-only MILo edge indexing."""
from itertools import permutations
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import milo_surface as ms


def _eval(fn, p, cells, sdf, radii=None):
    p = p.detach().requires_grad_()
    sdf = sdf.detach().requires_grad_()
    xyz, tri = fn(p, cells, sdf, radii)
    # Different loss weights make a permutation in the welded rows visible.
    w = torch.linspace(.1, 1., len(xyz), dtype=p.dtype, device=p.device)
    grad = torch.autograd.grad((xyz.square().sum(1) * w).sum(), (p, sdf))
    return xyz.detach(), tri, *grad


def test_cases_and_winding(monkeypatch):
    p = torch.cat([torch.zeros(1, 3), torch.eye(3)])
    cells = torch.tensor(list(permutations(range(4))))
    topo = ms.prepare(cells, len(p))
    monkeypatch.setattr(ms, "_BLOCK", 3)
    for case in range(16):
        sdf = torch.tensor([-1. if case & (1 << i) else 1. for i in range(4)])
        ref = _eval(ms.extract, p, topo, sdf)
        actual = _eval(ms.extract_streamed, p, cells, sdf)
        torch.testing.assert_close(actual, ref)


def test_zero_weld_and_edge_filter(monkeypatch):
    p = torch.cat([torch.zeros(1, 3), torch.eye(3), -torch.eye(3)])
    cells = torch.tensor([[0, 1, 2, 3], [0, 4, 5, 6], [0, 1, 2, 6]], dtype=torch.int32)
    sdf = torch.tensor([0., -1., -1., 1., -1., -1., 1.])
    topo = ms.prepare(cells, len(p))
    monkeypatch.setattr(ms, "_BLOCK", 1)
    for radii in (None, torch.tensor([.7, .1, 1., 1., 1., 1., 1.]), torch.full((7,), .01)):
        ref = _eval(ms.extract, p, topo, sdf, radii)
        xyz, tri, *grad = result = _eval(ms.extract_streamed, p, cells, sdf, radii)
        torch.testing.assert_close(result, ref)
        if len(tri):
            assert (xyz == 0).all(1).sum().item() == 1
            assert int(tri.max()) == len(xyz)-1
        else:
            assert xyz.shape == (0, 3)
        assert all(g.isfinite().all() for g in grad)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_streamed_sphere(monkeypatch, dtype):
    gen = torch.Generator().manual_seed(71)
    p = torch.rand(600, 3, generator=gen, dtype=torch.double) * 2 - 1
    cells = ms.triangulate(p, backend="scipy").to(dtype)
    topo = ms.prepare(cells, len(p))
    monkeypatch.setattr(ms, "_BLOCK", 79)
    with monkeypatch.context() as m:
        m.setattr(ms, "prepare", lambda *x: pytest.fail("unexpected full topology"))
        for radius in (.3, .66):
            sdf = p.norm(dim=1) - radius
            for r in (None, torch.rand(600, generator=gen, dtype=p.dtype) * .35):
                ref = _eval(ms.extract, p, topo, sdf, r)
                result = _eval(ms.extract_streamed, p, cells, sdf, r)
                torch.testing.assert_close(result, ref)
                xyz, tri = result[:2]
                if r is None:
                    edges = torch.cat([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
                    keys = edges[:, 0]*len(xyz)+edges[:, 1]
                    rev = edges[:, 1]*len(xyz)+edges[:, 0]
                    torch.testing.assert_close(keys.sort().values, rev.sort().values)
                    assert len(xyz) - len(keys)//2 + len(tri) == 2


def test_sorted_merge_peak_and_skew(monkeypatch):
    block = 128
    monkeypatch.setattr(ms, "_BLOCK", block)
    gen = torch.Generator().manual_seed(123)
    # Force keys shared across every block, with a few extreme outliers.
    local = [torch.cat([torch.arange(150), torch.randint(150, 350, (150,), generator=gen),
                        torch.tensor([4**25+i])]).unique() for i in range(32)]
    indices = torch.stack([torch.randint(len(x), (block, 4), generator=gen, dtype=torch.int32)
                           for x in local]).flatten(end_dim=1)
    mapped = torch.cat([x[rows] for x, rows in zip(local, indices.split(block))])
    expected = torch.unique(torch.cat(local))
    unique = torch.unique

    def bounded(x, **kwargs):
        assert len(x) <= 4*block
        return unique(x, **kwargs)

    monkeypatch.setattr(torch, "unique", bounded)
    keys = ms._merge_crossings(local, indices)
    torch.testing.assert_close(keys, expected)
    torch.testing.assert_close(keys[indices], mapped)


def test_empty_and_invalid():
    p = torch.randn(4, 3)
    cells = torch.empty((0, 4), dtype=torch.int32)
    v, f, dp, df = _eval(ms.extract_streamed, p, cells, p[:, 0])
    assert f.shape == v.shape == (0, 3)
    assert not dp.any() and not df.any()
    with pytest.raises(ValueError, match="out of range"):
        ms.extract_streamed(p, torch.tensor([[0, 1, 2, 4]]), p[:, 0])
    with pytest.raises(ValueError, match="integer"):
        ms.extract_streamed(p, cells.float(), p[:, 0])
    with pytest.raises(ValueError, match="pivots"):
        ms.extract_streamed(p, cells, p[:, 0], p[:2, 0])
