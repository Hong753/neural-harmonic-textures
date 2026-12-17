"""Exact and sampled OMeGa geometry penalties on synthetic open and closed meshes."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from omega_regularize import MeshTerms


def test_open_plane_and_reused_topology():
    # Reverse alternate faces. Normals should still agree across all spokes.
    v = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                      [-1., 0., 0.], [0., -1., 0.]], dtype=torch.float64) * .04
    f = torch.tensor([[0, 1, 2], [3, 2, 0], [0, 3, 4], [1, 4, 0]], dtype=torch.int32)
    terms = MeshTerms(f, len(v))
    assert terms.interior.tolist() == [0]
    assert len(terms.hinges) == 4
    assert tuple(x.item() for x in terms(v)) == (0., 0.)
    v[0, 2] = .02
    v.requires_grad_()
    lap, normal = terms(v)
    assert lap.item() == pytest.approx(.02)
    assert normal.item() == pytest.approx(1 / 3)
    (lap + normal).backward()
    assert v.grad[0, 2] > 0
    torch.testing.assert_close(v.grad.sum(0), torch.zeros_like(v[0]))
    assert torch.autograd.gradcheck(terms, (v,))


def test_fold_is_penalized_even_with_inconsistent_winding():
    v = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [.2, .8, 0.]])
    for face in ([1, 0, 3], [0, 1, 3]):
        terms = MeshTerms(torch.tensor([[0, 1, 2], face]), len(v))
        assert terms(v)[1].item() == pytest.approx(2.)
        v[3, 1] *= -1
        assert terms(v)[1].item() == pytest.approx(0.)
        v[3, 1] *= -1


def test_sampled_closed_regular_tetrahedron_and_isolated_vertex():
    v = torch.tensor([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.],
                      [10., 10., 10.]], requires_grad=True)
    f = torch.tensor([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    terms = MeshTerms(f, len(v))
    assert terms.interior.tolist() == [0, 1, 2, 3]
    assert len(terms.hinges) == 6
    for n in (1, 2, 65536):
        lap, normal = terms(v, samples=n)
        assert lap.item() == pytest.approx(4 / 3**.5)
        assert normal.item() == pytest.approx(4 / 3)
        (lap + normal).backward()
    assert torch.isfinite(v.grad).all()
    assert v.grad[-1].count_nonzero() == 0


@pytest.mark.parametrize("faces", [
    [], [[0, 0, 1]], [[0, 1, 2], [2, 1, 0]], [[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    [[0, 1, 2], [1, 0, 3]],
])
def test_unsupported_or_degenerate_hinges_return_differentiable_zero(faces):
    v = torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.],
                      [0., 1., 0.], [-1., 0., 1.]], requires_grad=True)
    terms = MeshTerms(torch.tensor(faces, dtype=torch.int64).reshape(-1, 3), len(v))
    total = sum(terms(v))
    assert total.item() == 0.
    total.backward()
    assert v.grad.count_nonzero() == 0
