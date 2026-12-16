"""Open-edge welding must never turn a small gap into a folded surface."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_stitch import stitch


def patch():
    v = torch.tensor([[0., 0., 0.], [.02, 0., 0.], [0., -.02, 0.]])
    f = torch.tensor([[0, 1, 2]])
    p = torch.tensor([[0., .003, 0.], [.02, .003, 0.], [0., .02, 0.]])
    return v, f, p


@pytest.mark.parametrize("flip", [True, False])
def test_compatible_open_edges(flip):
    v, f, p = patch()
    ids = stitch(v, f.flip(1) if flip else f, p, f)
    assert ids.dtype == torch.long and ids.tolist() == [0, 1, -1]
    assert not len(stitch(v, f, p[:0], f[:0]))
    assert (stitch(v, f[:0], p, f) == -1).all()


def test_rejects_ambiguous_seams():
    v, f, p = patch()
    for other in (p + torch.tensor([0., 0., .004]), p + .1, p * torch.tensor([1., -1., 1.])):
        assert (stitch(v, f, other, f) == -1).all()
    # A shared edge, even with a perfect match, is already occupied.
    occupied = torch.cat([v, torch.tensor([[.01, .03, 0.]])])
    assert (stitch(occupied, torch.tensor([[0, 1, 2], [1, 0, 3]]), p, f) == -1).all()
    # A second proposal may not grab the same edge.
    merged = stitch(v, f, torch.cat([p, p]), torch.cat([f, f+3]))
    assert (merged >= 0).sum() == 2
    # A degenerate patch after snapping must be rejected.
    p[2] = torch.tensor([.01, .001, 0.])
    assert (stitch(v, f, p, f) == -1).all()
