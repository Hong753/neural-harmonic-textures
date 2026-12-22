"""LiDAR zero-level and normal constraints on small analytic tetrahedra."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import joint_lidar_cells as lc


def fixture():
    # All measurements are centered at z=0 with +Z toward free space.
    # Cells 0 and 1 have BOTH sites on an edge. Cell 2 has only the
    # positive site, and still contains the measurement in its interior.
    xyz = torch.tensor([[.01, 0., 0.], [0., .01, 0.], [-.01, 0., 0.],
                        [.011, -.01, -.005], [-.011, -.01, -.005], [0., .01, -.005],
                        [0., 0., .005], [0., 0., -.005]])
    cells = torch.tensor([[0, 1, 6, 7], [7, 6, 1, 2], [6, 4, 3, 5]], dtype=torch.int32)
    pair = torch.tensor([[0., 0., 0., 0., 0., 1., .005, .03]])
    radii = torch.full((len(xyz),), .03)
    model = SimpleNamespace(cells=cells, field=torch.zeros(6), lidar_pairs=pair,
                            sites=lambda: (xyz, radii))
    return model, xyz, radii


@pytest.mark.parametrize("cell", [0, 1, 2])
def test_hit_value_and_signed_orientation(cell):
    model, xyz, radii = fixture()
    model.cells = model.cells[cell:cell+1]
    links = lc.build(model)
    assert links.tolist() == [[0, 0]] and links.dtype == torch.int32
    xyz.requires_grad_()
    # The analytic affine field vanishes at the hit and points upward.
    plane = xyz[:, 2].detach() * 50.
    zero, angle, n = lc.loss(model, links, 0, xyz, plane, radii)
    assert n == 1 and zero < 1.e-6 and angle < 1.e-6
    # Invert the sign. The normal must receive the maximum penalty.
    assert lc.loss(model, links, 0, xyz, -plane, radii)[1].item() == pytest.approx(2.)
    # A 45 degree tilt and nonzero offset have known residuals.
    field = (plane + 50.*xyz[:, 0].detach() + .2).requires_grad_()
    zero, angle, n = lc.loss(model, links, 0, xyz, field, radii)
    assert zero.item() == pytest.approx(.2-.05/2)
    assert angle.item() == pytest.approx(1.-2**-.5)
    (zero + angle).backward()
    assert field.grad.abs().sum() > 0 and field.grad.isfinite().all()
    assert xyz.grad is None


def test_links_are_bounded_and_rotate_across_cell_blocks(monkeypatch):
    model, xyz, radii = fixture()
    model.cells = model.cells.repeat(9, 1)
    expected = lc.build(model)
    assert expected.tolist() == [[0, 0], [0, 26]]
    monkeypatch.setattr(lc, "_CHUNK", 1)
    monkeypatch.setattr(lc, "_BATCH", 1)
    assert torch.equal(lc.build(model, xyz, radii), expected)
    field = torch.zeros(len(xyz))
    field[6] = .2
    # Perturb one of the three lower sites used only by cell 26.
    field[5] = .2
    values = [lc.loss(model, expected, step, xyz, field, radii) for step in range(3)]
    assert all(n == 1 for _, _, n in values)
    assert values[0][0] < values[1][0] and values[2][0] == values[0][0]


@pytest.mark.parametrize("invalid", ["outside", "sliver", "unsupported", "oversized"])
def test_invalidated_links_keep_backward_finite(invalid):
    model, xyz, radii = fixture()
    model.cells = model.cells[2:]
    links = lc.build(model)
    assert len(links) == 1
    if invalid == "outside":
        xyz[3:6, 0] += .02
    elif invalid == "sliver":
        xyz[5] = xyz[3] + 1.e-7
    elif invalid == "unsupported":
        radii[3:5] = .001
    else:
        model.lidar_pairs[0, 7] = .008
    assert not len(lc.build(model))
    field = torch.ones(len(xyz), requires_grad=True)
    for subset in (links, links[:0]):
        zero, angle, n = lc.loss(model, subset, 0, xyz, field, radii)
        assert n == 0 and zero == 0 and angle == 0
        (zero + angle).backward()
        assert not field.grad.any()


def test_unobserved_no_links_and_flat_fields():
    model, xyz, radii = fixture()
    links = lc.build(model)
    field = torch.full((len(xyz),), .3, requires_grad=True)
    zero, angle, n = lc.loss(model, links, 0, xyz, field, radii)
    assert n == 2 and angle == 0 and zero > 0
    (zero+angle).backward()
    assert field.grad.isfinite().all()
    model.cells = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    assert lc.build(model).shape == (0, 2)
    model.lidar_pairs = None
    assert lc.build(model).shape == (0, 2)


def test_two_interleaved_lidar_pairs_touch_the_same_tet():
    model, xyz, radii = fixture()
    other = model.lidar_pairs.clone()
    other[0, 0] = .01
    model.lidar_pairs = torch.cat((model.lidar_pairs, other))
    xyz = torch.cat((xyz, xyz[6:8]+torch.tensor([.01, 0., 0.])))
    radii = torch.full((len(xyz),), .03)
    model.cells = torch.tensor([[8, 1, 9, 6], [7, 8, 6, 1]], dtype=torch.int32)
    links = lc.build(model, xyz, radii)
    assert links.tolist() == [[0, 1], [1, 0]]
    zero, angle, n = lc.loss(model, links, 0, xyz, 50.*xyz[:, 2], radii)
    assert n == 2 and zero < 1.e-6 and angle < 1.e-6


def test_tetgen_recovers_plane_and_corrects_displaced_field():
    pytest.importorskip("tetgenpy")
    import joint_lidar_pairs as jp
    import milo_surface

    x = torch.linspace(-.04, .04, 10)
    points = torch.cartesian_prod(x, x)
    rows = torch.zeros(len(points), 8)
    rows[:, :2] = points
    rows[:, 5:] = torch.tensor([1., .003, .018])
    xyz, r = jp.sites(rows)
    cells = milo_surface.triangulate(xyz, "tetgenpy")
    model = SimpleNamespace(cells=cells, field=torch.zeros(0), lidar_pairs=rows)
    links = lc.build(model, xyz, r)
    assert len(links[:, 0].unique()) == len(rows)
    shift = torch.full((len(rows),), .1, requires_grad=True)
    sdf = jp.signed(rows, shift, .02)
    zero, angle, n = lc.loss(model, links, 0, xyz, sdf, r)
    assert n >= len(rows) and zero > 0 and angle < 1.e-6
    (zero + angle).backward()
    assert (shift.grad > 0).all()
