"""Synthetic calibrated scenes for joint MILo losses and their gradients."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from milo_losses import WEIGHTS, loss_terms


def sample():
    h, w = 13, 17
    z = torch.full((h, w), 2.)
    n = torch.zeros(h, w, 3)
    n[..., 2] = -1.
    photo = torch.zeros_like(n)
    frame = dict(K=torch.tensor([[40., 0., 8.5], [0., 40., 6.5], [0., 0., 1.]]),
                 rgb=photo, lidar=z.clone(), normal=n.clone())
    return dict(rgb=photo.clone().requires_grad_(), gs_depth=z.clone().requires_grad_(),
                alpha=torch.ones_like(z), frame=frame,
                surface=(z.requires_grad_(), n.requires_grad_(), torch.ones_like(z, dtype=torch.long)),
                sdf=torch.zeros(18, requires_grad=True), target=torch.zeros(18),
                confidence=torch.zeros(18))


def test_coincident_surface_and_photometry():
    batch = sample()
    terms = loss_terms(**batch)
    assert terms.keys() == set(WEIGHTS) | {"total"}
    assert all(term.ndim == 0 and term.abs() < 1e-6 for term in terms.values())
    batch["rgb"] = torch.full_like(batch["rgb"], .4, requires_grad=True)
    terms = loss_terms(**batch)
    terms["total"].backward()
    assert terms["total"] == terms["rgb"] and batch["rgb"].grad.abs().sum() > 0


def test_mesh_to_gs_and_gs_to_mesh_gradients():
    batch = sample()
    batch["frame"]["lidar"].zero_()
    g = batch["gs_depth"]
    m, n, _ = batch["surface"]
    with torch.no_grad():
        g.add_(.05)
        n[..., 0], n[..., 2] = .6, -.8
    terms = loss_terms(**batch)
    assert terms["depth"].item() == pytest.approx(torch.log1p(torch.tensor(.05)).item(), abs=1e-6)
    assert terms["normal"].item() == pytest.approx(.2)
    dg, dm = torch.autograd.grad(terms["depth"], (g, m), retain_graph=True)
    assert (dg > 0).all()
    torch.testing.assert_close(dg, -dm)
    dg, dn = torch.autograd.grad(terms["normal"], (g, n))
    assert dg.abs().sum() > 0 and dn.abs().sum() > 0


def test_scan_targets_do_not_drag_an_occluded_wall():
    batch = sample()
    g = batch["gs_depth"]
    m, n, _ = batch["surface"]
    with torch.no_grad():
        m.fill_(6.)
        g.add_(.02)
        batch["frame"]["normal"][..., 0] = .6
        batch["frame"]["normal"][..., 2] = -.8
    terms = loss_terms(**batch)
    assert terms["depth"] == terms["normal"] == 0
    assert terms["lidar_depth"] > 0 and terms["lidar_normal"] > 0
    terms["total"].backward()
    assert g.grad.abs().sum() > 0 and not m.grad.any() and not n.grad.any()


def test_lidar_updates_mesh_without_opaque_gaussians():
    batch = sample()
    m, n, _ = batch["surface"]
    with torch.no_grad():
        m.sub_(.02)
        n[..., 0], n[..., 2] = -.6, -.8
        batch["alpha"].fill_(.05)
    terms = loss_terms(**batch)
    assert terms["depth"] == terms["normal"] == 0
    terms["total"].backward()
    assert (m.grad < 0).all() and n.grad.abs().sum() > 0 and not batch["gs_depth"].grad.any()


def test_stencil_does_not_cross_depth_discontinuity():
    batch = sample()
    with torch.no_grad():
        batch["gs_depth"][:, :6] = 1.
        batch["surface"][0][:, :6] = 1.
        batch["frame"]["lidar"][:, :6] = 1.
    terms = loss_terms(**batch)
    assert terms["normal"] == 0 and terms["lidar_normal"] == 0


def test_missing_data_has_no_effect_or_nan_gradients():
    batch = sample()
    m, n, ids = batch["surface"]
    with torch.no_grad():
        m.fill_(float("inf"))
        n.fill_(float("nan"))
        ids.fill_(-1)
        batch["gs_depth"].fill_(float("nan"))
        batch["frame"]["lidar"].fill_(float("nan"))
        batch["frame"]["normal"].fill_(float("nan"))
        batch["target"].fill_(float("nan"))
    terms = loss_terms(**batch)
    assert all(torch.isfinite(x) and x.abs() < 1e-6 for x in terms.values())
    terms["total"].backward()
    for x in (m, n, batch["gs_depth"], batch["sdf"]):
        assert not x.grad.any()


def test_only_supported_centers_receive_erosion_and_free_space_wins():
    batch = sample()
    s, ref, conf = (batch[k] for k in ("sdf", "target", "confidence"))
    with torch.no_grad():
        s.fill_(.1)
        ref[[2, 8]] = -.2
        ref[[4, 17]] = .2
        conf[[2, 4, 8, 17]] = 1.
    terms = loss_terms(**batch)
    for key, expected in (("erosion", [8]), ("interior", [2, 8]), ("free_space", [4, 17]),
                          ("anchor", [2, 4, 8, 17])):
        grad, = torch.autograd.grad(terms[key], s, retain_graph=True)
        assert grad.nonzero().flatten().tolist() == expected
    terms["total"].backward()
    assert s.grad[2] > 0 and s.grad[8] > 0 and s.grad[4] < 0 and s.grad[17] < 0
    batch["confidence"].zero_()
    assert loss_terms(**batch)["erosion"] == 0


def test_rejects_mismatched_geometry_and_fields():
    batch = sample()
    with pytest.raises(ValueError, match="calibrated"):
        loss_terms(**dict(batch, alpha=batch["alpha"][:-1]))
    with pytest.raises(ValueError, match="nine"):
        loss_terms(**dict(batch, sdf=batch["sdf"][:-1]))
