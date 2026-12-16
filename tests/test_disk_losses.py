"""Depth residuals and refinement signals for mesh-bound NHT."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_losses import loss_terms, ssim
from nht_disk_surface import render_surface


def scene(h=13, w=15):
    K = torch.tensor([[15., 0., w / 2.], [0., 15., h / 2.], [0., 0., 1.]])
    z = torch.full((h, w), 2.)
    n = torch.zeros(h, w, 3)
    n[..., 2] = -1
    lidar = torch.zeros_like(z)
    lidar[::3, ::3] = 2.
    return dict(rgb=torch.full_like(n, .5), K=K, lidar=lidar, depth=z, normal=n,
                plane=torch.ones_like(z, dtype=torch.long))


def test_gradients_reach_mesh_and_appearance():
    frame = scene()
    z, n = frame["depth"], frame["normal"]
    vertices = torch.tensor([[-2., -2., 2.02], [4., -2., 2.04], [-2., 4., 2.04]], requires_grad=True)
    faces = torch.tensor([[0, 1, 2]])
    mesh = render_surface(vertices, faces, frame["K"], torch.eye(4), 15, 13)
    rgb = (frame["rgb"] + .15).requires_grad_()
    alpha = torch.full_like(z, .7, requires_grad=True)
    disk_z = (z + .01).requires_grad_()
    disk_normal = (n + torch.tensor([.06, 0., .002])).requires_grad_()
    losses, stats = loss_terms(frame, rgb, alpha, disk_z, disk_normal, *mesh, 1)
    assert set(losses) == {"rgb", "lidar", "depth", "normal", "planar", "consistency", "coverage"}
    assert all(0 < value < 1 for value in losses.values())
    for key in ("lidar", "depth", "normal", "planar"):
        grad, = torch.autograd.grad(losses[key], vertices, retain_graph=True)
        assert grad.isfinite().all() and grad.abs().sum() > 0
        if key in ("lidar", "depth"):
            assert grad[:, 2].sum() > 0
    sum(losses.values()).backward()
    for parameter in (vertices, rgb, alpha, disk_z, disk_normal):
        assert parameter.grad.isfinite().all() and parameter.grad.norm() > 0
    assert alpha.grad.sum() < 0
    assert all(value.shape == (1,) and not value.requires_grad for value in stats.values())


def test_conflicts_are_one_sided_and_background_is_excluded():
    frame = scene(1, 7)
    frame["lidar"].zero_()
    frame["lidar"][0, 3] = 1.  # overrides farther joint depth
    frame["depth"][0, 4] = 0.
    frame["normal"][0, 4] = 0.
    z = torch.tensor([[1., 3., 2., 1., 2., 0., 0.]])
    ids = torch.tensor([[0, 1, 2, 3, 4, -1, -1]])
    n = frame["normal"]
    losses, stats = loss_terms(frame, frame["rgb"] + .25, torch.ones_like(z), z, n, z, n, ids, 6)
    assert stats["hits"].tolist() == [1, 1, 1, 1, 1, 0]
    assert stats["evidence"].tolist() == [1, 1, 1, 1, 0, 0]
    assert stats["texture"].tolist() == [.25, .25, .25, .25, .25, 0.]
    assert stats["geometry"].tolist() == [1, 1, 0, 0, 0, 0]
    assert stats["conflict"].tolist() == [1, 0, 0, 0, 0, 0]
    assert losses["lidar"] == losses["planar"] == losses["normal"] == 0.


@pytest.mark.parametrize("empty", [True, False])
def test_no_mesh_or_no_supervision(empty):
    frame = scene()
    z = torch.ones_like(frame["depth"], requires_grad=True)
    n = frame["normal"].clone()
    ids = torch.zeros_like(frame["plane"])
    if empty:
        ids.fill_(-1)
    else:
        for key in ("depth", "normal", "lidar"):
            frame[key].zero_()
    losses, stats = loss_terms(frame, frame["rgb"], z, z, n, z, n, ids, int(not empty))
    assert all(value.abs() < 1.e-6 for value in losses.values())
    assert all(value.sum() == 0 for key, value in stats.items() if key != "hits")
    sum(losses.values()).backward()
    assert z.grad.isfinite().all()
    assert ssim(frame["rgb"], frame["rgb"]) == pytest.approx(1., abs=1.e-6)
