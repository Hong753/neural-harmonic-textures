"""Check the projected NHT phases, opacity and gradients independently of CUDA gsplat."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nht_appearance_render as ar


def test_local_phase_projection_with_flat_rotated_splat():
    # A quarter turn about Z in local coordinates and another about Y in the view.
    q = torch.tensor([[.5**.5, 0., 0., .5**.5]])
    R = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    view = torch.eye(4)
    view[:3, :3] = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    K = torch.tensor([[50., 0., 9.], [0., 47., 8.], [0., 0., 1.]])
    uv, z = torch.tensor([[10., 6.]]), torch.tensor([2.])
    scales = torch.tensor([[.12, 1.e-11, .4]])
    J = torch.tensor([[25., 0., -.5], [0., 23.5, 1.]])
    A = J @ view[:3, :3] @ R @ scales[0].diag()
    C = A @ A.T + torch.eye(2) * .3
    conics = C.inverse().flatten()[[0, 1, 3]][None]
    features = torch.randn(1, 48, requires_grad=True)
    plane = ar._phase_plane(features, q, scales, uv, z, conics, view, K, 18, 16)[0]
    delta = torch.tensor([.6, -.75])
    local = A.T @ torch.linalg.solve(C, delta)
    # Solve for the four weights using the tetrahedron vertices directly.
    vertices = torch.tensor([[6**.5, -2**.5, -1., 1.], [-6**.5, -2**.5, -1., 1.],
                             [0., 2*2**.5, -1., 1.], [0., 0., 3., 1.]])
    weights = torch.linalg.solve(vertices.T, torch.cat((local, torch.ones(1))))
    expected = weights @ features.reshape(4, 12)
    actual = plane[0] + delta @ plane[1:]
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(features.grad.view(4, 12), weights[:, None].expand(-1, 12))


def test_ewa_bins_use_native_backward_and_eye_relative_rays(monkeypatch):
    pose = torch.eye(4)
    pose[:3, 3] = torch.tensor([5., 6., -7.])
    pose[:3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    K = torch.eye(3)
    g = dict(means=torch.tensor([[5., 6., -5.]]), scales=torch.full((1, 3), .4),
             quats=torch.tensor([[1., 0., 0., 0.]]), opacities=torch.tensor([.6]))
    features, params = torch.ones(1, 48, requires_grad=True), torch.ones(3, requires_grad=True)
    ids = torch.tensor([0], dtype=torch.int32)
    offsets = torch.tensor([[[0]]], dtype=torch.int32)

    def project(**kwargs):
        torch.testing.assert_close(kwargs["viewmats"][0], pose.inverse())
        assert all(kwargs[k] is t for k, t in g.items())
        assert kwargs["packed"] is False and not kwargs["calc_compensations"]
        return torch.ones(1, 1, 2), torch.zeros(1, 1, 2), torch.ones(1, 1), torch.ones(1, 1, 3), None

    def apply(x, q, s, f, o, p, view, intrinsics, w, h, tile, off, idx, *args):
        assert (w, h, tile, *args) == (16, 16, 16, 3., False, 128, 3, 16384.)
        assert q is g["quats"] and s is g["scales"] and o is g["opacities"]
        assert off is offsets and idx is ids
        torch.testing.assert_close(x, torch.tensor([[0., 0., 2.]]))
        torch.testing.assert_close(view[:3, :3], pose[:3, :3].T)
        assert not view[:3, 3].any()
        return f.mean() * p, o

    monkeypatch.setitem(sys.modules, "gsplat.cuda._wrapper", SimpleNamespace(
        fully_fused_projection=project, isect_tiles=lambda *a, **k: (None, ids, ids),
        isect_offset_encode=lambda *a: offsets))
    monkeypatch.setitem(sys.modules, "gsplat.nht._fused_train", SimpleNamespace(
        DEFAULT_LOSS_SCALE=16384., _NHTFusedRasterize=SimpleNamespace(apply=apply)))
    rgb, _ = ar.render(g, features, SimpleNamespace(ray_dir_scale=3.), params, pose, K, 16, 16, "ewa-bins")
    rgb.sum().backward()
    assert features.grad.abs().min() > 0 and params.grad.abs().min() > 0
    torch.testing.assert_close(g["means"], torch.tensor([[5., 6., -5.]]))


def test_thin_splats_and_aa_are_handled_by_footprints_only(monkeypatch):
    g = dict(scales=torch.tensor([[.1, .1, 1.e-10], [.1, .1, .2], [.1, .2, .3]]),
             opacities=torch.tensor([.8, .9, .4]))
    def project(**kw):
        # Middle row is outside the frustum, with undefined projected data.
        radii = torch.tensor([[[3, 3], [0, 0], [2, 2]]], dtype=torch.int32)
        uv = torch.tensor([[[1., 2.], [torch.nan, torch.nan], [5., 4.]]])
        comp = torch.tensor([[.5, torch.nan, .75]]) if kw["calc_compensations"] else None
        return radii, uv, torch.ones(1, 3), torch.ones(1, 3, 3), comp

    def tiles(uv, radii, *args, conics, opacities, **kwargs):
        if conics is None:
            assert radii[0, :, 0].tolist() == [0, 0, 2]
        else:
            assert torch.isfinite(uv).all() and radii[0, :, 0].tolist() == [3, 2]
            torch.testing.assert_close(opacities, torch.tensor([[.4, .3]]))
        return None, None, torch.arange(1)

    monkeypatch.setitem(sys.modules, "gsplat.cuda._wrapper", SimpleNamespace(
        fully_fused_projection=project, isect_tiles=tiles, isect_offset_encode=lambda *a: torch.zeros(1)))
    args = (g, torch.eye(4), torch.eye(3), 16, 16, 8)
    assert ar._project(*args, False, compact=False)[2] is None
    assert ar._project(*args, True, compact=True)[2].tolist() == [0, 2]
    assert g["scales"][0, 2] < 1.e-9


@pytest.mark.skipif(not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("count", [0, 4])
def test_ewa_matches_dense_blending_and_gradients(count):
    from nht_appearance_ewa import composite
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    w, h = 13, 9
    fp = torch.tensor([[5.5, 5.5, .04, -.002, .03, .995], [5.5, 5.5, .11, .01, .15, .995],
                       [8.1, 3., .55, .03, .25, .78], [9., 7., .05, -.005, .28, .48]], device=device)[:count]
    planes = torch.randn(count, 3, 12, generator=torch.Generator().manual_seed(6)).to(device).requires_grad_()
    offsets = torch.arange(4, device=device, dtype=torch.int32).view(1, 2, 2)*count
    ids = torch.arange(count, device=device, dtype=torch.int32).repeat(4)
    features, alpha = composite(fp, planes, offsets, ids, w, h, 8)
    y, x = torch.meshgrid(torch.arange(h, device=device)+.5, torch.arange(w, device=device)+.5, indexing="ij")
    trans, active = torch.ones_like(x), torch.ones_like(x, dtype=torch.bool)
    expected = torch.zeros_like(features) + planes.sum()*0.
    for row, p in zip(fp, planes):
        dx, dy = x-row[0], y-row[1]
        sigma = .5*(row[2]*dx.square() + row[4]*dy.square()) + row[3]*dx*dy
        a = (row[5] * (-sigma).exp()).clamp_max(.99)
        a = torch.where(a >= 1./255., a, 0.)
        active &= trans * (1-a) > 1.e-4
        a = torch.where(active, a, 0.)
        phase = p[0] + dx[..., None]*p[1] + dy[..., None]*p[2]
        expected = expected + (a*trans)[..., None]*torch.cat((phase.sin(), phase.cos()), -1)
        trans = trans * (1-a)
    torch.testing.assert_close(features, expected, atol=3.e-6, rtol=1.e-5)
    torch.testing.assert_close(alpha, 1-trans, atol=2.e-6, rtol=1.e-5)
    grad = torch.randn_like(features)
    actual = torch.autograd.grad(features, planes, grad)[0]
    torch.testing.assert_close(actual, torch.autograd.grad(expected, planes, grad)[0], atol=1.e-4, rtol=2.e-4)
