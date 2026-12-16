"""Run GPU parity without a CUDA device via TRITON_INTERPRET=1."""
import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_render import rasterize


def scene(dtype=torch.float32, device="cpu"):
    def tensor(x):
        return torch.tensor(x, dtype=dtype, device=device)
    centers = tensor([[.13, -.03, 2.3], [-.04, .01, 1.6], [.33, -.16, 2.6]])
    u = tensor([[.32, .0, .08], [.19, .0, -.04], [-.23, .0, .04]])
    v = tensor([[.0, .24, .0], [.0, .21, .0], [.0, .32, .0]])
    features = torch.randn((3, 3, 8), dtype=dtype, generator=torch.Generator().manual_seed(9)).to(device)
    opacity = tensor([.64, .48, .75])
    K = tensor([[14., 0., 5.5], [0., 15., 4.5], [0., 0., 1.]])
    return [x.requires_grad_() for x in (centers, u, v, features, opacity)], K


def test_occlusion_and_features():
    args, K = scene()
    # Inputs list the far disk first. At the principal point the near one
    # contributes 0.25 and the far one contributes 0.75 * 0.5.
    c, u, v, f, a = [x[:2].detach() for x in args]
    c[:, :2] = 0.
    u[:, 2] = 0.
    a[:] = torch.tensor([.5, .25])
    f[0] = 0.
    f[1] = torch.pi / 2
    h, alpha, z, normals = rasterize(c, u, v, f, a, K, 11, 9)
    assert alpha[4, 5].item() == pytest.approx(.625)
    assert z[4, 5].item() == pytest.approx(2.3 * .375 + 1.6 * .25)
    torch.testing.assert_close(h[4, 5, :8], torch.full((8,), .25))
    torch.testing.assert_close(h[4, 5, 8:], torch.full((8,), .375))
    torch.testing.assert_close(normals[4, 5], torch.tensor([0., 0., -.625]))


def test_ray_plane_depth_and_local_phase():
    args, K = scene()
    c, u, v, f, a = [x[:1].detach() for x in args]
    c[:] = torch.tensor([0., 0., 2.])
    u[:] = torch.tensor([.2, 0., .1])
    f[:] = 0.
    f[:, 1] = 1.
    h, alpha, z, _ = rasterize(c, u, v, f, a, K, 11, 9)
    # Right of the principal point, x / z = 1 / fx.
    s = 2. / (14. * .2 - .1)
    assert (z[4, 6] / alpha[4, 6]).item() == pytest.approx(2. + .1*s)
    assert (h[4, 6, 0] / alpha[4, 6]).item() == pytest.approx(torch.sin(torch.tensor(s)).item())


def test_reference_gradients():
    args, K = scene(torch.float64)
    K[:2, 2] = 1.4
    assert torch.autograd.gradcheck(
        lambda *params: rasterize(*params, K, 3, 3, backend="torch"), args, fast_mode=True)


def test_empty_and_behind_camera():
    args, K = scene()
    for count in (0, 3):
        c, *rest = (x[:count] for x in args)
        outputs = rasterize(-c, *rest, K, 11, 9)
        assert all(x.count_nonzero() == 0 for x in outputs)
        assert all(x.count_nonzero() == 0 for x in torch.autograd.grad(sum(x.sum() for x in outputs), args))


@pytest.mark.skipif(not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("count", [0, 3])
def test_kernel_forward_and_backward(count):
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    args, K = scene(device=device)
    cropped = [x[:count] for x in args]
    ref = rasterize(*cropped, K, 11, 9, backend="torch")
    out = rasterize(*cropped, K, 11, 9, backend="triton")
    torch.testing.assert_close(out, ref, atol=2e-6, rtol=1e-5)
    weights = [torch.randn(o.shape, generator=torch.Generator().manual_seed(i)).to(device)
               for i, o in enumerate(ref)]
    expected = torch.autograd.grad(ref, args, grad_outputs=weights)
    actual = torch.autograd.grad(out, args, grad_outputs=weights)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=2e-4)


def test_eye_plane_bin_budget():
    from nht_disk_render import _geometry, _tiles
    c = torch.tensor([[0., 0., .01], [1., 0., .01]])
    u = torch.tensor([[.04, .0, .02]]).expand_as(c)
    v = torch.tensor([[.0, .05, .0]]).expand_as(c)
    K = torch.tensor([[1600., 0., 1024.], [0., 1600., 768.], [0., 0., 1.]])
    offsets, keys = _tiles(_geometry(c, u, v, K), K, 2048, 1536)
    assert offsets[-1] == len(keys) and 0 < len(keys) <= 256
    # The second disk also crosses the eye plane but misses the whole frustum.
    assert torch.all((keys & 0xffffffff) == 0)


@pytest.mark.skipif(not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or TRITON_INTERPRET=1")
def test_merged_tile_order_and_near_crossings():
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    inputs, K = scene(device=device)
    with torch.no_grad():
        centers, u, v, _, _ = inputs
        centers[:, :2] = 0.
        centers[:, 2] = 1.
        # The middle disk spans both grid levels' spatial extent and crosses
        # the eye plane. Equal Z for all three exercises the stable tie break.
        u[1] = u.new_tensor([.8, .0, .32])
        v[1] = v.new_tensor([.0, .8, .0])
        u[0] *= .2
        u[2] *= .2
        v[0] *= .2
        v[2] *= .2
        K[:2, 2] = 19.5
    ref = rasterize(*inputs, K, 39, 39, backend="torch")
    out = rasterize(*inputs, K, 39, 39, backend="triton")
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    weights = [torch.randn(o.shape, generator=torch.Generator().manual_seed(i)).to(device)
               for i, o in enumerate(ref)]
    expected = torch.autograd.grad(ref, inputs, grad_outputs=weights)
    actual = torch.autograd.grad(out, inputs, grad_outputs=weights)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=3e-4)
