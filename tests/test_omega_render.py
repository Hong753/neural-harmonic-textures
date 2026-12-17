"""Harmonic disk rendering for 12-channel OMeGa-NHT phase fields."""

import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_render import rasterize


def _case(device="cpu", count=3, dtype=torch.float32):
    def tensor(x):
        return torch.tensor(x, dtype=dtype, device=device)
    c = tensor([[.03, -.02, 1.7], [-.04, .07, 1.3], [.05, .12, 2.1]])
    u = tensor([[.1, .0, .03], [.21, .0, -.04], [.13, .04, .0]])
    v = tensor([[.0, .14, .0], [.0, .16, .0], [-.04, .13, .04]])
    # Include non-contiguous phase rows and an odd image size to detect
    # accidental reads or writes in any of the four padded Triton lanes.
    f = torch.randn((3, 3, 15), generator=torch.Generator().manual_seed(29),
                    dtype=dtype).to(device)[..., :12]
    a = tensor([.53, .67, .12])
    K = tensor([[14., 0., 6.5], [0., 15., 4.5], [0., 0., 1.]])
    return [x[:count].requires_grad_() for x in (c, u, v, f, a)], K


def test_phase_blocks_and_auxiliary_offsets():
    args, K = _case(count=1)
    c, u, v, f, a = [x.detach() for x in args]
    c[0, :2] = 0.
    harmonics, alpha, depth, normal = rasterize(c, u, v, f, a, K, 13, 9)
    assert harmonics.shape == (9, 13, 24)
    torch.testing.assert_close(harmonics[4, 6, :12], f[0, 0].sin() * a[0])
    torch.testing.assert_close(harmonics[4, 6, 12:], f[0, 0].cos() * a[0])
    torch.testing.assert_close(alpha[4, 6], a[0])
    torch.testing.assert_close(depth[4, 6], c[0, 2] * a[0])
    torch.testing.assert_close(normal[4, 6].norm(), a[0])
    with pytest.raises(ValueError, match="Nx3x12"):
        rasterize(c, u, v, f[..., :11], a, K, 13, 9)


def test_reference_gradients():
    args, K = _case(dtype=torch.float64)
    K[:2, 2] = 1.5
    assert torch.autograd.gradcheck(
        lambda *params: rasterize(*params, K, 3, 3, backend="torch"), args, fast_mode=True)


@pytest.mark.skipif(not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("count", [0, 3])
def test_kernel_matches_reference(count):
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    args, K = _case(device, count)
    ref = rasterize(*args, K, 13, 9, backend="torch")
    out = rasterize(*args, K, 13, 9, backend="triton")
    torch.testing.assert_close(out, ref, atol=2e-6, rtol=1e-5)
    weights = [torch.randn(o.shape, generator=torch.Generator().manual_seed(i)).to(device)
               for i, o in enumerate(ref)]
    expected = torch.autograd.grad(ref, args, grad_outputs=weights)
    actual = torch.autograd.grad(out, args, grad_outputs=weights)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=2e-4)
    if count:
        assert all(torch.isfinite(g).all() and g.count_nonzero() for g in actual)
        assert (actual[3].abs().sum((0, 1)) > 0).all()
