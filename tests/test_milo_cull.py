"""Reference and render checks for pre-marching tetrahedron culling."""
import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import milo_cull as cull
from milo_surface import extract, triangulate
from nht_disk_surface import render_surface


def camera():
    pose = torch.tensor([[0., 0., 1., 1.], [0., 1., 0., 2.],
                         [-1., 0., 0., 3.], [0., 0., 0., 1.]])
    K = torch.tensor([[30., 15., 11.], [0., 26., 8.], [0., 0., 1.]])
    return K, pose, 24, 16


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_frustum_and_sign_bits(dtype):
    K, pose, w, h = camera()
    mid = [0., 0., 1.]
    coordinates = torch.tensor([
        [mid]*4,  # ordinary crossing
        [[-1., 0., 1.]]*4, [[1., 0., 1.]]*4,
        [[0., -1., 1.]]*4, [[0., 1., 1.]]*4,
        [[0., 0., .005]]*4, [[0., 0., -1.]]*4,
        [mid]*4, [mid]*4,  # both sign conventions for empty cells
        [[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.], [0., 0., -1.]],
        [[-.45, .25, 1.]]*4,  # enters left edge only with camera skew
        [[-.38, 0., 1.]]*4,  # half-pixel guard
        [mid]*4,  # negative-to-zero is a crossing
    ])
    xyz = coordinates.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
    cells = torch.arange(len(xyz), dtype=dtype).reshape(-1, 4)
    sdf = torch.tensor([-1., .2, .3, .4]).repeat(len(cells), 1)
    sdf[7].fill_(-1.)
    sdf[8].zero_()
    sdf[-1] = torch.tensor([-1., 0., 0., 0.])
    selected = cull.visible_cells(xyz, cells, sdf.reshape(-1, 1), K, pose, w, h)
    torch.testing.assert_close(selected, cells[[0, 9, 10, 11, 12]])
    empty = cull.visible_cells(xyz, cells[:0], sdf, K, pose, w, h)
    torch.testing.assert_close(empty, cells[:0])


def test_same_depth_normals_and_gradients():
    K, pose, w, h = camera()
    gen = torch.Generator().manual_seed(15)
    camera_xyz = torch.rand(250, 3, generator=gen)*torch.tensor([5., 4., 3.]) - torch.tensor([2.5, 2., .3])
    xyz = camera_xyz @ pose[:3, :3].T + pose[:3, 3]
    sdf = (camera_xyz - torch.tensor([0., 0., 1.7])).norm(dim=1) - 1.1
    cells = triangulate(xyz, backend="scipy")
    xyz.requires_grad_()
    sdf.requires_grad_()
    subset = cull.visible_cells(xyz, cells, sdf, K, pose, w, h)
    assert 0 < len(subset) < len(cells)

    def render(tets):
        v, f = extract(xyz, tets, sdf)
        z, normal, ids = render_surface(v, f, K, pose, w, h)
        assert (ids >= 0).any()
        dx, ds = torch.autograd.grad(z.mean() + .2*normal.mean(), (xyz, sdf))
        assert dx.abs().sum() > 0 and ds.abs().sum() > 0
        return z, normal, ids >= 0, dx, ds

    torch.testing.assert_close(render(subset), render(cells))


@pytest.mark.skipif(cull.triton is None or
                    (not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1"),
                    reason="requires Triton on CUDA or its CPU interpreter")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_triton_parity(dtype):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator().manual_seed(29)
    K, pose, w, h = camera()
    xyz = torch.randn(913, 3, generator=gen) + pose[:3, 3]
    # Odd sizes and noncontiguous inputs check the partial block and layout.
    cells = torch.randint(len(xyz), (4, 793), generator=gen, dtype=dtype).T
    sdf = torch.randn(len(xyz), 2, generator=gen)[:, 0]
    sdf[::7] = 0.
    expected = cull._torch_mask(xyz, cells, sdf, K, pose, w, h)
    assert expected.any() and (~expected).any()
    args = [t.to(device) for t in (xyz, cells, sdf, K, pose)]
    for _ in range(2):
        keep = cull._gpu_mask(*args, w, h)
        torch.testing.assert_close(keep.cpu(), expected)
        torch.testing.assert_close(args[1][keep].cpu(), cells[expected])
