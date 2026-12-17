"""Synthetic signed fields, occlusion, sensor preference, and GPU kernel parity."""
import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import milo_fusion as fusion


class Scan:
    train = [1, 2, 3, 4, 5, 6, 7, 9, 10]
    val = [0, 8]
    scene_scale = 10.
    device = torch.device("cpu")

    def __init__(self, xyz):
        self.xyz = torch.tensor(xyz, dtype=torch.float32).reshape(-1, 3)

    def camera(self, index):
        assert index in self.train
        K = torch.tensor([[4., 0., 1.5], [0., 4., 1.5], [0., 0., 1.]])
        return K, torch.eye(4), 3, 3

    def scan(self):
        return self.xyz, None


def test_nearest_scan_and_occlusion():
    scan = Scan([[0., 0., 2.5], [0., 0., 2.]])
    points = torch.tensor([[0., 0., z] for z in (1., 1.98, 2., 2.02, 2.1, -1.)] +
                          [[12., 0., 2.]], requires_grad=True)
    # The foreground scan blocks the remoter rendered layer.
    sdf, conf = fusion.fuse(points, torch.full((len(points),), .04), scan,
                            lambda _: torch.full((3,3), 2.5))
    assert not sdf.requires_grad and not conf.requires_grad
    torch.testing.assert_close(sdf, torch.tensor([1., .5, 0., -.5, -1., -1., -1.]))
    torch.testing.assert_close(conf, torch.tensor([.9, .9, .9, .9, 0., 0., 0.]))


def test_rendered_front_survives_sparse_scan_and_invalid_pixels():
    points = torch.tensor([[0., 0., 2.01]])
    render = torch.full((3, 3), 2.)
    scan = Scan([[0., 0., 3.]])
    sdf, conf = fusion.fuse(points, torch.tensor([.04]), scan, lambda _: render, views=1)
    assert sdf.item() == pytest.approx(-.25, abs=1e-6)
    assert conf.item() == pytest.approx(.2)
    # A near tie uses the scanner for improved metric accuracy.
    render.fill_(2.99)
    sdf, conf = fusion.fuse(points, torch.tensor([.04]), scan, lambda _: render, views=1)
    assert sdf.item() == 1 and conf.item() == .5
    for value in (0., float("nan"), float("inf")):
        sdf, conf = fusion.fuse(points, torch.tensor([.04]), Scan([]),
                                lambda _: render.fill_(value), views=1)
        assert sdf.item() == -1 and conf.item() == 0


def test_streaming_and_weighted_average(monkeypatch):
    monkeypatch.setattr(fusion, "_CHUNK", 1)
    scan = Scan([])
    indices = []
    def render(i):
        assert not torch.is_grad_enabled()
        indices.append(i)
        return torch.full((3, 3), 2.01 if i != 5 else 1.99)

    points = torch.tensor([[0., 0., 2.], [0., 0., 2.]])
    sdf, conf = fusion.fuse(points, torch.tensor([0., 10.]), scan, render, views=3)
    assert indices == [1, 5, 10]
    torch.testing.assert_close(sdf, torch.tensor([.5/3, .125/3]))
    assert 0. < conf[0] < conf[1] < 1.
    indices.clear()
    fusion.fuse(points, torch.tensor([.05, .05]), scan, render)
    assert indices == scan.train
    with pytest.raises(ValueError, match="camera Z"):
        fusion.fuse(points, torch.tensor([.05, .05]), scan, lambda _: torch.zeros(5, 3))
    scan.val = [0, 5]
    with pytest.raises(ValueError, match="disjoint"):
        fusion.fuse(points, torch.ones(2), scan, render)


def test_subpixel_depth_and_discontinuity():
    # At z=2, x=.125 projects one quarter of a pixel from image center.
    points = torch.tensor([[.125, 0., 2.]])
    image = torch.full((3,3), 2.)
    image[1,2] += .016
    sdf, _ = fusion.fuse(points, torch.tensor([.04]), Scan([]), lambda _: image)
    assert sdf.item() == pytest.approx(.1, abs=2.e-5)
    image[1,2] = 4.
    sdf, _ = fusion.fuse(points, torch.tensor([.04]), Scan([]), lambda _: image)
    assert sdf.item() == 0.


@pytest.mark.skipif(not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or the Triton interpreter")
def test_kernel_matches_reference():
    torch.manual_seed(81)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Rotated and translated pose, invalid depth, partial and empty blocks.
    pose = torch.tensor([[0., 0., 1., 1.], [0., 1., 0., 2.],
                         [-1., 0., 0., 3.], [0., 0., 0., 1.]])
    K = torch.tensor([[34., .1, 17.], [0., 33., 12.], [0., 0., 1.]])
    xyz = torch.randn(787, 3)
    xyz[:, 0] = 3. + xyz[:, 0]*.04
    xyz[:, 1] += 2.
    xyz[:, 2] += 3.
    xyz[:256,0] = -1.
    tau = .02 + torch.rand(len(xyz)) * .06
    scan = torch.rand(24, 34)*.04 + 1.98
    scan[::2] = 0.
    render = torch.rand(24, 34)*.02 + 1.99
    render[1::3] = float("nan")
    inputs = [xyz, tau, K, pose, scan, render]
    expected = torch.zeros(3, len(xyz))
    result = expected.clone().to(device)
    for _ in range(2):
        fusion._integrate_torch(*inputs, expected)
        fusion._integrate_gpu(*(x.to(device) for x in inputs), result)
    assert (expected[2] > 0).sum() > 100
    torch.testing.assert_close(result.cpu(), expected, atol=3.e-5, rtol=3.e-5)
