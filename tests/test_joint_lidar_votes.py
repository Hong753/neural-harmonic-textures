"""Real CPU scan projections and triangle hits for independent LiDAR refinement."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_lidar_votes import propose


class Data:
    train, val = [1, 2, 3, 4], [0]
    device = torch.device('cpu')

    def __init__(self, points=((0., 0., 1.),)):
        self.xyz = torch.tensor(points, dtype=torch.float32)
        self.n = torch.zeros_like(self.xyz, dtype=torch.float16)
        self.n[:, 2] = 1
        self.origins = [-.02, 0., .02, .04]

    def camera(self, index):
        assert index in self.train
        pose = torch.eye(4)
        pose[0, 3] = self.origins[index-1]
        if index == 4:
            pose[0, 0] = pose[2, 2] = -1.
            pose[2, 3] = 2.
        return torch.tensor([[100., 0., 16.5], [0., 100., 12.5], [0., 0., 1.]]), pose, 24, 32

    def scan(self):
        return self.xyz, self.n


class Model:
    def __init__(self, mesh_z=None, width=.04, gs_z=1.):
        self.mesh_z, self.width, self.gs_z = mesh_z, width, gs_z

    def splats(self):
        return self

    def depth(self, K, pose, width, height, raw):
        assert raw is self and not torch.is_grad_enabled()
        return torch.full((height, width), self.gs_z), torch.full((height, width), .99)

    def mesh(self):
        z, w = self.mesh_z, self.width
        if z is None:
            return torch.empty(0, 3), torch.empty(0, 3, dtype=torch.int32)
        return (torch.tensor([[-w, -w, z], [w, -w, z], [0., w, z]]),
                torch.tensor([[0, 1, 2]], dtype=torch.int32))


def run(model, data, views=(1, 2, 3), limit=100, installed=torch.empty(0, 8)):
    return propose(model, data, views, limit, installed, seed=31)


def test_perfect_gaussian_depth_still_adds_pairs_at_holes():
    data, model = Data(), Model()
    pairs, stats = run(model, data)
    torch.testing.assert_close(pairs, torch.tensor([[0., 0., 1., 0., 0., -1., .006, .035]]))
    assert stats["gaps"] == stats["selected"] == 1
    assert not len(run(model, data, installed=pairs)[0])
    # A previously inserted center in an adjacent grid cell also suppresses a repeat.
    pairs[0, 0] -= .009
    assert not len(run(model, data, installed=pairs)[0])


def test_foreground_and_wrong_side_veto():
    data = Data()
    assert not len(run(Model(mesh_z=.8), data)[0])
    assert not len(run(Model(gs_z=.8), data)[0])
    assert not len(run(Model(), data, views=[1, 2, 4])[0])
    data.n.zero_()
    assert not len(run(Model(), data)[0])


def test_metric_defects_and_coarse_faces():
    data = Data()
    assert not len(run(Model(1.), data)[0])
    assert len(run(Model(1.03), data)[0]) == 1
    assert len(run(Model(1., width=.2), data)[0]) == 1
    data.n[0] = torch.tensor([.8, 0., .6])
    pairs, stats = run(Model(1.), data)
    assert stats["detail"] == 1 and not stats["gaps"]
    torch.testing.assert_close(pairs[0, 6:], torch.tensor([.003, .018]))


def test_near_silhouette_only_and_row_zero():
    # Front returns win a tie at the same pixel, and far silhouette pixels
    # adjacent to the scan edge receive no extra geometry.
    data = Data([(0., 0., 1.), (0., 0., 1.25), (.0125, 0., 1.25)])
    pairs, stats = run(Model(), data)
    assert stats["detail"] == 1
    torch.testing.assert_close(pairs[:, :3], data.xyz[:1])


def test_repeated_poses_training_only_and_empty():
    data = Data()
    with pytest.raises(ValueError, match="training"):
        run(Model(), data, views=[0, 1])
    for indices in ([], [1], [1, 1]):
        assert run(Model(), data, views=indices)[0].shape == (0, 8)
    assert not len(run(Model(), data, limit=0)[0])
    data.origins = [0.]*4
    assert not len(run(Model(), data)[0])


def test_reproducible_budget_and_spatial_thinning():
    data = Data([(i*.01, j*.01, 1.) for i in range(-8, 9) for j in range(-6, 7)])
    a, stats = run(Model(), data, limit=20)
    b, _ = run(Model(), data, limit=20)
    torch.testing.assert_close(a, b)
    assert 0 < len(a) <= 20 < stats["candidates"]
    assert torch.pdist(a[:, :3]).min() >= .014
    more, _ = run(Model(), data, limit=20, installed=a)
    assert len(more) > 0
    assert torch.cdist(a[:, :3], more[:, :3]).min() >= .014


def test_pairs_alone_recover_an_opaque_patch_with_no_initial_triangles():
    from milo_surface import triangulate, extract_streamed
    from nht_disk_surface import render_surface

    data = Data([(i*.02, j*.02, 1.) for i in range(-5, 6) for j in range(-5, 6)])
    pairs, stats = run(Model(), data, limit=512)
    assert stats["gaps"] == len(pairs) == 121
    signs = torch.tensor([1., -1.]).repeat(len(pairs))
    delta = pairs[:, 3:6] * pairs[:, 6:7]
    pts = pairs[:, :3].repeat_interleave(2, 0) + delta.repeat_interleave(2, 0)*signs[:, None]
    cells = triangulate(pts, backend="auto")
    v, f = extract_streamed(pts, cells, .5*signs, pairs[:, 7].repeat_interleave(2))
    K, pose, h, w = data.camera(2)
    depth, normal, _ = render_surface(v, f, K, pose, w, h)
    torch.testing.assert_close(depth[3:-3, 7:-7], torch.ones(18, 18))
    torch.testing.assert_close(normal[12, 16], torch.tensor([0., 0., -1.]))
