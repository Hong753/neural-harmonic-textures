"""Metric RGBD fixtures for creating additional mesh patches."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_gaps import propose_gaps


class Capture:
    train = [1, 2]
    val = [0]

    def __init__(self, baseline=.25):
        self.baseline = baseline
        self.frames = {}
        for i in self.train:
            K, pose, h, w = self.camera(i)
            self.frames[i] = dict(
                K=K, c2w=pose, rgb=torch.tensor([.1, .2, .3]).expand(h, w, 3),
                depth=torch.full((h, w), 2.), lidar=torch.zeros(h, w),
                normal=torch.tensor([0., 0., -1.]).expand(h, w, 3).clone())

    def camera(self, i):
        assert i in self.train
        pose = torch.eye(4)
        pose[:3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        pose[:3, 3] = torch.tensor([3., 4. + self.baseline * (i - 1), 5.])
        return torch.tensor([[100., 0., 64.], [0., 100., 48.], [0., 0., 1.]]), pose, 96, 128

    def frame(self, i):
        return self.frames[i]

    def patch(self, depth=0., limit=2048):
        z = torch.full((96, 128), depth) if isinstance(depth, float) else depth
        return propose_gaps(self, 1, self.frame(1), z, torch.where(z > 0, 5, -1),
                            max_faces=limit)


def test_centered_connected_and_bounded():
    data = Capture()
    v, f, rgb = data.patch(limit=37)
    assert f.shape == (36, 3) and f.dtype == torch.long
    assert len(v) < len(f) * 2 and f.min() == 0 and f.max() == len(v) - 1
    torch.testing.assert_close(rgb, torch.tensor([.1, .2, .3]).expand_as(v))
    torch.testing.assert_close(v[:, 2], torch.full_like(v[:, 2], 7.))
    a, b, c = v[f].unbind(1)
    assert (torch.linalg.cross(b-a, c-a)[:, 2] < 0).all()
    assert len(data.patch(4.)[1]) > 0  # front surface missing over a distant wall
    for depth in (1., 2., 2.07):
        assert not len(data.patch(depth)[1])
    with pytest.raises(ValueError, match="training camera"):
        propose_gaps(data, 0, {}, None, None)


def test_corroboration_lidar_and_free_space_veto():
    data = Capture(.001)  # almost identical poses do not confirm a gap
    assert not len(data.patch()[1])
    data.frame(1)["lidar"][::2, ::2] = 2.
    assert len(data.patch()[1]) > 0
    data = Capture()
    data.frame(2)["normal"][:] = torch.tensor([1., 0., 0.])
    assert not len(data.patch()[1])
    data.frame(2)["depth"].fill_(3.)
    data.frame(1)["lidar"][:, 32:64] = 2.
    assert not len(data.patch()[1])
    data.frame(2)["depth"].fill_(1.)  # occluded, independent LiDAR still agrees
    assert len(data.patch()[1]) > 0
    data.frame(1)["lidar"].fill_(3.)
    assert not len(data.patch()[1])


def test_no_bridges_across_occluders_or_depth_edges():
    data = Capture()
    mesh_z = torch.zeros(96, 128)
    mesh_z[:, 47] = 1.  # between grid vertices
    data.frame(1)["depth"][:, 79] = 2.05  # 5 cm discontinuity
    v, f, _ = data.patch(mesh_z, limit=10000)
    x = ((v[:, 1] - 4.) * 50 + 64 - .5).round().long()[f]
    assert len(f)
    for stripe in [47, 79]:
        assert (x.min(1).values < stripe).any() and (x.max(1).values > stripe).any()
        assert ((x.max(1).values < stripe) | (x.min(1).values > stripe)).all()
