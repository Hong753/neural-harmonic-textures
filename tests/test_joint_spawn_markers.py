"""Birth counts are pinned to the snapshot; projected dots respect occlusion."""

import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_spawn_markers import markers, summary


def snapshot(step, n):
    return dict(step=step, config=dict(spawn_early=[10, 20], spawn_late=[30]),
                plane_anchors=torch.zeros(n, 6), plane_start=1000)


def event(step, count, total):
    return json.dumps(dict(step=step, plane_spawn=dict(born=count, population=1000+total),
                           spawned_gaussians=count, gaussians=1000+total)) + "\n"


def test_summary_uses_saved_schedule_and_latest_committed_retry(tmp_path):
    log = tmp_path / "training.jsonl"
    log.write_text(event(10, 5, 5) + event(20, 8, 13) + event(20, 2, 7)
                   + '{"step": 20, "gaussians": 1007}\n' + event(30, 0, 7)
                   + '{"step": 30, "plane_spawn":')
    assert summary(snapshot(9, 0), tmp_path) == dict(earliest=10, step=None, total=0, recent=None)
    assert summary(snapshot(10, 5), tmp_path)["recent"] == 5
    assert summary(snapshot(29, 7), tmp_path) == dict(earliest=10, step=20, total=7, recent=2)
    assert summary(snapshot(30, 7), tmp_path) == dict(earliest=10, step=30, total=7, recent=0)


def test_missing_or_stale_log_leaves_latest_unknown(tmp_path):
    log = tmp_path / "training.jsonl"
    obj = snapshot(25, 7)
    assert summary(obj, tmp_path) == dict(earliest=10, step=20, total=7, recent=None)
    for text in (event(10, 7, 7), event(10, 3, 3)+event(20, 1, 4),
                 event(10, 3, 4)+event(20, 4, 7), event(10, 4, 4)+event(20, 3, 7).replace('"born": 3', '"born": 0')):
        log.write_text(text)
        assert summary(obj, tmp_path)["recent"] is None
    assert summary(snapshot(35, 0), tmp_path)["recent"] == 0
    assert summary(dict(snapshot(0, 0), config={}), tmp_path)["earliest"] == 18000


def camera():
    K = torch.tensor([[10., 2., 7.5], [0., 10., 5.5], [0., 0., 1.]])
    pose = torch.eye(4)
    pose[:3, 3] = torch.tensor([1., -2., 4.])
    pose[:3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    return K, pose, torch.zeros(11, 15), torch.zeros(11, 15)


def anchors(*rows):
    K, pose, *_ = camera()
    uvz = torch.tensor(rows, dtype=torch.float32).reshape(-1, 3)
    pixels = torch.cat((uvz[:, :2]+.5, torch.ones(len(rows), 1)), dim=1)
    xyz = (pixels @ torch.linalg.inv(K).T * uvz[:, 2:]) @ pose[:3, :3].T + pose[:3, 3]
    return torch.cat((xyz, torch.zeros_like(xyz)), dim=1)


def test_projection_skew_world_pose_empty_clipping_and_ties():
    frame = camera()
    assert not markers(anchors(), None, *frame).any()
    xyz = anchors((0, 0, 4), (14, 10, 4), (6, 4, 1), (11, 4, 2),
                  (6, 4, 3), (11, 4, 2), (9, 8, -2), (-1, 3, 4), (15, 5, 1))
    out = markers(xyz, 5, *frame)
    assert out.dtype == torch.uint8 and out.shape == (11, 15)
    assert out[0, 0] == out[10, 14] == 1
    assert out[4, 6] == 1 and out[4, 11] == 2
    assert not out[8, 9] and not out[3, 0] and not out[5, 14]
    assert not out[0, -1] and not out[-1, 0]
    for recent in (None, 0):
        assert markers(xyz, recent, *frame).max() == 1
    with pytest.raises(ValueError, match="number"):
        markers(xyz, len(xyz)+1, *frame)


def test_occluded_centers_and_marker_footprints():
    K, pose, z, alpha = camera()
    xyz = anchors((2, 2, 2), (7, 2, 2), (12, 2, 2), (2, 8, 2), (7, 8, 2), (12, 8, 2))
    mesh, lidar = torch.zeros_like(z), torch.zeros_like(z)
    z[2, 2] = z[8, 2] = alpha[2, 2] = lidar[2, 7] = mesh[2, 12] = 1
    mesh[8, 7] = 1.98  # acceptable small depth residual
    lidar[8, 13] = 1
    out = markers(xyz, 1, K, pose, z, alpha, lidar=lidar, mesh_z=mesh)
    assert not out[:5].any()
    assert out[8, 2] == 1 and out[8, 7] == 1
    assert out[8, 12] == out[8, 11] == 2 and not out[8, 13]


def test_overlapping_disks_use_camera_depth():
    xyz = anchors((3, 7, 2), (5, 7, 3))
    result = markers(xyz, 1, *camera())
    assert result[7, 4] == 1
    assert markers(xyz.flip(0), 1, *camera())[7, 4] == 2


def test_input_guards_and_scaled_rounded_footprint():
    K, pose, z, alpha = camera()
    xyz = anchors((7, 5, 2))
    with pytest.raises(ValueError, match="camera"):
        markers(xyz, 0, K, pose[:3], z, alpha)
    with pytest.raises(ValueError, match="aligned"):
        markers(xyz, 0, K, pose, z, alpha, lidar=z[:1])
    with pytest.raises(ValueError, match="anchor"):
        markers(xyz[:, :3], 0, K, pose, z, alpha)
    z = torch.zeros(11, 2048)
    out = markers(xyz, 1, K, pose, z, z)
    assert out[5, 4] == 2 and out[5, 3] == 0 and out[2, 4] == 0
