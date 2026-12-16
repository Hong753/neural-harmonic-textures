"""A level camera looking across a horizontal tabletop, using CPU tensors."""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_gaps import propose_gaps, repair_depth


def test_missing_tabletop_at_four_metres():
    # Crop a 2048x1536 camera and its 784x588 prior below the optical axis.
    # Nearest depth alone makes false vertical steps. The old patch test
    # rejected every quad even with perfect normals and dense LiDAR.
    h, w = 128, 512
    prior_hw = (49, 196)
    K = torch.tensor([[1300., 0., 256.], [0., 1300., -146.], [0., 0., 1.]])

    def table(rows, cols):
        y = (torch.arange(rows) + .5)[:, None] * (h / rows)
        x = (torch.arange(cols) + .5) * (w / cols)
        z = K[1, 1] * .65 / (y - K[1, 2])
        inside = (((x - K[0, 2]) * z / K[0, 0]).abs() < .65) & ((z - 4.).abs() < .35)
        return z * inside

    class Capture:
        train = [1]

        def camera(self, i):
            return K, torch.eye(4), h, w

    low = (1000 * table(*prior_hw)).round() / 1000
    depth = F.interpolate(low[None, None], (h, w), mode="nearest-exact")[0, 0]
    scan = table(h, w)
    frame = dict(K=K, c2w=torch.eye(4), prior_hw=prior_hw, depth=depth, lidar=scan,
                 rgb=torch.full((h, w, 3), .4), normal=torch.tensor([0., -1., 0.]).expand(h, w, 3))
    raw = depth.clone()
    corrected = repair_depth(frame)
    both = (depth > 0) & (scan > 0)
    assert (corrected[both] - scan[both]).abs().max() < .001
    assert torch.equal(corrected > 0, depth > 0)
    # If the measured return confirms the original sample, do not override
    # it with a significantly different extrapolation.
    shift = both & ((corrected - raw).abs() > .015)
    assert shift.any()
    guarded = repair_depth(dict(frame, lidar=raw))
    torch.testing.assert_close(guarded[shift], raw[shift])

    # The missing tabletop exposes a real wall. Check recovered metric area
    # rather than counting faces, since a single tiny patch is insufficient.
    legacy = dict(frame)
    legacy.pop("prior_hw")
    _, old_faces, _ = propose_gaps(Capture(), 1, legacy, torch.full_like(scan, 6.),
                                    torch.zeros_like(scan, dtype=torch.long), max_faces=4096, repair=True)
    assert len(old_faces) == 0
    v, f, _ = propose_gaps(Capture(), 1, frame, torch.full_like(scan, 6.),
                           torch.zeros_like(scan, dtype=torch.long), max_faces=4096, repair=True)
    assert 0 < len(f) <= 4096
    a, b, c = v[f].unbind(1)
    area = .5 * torch.linalg.cross(b - a, c - a).norm(dim=1).sum()
    assert .8 * (1.3 * .7) < area < 1.1 * (1.3 * .7)
    assert (v[:, 1] - .65).abs().max() < .001
    assert torch.equal(depth, raw)


def test_repair_depth_preserves_boundaries_and_invalid_samples():
    z = torch.tensor([0., 0., 2., 2., 7., 7.]).repeat(4, 1)
    frame = dict(K=torch.tensor([[800., 0., 3.], [0., 800., 2.], [0., 0., 1.]]),
                 depth=z.clone(), normal=torch.tensor([0., 0., -1.]).expand(4, 6, 3).clone())
    torch.testing.assert_close(repair_depth(frame), z)
    frame["prior_hw"] = (2, 3)
    torch.testing.assert_close(repair_depth(frame), z)
    # A missing normal and a tangent plane parallel to the central ray
    # must not invent depth at the foreground/background boundary.
    frame["normal"][:, :2] = 0.
    frame["normal"][:, 2:4] = torch.tensor([1., 0., 0.])
    torch.testing.assert_close(repair_depth(frame), z)


def test_pruning_releases_slots_before_repair():
    from nht_disk_refine import refine
    from test_disk_refine import fixture
    model, evidence, patch = fixture()
    available = []

    def build(free_faces, free_disks):
        available.append((free_faces, free_disks))
        return patch if min(free_faces, free_disks) >= 2 else None

    # All six disk slots are occupied. This round prunes two disks.
    counts = refine(model, model.optimizer(), evidence, 5, 6, repair=True, gaps=build)
    assert available == [(2, 2)]
    assert counts["gap_faces"] == 2 and counts["pruned_disks"] == 2
    assert len(model.faces) == 5 and len(model.owner) == 6


def test_one_view_report(tmp_path):
    from check_tabletop import inspect_view
    from nht_disk_data import DiskData
    from test_disk_data import capture
    from test_disk_refine import fixture
    from PIL import Image
    source, scene, cache, device = capture(tmp_path, planes=False)
    data = DiskData(source, scene, cache, device, 0)
    model, _, _ = fixture()
    path = tmp_path / "comparison.jpg"
    inspect_view(data, model.state_dict(), 123, tmp_path, 2, path, 256, (0.,0.,1.,1.))
    with Image.open(path) as im:
        im.verify()
