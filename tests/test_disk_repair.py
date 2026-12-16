"""End-to-end surface coverage tests on metric toy scenes, without a GPU."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_data import DiskData
from nht_disk_model import DiskModel
from nht_disk_refine import Evidence, refine
from nht_disk_repair import RepairQueue, repair_batch
from nht_disk_support import diagnostics, observed_gaps, support_loss, support_masks
from train_disk_nht import arguments, geometry, optimize, render


class GapCapture:
    train = [1, 2]
    val = [0]
    device = "cpu"

    def camera(self, i):
        assert i in self.train
        return torch.tensor([[200., 0., 20.5], [0., 200., 20.5], [0., 0., 1.]]), torch.eye(4), 41, 41

    def frame(self, i):
        k, c, h, w = self.camera(i)
        z = torch.full((h, w), 2.)
        n = torch.tensor([0., 0., -1.]).expand(h, w, 3)
        return dict(K=k, c2w=c, depth=z, lidar=z.clone(), normal=n, rgb=torch.full_like(n, .4),
                    plane=torch.ones_like(z, dtype=torch.long))


def gap_scene(background=False):
    v, f = [], []
    boxes = [(-.3, -.04, 2.), (.04, .3, 2.)]
    if background:
        boxes.append((-.6, .6, 4.))
    for left, right, z in boxes:
        i = len(v)
        v.extend([[left, -.6, z], [left, .6, z], [right, -.6, z], [right, .6, z]])
        f.extend([[i, i+1, i+2], [i+1, i+3, i+2]])
    v = torch.tensor(v)
    m = DiskModel(v, torch.tensor(f), torch.full_like(v, .5))
    with torch.no_grad():
        m.shape[:, 3:5] = torch.tensor(.24).log()
        m.opacity[:4] = 4.
    return m


@pytest.mark.parametrize("background", [False, True])
def test_missing_region_is_reconstructed_even_with_opaque_disks(background):
    data, m = GapCapture(), gap_scene(background)
    frame = data.frame(1)
    _, a, dz, _ = render(m, frame)
    z, _, fid = geometry(m, frame)
    masks = support_masks(z, fid, a, dz)
    assert a[20, 20] > .8
    assert masks["front" if background else "spill"][20, 20]
    missing, ref = observed_gaps(z, fid, frame["lidar"], frame["depth"])
    assert missing[20, 20] and ref[20, 20] == 2
    if not background:
        loss = support_loss(z, fid, a, dz, missing, ref)
        loss.backward()
        assert loss > 0 and m.opacity.grad.sum() > 0
    queue = RepairQueue(data)
    for i in data.train:
        queue.observe(i, missing.float().mean())
    chunks, stats = repair_batch(data, m, queue, 2, 2048)
    assert stats["repair_views"] == 2 and chunks is not None
    # A duplicate view cannot propose a second copy of the same surface.
    other = RepairQueue(data)
    other.observe(1, 1.)
    single, _ = repair_batch(data, m, other, 1, 2048)
    assert len(chunks[1]) == len(single[1])
    before = len(m.faces)
    optimizer = m.optimizer()
    counts = refine(m, optimizer, Evidence(m), 3000, 3000, gaps=chunks, repair=True)
    assert 0 < counts["gap_faces"] == len(m.faces) - before <= 2048
    new_z, _, ids = geometry(m, frame)
    assert ids[20, 20] >= 0 and new_z[20, 20].item() == pytest.approx(2.)
    after = observed_gaps(new_z, ids, frame["lidar"], frame["depth"])[0]
    assert after.sum() < missing.sum() / 2
    assert len(m.owner) == len(m.faces)
    args = arguments(["orange4f", "--repair-surfaces"])
    terms, _ = optimize(m, optimizer, frame, Evidence(m), 7400, args)
    assert terms["loss"].isfinite() and m.vertices.grad.isfinite().all()
    print(f"back wall={background}, alpha={float(a[20,20].detach()):.3f}, "
          f"missing {int(missing.sum())} -> {int(after.sum())}, added {counts['gap_faces']} faces")


def test_missing_scores_ignore_appearance_and_preserve_earlier_views():
    data = GapCapture()
    q = RepairQueue(data)
    with pytest.raises(KeyError):
        q.observe(0, 1.)
    q.observe(1, .9)
    q.observe(2, .2)
    assert q.select(data, 1) == [1]
    q.observe(1, .9)
    other = RepairQueue(data, q.state_dict())
    assert other.select(data, 1) == [2]  # prioritizes unvisited cameras
    assert other.select(data, 1) == [1]
    assert other.select(data, 1) == []
    assert repair_batch(data, gap_scene(), other, 2, 0)[0] is None


def test_depth_and_coverage_conflicts_are_separate():
    mesh = torch.tensor([0., 0., 2., 2., 2., 2.])
    ids = torch.where(mesh > 0, 10, -1)
    alpha = torch.tensor([.8, .1, .95, .95, .95, .95])
    z = torch.tensor([2., 2., 1., 2., 2.2, 2.01])
    got = diagnostics(mesh, ids, alpha, z)
    for key in ("spill", "front", "behind", "missing"):
        assert got[f"{key}_fraction"] == pytest.approx((2 if key == "missing" else 1)/6)
    need, _ = observed_gaps(mesh, ids, torch.zeros_like(mesh), torch.tensor([2., 0., 1., 2., 3., 2.]))
    assert need.tolist() == [True, False, True, False, False, False]


def test_readonly_reuse(tmp_path):
    from test_disk_data import capture
    src, parent, old, device = capture(tmp_path, planes=False)
    d = DiskData(src, parent, old, device, 0)
    d.frame(1)
    fresh = DiskData(src, parent, tmp_path / "new", device, 0, reuse_inputs=old)
    fresh.frame(1)
    assert not list(fresh.cache.glob("*.npz")) and fresh._points is None
    fresh.frame(2)
    assert (fresh.cache / "000002.npz").exists()
    assert not (d.cache / "000002.npz").exists()
    assert DiskData(src, parent, tmp_path / "low", device, 16, reuse_inputs=old).reuse is None
