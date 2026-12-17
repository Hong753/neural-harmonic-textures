"""A raw metric scene with no priors, a large survey offset and overlapping layers."""
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import omega_lidar as loader


def capture(tmp_path):
    source = tmp_path / "capture"
    folder = source / "sparse/0"
    folder.mkdir(parents=True)
    (source / "images").mkdir()
    origin = np.array([6_000_000., -2_000_000., 4.])
    (folder / "cameras.bin").write_bytes(
        struct.pack("<QiiQQ4d", 1, 42, 1, 48, 32, 100, 100, 24, 16))
    with (folder / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 9))
        for i in reversed(range(9)):
            # Distant held-out cameras must not influence centering or scale.
            eye = origin + [(.03 * (i-1) if i % 8 else 100.), 0., 0.]
            f.write(struct.pack("<i7di", 100+i, 1, 0, 0, 0, *(-eye), 42))
            name = f"{i}.png"
            f.write(name.encode() + b"\0" + struct.pack("<Q", 0))
            Image.new("RGB", (48, 32), (255, i, 0)).save(source / "images" / name)
    y, x = np.mgrid[-12:12, -20:20]
    plane = np.stack([.02*(x+.5), .02*(y+.5), 2. + 0.*y], -1).reshape(-1, 3)
    points = np.vstack(([[.02,.02,4.],[-.25,.005,1.],[0.,0.,-1.]], plane))
    with (folder / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for i, p in enumerate(points):
            # Include one tracked return to exercise the variable-length layout.
            f.write(struct.pack("<Q3d3BdQ", i, *(p + origin), 10, 20, 30, 0., int(i == 1)))
            if i == 1:
                f.write(struct.pack("<ii", 101, 0))
    return source, tmp_path/"run"/"inputs"


def test_scan_and_normals(tmp_path, monkeypatch):
    source, cache = capture(tmp_path)
    before = {p: p.stat().st_mtime_ns for p in source.rglob("*")}
    data = loader.LidarData(source, cache, "cpu")
    assert data.identity == json.loads(json.dumps(data.identity))
    assert data.val == [0, 8] and data.train == list(range(1, 8))
    np.testing.assert_allclose(data.center, [6_000_000.09,-2_000_000.,4.], atol=1.e-8, rtol=0)
    assert data.scene_scale == pytest.approx(.099)
    with pytest.raises(ValueError, match="Held-out"):
        data.frame(0)
    with pytest.raises(IndexError):
        data.camera(-1)
    assert set(data.frame(0, False)) == {"rgb", "K", "c2w"}
    assert data._scan is None
    frame = data.frame(1)
    assert frame["rgb"].shape == (32,48,3)
    assert frame["c2w"][0,3].item() == pytest.approx(-.09)
    assert len(data.scan()[0]) == 963
    # The near plane wins against the more distant collinear point.
    z, n = frame["lidar"], frame["normal"]
    assert z[16,24].item() == 2. and z[0,0].item() == 0.
    assert z.count_nonzero() == 960
    torch.testing.assert_close(n[16,24], torch.tensor([0.,0.,-1.]))
    assert n[z == 0].count_nonzero() == 0
    np.testing.assert_array_equal(z.numpy(), data.project_lidar(1))
    assert not data.project_lidar(0).any()
    assert {p: p.stat().st_mtime_ns for p in source.rglob("*")} == before
    assert len(list(cache.glob("*.npy"))) == 1
    monkeypatch.setattr(loader, "_normals", lambda *a: pytest.fail("PCA cache missed"))
    smaller = loader.LidarData(source, cache, "cpu", 24)
    assert smaller.identity != data.identity
    k, _, h, w = smaller.camera(1)
    assert (h,w) == (16,24) and k[0,0].item() == 50.
    assert smaller.frame(1)["lidar"][8,12].item() == 2.


def test_depth_edge_and_invalid_support(tmp_path):
    data = loader.LidarData(*capture(tmp_path), "cpu")
    points, normals = data.scan()
    # Project the isolated 1 m screen into the 2 m plane.
    points[1,0] = -.015 - .09
    frame = data.frame(1)
    assert frame["lidar"][16, 22] == 1.
    assert frame["normal"][16, 22:25].count_nonzero() == 0
    assert frame["normal"][16, 26, 2] == -1.
    assert not normals[1].any()
    line = np.arange(15)[:,None] * np.array([[.01, 0., 0.]])
    assert not loader._normals(line).any()


@pytest.mark.skipif(not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or the Triton interpreter")
def test_nearest_hit_kernel():
    torch.manual_seed(45)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    xyz = torch.randn(537,3)
    xyz[:3] = torch.tensor([[.02,.02,4.],[.01,.01,2.],[.01,.01,2.]])
    K = torch.tensor([[100.,0.,24.],[0.,100.,16.],[0.,0.,1.]])
    pose = torch.eye(4)
    expected_z, expected_ids = loader._project(xyz, K, pose, 32, 48)
    assert expected_ids[16,24].item() == 1
    triton = loader.triton
    hits = torch.full((32,48), loader._EMPTY, device=device, dtype=torch.int64)
    loader._zbuffer[(triton.cdiv(len(xyz),256),)](
        xyz.to(device), pose.to(device), K.to(device), hits, len(xyz), 32, 48, 256)
    keys = torch.where(hits == loader._EMPTY, 0, hits).cpu()
    torch.testing.assert_close((keys >> 32).int().view(torch.float32), expected_z)
    torch.testing.assert_close(keys & 0xffffffff, expected_ids)
