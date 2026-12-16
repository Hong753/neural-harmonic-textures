"""Small raw binary COLMAP capture with jointly predicted depth and plane priors."""

from pathlib import Path
import json
import struct
import sys

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nht_disk_data as loader


def capture(tmp_path, *, bad_context=False, planes=True):
    source = tmp_path / "capture"
    sparse = source / "sparse/0"
    sparse.mkdir(parents=True)
    (source / "images").mkdir()
    origin = 2_000_000.0
    (sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 42, 1, 40, 32, 40, 40, 20, 16))
    with (sparse / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 9))
        for i in reversed(range(9)):
            name = f"{i}.png"
            Image.new("RGB", (40, 32), (255, i, 0)).save(source / "images" / name)
            x = origin + (i - 1) * .01 if i % 8 else 0.
            f.write(struct.pack("<i7di", 100 + i, 1, 0, 0, 0, -x, 0, 0, 42))
            f.write(name.encode() + b"\0" + struct.pack("<Q", 0))
    with (sparse / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", 4))
        for i, (x, z) in enumerate(((.01, 4.), (.01, 2.), (-.3, 1.), (0., -1.))):
            f.write(struct.pack("<Q3d3BdQ", i, origin + x, .01, z, 0, 0, 0, 0., 0))
    scene = tmp_path / "scene"
    root = scene / "nht/priors"
    inputs, digest = loader.select_inputs(source, 0)
    meta = dict(version=1, camera_convention="opencv", test_every=8, max_side=20,
                images=[row[0] for row in inputs], inputs_sha256=digest)
    joint = root / "worldmirror_covis32"
    joint.mkdir(parents=True)
    manifest = dict(meta, backend="worldmirror", depth_convention="camera_z_metres",
                    poses_sha256=loader._file_hash(sparse / "images.bin"),
                    scan_sha256=loader._file_hash(sparse / "points3D.bin"))
    (joint / "manifest.json").write_text(json.dumps(manifest))
    z = np.full((16, 20), 2., np.float32)
    n = np.zeros((*z.shape, 3), dtype=np.float16)
    n[..., 2] = 1  # exercises camera-facing convention
    conf = np.ones_like(z)
    conf[0, 0] = .001
    for i, name in enumerate(meta["images"], start=1):
        np.savez(joint / (name + ".npz"), normal=n, depth=z, valid=(z > 0), depth_confidence=conf,
                 joint_camera_indices=[i, 0 if bad_context else (2 if i == 1 else 1)])
    if planes:
        for folder, backend, left in (("planargs_all/pixelwise", "pixelwise-planarity", True),
                                      ("layout_all/sam3", "sam3", False)):
            path = root / folder
            path.mkdir(parents=True)
            (path / "manifest.json").write_text(json.dumps(dict(meta, backend=backend)))
            segments = ((np.indices(z.shape)[1] < 10) == left).astype(np.int32)
            for name in meta["images"]:
                np.savez(path / (name + ".npz"), segments=segments)
    return source, scene, scene / "nht/run/inputs", "cpu"


def test_native_split_lidar_planes_and_cache(tmp_path, monkeypatch):
    args = capture(tmp_path)
    data = loader.DiskData(*args, 0)
    assert data.train == list(range(1, 8)) and data.val == [0, 8]
    assert not list(args[2].rglob("*.npz"))
    assert data.center[0] == pytest.approx(2_000_000.03, abs=1.e-8, rel=0.)
    assert len(data.identity["planes"]) == 2
    assert data.identity == json.loads(json.dumps(data.identity))
    with pytest.raises(ValueError, match="Held-out"):
        data.frame(0)
    assert set(data.frame(8, False)) == {"rgb", "K", "c2w"}
    assert data._points is None
    a = data.frame(1)
    assert a["rgb"].shape == (32, 40, 3) and a["rgb"][0, 0, 0] == 1.
    assert a["c2w"][0, 3].item() == pytest.approx(-.03, abs=1.e-7)
    assert a["lidar"].count_nonzero() == 2 and a["lidar"][16, 20] == 2.
    assert a["depth"][0, 0] == 0 and a["depth"][16, 8] == 0
    assert a["normal"][16, 20, 2] == -1. and a["normal"][0, 0].count_nonzero() == 0
    assert set(a["plane"].unique().tolist()) == {0, 1, 2}
    assert len(list(args[2].rglob("*.npz"))) == 1
    with np.load(next(args[2].rglob("*.npz"))) as cached:
        assert cached["pixels"].size == 2
    second = loader.DiskData(*args, 0)
    monkeypatch.setattr(loader, "project_scan", lambda *a: pytest.fail("unexpected second projection"))
    b = second.frame(1)
    for key in a:
        torch.testing.assert_close(a[key], b[key])


def test_resize_and_optional_mask(tmp_path):
    args = capture(tmp_path, planes=False)
    data = loader.DiskData(*args, 20)
    K, pose, h, w = data.camera(1)
    assert (h, w) == (16, 20) and K[0, 0] == 20 and pose.shape == (4, 4)
    x = data.frame(1)
    assert x["plane"].count_nonzero() == 0
    assert x["depth"][8, 10] == 2. and x["lidar"][8, 10] == 2.
    assert loader.DiskData(*args, 0).cache != data.cache


def test_context_and_fingerprints(tmp_path):
    args = capture(tmp_path, bad_context=True)
    data = loader.DiskData(*args, 0)
    with pytest.raises(ValueError, match="training cameras only"):
        data.frame(1)
    Image.new("RGB", (40, 32), "green").save(args[0] / "images/1.png")
    with pytest.raises(ValueError, match="training photos"):
        loader.DiskData(*args, 0)


def test_dense_scan_and_changed_lidar(tmp_path, monkeypatch):
    args = capture(tmp_path)
    data = loader.DiskData(*args, 20)
    monkeypatch.setattr(loader, "project_scan",
                        lambda *a: np.full((16, 20), 2.0, dtype=np.float32))
    frame = data.frame(1)
    assert torch.all(frame["lidar"] == 2)
    with np.load(next(args[2].rglob("*.npz"))) as cached:
        assert "pixels" not in cached
    with data.scan_path.open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="matching poses and LiDAR"):
        loader.DiskData(*args, 20)


def test_single_sam_mask_at_corner(tmp_path):
    shape = (32, 48)
    K = np.array([[40, 0, 24], [0, 40, 16], [0, 0, 1]], np.float32)
    x = loader._rays(K, shape)[..., 0]
    normal = np.zeros((*shape, 3), np.float32)
    normal[:, :24] = [0., 0., -1.]
    normal[:, 24:] = [-.8, 0., -.6]
    depth = np.where(x < 0, 2., 1.2 / (.6 + .8 * x))
    path = tmp_path / "corner.npz"
    np.savez(path, normal=normal, depth=depth, valid=depth > 0,
             depth_confidence=np.ones(shape), joint_camera_indices=[1, 2])
    maps = loader._joint_maps(path, 1, {1, 2}, shape, K, np.zeros(shape),
                              {"sam3": np.ones(shape, dtype=np.int32)})
    left, right = maps["plane"][:, :24], maps["plane"][:, 24:]
    assert left.min() == left.max() > 0 and right.min() == right.max() > 0
    assert left.min() != right.min()
    np.testing.assert_allclose(maps["normal"], normal, atol=.001)
