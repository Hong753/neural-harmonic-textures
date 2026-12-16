"""Synthetic scanner returns and streamed PLYs, in metric survey coordinates."""
import json
from pathlib import Path
import shutil
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_init import export_mesh, initial_mesh
from nht_mesh_lidar import _POINT


CENTER = np.array([409023.445, -3796326.1313, 50.99])


def _scan(root, shift=0.):
    """Two disconnected planar regions separated by 30 cm."""
    y, x = np.indices((32, 96)).reshape(2, -1)
    points = np.zeros(len(x), _POINT)
    points["id"] = np.arange(len(x)) + 1
    points["xyz"] = CENTER + np.stack((x*.015 + .3*(x >= 48), y*.015, x*0.+shift), axis=1)
    points["rgb"] = [54, 113, 231]
    model = root / "sparse/0"
    model.mkdir(exist_ok=True, parents=True)
    path = model / "points3D.bin"
    path.write_bytes(struct.pack("<Q", len(points)) + points.tobytes())
    return SimpleNamespace(source=root, center=CENTER)


def test_native_gap_precision_cache(tmp_path):
    data = _scan(tmp_path / "source")
    output = tmp_path / "run"
    opts = dict(max_faces=1000, voxel=.018)
    v, f, c = initial_mesh(data, output, **opts)
    assert (v.dtype, f.dtype, c.dtype) == (np.float32, np.int64, np.float32)
    assert 500 < len(f) <= 1000
    assert v[:, 0].min() < .03 and v[:, 0].max() > 1.68
    assert np.ptp(v[f, 0], axis=1).max() < .3
    assert np.allclose(c*255, [54, 113, 231])
    manifest = json.loads((output / "initial_mesh.json").read_text())
    assert manifest["faces"] == len(f)
    path = output / "initial_mesh.ply"
    world = o3d.io.read_triangle_mesh(str(path))
    assert world.has_vertex_normals()
    np.testing.assert_allclose(np.asarray(world.vertices)-CENTER, v, atol=2e-8)
    stamp = path.stat().st_mtime_ns
    for new, old in zip(initial_mesh(data, output, **opts), (v, f, c)):
        np.testing.assert_array_equal(new, old)
    assert stamp == path.stat().st_mtime_ns

    path.write_bytes(b"incomplete")
    assert len(initial_mesh(data, output, **opts)[1]) == len(f)
    _scan(data.source, shift=.2)
    changed, *_ = initial_mesh(data, output, **opts)
    assert np.allclose(changed[:, 2], .2)


@pytest.mark.skipif(not shutil.which("g++"), reason="C++17 compiler required")
def test_streamed_world_mesh(tmp_path):
    x, y = np.indices((50, 50)).reshape(2, -1)
    v = np.stack([x*.02, y*.02, x*0.], axis=1).astype(np.float32)
    starts = np.flatnonzero((x < 49) & (y < 49))
    faces = starts[:, None, None] + np.array([[0, 50, 1], [1, 50, 51]])
    mesh = tmp_path / "source.ply"
    export_mesh(mesh, v, faces.reshape(-1, 3), np.ones_like(v), CENTER)
    source = mesh.read_bytes()
    xyz, f, c = initial_mesh(SimpleNamespace(center=CENTER), tmp_path / "out",
                             mesh=mesh, max_faces=512)
    assert 50 < len(f) <= 512
    assert np.allclose(c, 1)
    assert np.ptp(xyz[:, 0]) > .85 and abs(xyz).max() < 1
    assert mesh.read_bytes() == source


def test_variable_length_tracks(tmp_path):
    data = _scan(tmp_path / "source")
    path = data.source / "sparse/0/points3D.bin"
    rows = np.fromfile(path, _POINT, offset=8)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(rows)))
        for i, row in enumerate(rows):
            row["tracks"] = i % 3
            stream.write(row.tobytes() + struct.pack("<II", i, 1) * (i % 3))
    _, _, c = initial_mesh(data, tmp_path / "run", max_faces=1024, voxel=.02)
    assert np.allclose(c*255, [54, 113, 231])


def test_bad_geometry(tmp_path):
    data = _scan(tmp_path / "source")
    with pytest.raises(ValueError, match="grid spacing"):
        initial_mesh(data, tmp_path / "out", voxel=0)
    with pytest.raises(ValueError, match="triangle indices"):
        export_mesh(tmp_path / "bad.ply", np.eye(3), [[0, 1, 3]], np.eye(3), CENTER)
    assert not (tmp_path / "bad.ply").exists()
