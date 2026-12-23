"""CPU-only model selection, pose alignment and mislabeled renderer guards."""

import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_compare_gs import resolve_3dgs
from nht_live_models import draw, load_sh


@pytest.fixture
def inputs(tmp_path):
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:, 0, 3] = np.arange(5) + 100
    cameras = SimpleNamespace(names=[f"{i}.jpg" for i in range(5)], camtoworlds=poses)
    return "orange4f", tmp_path / "orange4f", tmp_path / "raw", cameras


def ply(run, step):
    path = run / f"point_cloud/iteration_{step}/point_cloud.ply"
    path.parent.mkdir(parents=True)
    fields = "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2 opacity f_dc_0 f_dc_1 f_dc_2"
    header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
    header += "".join(f"property float {k}\n" for k in fields.split()) + "end_header\n"
    path.write_bytes(header.encode() + struct.pack("<14f", 0, 0, 0, 1, *([0] * 10)))
    return path


def checkpoint(path, step=120000, method="3dgs"):
    path.parent.mkdir(parents=True, exist_ok=True)
    splats = dict(means=torch.zeros(1, 3), quats=torch.ones(1, 4), scales=torch.zeros(1, 3),
                  opacities=torch.ones(1), sh0=torch.zeros(1, 1, 3), shN=torch.zeros(1, 15, 3))
    gut = method == "3dgut"
    torch.save(dict(step=step-1, splats=splats, sh_control=dict(method=method, with_ut=gut, with_eval3d=gut)), path)


def test_scene_ply_is_latest_valid_iteration(inputs):
    _, parent, raw, _ = inputs
    old = ply(raw, 900)
    latest = ply(raw, 12000)
    ply(raw, 30000).write_bytes(b"ply")
    checkpoint(parent / "nht/3dgs_continuous/ckpts/ckpt_119999_rank0.pt")
    for path in (None, raw, raw / "point_cloud", latest):
        m = resolve_3dgs(*inputs, gs=path)
        assert m.path == latest and m.update == 12000 and m.kind == "3dgs"
        np.testing.assert_array_equal(m.transform, np.eye(4))
    assert resolve_3dgs(*inputs, gs=old).path == old
    assert resolve_3dgs(*inputs, gs=old.parent).path == old
    assert load_sh(m, "cpu").settings["with_ut"] is False


def test_align_external_model_and_disambiguate(inputs):
    _, parent, raw, cams = inputs
    run = parent / "legacy"
    path = ply(run, 45000)
    rows = [dict(img_name=str(i), position=[2*i, 0, 0], rotation=np.eye(3).tolist()) for i in range(5)]
    (run / "cameras.json").write_text(json.dumps(rows))
    m = resolve_3dgs(*inputs)
    assert m.path == path
    pose = draw(m, SimpleNamespace(render=lambda p, *_: p), cams.camtoworlds[3], np.eye(3), 32, 32)
    np.testing.assert_allclose(pose[:3, 3], [6, 0, 0])
    np.testing.assert_allclose(pose[:3, :3], np.eye(3))
    other = parent / "other"
    ply(other, 60000)
    (other / "cameras.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Multiple"):
        resolve_3dgs(*inputs)
    assert resolve_3dgs(*inputs, gs=run).path == path
    (run / "cameras.json").unlink()
    with pytest.raises(ValueError, match="--gs-frame"):
        resolve_3dgs(*inputs, gs=path)
    np.testing.assert_array_equal(resolve_3dgs(*inputs, gs=path, frame="colmap").transform, np.eye(4))


def test_appearance_input_uses_verified_transform(inputs):
    _, parent, raw, cams = inputs
    path = ply(parent / "saved", 12000)
    app = parent / "nht/appearance_3dgs"
    app.mkdir(parents=True)
    T = np.diag([.25, .25, .25, 1.])
    info = dict(input_ply=str(path), variant="appearance_3dgs_v1", baseline_antialiasing=True,
                source_scene=str(raw), validation_all_images=cams.names[::8], lidar=dict(colmap_to_training=T.tolist()))
    (app / "probe.json").write_text(json.dumps(info))
    m = resolve_3dgs(*inputs)
    np.testing.assert_allclose(m.transform, T)
    assert load_sh(m, "cpu").settings["rasterize_mode"] == "antialiased"
    info["validation_all_images"] = ["wrong.jpg"]
    (app / "probe.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="different capture"):
        resolve_3dgs(*inputs)


def test_continuous_sh_and_incorrect_renderer(inputs):
    _, parent, raw, _ = inputs
    with pytest.raises(FileNotFoundError, match="--gs"):
        resolve_3dgs(*inputs)
    run = parent / "nht/3dgs_continuous"
    path = run / "ckpts/ckpt_119999_rank0.pt"
    checkpoint(path)
    T = np.diag([.25, .25, .25, 1.])
    (run / "probe.json").write_text(json.dumps(dict(source_scene=str(raw), lidar=dict(colmap_to_training=T.tolist()))))
    for target in (None, run, path):
        m = resolve_3dgs(*inputs, gs=target)
        assert m.update == 120000 and load_sh(m, "cpu").settings["method"] == "3dgs"
        np.testing.assert_allclose(m.transform, T)
    checkpoint(path, method="3dgut")
    with pytest.raises(ValueError, match="conventional"):
        resolve_3dgs(*inputs)
    bad = ply(raw, 1)
    (raw / "cfg.yml").write_text("with_ut: true\n")
    with pytest.raises(ValueError, match="conventional"):
        resolve_3dgs(*inputs, gs=bad)


def test_skip_3dgut_and_reject_untrained_cloud(inputs):
    _, parent, raw, _ = inputs
    gut = parent / "3dgut_control"
    path = ply(gut, 30000)
    (gut / "cameras.json").write_text("[]")
    bad = ply(raw, 60000)
    bad.write_bytes(b"ply")
    with pytest.raises(FileNotFoundError, match="--gs"):
        resolve_3dgs(*inputs)
    with pytest.raises(ValueError, match="conventional"):
        resolve_3dgs(*inputs, gs=path, frame="colmap")
    with pytest.raises(ValueError, match="trained Gaussian"):
        resolve_3dgs(*inputs, gs=bad)


def test_equivalent_relocated_capture(inputs):
    _, parent, raw, _ = inputs
    other = parent / "copy"
    path = ply(other, 12800)
    for source in (raw/"sparse", other/"sparse/0"):
        source.mkdir(parents=True)
        (source/"images.bin").write_bytes(b"poses")
        (source/"cameras.bin").write_bytes(b"intrinsics")
    assert resolve_3dgs(*inputs, gs=path).path == path
    (other/"sparse/0/images.bin").write_bytes(b"new poses")
    with pytest.raises(ValueError, match="Unknown coordinate frame"):
        resolve_3dgs(*inputs, gs=path)
