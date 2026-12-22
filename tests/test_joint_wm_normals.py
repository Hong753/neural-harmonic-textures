"""Joint WorldMirror normal priors on a small registered COLMAP scene."""
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import joint_wm_normals as wm
import nht_worldmirror
from omega_lidar import LidarData
from test_disk_data import capture


def _scene(tmp_path, **kwargs):
    source, scene, cache, device = capture(tmp_path, **kwargs)
    return LidarData(source, cache, device), scene / "nht/priors/worldmirror_covis32"


def test_legacy_maps_and_no_depth_targets(tmp_path):
    data, root = _scene(tmp_path)
    normal = np.zeros((16, 20, 3), np.float16)
    normal[..., 2] = 2
    normal[:, :4] = [-2., 0., 0.]  # At the left edge, positive X faces camera.
    normal[0, 0, 0] = np.nan
    valid = np.ones((16, 20), bool)
    valid[2, 3] = False
    # These object members would raise if loaded with allow_pickle=False.
    np.savez_compressed(root / "1.png.npz", normal=normal, valid=valid, joint_camera_indices=[1, 2],
                        depth=np.array(None), depth_confidence=np.array(None))
    loader = wm.Normals(data, root)
    assert loader.identity == json.loads(json.dumps(loader.identity))
    assert loader.identity["scored_views"] == 0
    for index in data.val:
        with pytest.raises(ValueError, match="Held-out"):
            loader.get(index, 32, 40)
    n, w = loader.get(1, 32, 40)
    assert n.shape == (32, 40, 3) and w.shape == (32, 40)
    assert w.dtype == n.dtype == torch.float32 and n.device == w.device == data.device
    assert (w >= 0).all() and (w <= 1).all()
    assert w[:2, :2].sum() == 0 and w[4:6, 6:8].sum() == 0
    assert not n[w == 0].any()
    torch.testing.assert_close(n[16, 4], torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(n[16, 20], torch.tensor([0., 0., -1.]))
    assert w[16, 6] < w[16, 4] == w[16, 20] == 1
    assert loader.get(2, 16, 20)[1][0, 0] == 1  # Old depth confidence here is .001.


def test_native_normal_scores_and_map_signature(tmp_path):
    data, root = _scene(tmp_path)
    path = root / "1.png.npz"
    original = wm.Normals(data, root).identity
    scores = np.full((16, 20), 2., np.float32)
    scores[0, :4] = [np.nan, 0., .1, np.inf]
    with np.load(path) as arrays:
        content = dict(arrays)
    np.savez_compressed(path, **content, normal_confidence=scores)
    loader = wm.Normals(data, root)
    assert loader.identity != original and loader.identity["scored_views"] == 1
    n, w = loader.get(1, 16, 20)
    assert not n[0, [0, 1, 3]].any()
    assert not w[0, [0, 1, 3]].any() and 0. < w[0, 2] < .1 and w[0, 4] == 1.
    np.savez_compressed(path, **content, normal_confidence=scores.T)
    with pytest.raises(ValueError, match="normal map"):
        wm.Normals(data, root).get(1, 16, 20)


@pytest.mark.parametrize("key", ["images", "backend", "poses_sha256", "scan_sha256", "camera_convention"])
def test_manifest_mismatch(tmp_path, key):
    data, root = _scene(tmp_path)
    path = root / "manifest.json"
    spec = json.loads(path.read_text())
    spec[key] = "wrong"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="orld[Mm]irror"):
        wm.Normals(data, root)


def test_training_only_context_and_changed_photo(tmp_path):
    data, root = _scene(tmp_path, bad_context=True)
    with pytest.raises(ValueError, match="training cameras only"):
        wm.Normals(data, root)
    data.train.pop()
    with pytest.raises(ValueError, match="full training split"):
        wm.Normals(data, root)
    data.train.append(7)
    Image.new("RGB", (40, 32), "green").save(data.source / "images/1.png")
    with pytest.raises(ValueError, match="training photos"):
        wm.Normals(data, root)


def test_prepare_only_when_missing(tmp_path, monkeypatch):
    scene = tmp_path / "orange_office"
    root = scene / "nht/priors/worldmirror_covis32"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,2")
    monkeypatch.setenv("CONDA_EXE", "/opt/anaconda3/bin/conda")

    def prepare(cmd, *, check):
        assert check and cmd[:5] == ["/opt/anaconda3/bin/conda", "run", "--no-capture-output",
                                     "-n", "nht-worldmirror"]
        assert cmd[cmd.index("--gpu")+1] == "4" and cmd[cmd.index("--output")+1] == str(root)
        assert cmd[cmd.index("--source")+1] == "/raw"
        assert cmd[cmd.index("--grouping")+1] == "covis"
        root.mkdir(parents=True)
        (root / "manifest.json").touch()
    call = Mock(side_effect=prepare)
    monkeypatch.setattr(wm.subprocess, "run", call)
    for override in (None, root, None):
        assert wm.resolve_cache(scene, scene.name, Path("/raw"), override) == root
    with pytest.raises(FileNotFoundError, match="completed"):
        wm.resolve_cache(scene, scene.name, Path("/raw"), tmp_path / "missing")
    call.assert_called_once()


def test_export_normal_confidence(tmp_path, monkeypatch):
    import prepare_worldmirror as export

    shape = (1, 2, 28, 42)
    model = nht_worldmirror.WorldMirror.__new__(nht_worldmirror.WorldMirror)
    model.device = torch.device("cpu")
    model.model = Mock(return_value=dict(
        depth=torch.full(shape, 2.), depth_conf=torch.full(shape, 7.),
        normals=torch.tensor([0., 0., 1.]).expand(*shape, 3),
        normals_conf=torch.full((*shape, 1), 3.)))
    model.model.return_value["normals_conf"][0, 0, 0, 0] = torch.nan
    photo = tmp_path / "test.png"
    Image.new("RGB", (42, 28)).save(photo)
    cameras = {i: dict(photo=photo, size=(42, 28), K=np.eye(3), c2w=np.eye(4)) for i in (1, 2)}
    monkeypatch.setattr(export, "project_scan", lambda *args: np.ones(shape[2:]))
    monkeypatch.setattr(export, "scale_vote", lambda *args: (1., True))
    _, arrays = next(export.predict_group(model, cameras, [1, 2], [1], None, 42))
    assert arrays["normal_confidence"][0, 0] == 0. and arrays["normal_confidence"][0, 1] == 3.
    assert (arrays["depth_confidence"] == 7.).all()
    del model.model.return_value["normals_conf"]
    _, legacy = next(export.predict_group(model, cameras, [1, 2], [1], None, 42))
    assert "normal_confidence" not in legacy
