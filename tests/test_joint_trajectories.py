"""Synchronized joint tours, using real COLMAP, mesh extraction, shading and FFmpeg."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import milo_model as mm
import render_joint_trajectories as video
from test_joint_view import joint, save
from view_milo_nht import _restore_model


def scene(tmp_path, monkeypatch, name="orange4f"):
    monkeypatch.setattr(mm, "create_shader", lambda cfg, dev: torch.nn.Linear(1, 1, bias=False))
    monkeypatch.setitem(video.SCENES, name, (video.SCENES[name][0], 2))
    a = video.arguments([name, "--root", str(tmp_path)])
    obj = joint(tmp_path)
    model = _restore_model(obj, "cpu")
    model.attach(torch.tensor([0]))
    with torch.no_grad():
        model.field.fill_(1.)
        model.field[-1] = -1.
    model.retriangulate("scipy")
    root = Path(obj["source"])/"sparse/0"
    inputs = {label: hashlib.sha256((root/filename).read_bytes()).hexdigest()
              for label, filename in (("poses_sha256", "images.bin"), ("cameras_sha256", "cameras.bin"))}
    cfg = dict(obj["config"], scene=a.scene, steps=128000, inputs=inputs)
    obj.update(step=128000, config=cfg, mesh_ready=True, model=model.state_dict())
    save(a.run/"final.pt", obj)
    return a, obj


@pytest.mark.parametrize("name", ["orange4f", "orange_office"])
def test_paths_and_legacy_transform(tmp_path, monkeypatch, name):
    a, _ = scene(tmp_path, monkeypatch, name)
    _, cameras, center, _ = video.load_scene(a)
    original = cameras.camtoworlds.copy()
    recorded, ids = video.trajectory(a, cameras, center, "recorded")
    np.testing.assert_allclose(recorded[:, 0, 3], [0., .04], atol=1e-9)
    assert ids.tolist() == [0, 1]
    novel, refs = video.trajectory(a, cameras, center, "novel")
    assert not np.allclose(novel, recorded)
    np.testing.assert_array_equal(novel, video.trajectory(a, cameras, center, "novel")[0])
    run = a.parent/"nht"/video.SCENES[name][0]
    run.mkdir()
    transform = np.array([[0., -.3, 0., 5.], [.3, 0., 0., -900000.], [0., 0., .3, .1], [0., 0., 0., 1.]])
    (run/"probe.json").write_text(json.dumps(dict(lidar=dict(colmap_to_training=transform.tolist()))))
    legacy = video.transform_cameras(transform, original)
    expected, ref = video.explore_camera_path(legacy, cameras.camera_ids, seed=42, num_frames=2,
                                             offset_scale=1.25, angle_deg=35.)
    actual, ids = video.trajectory(a, cameras, center, "novel")
    actual[:, :3, 3] += center
    np.testing.assert_allclose(video.transform_cameras(transform, actual), expected, atol=1e-8)
    np.testing.assert_array_equal(ref, ids)
    np.testing.assert_array_equal(original, cameras.camtoworlds)


def test_refuse_partial_mismatched_or_wrong_capture(tmp_path, monkeypatch):
    a, obj = scene(tmp_path, monkeypatch)
    path = a.run/"final.pt"
    path.rename(a.run/"checkpoint.pt")
    with pytest.raises(FileNotFoundError, match="128k"):
        video.load_scene(a)
    for wrong in (dict(step=126000), dict(joint=False), dict(mesh_ready=False),
                  dict(config=dict(obj["config"], scene="orange_office"))):
        save(path, dict(obj, **wrong))
        with pytest.raises(ValueError, match="128k"):
            video.load_scene(a)
    save(path, obj)
    (Path(obj["source"])/"sparse/0/images.bin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="differs from training"):
        video.load_scene(a)


@pytest.mark.skipif(not all(shutil.which(v) for v in ("ffmpeg", "ffprobe")), reason="Needs FFmpeg")
def test_actual_movies_use_one_mesh_and_identical_camera_pairs(tmp_path, monkeypatch):
    a, _ = scene(tmp_path, monkeypatch)
    obj, cameras, center, stamp = video.load_scene(a)
    a.out.mkdir()
    frames, meshes, extractions = [], [], []
    import nht_disk_surface as surface
    render_surface = surface.render_surface
    extract = mm.MiloModel.mesh

    def clay(vertices, faces, K, pose, w, h):
        meshes.append((pose.clone(), K.clone()))
        return render_surface(vertices, faces, K, pose, w, h)

    def rgb(self, K, pose, w, h, raw):
        assert not torch.is_grad_enabled() and raw["features"].shape[-1] == 48
        frames.append((pose.clone(), K.clone()))
        return torch.tensor([1., 0., 0.]).expand(h, w, 3), torch.ones(h, w)

    def mesh(self):
        extractions.append(1)
        return extract(self)

    monkeypatch.setattr(mm.MiloModel, "mesh", mesh)
    monkeypatch.setattr(mm.MiloModel, "rgb", rgb)
    monkeypatch.setattr(surface, "render_surface", clay)
    render = video.make_renderer(obj, "cpu")
    for kind, count in (("recorded", 3), ("novel", 2)):
        video.export(a, cameras, center, stamp, kind, lambda: render)
        path = a.out/f"orange4f_{kind}.mp4"
        assert video.inspect_video(path, 2) == (128*count, 124)
        with Image.open(path.with_suffix(".png")) as preview:
            image = np.asarray(preview)[28:]
            if count == 3:
                assert (image[:, :128] == [70, 100, 110]).all()
            assert (image[:, -256:-128] == [255, 0, 0]).all()
            assert image[:, -128:].max() > 0
        assert json.loads(path.with_suffix(".json").read_text())["step"] == 128000
        video.export(a, cameras, center, stamp, kind, lambda: pytest.fail("Re-rendered a completed tour"))
    assert extractions == [1] and len(frames) == len(meshes) == 4
    for pair, other in zip(frames, meshes):
        torch.testing.assert_close(pair, other, atol=0, rtol=0)
    a.no_gt = True
    with pytest.raises(ValueError, match="--out"):
        video.export(a, cameras, center, stamp, "recorded", lambda: render)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_interruption_never_publishes_partial_movie(tmp_path, monkeypatch):
    a, _ = scene(tmp_path, monkeypatch)
    _, cameras, center, stamp = video.load_scene(a)
    a.out.mkdir()
    a.no_gt = True
    calls = []

    def render(pose, K, w, h):
        if calls:
            raise RuntimeError("Interrupted")
        calls.append(True)
        return [np.zeros((h, w, 3), np.uint8)] * 2

    with pytest.raises(RuntimeError, match="Interrupted"):
        video.export(a, cameras, center, stamp, "recorded", lambda: render)
    assert not list(a.out.glob("*.mp4")) and not list(a.out.glob("*.json"))
    with Image.open(a.out/"orange4f_recorded.png") as preview:
        assert preview.size == (256, 124)
