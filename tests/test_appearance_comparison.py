"""Exercise the full compositor, video encoder and camera transforms without CUDA."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import render_appearance_comparison as movies
from nht_live_models import Model
from nht_trajectory_dataset import RecordedCameras


COLORS = [(215, 50, 70), (55, 190, 115), (30, 96, 207)]
W, H, N = 480, 270, 9


class Renderer:
    def __init__(self, model):
        self.step = model.update - 1
        self.appearance_renderer = model.config.get("appearance_renderer", "native")
        self.index = model.priority
        self.calls = []
        if self.index == 0:
            # A rectangular floor below the eye of a +Z-facing camera.
            x, z = torch.meshgrid(torch.linspace(-.7, .7, 301), torch.linspace(-.3, .3, 121), indexing="xy")
            means = torch.stack((x, torch.ones_like(x), z), -1).reshape(-1, 3)
            self.splats = dict(means=means, opacities=torch.ones(len(means)), scales=torch.zeros_like(means),
                               quats=torch.tensor([[1., 0., 0., 0.]]).expand(len(means), -1))
            self.coeffs = torch.zeros(len(means), 1, 3)

    def render(self, pose, K, width, height):
        assert (width, height) == (W, H)
        self.calls.append((pose.copy(), K.copy()))
        rgb = np.full((height, width, 3), COLORS[self.index], np.uint8)
        return rgb if not self.index else (rgb, np.ones((height, width)))


@pytest.fixture
def capture(tmp_path, monkeypatch):
    poses = np.tile(np.eye(4), (N, 1, 1))
    poses[:, 0, 3] = np.linspace(-.5, .5, N)
    ks = np.tile(np.array([[310., 0., W/2], [0., 310., H/2], [0., 0., 1.]]), (N, 1, 1))
    ks[:, 0, 0] += np.arange(N)
    paths = [tmp_path / f"{i}.png" for i in range(N)]
    for i, path in enumerate(paths):
        Image.new("RGB", (W, H), (190, 170, 20 + 15*i)).save(path)
    cameras = RecordedCameras([p.name for p in paths], poses, ks, np.tile([W, H], (N, 1)), paths, np.ones(N))
    scene = SimpleNamespace(cameras=cameras, scene="orange_office", parent=tmp_path, raw=tmp_path, probe={}, count=N)
    sim = np.array([[0., -2., 0., 3.], [2., 0., 0., 2.], [0., 0., 2., 1.], [0., 0., 0., 1.]])
    models = [Model(tmp_path / str(i), tmp_path, kind, kind, update, sim if i == 2 else np.eye(4),
                    (1, 2, 3, 4), i, {"appearance_renderer": "ewa-bins"} if i == 1 else {})
              for i, (kind, update) in enumerate(zip(("3dgs", "nht", "nht"), (128000, 5000, 120000)))]
    renderers = [Renderer(m) for m in models]
    renderers[1].splats = {k: v.clone() for k, v in renderers[0].splats.items()}
    renderers[1].splats["quats"] *= 2
    monkeypatch.setattr(movies, "LiveScene", lambda *a, **kw: scene)
    monkeypatch.setattr(movies, "select_models", lambda *a: models)
    monkeypatch.setattr(movies, "load_model", lambda m: renderers[m.priority])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return cameras, renderers, sim


def test_previews_and_mismatched_settings(tmp_path, capture):
    out = tmp_path / "preview"
    args = ["--preview-only", "--out", str(out)]
    movies.main(args)
    assert sorted(p.name for p in out.iterdir()) == ["comparison.json", "random.png", "recorded.png"]
    info = json.loads((out / "comparison.json").read_text())
    assert [m["update"] for m in info["models"]] == [128000, 5000, 120000]
    with pytest.raises(ValueError, match="Different checkpoints or settings"):
        movies.main(args + ["--seed", "8"])
    capture[1][1].splats["means"][0, 2] += .1
    with pytest.raises(ValueError, match="disagree on means"):
        movies.main(args)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Requires FFmpeg")
@pytest.mark.parametrize("kind,layout", [("recorded", "map"), ("random", "map"), ("random", "row")])
def test_video_layout_and_shared_camera(tmp_path, capture, kind, layout):
    cameras, renderers, sim = capture
    if kind == "random":
        for photo in cameras.paths:
            photo.unlink()  # Novel views must never substitute a nearby GT image.
    out = tmp_path / "videos"
    args = ["--out", str(out), "--path", kind, "--random-layout", layout]
    movies.main(args)
    path = out / f"{kind}.mp4"
    cols, rows = (3, 1) if layout == "row" else (2, 2)
    hh = 26
    width, height = movies.inspect_video(path, N)
    assert (width, height) == (W*cols, (H+hh)*rows)
    raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", str(path),
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    frames = np.frombuffer(raw, np.uint8).reshape(N, height, width, 3)
    for i, frame in enumerate(frames):
        panels = frame[hh+H//2::H+hh, W//2::W].reshape(-1, 3)
        np.testing.assert_allclose(panels[-3:], COLORS, atol=6)
        if kind == "recorded":
            np.testing.assert_allclose(panels[0], [190, 170, 20 + 15*i], atol=6)
    if kind == "random" and layout == "map":
        region = frames[:, hh:hh+H, :W].astype(int)
        assert np.count_nonzero(abs(region[0] - region[-1]) > 35) > 100
    poses, ids = movies.plan(cameras, kind, 42)
    if kind == "random":
        assert not np.allclose(poses, cameras.camtoworlds)
    for j, renderer in enumerate(renderers):
        assert len(renderer.calls) == N
        for i, (pose, intrinsics) in enumerate(renderer.calls):
            expected = poses[i].copy()
            if j == 2:
                expected = sim @ expected
                expected[:3, :3] /= 2.
            np.testing.assert_allclose(pose, expected, atol=1.e-10)
            np.testing.assert_allclose(intrinsics, cameras.Ks[ids[i]])
    movies.main(args)
    assert all(len(renderer.calls) == N for renderer in renderers)
