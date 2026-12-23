"""CPU coverage for camera pairing, panel layout and the chaptered MP4."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import compare_joint_trajectories as video
from test_joint_compare_gs import ply
from test_joint_trajectories import scene
from test_joint_view import save


def setup(root, name, monkeypatch):
    _, obj = scene(root, monkeypatch, name)
    for k, (folder, wm, pairs) in enumerate(video.RUNS):
        cfg = dict(obj["config"], wm_spawn=wm, adaptive_lidar=pairs)
        center = np.array(obj["center"]) + [k*.01, 0., 0.]
        save(root/name/"nht"/folder/"final.pt", dict(obj, config=cfg, center=center.tolist()))
    ply(Path(obj["source"]), 12800)
    a = video.arguments([name, "--root", str(root), "--panel-width", "256"])
    a.out.mkdir(exist_ok=True, parents=True)
    return a, video.inputs(a)


def test_alignment_and_mislabeled_variants(tmp_path, monkeypatch):
    a, (cams, variants, gs) = setup(tmp_path, "orange4f", monkeypatch)
    gs.transform[:3, :3] *= .5
    gs.transform[0, 3] = -1.5e6
    for kind in video.KINDS:
        raw, refs, sh, joint = video.cameras_for_path(a, cams, variants, gs, kind)
        np.testing.assert_allclose(sh[:, 0, 3], .5*raw[:, 0, 3]-1.5e6, atol=1e-9)
        np.testing.assert_allclose(sh[:, :3, :3], raw[:, :3, :3])
        for pose, (run, _, _) in zip(joint, video.RUNS):
            np.testing.assert_allclose(pose[:, :3, 3] + variants[run][1], raw[:, :3, 3], atol=1e-9, rtol=0.)
            np.testing.assert_allclose(pose[:, :3, :3], raw[:, :3, :3])
    obj = variants[video.RUNS[0][0]][0]
    save(tmp_path/a.scene/"nht"/video.RUNS[-1][0]/"final.pt", obj)
    with pytest.raises(ValueError, match="WorldMirror"):
        video.inputs(a)


@pytest.mark.skipif(not all(shutil.which(t) for t in ("ffmpeg", "ffprobe")), reason="Needs FFmpeg")
def test_real_ffmpeg_and_grid(tmp_path, monkeypatch):
    from nht_sh_control import SHRenderer
    import milo_model
    calls = []

    def render(self, pose, K, w, h):
        calls.append(pose)
        return np.full((h, w, 3), (20, 30, 40), np.uint8)

    def rgb(self, K, pose, w, h, raw):
        assert not len(self.cells) and not len(self.selected)
        return torch.ones(h, w, 3)*.5, torch.ones(h, w)

    monkeypatch.setattr(SHRenderer, "render", render)
    monkeypatch.setattr(milo_model.MiloModel, "rgb", rgb)
    for name in video.SCENES:
        a, (cams, variants, gs) = setup(tmp_path/name, name, monkeypatch)
        a.out = tmp_path
        renderers = video.build_renderers(variants, gs, "cpu")
        for kind in video.KINDS:
            if kind == "novel":
                for path in cams.paths:
                    path.unlink()  # No photo access, even when references are available.
            path = video.export(a, cams, variants, gs, kind, lambda: renderers)
            with Image.open(path.with_suffix(".png")) as img:
                assert img.size == (1024, 456)
                assert img.getpixel((90, 100)) == (20, 30, 40)
                assert (img.getpixel((90, 312)) == (70, 100, 110)) == (kind == "recorded")
                for col in (1, 2, 3):
                    assert img.getpixel((90 + col*256, 100)) == (128, 128, 128)
                    assert np.asarray(img)[264:, col*256:(col+1)*256].max() > 0
            video.export(a, cams, variants, gs, kind, lambda: pytest.fail("Re-rendered"))
    assert len(calls) == 8
    movie = video.combine(tmp_path)
    assert video.combine(tmp_path) == movie
    chapters = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(movie)]))["chapters"]
    assert [ch["tags"]["title"] for ch in chapters] == [
        "Orange 4F - Recorded", "Orange 4F - Novel", "Orange Office - Recorded", "Orange Office - Novel"]
    np.testing.assert_allclose([float(ch["start_time"]) for ch in chapters], [0, .2, .4, .6])
    assert video.inspect_video(movie, 8) == (1024, 456)


def test_two_gpu_driver(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(sys, "argv", ["compare_joint_trajectories.py", "both", "--gpus", "4", "5",
                                     "--gs", "4f.ply", "office.pt", "--out", str(tmp_path)])
    monkeypatch.setattr(video.subprocess, "run", lambda cmd, check: commands.append(cmd))
    monkeypatch.setattr(video, "combine", lambda path: commands.append(path))
    video.main()
    assert commands.pop() == tmp_path
    for cmd, name, gpu, gs in zip(sorted(commands), video.SCENES, ("4", "5"), ("4f.ply", "office.pt")):
        args = video.arguments(cmd[3:])
        assert args.scene == name and args.gpus == [int(gpu)] and args.gs == [Path(gs)]
    assert len(commands) == 2
