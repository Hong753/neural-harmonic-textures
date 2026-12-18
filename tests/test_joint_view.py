"""Preview before mesh initialization and across atomic training snapshots."""
import io
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from test_disk_view import setup_scene
import milo_model as mm
import view_milo_nht as view


def joint(root):
    obj = setup_scene(root)
    frame = dict(rotation=np.eye(3).tolist(), inverse_quat=[1., 0., 0., 0.],
                 shift=[0., 0., 0.], scale=1.)
    base = dict(means=torch.tensor([[0., 0., 2.]]), scales=torch.full((1, 3), -3.),
                quats=torch.tensor([[1., 0., 0., 0.]]), opacities=torch.ones(1),
                features=torch.full((1, 48), .25, dtype=torch.half))
    shader = torch.nn.Linear(1, 1, bias=False)
    shader.weight.data.fill_(.5)
    model = mm.MiloModel(base, shader, {}, frame)
    return dict(obj, kind="milo_lidar", version=1, step=0, joint=True, mesh_ready=False,
                model=model.state_dict(), shader={}, frame=frame, config=dict(streamed=True))


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def test_joint_live_transition(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "create_shader", lambda cfg, dev: torch.nn.Linear(1, 1, bias=False))
    obj = joint(tmp_path)
    run = tmp_path / "run"
    scene = view.MiloScene("orange4f", run)
    preview = view.MiloPreview(scene, 0)
    assert not preview.catalog()["models"]
    save(run / "initial.pt", obj)
    preview.next_scan = 0
    catalog = preview.catalog()
    assert catalog["count"] == 2
    assert {m["kind"] for m in catalog["models"]} == {
        "latest/texture", "latest/gaussian_depth", "latest/coverage"}
    assert any("first mesh" in note for note in catalog["notices"])
    first = catalog["models"][0]

    def restore(item):
        model = view._restore_model(view._load(item.path, item.stamp), "cpu")
        assert not model.training and not model.shader.training
        assert model.shader.weight.item() == .5
        return view.Snapshot(model, "cpu")

    def rgb(self, K, pose, width, height):
        assert len(self.selected) == 0
        torch.testing.assert_close(pose, torch.eye(4))
        return (self.base_features[0, :3].float().expand(height, width, 3),
                self.shader.weight.expand(height, width))

    def depth(self, K, pose, width, height):
        z = self.base_means[0, 2].expand(height, width)
        return z, torch.ones_like(z)

    monkeypatch.setattr(preview, "_restore", restore)
    monkeypatch.setattr(mm.MiloModel, "rgb", rgb)
    monkeypatch.setattr(mm.MiloModel, "depth", depth)

    def draw(key):
        _, png, _ = preview.render(dict(ids=[key], index=0, yaw=0., pitch=0., width=128,
                                        offset=[0., 0., 0.], lossless=True))
        return np.asarray(Image.open(io.BytesIO(png)))

    images = {m["kind"]: draw(m["id"]) for m in catalog["models"]}
    assert np.all(images["latest/texture"] == 64)
    assert np.all(images["latest/coverage"] == 128)
    assert images["latest/gaussian_depth"][48, 64].argmax() == 1
    save(run/"checkpoint.pt", dict(obj, step=44_000))
    preview.next_scan = 0
    before = preview.catalog()["models"][0]
    assert before["name"] == first["name"] and before["id"] != first["id"]
    assert np.all(draw(before["id"]) == 64)
    model = view._restore_model(obj, "cpu")
    model.attach(torch.tensor([0]))
    with torch.no_grad():
        model.field.fill_(1.)
        model.field[-1] = -1.
    model.retriangulate("scipy")
    save(run/"checkpoint.pt", dict(obj, step=45_000, mesh_ready=True, model=model.state_dict()))
    preview.next_scan = 0
    models = preview.catalog()["models"]
    assert len(models) == len(view.MODES) + 3
    assert models[0]["name"] == first["name"] and models[0]["step"] == 45_000
    assert not any(m["kind"] == "initial/clay" for m in models)
    mesh = next(m for m in models if m["kind"] == "latest/mesh_depth")
    assert draw(mesh["id"])[48, 64].max() > 0
    assert next(reversed(preview.cache.values())).model.streamed
    with pytest.raises(ValueError, match="Checkpoint changed"):
        draw(before["id"])


def test_reference_runs_and_bad_headers(tmp_path):
    initial = joint(tmp_path)
    ref = {k: v for k, v in initial.items() if k not in ("joint", "mesh_ready")}
    paths = [tmp_path / name / "final.pt" for name in ("dense", "regular")]
    save(paths[0], dict(ref, step=24_000))
    save(paths[1], dict(ref, step=12_000))
    run = tmp_path / "joint"
    scene = view.MiloScene("orange_office", run, baseline=paths)
    assert scene.scan() == ({}, [])
    save(run/"initial.pt", initial)
    save(run/"checkpoint.pt", dict(initial, step=12_000))
    models, _ = scene.scan()
    assert [m.update for m in models.values() if not m.priority] == [12_000, 0, 24_000, 12_000]
    assert {m.path for m in models.values() if m.kind.endswith("/clay")} == set(paths)
    save(run/"checkpoint.pt", dict(initial, mesh_ready="False"))
    models, notes = scene.scan()
    assert any("mesh stage" in s for s in notes)
    assert next(iter(models.values())).path == run/"initial.pt"


@pytest.mark.parametrize("scene,gpu,port", [("orange4f", "4", 8104), ("orange_office", "5", 8105)])
def test_joint_launchers(tmp_path, scene, gpu, port):
    exe = tmp_path / "python"
    exe.write_text('#!/bin/bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@"\n')
    exe.chmod(0o755)
    env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", CUDA_VISIBLE_DEVICES="1",
               CONTINUOUS="should not be loaded")

    def launch(mode, *rest):
        lines = subprocess.check_output(["bash", SCRIPTS/"joint_nht.sh", mode, scene, gpu, *rest],
                                        cwd=tmp_path, env=env, text=True).splitlines()
        return lines[1:]

    root = f"/data/3dgs_outputs/{scene}/nht"
    out = root + "/joint_milo_layout_128k"
    src = f"/data/colmap_scenes/{scene}"
    if scene == "orange4f" and not Path(src, "images").is_dir():
        src = "/data/gh_workspace/data/orange_4F_first_gs_input"
    train = [gpu, "-u", "scripts/train_joint_nht.py", scene, "--source"]
    assert launch("train") == train + [src, "--output", out]
    assert launch("resume") == train + [src, "--output", out, "--resume"]
    view = [gpu, "-u", "scripts/view_milo_nht.py", scene, "--output"]
    opts = ["--bind", "0.0.0.0", "--port"]
    refs = ["--baseline", root + "/milo_dense_24k/final.pt", "--baseline", root + "/milo_lidar_12k/final.pt"]
    assert launch("view") == view + [out] + opts + [str(port)] + refs
    env.update(SOURCE="/source path", OUTPUT="/new run", PLANE_CACHE="/old priors")
    assert launch("resume", "--seed", "17") == train + [
        env["SOURCE"], "--output", env["OUTPUT"], "--resume", "--plane-cache", env["PLANE_CACHE"],
        "--seed", "17"]
    assert launch("view", "8137", "example.org") == view + [env["OUTPUT"]] + opts + [
        "8137", "--public-host", "example.org"] + refs


@pytest.mark.parametrize("args", [[], ["train", "unknown", "1"], ["view", "orange4f", "abc"],
                                  ["view", "orange4f", "0", "8104", "example.org", "extra"]])
def test_reject_invalid_arguments(args):
    result = subprocess.run(["bash", SCRIPTS/"joint_nht.sh", *args], text=True, capture_output=True)
    assert result.returncode == 2 and "Usage:" in result.stderr
