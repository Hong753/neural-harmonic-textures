"""Exercise live snapshot discovery, GPU cache lifecycle and camera frames on CPU."""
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
import view_milo_nht as view


def snapshot(tmp_path):
    obj = setup_scene(tmp_path)
    return dict(obj, kind="milo_lidar", version=1, step=0)


def test_milo_snapshot_mesh(tmp_path):
    from milo_model import MiloModel

    frame = dict(rotation=np.eye(3).tolist(), inverse_quat=[1., 0., 0., 0.], shift=[0., 0., 0.], scale=1.)
    splats = dict(means=torch.tensor([[0., 0., 2.]]), scales=torch.full((1, 3), -3.),
                  quats=torch.tensor([[1., 0., 0., 0.]]), opacities=torch.ones(1), features=torch.zeros(1, 48))
    model = MiloModel(splats, torch.nn.Identity(), {}, frame)
    model.attach(torch.tensor([0]))
    with torch.no_grad():
        model.field.fill_(1.)
        model.field[-1] = -1.
    model.retriangulate("scipy")
    path = tmp_path / "initial.pt"
    torch.save(dict(snapshot(tmp_path), shader={}, frame=frame, model=model.state_dict()), path)
    obj = view._load(path, view.signature(path))
    restored = MiloModel.from_snapshot(obj, "cpu", shader=torch.nn.Identity()).eval()
    snap = view.Snapshot(restored, torch.device("cpu"))
    K = np.array([[90., 0., 64.], [0., 90., 48.], [0., 0., 1.]])
    image = view.MiloFrame(snap, "mesh_depth").render(np.eye(4), K, 128, 96)
    assert image[48, 64].max() > 0
    assert restored.topology is None and snap.mesh is snap.mesh


def test_viewer_follows_initial_rolling_and_final(tmp_path):
    scene = view.MiloScene("orange4f", tmp_path)
    assert scene.scan() == ({}, [])
    obj = snapshot(tmp_path)
    path = tmp_path / "initial.pt"
    path.write_bytes(b"PK")
    assert not scene.scan()[0]
    torch.save(dict(obj, kind="omega_lidar"), path)
    assert not scene.scan()[0]
    torch.save(obj, path)
    initial, notices = scene.scan()
    assert not notices
    first = next(iter(initial.values()))
    np.testing.assert_allclose(first.transform @ scene.cameras.camtoworlds[0], np.eye(4))
    torch.save(dict(obj, step=500), tmp_path/"checkpoint.pt")
    current, notices = scene.scan()
    assert not notices and first.key not in current
    latest = next(iter(current.values()))
    assert latest.label == first.label and latest.update == 500
    pinned = [m for m in current.values() if m.label.startswith("Initial")]
    assert len(pinned) == len(view.MODES) and all(m.update == 0 for m in pinned)
    torch.save(dict(obj, step=12000), tmp_path/"final.pt")
    final, notices = scene.scan()
    assert not notices and latest.key not in final
    assert [m.update for m in final.values() if m.priority == 0] == [12000, 500, 0]
    assert all(item.key in final for item in pinned)


class FakeModel:
    def __init__(self):
        self.mesh_calls = 0

    def mesh(self):
        self.mesh_calls += 1
        return torch.tensor([[-.8, -.8, 2.], [.8, -.8, 2.], [0., .8, 2.]]), torch.tensor([[0, 1, 2]])

    def rgb(self, K, pose, width, height):
        assert not torch.is_grad_enabled()
        torch.testing.assert_close(pose, torch.eye(4))
        return torch.full((height, width, 3), .25), torch.ones(height, width)

    def depth(self, K, pose, width, height):
        assert not torch.is_grad_enabled()
        return torch.full((height, width), 2.), torch.ones(height, width)


def test_render_and_replace(tmp_path, monkeypatch):
    obj = snapshot(tmp_path)
    torch.save(obj, tmp_path / "initial.pt")
    preview = view.MiloPreview(view.MiloScene("orange_office", tmp_path), gpu=0)
    loads = []

    def load(m):
        loads.append(m.path)
        return view.Snapshot(FakeModel(), torch.device("cpu"))

    monkeypatch.setattr(preview, "_restore", load)

    def frame(ids):
        mime, content, headers = preview.render(dict(ids=ids, index=0, offset=[0., 0., 0.],
                                                    yaw=0., pitch=0., width=128, lossless=True))
        assert mime == "image/png" and headers["X-Camera"] == "0.png"
        return np.asarray(Image.open(io.BytesIO(content)))

    catalog = preview.catalog()
    assert catalog["count"] == 2 and len(catalog["models"]) == len(view.MODES)
    frames = {}
    for entry in catalog["models"]:
        kind = entry["kind"].split("/")[-1]
        image = frame([entry["id"], "gt"])
        if kind == "texture":
            assert next(iter(preview.cache.values())).model.mesh_calls == 0
        assert np.all(image[:, 128:] == [70, 100, 110])
        frames[kind] = image[:, :128]
    assert len(loads) == 1 and next(iter(preview.cache.values())).model.mesh_calls == 1
    assert np.all(frames["texture"] == 64) and np.all(frames["coverage"] == 255)
    assert frames["clay"][48, 64].min() > 0 and frames["clay"][0, 0].max() == 0
    assert np.all(frames["normals"][48, 64] == [128, 128, 0])
    assert np.array_equal(frames["mesh_depth"][36, 64], frames["gaussian_depth"][36, 64])
    assert frames["support"][0, 0, 0] == 255 and frames["support"][0, 0, 1] < 32
    assert np.ptp(frames["support"][36, 64]) == 0
    for step in (1000, 2000):
        path = tmp_path / "checkpoint.pt"
        new = tmp_path / "new.pt"
        torch.save(dict(obj, step=step), new)
        new.replace(path)
        preview.next_scan = 0
        models = preview.catalog()["models"]
        assert frame([m["id"] for m in models if m["name"].endswith("NHT RGB")]).shape == (96, 256, 3)
        assert len(preview.cache) == 2
        assert (path, view.signature(path)) in preview.cache
    assert len(loads) == 3
    preview.release()
    assert not preview.cache


@pytest.mark.parametrize("scene,gpu,port", [("orange4f", 4, 8100), ("orange_office", 5, 8101)])
def test_launcher(tmp_path, scene, gpu, port):
    stub = tmp_path / "python"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@"\n')
    stub.chmod(0o755)
    output = f"/data/3dgs_outputs/{scene}/nht/milo_lidar_12k"
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "CUDA_VISIBLE_DEVICES": "9",
           "SOURCE": "/data/raw capture", "CONTINUOUS": "/data/continuous model"}

    def args(mode, *flags):
        result = subprocess.check_output(["bash", SCRIPTS / "milo_lidar.sh", mode, scene,
                                          str(gpu), *flags], env=env, text=True)
        return result.splitlines()[1:]

    train = [str(gpu), "-u", "scripts/train_milo.py", scene, "--source", env["SOURCE"], "--output", output]
    assert args("train") == train + ["--continuous", env["CONTINUOUS"]]
    assert args("resume", "--steps", "12000") == train + ["--resume", "--continuous", env["CONTINUOUS"],
                                                          "--steps", "12000"]
    viewer = [str(gpu), "-u", "scripts/view_milo_nht.py", scene, "--output", output,
              "--bind", "0.0.0.0", "--port"]
    assert args("view") == viewer + [str(port)]
    assert args("view", "8102", "server.example") == viewer + ["8102", "--public-host", "server.example"]
