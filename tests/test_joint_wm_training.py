"""Exercise launchers, plane births, mesh, viewer and checkpoint boundaries on CPU."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from test_joint_training import tiny
import joint_model as jm
from joint_wm_normals import Normals
import train_joint_nht as trainer
import view_milo_nht as viewer


@pytest.mark.parametrize("scene,count,port", [("orange4f", 3539, 8106), ("orange_office", 3180, 8107)])
def test_launcher_and_schedule(tmp_path, scene, count, port):
    stub = tmp_path / "python"
    stub.write_text('#!/bin/bash\necho "$CUDA_VISIBLE_DEVICES"\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", OUTPUT="/previous", CUDA_VISIBLE_DEVICES="0",
               SOURCE=str(tmp_path / "capture"), WORLD_MIRROR_CACHE=str(tmp_path / "wm"))

    def command(mode, gpu, *args):
        out = subprocess.check_output(["bash", str(ROOT/"scripts/joint_wm.sh"), mode, scene, str(gpu), *args],
                                      text=True, cwd=tmp_path, env=env)
        return out.splitlines()

    train = command("train", 4)
    assert train[1:4] == ["4", "-u", "scripts/train_joint_nht.py"]
    a = trainer.arguments(train[4:])
    assert a.scene == scene and a.steps == 128000 and not a.resume
    assert a.worldmirror == tmp_path/"wm" and a.wm_spawn
    assert str(a.output) == f"/data/3dgs_outputs/{scene}/nht/joint_milo_wm_spawn_128k"
    assert trainer.arguments(command("resume", 5)[4:]).resume
    view = command("view", 7)
    assert view[:4] == ["7", "-u", "scripts/view_milo_nht.py", scene]
    assert view[4:10] == ["--output", str(a.output), "--bind", "0.0.0.0", "--port", str(port)]
    assert command("view", 6, "8800", "host")[9:12] == ["8800", "--public-host", "host"]
    train = [i for i in range(count) if i % 8]
    assert (a.fixed, a.geometry, a.mesh, a.color) == (7000, 15000, 45000, 120000)
    assert a.spawn_early == [18000, 24000, 30000, 36000, 42000]
    assert a.spawn_late == [57000, 69000, 81000, 93000]
    assert sorted(i for step in a.spawn_early for i in trainer.spawn_pass(a, train, step)[0]) == train
    late = [i for step in a.spawn_late for i in trainer.spawn_pass(a, train, step)[0]]
    assert len(set(late)) == 4*256 and set(late).issubset(train)
    assert trainer.spawn_pass(a, train, a.color) is None
    assert trainer.spawn_pass(a, train, a.mesh) is None


@pytest.mark.parametrize("pair_growth", [False, True])
def test_scratch_spawn_mesh_resume(tiny, tmp_path, monkeypatch, pair_growth):
    a, data, baseline = tiny
    old = trainer.configuration(a, data, baseline)
    assert "wm_spawn" not in old and "wm_normal" not in old["weights"]
    a.wm_spawn = True
    a.spawn_early, a.spawn_late = [7], [10]
    a.early_limit, a.late_limit = 8, 5
    if pair_growth:
        a.adaptive_lidar, a.lidar_passes, a.lidar_pair_limit = True, [9, 11], 32
    masks = trainer.resolve_root(tmp_path)
    root = tmp_path / "wm"
    root.mkdir()
    meta = json.loads((masks/"sam3/manifest.json").read_text())
    meta.update(backend="worldmirror", group_size=7, poses_sha256=data.identity["poses_sha256"],
                scan_sha256=data.identity["scan_sha256"])
    (root/"manifest.json").write_text(json.dumps(meta))
    for name in meta["images"]:
        normal = np.zeros((32, 48, 3), np.float16)
        normal[..., 2] = -1.
        normal[..., 0] = .1
        np.savez(root/(name+".npz"), normal=normal, valid=np.ones((32, 48), bool),
                 joint_camera_indices=data.train)
    layout = trainer.Layout(data, masks, a.output/"wm_layout", normals=Normals(data, root))
    config = trainer.configuration(a, data, layout)
    assert json.loads(json.dumps(config)) == config and config["weights"]["wm_normal"] > 0
    state = jm.fresh(a, data)
    assert state.model.count == len(data.scan()[0])
    # Simulate undercoverage in the tiny CUDA stand-in. The real placement,
    # visibility, resizing, metric field fusion and triangulation all run.
    depth = jm.JointModel.depth

    def patchy(self, K, pose, width, height, raw=None):
        z, alpha = depth(self, K, pose, width, height, raw)
        if raw is None:
            alpha = .1*alpha
        return z, alpha

    monkeypatch.setattr(jm.JointModel, "depth", patchy)

    def restart(state):
        jm.save(a, data, state, config)
        path = trainer.existing(a)
        check = torch.load(path, weights_only=True, mmap=True)
        snapshot = viewer._restore_model(check, torch.device("cpu"))
        assert snapshot.count == state.model.count
        restored = jm.restore(a, data, path, config)
        if hasattr(state.model, "plane_anchors"):
            torch.testing.assert_close(state.model.plane_anchors, restored.model.plane_anchors)
        if state.done >= a.mesh:
            torch.testing.assert_close(snapshot.sites(), restored.model.sites())
        for key, opt in state.opts.items():
            p, q = state.model.gaussians[key], restored.model.gaussians[key]
            torch.testing.assert_close(opt.state[p], restored.opts[key].state[q])
        return restored

    a.resume = True
    while state.done < a.steps:
        i = data.train[state.done % len(data.train)]
        use = a.geometry <= state.done < a.color
        frame = data.frame(i, supervision=use)
        frame["scene_scale"] = data.scene_scale
        targets = layout.targets(i, frame) if use else None
        terms, _ = trainer.optimize(a, state, frame, targets)
        if use:
            assert terms["wm_pixels"] > 0
        if state.done == a.geometry:
            with torch.no_grad():
                xyz = state.model.metric()[0]
                state.model.base_opacities[xyz[:, 0].abs() > .11] = -20
        trainer.refine(a, state, data, layout)
        if state.done == a.mesh:
            assert (state.model.selected >= state.model._plane_start).any()
        if state.done in (a.geometry, 7, 10):
            state = restart(state)
    births = [json.loads(line) for line in (a.output/"training.jsonl").read_text().splitlines()
              if '"plane_spawn"' in line]
    assert [b["step"] for b in births] == [7, 10]
    assert all(b["spawned_gaussians"] > 0 for b in births)
    assert sum(b["spawned_gaussians"] for b in births) == len(state.model.plane_anchors)
    if pair_growth:
        assert len(state.model.lidar_pairs) and not state.model.lidar_shift.requires_grad
    assert not state.model.base_means.requires_grad and not state.model.field.requires_grad
    assert state.model.base_features.requires_grad
