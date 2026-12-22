"""Exercise launchers and the full mixed Gaussian / measured-site lifecycle on CPU."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from test_joint_training import tiny
import joint_lidar_pairs as pairs
import joint_model as jm
import milo_growth
import train_joint_nht as trainer
import view_milo_nht as viewer


@pytest.mark.parametrize("scene,count,port", [("orange4f", 3539, 8108), ("orange_office", 3180, 8109)])
def test_lidar_launcher_and_full_split(tmp_path, scene, count, port):
    stub = tmp_path / "python"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@"\n')
    stub.chmod(0o755)
    env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", OUTPUT="/wrong", WM_RUN_DIR="/wrong",
               SOURCE=str(tmp_path/"raw space"), WORLD_MIRROR_CACHE=str(tmp_path/"wm"),
               PLANE_CACHE=str(tmp_path/"masks"), CUDA_VISIBLE_DEVICES="1")

    def command(mode, gpu, *extra):
        return subprocess.check_output(["bash", ROOT/"scripts/joint_lidar.sh", mode, scene,
                                        str(gpu), *extra], env=env, cwd=tmp_path, text=True).splitlines()

    train = command("train", 4)
    assert train[1:4] == ["4", "-u", "scripts/train_joint_nht.py"]
    a = trainer.arguments(train[4:])
    assert a.steps == 128000 and a.adaptive_lidar and a.wm_spawn and not a.resume
    assert a.source == tmp_path/"raw space" and a.worldmirror == tmp_path/"wm"
    assert a.plane_cache == tmp_path/"masks"
    assert str(a.output) == f"/data/3dgs_outputs/{scene}/nht/joint_milo_lidar_pairs_128k"
    assert a.lidar_pair_limit == 196608 and len(a.lidar_passes) == 12
    assert (a.lidar_passes[0], a.lidar_passes[-1]) == (49000, 109000)
    assert all((s-a.mesh) % a.rebuild_every == 0 and s not in a.spawn_late for s in a.lidar_passes)
    split = [j for j in range(count) if j % 8]
    assert sorted(i for s in a.lidar_passes for i in trainer.lidar_pass(a, split, s)) == split
    assert trainer.arguments(command("resume", 7)[4:]).resume
    view = command("view", 6)
    assert view[:10] == ["6", "-u", "scripts/view_milo_nht.py", scene, "--output", str(a.output),
                         "--bind", "0.0.0.0", "--port", str(port)]
    assert view[-1].endswith("/joint_milo_wm_spawn_128k/final.pt")
    assert command("view", 3, "8290", "server")[9:12] == ["8290", "--public-host", "server"]
    with pytest.raises(SystemExit):
        trainer.arguments(train[4:] + ["--lidar-pair-limit", "0"])


def adaptive(a):
    a.adaptive_lidar = a.wm_spawn = True
    a.spawn_early, a.spawn_late = [], []
    a.lidar_pair_limit = 96
    a.lidar_passes = [9, 11]
    a.color, a.steps = 13, 15
    a.triangulator = "auto"


def test_growth_resume_and_freeze(tiny):
    a, data, layout = tiny
    adaptive(a)
    config = trainer.configuration(a, data, layout)
    state = jm.fresh(a, data)
    assert state.model.count == len(data.scan()[0])

    def advance(run):
        step = run.done
        i = data.train[step % len(data.train)]
        geom = a.geometry <= step < a.color
        frame = data.frame(i, supervision=geom)
        frame["scene_scale"] = data.scene_scale
        terms, _ = trainer.optimize(a, run, frame, layout.targets(i, frame) if geom else None)
        if step in range(9, a.color):
            assert terms["lidar_zero"].isfinite() and terms["lidar_gradient"].isfinite()
        if run.done in a.lidar_passes:
            count = run.model.count
            splats = {k: v.clone() for k, v in run.model.splats().items()}
            features = run.model.base_features
        trainer.refine(a, run, data, layout)
        if run.done in a.lidar_passes:
            assert run.model.count == count and run.model.base_features is features
            torch.testing.assert_close(dict(run.model.splats()), splats)

    def roundtrip(state):
        jm.save(a, data, state, config)
        path = a.output/"checkpoint.pt"
        snapshot = torch.load(path, weights_only=True, mmap=True)
        displayed = viewer._restore_model(snapshot, "cpu")
        restored = jm.restore(a, data, path, config)
        model = state.model
        for other in (restored.model, displayed):
            assert other.lidar_latest == model.lidar_latest
            torch.testing.assert_close(model.sites(), other.sites())
            torch.testing.assert_close(model.sdf(), other.sdf())
            torch.testing.assert_close(model.mesh(), other.mesh())
        torch.testing.assert_close(model.lidar_links, restored.model.lidar_links)
        assert state.field.state_dict()["param_groups"] == restored.field.state_dict()["param_groups"]
        torch.testing.assert_close(state.field.state_dict()["state"], restored.field.state_dict()["state"])
        return restored

    while state.done < 9:
        advance(state)
    assert state.model.lidar_latest > 0
    assert state.model.site_count == 9*len(state.model.selected)+2*len(state.model.lidar_pairs)
    first = state.model.lidar_pairs.clone()
    assert len(state.model.lidar_links)
    state = roundtrip(state)
    owners = len(state.model.selected)
    advance(state)  # Normal Gaussian pivot growth moves the LiDAR suffix.
    assert len(state.model.selected) > owners
    torch.testing.assert_close(state.model.lidar_pairs, first)
    assert len(state.field.state[state.model.lidar_shift]["exp_avg"]) == len(first)
    state = roundtrip(state)
    advance(state)  # Second pair batch, including a Gaussian-only depth refresh.
    assert state.model.lidar_latest and len(state.model.lidar_pairs) > len(first)
    torch.testing.assert_close(state.model.lidar_pairs[:len(first)], first)
    assert not state.field.state[state.model.lidar_shift]["exp_avg"][len(first):].any()
    clone = roundtrip(state)
    advance(state)
    advance(clone)
    torch.testing.assert_close(clone.model.state_dict(), state.model.state_dict(), rtol=0, atol=0)
    advance(state)
    assert state.done == a.color
    frozen = state.model.lidar_shift.clone()
    while state.done < a.steps:
        advance(state)
    assert not state.model.lidar_shift.requires_grad
    torch.testing.assert_close(frozen, state.model.lidar_shift)
    jm.save(a, data, state, config)
    final = torch.load(a.output/"final.pt", weights_only=True)
    assert "lidar_links" not in final
    torch.testing.assert_close(viewer._restore_model(final, "cpu").mesh(), state.model.mesh())


def test_symmetric_sites_with_bounded_learned_offset():
    rows = torch.tensor([[.2, 0., 2., 0., 0., -1., .006, .035]])
    points, radius = pairs.sites(rows)
    torch.testing.assert_close(points.mean(0), rows[0,:3])
    torch.testing.assert_close(radius, torch.tensor([.035, .035]))
    for shift in (-10., 0., 10.):
        values = pairs.signed(rows, torch.tensor([shift]), .02)
        assert values[0] > 0 and values[1] < 0
        crossing = torch.lerp(*points, values[0]/(values[0]-values[1]))
        assert (crossing - rows[0,:3]).norm() <= .003001
        if not shift:
            torch.testing.assert_close(crossing, rows[0,:3])


def test_full_scratch_export(tiny):
    pytest.importorskip("open3d")
    a, data, layout = tiny
    adaptive(a)
    trainer.run(a, data, layout, None)
    final = json.loads((a.output/"stats/val_step14.json").read_text())
    assert final["lidar_pairs"] > 0
    assert final["sites"] == final["pivot_owners"]*9 + 2*final["lidar_pairs"]
    assert (a.output/"mesh.ply").stat().st_size > 0
    a.resume = True
    trainer.run(a, data, layout, trainer.existing(a))


def test_mesh_gaps_on_visually_covered_measurements():
    from milo_evaluate import _covered_gaps, _covered_stats, _compare
    laser = torch.tensor([[1., 2., 3., 4., 0., 5.]])
    z = torch.tensor([[0., 2., 3.8, 4., 0., 0.]])
    depth = torch.tensor([[1., 2., 3., 4., 1., 5.1]])
    alpha = torch.tensor([[.99, .65, .8, .4, .9, .9]])
    _, gaps = _compare(z, laser)
    counts = _covered_gaps(laser, depth, alpha, gaps)
    assert _covered_stats(counts) == dict(covered_returns=3, missing=2, gap_fraction=2/3)
    assert _covered_stats(counts*0)["gap_fraction"] is None


def test_growth_throttled_before_probing(tiny, monkeypatch):
    a, data, layout = tiny
    state = jm.fresh(a, data)
    model = state.model
    model.attach(torch.arange(7))
    field = model.field_optimizer()
    monkeypatch.setattr(milo_growth, "site_budget", lambda model, requested: 0)
    stats = pairs.refine_pairs(model, field, data, data.train, 256, a.seed)
    assert stats["added"] == 0 and stats["skipped"] == "memory" and stats["limit"] == 0
    assert model.lidar_pairs is None and len(field.param_groups) == 1
