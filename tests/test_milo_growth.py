"""Verify dense refinement, optimizer migration, snapshot recovery and baseline comparison."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0, str(SCRIPTS))
from test_milo_training import dataset, gpu_stubs
from test_milo_view import snapshot
import milo_growth as growth
from milo_model import MiloModel, read_continuous
import train_milo as trainer
from view_milo_nht import MiloScene


def test_extension_preserves_optimizer_and_old_sites(tmp_path, gpu_stubs):
    data, p, _, _, _ = dataset(tmp_path)
    m, _ = read_continuous(p, data)
    m.attach(torch.arange(16))
    m.streamed = True
    m.retriangulate("scipy")
    opt = m.optimizer()
    sum(g["params"][0].sum() for g in opt.param_groups).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    old = {key: value.clone() for key, value in m.state_dict().items()}
    sites = m.sites()
    moments = {g["name"]:opt.state[g["params"][0]] for g in opt.param_groups}
    raw = m.splats()
    # Keep copies separate from the optimizer tensors that get resized.
    moments = {name: {k:v.clone() for k,v in state.items()} for name,state in moments.items()}
    target = torch.linspace(-.9, .9, 18)
    extra = torch.tensor([32, 20])
    box = m.candidate_sites(extra, 1.1)
    growth.append(m, opt, extra, 1.1, target, torch.ones(18))
    assert len(m.cells) == 0 and m.topology is None
    torch.testing.assert_close(m.splats(), raw)
    for before, added, after in zip(sites, box, m.sites()):
        torch.testing.assert_close(torch.cat((before, added)), after)
    for group in opt.param_groups:
        name, param = group["name"], group["params"][0]
        assert param is getattr(m, name)
        n = len(old[name])
        torch.testing.assert_close(param[:n], old[name])
        state = opt.state[param]
        assert state["step"] == 1
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(state[key][:n], moments[name][key])
            assert not state[key][n:].any()
    torch.testing.assert_close(m.sdf()[-18:], target)
    with pytest.raises(ValueError, match="Repeated"):
        growth.append(m, opt, extra, 1.1, target, torch.ones(18))
    m.retriangulate("scipy")
    snap = dict(kind="milo_lidar", version=1, config=dict(streamed=True), model=m.state_dict(),
                frame=m.frame, shader=m.shader_config)
    restored = MiloModel.from_snapshot(snap, "cpu")
    assert restored.streamed and restored.topology is None
    torch.testing.assert_close(m.sites(), restored.sites())
    torch.testing.assert_close(m.mesh(), restored.mesh())


def test_dense_train_and_resume_after_growth(tmp_path, gpu_stubs, monkeypatch):
    pytest.importorskip("open3d")
    data, path, raw, _, _ = dataset(tmp_path)
    out = tmp_path/"dense"
    a = trainer.arguments(["orange4f", "--dense", "--source", str(data.source), "--output", str(out),
                           "--continuous", str(path), "--pivot-gaussians", "20", "--steps", "7",
                           "--warmup", "1", "--save-every", "5", "--rebuild-every", "3",
                           "--grow-count", "6", "--grow-every", "2", "--max-pivot-gaussians", "28",
                           "--refresh-every", "4", "--refresh-views", "3", "--no-lpips",
                           "--paint-views", "3", "--triangulator", "scipy"])
    # Exercise real multisensor fusion and optimization with a deterministic
    # candidate pool. Gap selection is covered separately with real triangles.
    def candidates(model, data, limit, views, seed):
        return torch.arange(model.count)[~torch.isin(torch.arange(model.count), model.selected)][:limit]
    monkeypatch.setattr(growth, "choose", candidates)
    trainer.run(a, data)
    def read():
        return torch.load(out/"final.pt", map_location="cpu", weights_only=True)
    final = read()
    stats = json.loads((out/"stats/val_step6.json").read_text())
    assert stats["views"] == 2 and 20 < stats["pivot_owners"] <= 28
    assert stats["sites"] == stats["pivot_owners"] * 9
    assert stats["triangles"] > 0 and stats["tetrahedra"] > 0
    for k, v in raw.items():
        torch.testing.assert_close(v, final["model"]["base_"+k])
    assert (out/"mesh.ply").stat().st_size > 0
    events = [json.loads(line) for line in (out/"training.jsonl").read_text().splitlines()]
    assert [e["step"] for e in events if e.get("event") == "growth"] == [2, 4]
    assert "view_faces" in events[0] and "faces" not in events[0]
    (out/"final.pt").unlink()
    a.resume = True
    trainer.run(a, data)
    torch.testing.assert_close(read()["model"], final["model"])
    a.dense = False
    with pytest.raises(ValueError, match="mode"):
        trainer.setup(a, data)


def test_missing_fusion_does_not_create_pivots(tmp_path, gpu_stubs, monkeypatch):
    data, p, _, _, _ = dataset(tmp_path)
    model, _ = read_continuous(p, data)
    model.attach(torch.arange(15))
    monkeypatch.setattr(growth, "choose", lambda *args: torch.tensor([16]))
    monkeypatch.setattr(model, "measurements", lambda *args: (-torch.ones(9),torch.zeros(9)))
    a = trainer.arguments(["orange4f", "--dense", "--output", str(tmp_path/"out"),
                           "--source", str(data.source)])
    assert (a.steps, a.pivot_gaussians, a.max_pivot_gaussians) == (24000, 2000000, 4000000)
    assert growth.grow(model, model.optimizer(), data, a, 4000) == 0
    assert len(model.selected) == 15
    trainer.check_surface(torch.tensor([[20., 0., 8.], [0., 20., 8.], [0., 0., 1.]]), "auto", True)


def test_baseline_remains_distinct_at_12000(tmp_path):
    obj = snapshot(tmp_path)
    output = tmp_path/"dense"
    output.mkdir()
    ref = tmp_path/"final.pt"
    scene = MiloScene("orange4f", output, baseline=ref)
    torch.save(dict(obj, step=12000), ref)
    assert not scene.scan()[0]
    torch.save(dict(obj, step=12000), output/"checkpoint.pt")
    models, notices = scene.scan()
    assert not notices
    assert {m.kind for m in models.values() if m.priority == 0} == {"latest/texture","baseline/texture"}


@pytest.mark.parametrize("scene,port", [("orange4f",8102), ("orange_office",8103)])
def test_dense_launchers(tmp_path, scene, port):
    exe = tmp_path/"python"
    exe.write_text('#!/bin/bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@"\n')
    exe.chmod(0o755)
    env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", SOURCE="/path with spaces")
    def args(mode, *extra):
        return subprocess.check_output(["bash", SCRIPTS/"milo_lidar.sh", mode, scene,
                                        "4", *extra], text=True, env=env).splitlines()[1:]
    base = f"/data/3dgs_outputs/{scene}/nht"
    train = ["4", "-u", "scripts/train_milo.py", scene, "--source", env["SOURCE"],
             "--output", base+"/milo_dense_24k"]
    dense = ["--dense", "--triangulator", "tetgenpy"]
    assert args("dense") == train+dense
    assert args("resume-dense") == train+["--resume"]+dense
    viewer = ["4", "-u", "scripts/view_milo_nht.py", scene, "--output", base+"/milo_dense_24k",
              "--bind", "0.0.0.0", "--port"]
    ref = ["--baseline", base+"/milo_lidar_12k/final.pt"]
    assert args("view-dense") == viewer+[str(port)]+ref
    assert args("view-dense", "8150", "example.org") == viewer+["8150", "--public-host", "example.org"]+ref


def test_matched_camera_report(tmp_path, capsys):
    from milo_report import compare
    def row(name, n, psnr, gap):
        scan = dict(projected_returns=n, gap_fraction=gap, within_3cm=1.-gap, in_front_over_10cm=0.)
        return dict(filename=name, mesh_scan=scan, gs_scan=scan, psnr=psnr)
    def publish(name, step, rows):
        folder = tmp_path/"orange4f/nht"/name/"stats"
        folder.mkdir(parents=True)
        (folder/"val_step.json").write_text(json.dumps(dict(step=step, views=len(rows), triangles=15)))
        (folder/"val_step_cameras.json").write_text(json.dumps(rows))
    publish("milo_lidar_12k", 12000, [row("a", 30, 20., .1), row("b", 10, 26., .3), row("c", 300, 9., 1.)])
    publish("milo_dense_24k", 4000, [row("b", 10, 25., .1), row("a", 30, 21., .1)])
    compare(tmp_path, "orange4f")
    report = capsys.readouterr().out
    assert "2 matching held-out" in report and report.count("23.000") == 2
    assert "15.00%" in report and "10.00%" in report
