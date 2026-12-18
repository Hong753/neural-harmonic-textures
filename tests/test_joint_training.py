"""A tiny complete scratch run. Only the CUDA NHT and depth backends are substituted."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import joint_model as jm
import milo_model
from test_joint_layout import evidence
from test_milo_training import Shader
import train_joint_nht as trainer
import view_milo_nht as viewer


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    data, root, out = evidence(tmp_path)
    layout = trainer.Layout(data, root, out)
    a = trainer.arguments(["orange4f", "--source", str(data.source), "--output", str(out.parent),
                           "--pivot-gaussians", "60", "--max-pivot-gaussians", "68", "--no-lpips"])
    a.fixed, a.ramp, a.refine_every = 2, 1, 1
    a.geometry, a.mesh, a.color, a.steps = 6, 8, 12, 14
    a.grow_every, a.grow_count, a.rebuild_every, a.refresh_every = 2, 8, 2, 3
    a.save_every = 2
    a.triangulator = "scipy"
    monkeypatch.setattr(jm, "create_shader", lambda *_: Shader())
    monkeypatch.setattr(milo_model, "create_shader", lambda *_: Shader())

    def nht(*, means, features, mlp_params, scales, quats, opacities, width, height, **_):
        values = torch.stack((means.mean()/20. + features.mean(), quats.mean()*mlp_params[0],
                              opacities.mean() + scales.mean()))
        return values.sigmoid().expand(height, width, 3), means.new_ones((height, width))

    def depth(*, means, viewmats, Ks, width, height, **kwargs):
        z = (means @ viewmats[0, 2, :3] + viewmats[0, 2, 3]).median()
        K = Ks[0]
        x = (torch.arange(width)+.5-K[0,2])/K[0,0]
        y = (torch.arange(height)+.5-K[1,2])/K[1,1]
        result = ((z+.001)*(1+x**2+y[:,None]**2).sqrt())[None, :, :, None]
        return result, torch.ones_like(result), {}

    monkeypatch.setitem(sys.modules, "gsplat.nht", SimpleNamespace(nht_fused_render=nht))
    monkeypatch.setitem(sys.modules, "gsplat.rendering", SimpleNamespace(rasterization=depth))
    return a, data, layout


def test_real_schedule_and_guard(tmp_path):
    for scene in ("orange4f", "orange_office"):
        a = trainer.arguments([scene, "--source", str(tmp_path.parent/"raw"), "--output", str(tmp_path)])
        assert a.steps == 128000 and a.fusion_views == 0
        assert a.pivot_gaussians == 2_000_000 and a.max_pivot_gaussians == 4_000_000
        assert [trainer.phase(a, n) for n in (6999, 7000, 29999, 30000, 44999, 45000, 119999,
                                               120000, 127999)] == [
            "fixed_xyz", "continuous", "continuous", "lidar_layout", "lidar_layout",
            "joint", "joint", "color", "color"]
        assert not hasattr(a, "continuous")
        assert trainer.existing(a) is None
        a.resume = True
        with pytest.raises(FileNotFoundError):
            trainer.existing(a)


def test_scratch_to_appearance_resume_and_growth(tiny):
    a, data, layout = tiny
    config = trainer.configuration(a, data, layout)
    assert config == json.loads(json.dumps(config))
    state = jm.fresh(a, data)
    initial = {k: v.detach().clone() for k, v in state.model.splats().items()}
    assert len(initial["means"]) == len(data.scan()[0])
    torch.testing.assert_close(state.model.metric()[0], data.scan()[0])
    assert state.model.shader.training and all(p.requires_grad for p in state.model.shader.parameters())

    def advance(run):
        i = data.train[run.done % len(data.train)]
        enabled = a.geometry <= run.done < a.color
        frame = data.frame(i, supervision=enabled)
        frame["scene_scale"] = data.scene_scale
        targets = layout.targets(i, frame) if enabled else None
        terms, _ = trainer.optimize(a, run, frame, targets)
        assert terms["total"].isfinite()
        trainer.refine(a, run, data, layout)
        return terms

    for _ in range(a.fixed):
        advance(state)
    assert torch.equal(state.model.base_means, initial["means"])
    for k in ("features", "quats", "opacities", "scales"):
        assert not torch.equal(state.model.splats()[k], initial[k])
    assert state.ema["backbone.params"].item() != 1.
    advance(state)
    assert not torch.equal(state.model.base_means, initial["means"])
    assert state.growth.events == 1 and state.model.count == len(initial["means"])

    def roundtrip(run):
        jm.save(a, data, run, config)
        path = a.output/"checkpoint.pt"
        saved = torch.load(path, weights_only=True, mmap=True)
        assert saved["mesh_ready"] == bool(len(run.model.selected))
        snapshot = viewer._restore_model(saved, torch.device("cpu"))
        for k, p in run.model.splats().items():
            torch.testing.assert_close(p, snapshot.splats()[k])
        for k, p in snapshot.shader.named_parameters():
            assert torch.equal(p, run.ema[k])
        if saved["mesh_ready"]:
            torch.testing.assert_close(snapshot.sites(), run.model.sites())
            torch.testing.assert_close(snapshot.mesh(), run.model.mesh())
        with pytest.raises(ValueError, match="matching scratch"):
            jm.restore(a, data, path, dict(config, scene="other"))
        restored = jm.restore(a, data, path, config)
        advance(run)
        advance(restored)
        for k, p in run.model.state_dict().items():
            torch.testing.assert_close(p, restored.model.state_dict()[k], atol=0, rtol=0)
        return restored

    state = roundtrip(state)
    assert state.model.count > len(initial["means"])
    while state.done < a.mesh:
        terms = advance(state)
    assert terms["plane_pixels"] > 0
    assert state.growth is None
    model = state.model
    assert len(model.selected) == a.pivot_gaussians
    assert not hasattr(model, "displacement")
    xyz, _ = model.sites()
    grads = torch.autograd.grad(xyz[::9].sum(), (model.base_means, model.base_scales, model.base_quats))
    assert all(g.isfinite().all() and g.abs().max() > 0 for g in grads)
    field = model.field.detach().clone()
    terms = advance(state)
    assert "plane_sdf" in terms and not torch.equal(model.field, field)
    advance(state)
    state = roundtrip(state)
    while state.done < a.color:
        advance(state)
    model = state.model
    locked = {k: v.clone() for k, v in model.state_dict().items()}
    while state.done < a.steps:
        advance(state)
    for k, v in model.state_dict().items():
        if k in ("shader.backbone.params", "gaussians.features"):
            assert not torch.equal(v, locked[k])
        else:
            assert torch.equal(v, locked[k])


def test_end_to_end_export_and_final_resume(tiny):
    pytest.importorskip("open3d")
    a, data, layout = tiny
    trainer.run(a, data, layout, None)
    with pytest.raises(FileExistsError):
        trainer.existing(a)
    a.resume = True
    assert trainer.existing(a) == a.output/"final.pt"
    check = torch.load(a.output/"initial.pt", weights_only=True)
    assert check["step"] == 0 and not check["mesh_ready"]
    assert (a.output/"mesh.ply").stat().st_size > 100
    assert (a.output/"initial_mesh.json").is_file()
    assert (a.output/"stats"/"val_subset_step1.json").is_file()
    stats = json.loads((a.output/"stats"/"val_step13.json").read_text())
    assert stats["views"] == 2 and stats["step"] == 14 and stats["triangles"] > 0
    events = [json.loads(line) for line in (a.output/"training.jsonl").read_text().splitlines()]
    assert all(int(e["image"].split(".")[0]) % 8 for e in events if "image" in e)
    trainer.run(a, data, layout, trainer.existing(a))
    assert len(events) == len((a.output/"training.jsonl").read_text().splitlines())


def test_preflight_probes_decoder_and_features(tiny, monkeypatch):
    import milo_fusion
    a, _, _ = tiny
    native = sys.modules["gsplat.nht"]
    native.nht_fused_supported = lambda *args, **kwargs: (True, "")
    monkeypatch.setattr(milo_fusion, "_integrate_gpu", milo_fusion._integrate_torch)
    trainer.check_backends(a, torch.device("cpu"))
    original = native.nht_fused_render

    def broken(**kw):
        kw["features"] = kw["features"] * 0
        return original(**kw)

    native.nht_fused_render = broken
    with pytest.raises(RuntimeError, match="gradient check failed"):
        trainer.check_backends(a, torch.device("cpu"))


def test_only_mask_backends_generated_if_missing(tiny, monkeypatch):
    a, _, layout = tiny
    calls = []
    original = trainer.resolve_root

    def local_only(scene, override):
        if override is None:
            raise FileNotFoundError()
        return original(scene, override)

    def fake_launch(command, *, env, cwd, check):
        calls.append(command)
        assert command == ["bash", "scripts/prepare_office_planes.sh", "", "masks"]
        assert env["SOURCE"] == str(a.source) and env["VIEWS"] == "0"
        assert env["PLANE_CACHE"] == str(a.output/"masks") and check
        for key in ("sam3", "pixelwise"):
            dest = a.output/"masks"/key
            dest.mkdir(parents=True)
            (dest/"manifest.json").write_text("{}")

    monkeypatch.setattr(trainer, "resolve_root", local_only)
    monkeypatch.setattr(trainer.subprocess, "run", fake_launch)
    assert trainer.mask_root(a) == trainer.mask_root(a) == a.output/"masks"
    a.plane_cache = layout.output/"bad"
    with pytest.raises(FileNotFoundError):
        trainer.mask_root(a)
    assert len(calls) == 1


def test_structural_growth_votes_need_visibility_and_semantic_support():
    from milo_candidates import _evidence
    depth = torch.full((1, 5), 2.)
    n = torch.tensor([[[0., 0., -1.]]]).expand(1, 5, 3)
    rough = torch.tensor([[[.28, 0., -.96]]]).expand(1, 5, 3)
    layout = dict(depth=depth, normal=n, weight=torch.tensor([[1., 0., 1., 1., 1.]]))
    surface = depth.clone()
    surface[0, 2] = 1.6
    scan = depth.clone()
    scan[0, 3] = 0.
    gs = torch.tensor([[2., 2., 2., 0., 1.]])
    alpha = torch.tensor([[1., 1., 1., 0., .6]])
    args = ((surface, rough, torch.zeros_like(depth)), (gs, alpha), scan, n)
    baseline = _evidence(*args)
    with_layout = _evidence(*args, layout)
    assert baseline[0, 2] == 0 and with_layout[0, 2] > 0
    # Furniture, a closer triangle, missing evidence and a nearer Gaussian
    # must all retain their usual scores without any structural bonus.
    torch.testing.assert_close(with_layout[1:], baseline[1:])
