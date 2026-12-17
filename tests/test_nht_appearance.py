"""CPU oracle for the initializer and a small end-to-end fixed-geometry fit."""
import csv
import json
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_local_run import load_config
import nht_appearance as app
from live_preview import Preview
from nht_live_models import LiveScene, load_sh
import train_nht_appearance as fit


def write_ply(root, iteration):
    path = root / f"point_cloud/iteration_{iteration}/point_cloud.ply"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["x", "y", "z", "opacity", "rot_0", "rot_1", "rot_2", "rot_3",
              "scale_0", "scale_1", "scale_2", "f_dc_0", "f_dc_1", "f_dc_2"]
    fields += [f"f_rest_{i}" for i in range(45)]
    header = ["ply", "format binary_little_endian 1.0", "element vertex 2"]
    header += [f"property float {name}" for name in fields]
    points = np.array([[0., 0., 2., 2., 2., 0., 0., 0., -2., -2., -2., -.6, .5, 1.] + [.01]*45,
                       [.3, 0., 3., 1., 1., 0., 0., 0., -1., -2., -1., .6, -1., .2] + [.02]*45])
    path.write_bytes(("\n".join(header) + "\nend_header\n").encode() + points.astype("<f4").tobytes())
    return path


@pytest.fixture
def scene(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "orange_office/nht/appearance_3dgs"
    sparse = source / "sparse/0"
    sparse.mkdir(parents=True)
    (source / "images").mkdir()
    (sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 16, 16, 28., 28., 8., 8.))
    rows = []
    with (sparse / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 9))
        for i in reversed(range(9)):
            f.write(struct.pack("<i7di", i+1, 1., 0., 0., 0., -.05*i, 0., 0., 1))
            f.write(f"{i}.png".encode() + b"\0" + struct.pack("<Q", 0))
            Image.new("RGB", (16, 16), (60+i, 99, 180)).save(source / f"images/{i}.png")
            rows.append(dict(img_name=str(i), position=[.1*i + 1., 0., 0.], rotation=np.eye(3).tolist()))
    (source / "cameras.json").write_text(json.dumps(rows))
    write_ply(source, 9999)
    write_ply(source, 12800)
    write_ply(source, 16000).write_bytes(b"ply\n")
    return ["--source", str(source), "--output", str(output), "--steps", "3", "--workers", "0"]


def test_pick_latest_align_and_split(scene):
    a = fit.arguments(scene)
    fit.main(scene + ["--check"])
    assert not a.output.exists()
    path = fit.choose_ply(a)
    assert path.parent.name == "iteration_12800"
    assert fit.choose_ply(fit.arguments(scene + ["--iteration", "9999"])).parent.name == "iteration_9999"
    with pytest.raises(ValueError):
        fit.choose_ply(fit.arguments(scene + ["--iteration", "16000"]))
    photos = fit.Photos(a, path)
    assert photos.eval == [0, 8] and photos.train == list(range(1, 8))
    np.testing.assert_allclose(photos.cams.camtoworlds[:, 0, 3], 1. + .1*np.arange(9))
    np.testing.assert_allclose(photos.cams.camtoworlds[:, :3, :3], np.tile(np.eye(3), (9, 1, 1)))
    a.colmap_frame = True
    assert fit.Photos(a, path).cams.camtoworlds[0, 0, 3] == 0.
    whole = fit.order(photos.train, 42, 0, 25)
    assert fit.order(photos.train, 42, 5, 25) == whole[5:]
    assert sorted(whole[:7]) == photos.train and not set(whole).intersection(photos.val)


class Shader(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.backbone = torch.nn.Module()
        self.backbone.params = torch.nn.Parameter(torch.randn(128*(48+2*128+16)) * .05)
        self.ray_dir_scale, self.encoded_dim = 3., 24

    def forward(self, data):
        return decode(data[..., :24], self.backbone.params), None


def decode(encoded, params):
    # The plain-torch reference uses the pinned tcnn linear weight layout.
    x = F.pad(encoded, (0, 48-24), value=1.)
    x[..., 24:33] = torch.linspace(-2., 3., 9)
    blocks = params.split([48*128, 128*128, 128*128, 16*128])
    for block in blocks[:-1]:
        x = F.linear(x, block.view(128, -1)).relu()
    return F.linear(x, blocks[-1].view(16, 128)[:3]).sigmoid()


def test_dc_mixture_and_padded_fp16_decoder():
    rgb = torch.rand(1024, 3)
    rgb[:3] = torch.eye(3)
    features = app.dc_features((rgb-.5)/app.C0).half().float().view(-1, 4, 12)
    params = Shader().backbone.params
    app.seed_decoder(params)
    phases = (features * torch.tensor([.1, .3, .4, .2])[None, :, None]).sum(1)
    data = torch.stack((phases.sin(), phases.cos()), dim=-1).flatten(1)
    for alpha, beta in [(1., 0.), (.57, .28), (0., 0.)]:
        mixed = alpha*data + beta*data.flip(0)
        decoded = decode(mixed.half(), params.detach().half()).float()
        torch.testing.assert_close(decoded, alpha*rgb + beta*rgb.flip(0), atol=.008, rtol=0)
    with pytest.raises(ValueError, match="pinned"):
        app.seed_decoder(torch.ones(32))


@pytest.fixture
def kernels(monkeypatch):
    """Two overlapping transmittance layers. Only the CUDA entry points are replaced."""
    def weights(opacities, height, width):
        y, x = torch.meshgrid(torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing="ij")
        a = opacities[:, None, None] * (-(x*x + y*y)).exp()
        return a * torch.cat((torch.ones_like(a[:1]), (1.-a).cumprod(0)[:-1]))

    def fused(**kw):
        assert not any(kw[name].requires_grad for name in app.FROZEN)
        assert kw["viewmat"].shape == (4, 4) and kw["K"].shape == (3, 3)
        assert (kw["quats"].norm(dim=-1) - 1).abs().max() < 1.e-6
        w = weights(kw["opacities"], kw["height"], kw["width"])
        f = kw["features"].view(-1, 4, 12).mean(1)
        harmonics = torch.stack((f.sin(), f.cos()), -1).flatten(1)
        return decode(torch.einsum("nhw,nc->hwc", w, harmonics), kw["mlp_params"]), w.sum(0)

    controls = []
    def rasterization(**kw):
        assert kw["sh_degree"] == 3 and kw["colors"].shape == (2, 16, 3)
        assert kw["with_ut"] == kw["with_eval3d"]
        controls.append(kw["with_ut"])
        w = weights(kw["opacities"], kw["height"], kw["width"])
        rgb = torch.einsum("nhw,nc->hwc", w, kw["colors"][:, 0] * app.C0 + .5)
        return rgb[None], w.sum(0)[None, ..., None], {}

    monkeypatch.setitem(sys.modules, "gsplat.nht", SimpleNamespace(
        nht_fused_render=fused, DeferredShaderModule=Shader, nht_fused_supported=lambda *a, **k: (True, "")))
    monkeypatch.setitem(sys.modules, "gsplat.rendering", SimpleNamespace(rasterization=rasterization))
    return controls


def test_fit_checkpoint_and_viewer(scene, kernels, tmp_path):
    a = fit.arguments(scene)
    ply = fit.choose_ply(a)
    before = ply.read_bytes()
    photos = fit.Photos(a, ply)
    raw, coeffs, _ = fit.load_ply(ply, "cpu")
    a.output.mkdir(parents=True)
    fit.train(a, photos, ply, torch.device("cpu"))
    assert kernels == [False, True, False, True]
    assert before == ply.read_bytes()
    state = torch.load(a.output / "ckpts/ckpt_2_rank0.pt", weights_only=True, mmap=True)
    for key in app.FROZEN:
        assert torch.equal(state["splats"][key], raw[key])
    assert set(state["splats"]) == {*app.FROZEN, "features"} and state["step"] == 2
    assert state["splats"]["features"].dtype == torch.float16
    assert not torch.equal(state["splats"]["features"].view(-1, 4, 12)[:, :, :3],
                           app.dc_features(coeffs[:, 0]).half().view(-1, 4, 12)[:, :, :3])
    assert "backbone.params" in state["deferred_ema"]
    assert not torch.equal(state["deferred_ema"]["backbone.params"], state["deferred_module"]["backbone.params"])
    assert load_config(a.output / "cfg.yml")["camera_model"] == "pinhole"
    metrics = json.loads((a.output / "metrics.json").read_text())
    assert set(metrics) == {"3dgs_sh", "3dgut_sh", "nht_00000", "nht_00003"}
    for item in metrics.values():
        assert [v["image"] for v in item["views"]] == ["0.png", "8.png"]
    assert (a.output / "renders/view_00008/nht_00003.png").is_file()
    with pytest.raises(FileExistsError):
        fit.train(a, photos, ply, torch.device("cpu"))
    # Same metadata format as the user's existing Continuous run.
    reference = a.output.parent / "continuous"
    reference.mkdir()
    probe = json.loads((a.output / "probe.json").read_text())
    probe["lidar"]["colmap_to_training"] = np.eye(4).tolist()
    (reference / "probe.json").write_text(json.dumps(probe))
    models, notices = LiveScene("orange_office", tmp_path).scan()
    assert not notices and len(models) == 1
    model = next(iter(models.values()))
    assert model.kind == "nht" and model.update == 3
    np.testing.assert_allclose(model.transform, photos.transform)


def test_appearance_preview_follows_standalone_run(scene, tmp_path):
    a = fit.arguments(scene)
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    photos.aa = True
    fit.write_json(a.output / "probe.json", photos.manifest(a, ply))
    # The viewer must pin the requested PLY even if another iteration now exists.
    write_ply(a.source, 64000)
    view = Preview(LiveScene("orange_office", tmp_path, appearance=True), gpu=6)
    data = view.catalog()
    assert data["appearance"] and [m["kind"] for m in data["models"]] == ["3dgs"]
    original = next(iter(view.models.values()))
    assert original.path == ply and original.update == 12800
    baseline = load_sh(original, device="cpu")
    assert baseline.settings["rasterize_mode"] == "antialiased"
    torch.testing.assert_close(baseline.splats["quats"].norm(dim=1), torch.ones(2))
    fit.write_json(a.output / "cfg.yml", {"appearance_renderer": "ewa-bins"})
    ckpts = a.output / "ckpts"
    ckpts.mkdir()
    torch.save({"step": -1, "feature": torch.zeros(1)}, ckpts / "initial.pt")
    new = ckpts / "ckpt_249_rank0.pt"
    new.write_bytes(b"PK")
    view.next_scan = 0
    assert [m["step"] for m in view.catalog()["models"]] == [0, 12800]
    torch.save({"step": 249, "feature": torch.ones(1)}, new)
    view.next_scan = 0
    data = view.catalog()
    assert [(m["name"], m["step"]) for m in data["models"]] == [
        ("NHT · ewa-bins", 250), ("NHT · ewa-bins", 0), ("3DGS", 12800)]
    # The PLY frame was already applied once when loading the camera table.
    np.testing.assert_allclose(view.scene.cameras.camtoworlds, photos.cams.camtoworlds, atol=1.e-9)
    for model in view.models.values():
        np.testing.assert_array_equal(model.transform, np.eye(4))


def test_comparison_pins_fitted_transfer_and_independent_continuous(scene, tmp_path, capsys):
    import render_appearance_comparison as movies
    a = fit.arguments(scene)
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    fit.write_json(a.output / "probe.json", photos.manifest(a, ply))
    fit.write_json(a.output / "cfg.yml", {"appearance_renderer": "ewa-bins"})
    write_ply(a.source, 64000)
    transfer = a.output / "ckpts"
    transfer.mkdir()
    torch.save({"step": -1, "features": torch.ones(1)}, transfer / "initial.pt")
    live = LiveScene("orange_office", tmp_path, appearance=True)
    with pytest.raises(ValueError, match="No fitted"):
        movies.select_models(live)
    torch.save({"step": 249, "features": torch.ones(1)}, transfer / "ckpt_249_rank0.pt")
    (transfer / "ckpt_999_rank0.pt").write_bytes(b"PK")
    with pytest.raises(ValueError, match="independent"):
        movies.select_models(live, a.output)

    scratch = tmp_path / "orange_office/3dgs_finetuning/a100_nht_native120k/continuous"
    (scratch / "ckpts").mkdir(parents=True)
    cfg = {"deferred_opt_feature_dim": 48}
    fit.write_json(scratch / "cfg.yml", cfg)
    torch.save({"step": 119999, "features": torch.ones(1)}, scratch / "ckpts/ckpt_119999_rank0.pt")
    transform = np.diag([.25, .25, .25, 1.])
    transform[:3, 3] = [5, 2, 1]
    meta = dict(source_scene=str(a.source), initialization="colmap_points3D",
                lidar=dict(colmap_to_training=transform.tolist()))
    fit.write_json(scratch / "probe.json", meta)
    original, fitted, independent = movies.select_models(live)
    assert original.path == ply and fitted.update == 250
    assert independent.update == 120000 and independent.run == scratch
    np.testing.assert_allclose(independent.transform @ photos.transform, transform, atol=1.e-9)
    assert movies.select_models(live, transfer_update=0)[1].update == 0
    movies.main(["orange_office", "--root", str(tmp_path), "--check"])
    assert "ckpt_119999_rank0.pt" in capsys.readouterr().out
    assert not (a.output.parent / "comparisons").exists()
    fit.write_json(scratch / "probe.json", {**meta, "source_scene": "/elsewhere"})
    with pytest.raises(ValueError, match="Different source scene"):
        movies.select_models(live)


def test_separate_30k_trajectory_run(scene, tmp_path, monkeypatch):
    import render_appearance_comparison as movies

    a = fit.arguments(scene)
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    longer = a.output.parent / "appearance_3dgs_30k"
    scratch = a.output.parent / "continuous"
    for run, update in [(a.output, 5000), (longer, 30000), (scratch, 120000)]:
        (run / "ckpts").mkdir(parents=True)
        torch.save(dict(step=update-1, features=torch.ones(1)), run / f"ckpts/ckpt_{update-1}_rank0.pt")
        if run != scratch:
            fit.write_json(run / "probe.json", {**photos.manifest(a, ply), "steps": update})
            fit.write_json(run / "cfg.yml", {"appearance_renderer": "ewa" if run == longer else "native"})
    fit.write_json(scratch / "cfg.yml", {"deferred_opt_feature_dim": 48})
    fit.write_json(scratch / "probe.json", dict(source_scene=str(a.source),
                   lidar=dict(colmap_to_training=np.eye(4).tolist())))
    paths = {}

    def record(out, kind, models, renderers, cameras, w, h, seed, layout, preview_only):
        assert layout == "map" and seed == 42
        paths[models[1].update, kind] = movies.plan(cameras, kind, seed)

    monkeypatch.setattr(movies, "load_renderers", lambda models: ())
    monkeypatch.setattr(movies, "export", record)
    args = ["orange_office", "--root", str(tmp_path), "--preview-only"]
    movies.main(args)
    movies.main(args + ["--transfer-run", longer.name, "--transfer-update", "30000"])
    root = a.output.parent / "comparisons/appearance_3dgs"
    manifests = [json.loads(p.read_text()) for p in root.glob("*/comparison.json")]
    assert len(manifests) == 2
    by_step = {m["models"][1]["update"]: m["models"] for m in manifests}
    assert by_step[5000][0] == by_step[30000][0] and by_step[5000][2] == by_step[30000][2]
    assert by_step[30000][1]["path"] == str(longer / "ckpts/ckpt_29999_rank0.pt")
    assert by_step[30000][1]["config"]["appearance_renderer"] == "ewa"
    for kind in ("recorded", "random"):
        for before, after in zip(paths[5000, kind], paths[30000, kind], strict=True):
            np.testing.assert_array_equal(before, after)
    movies.main(args + ["--transfer-run", str(longer), "--transfer-update", "30000", "--check"])
    with pytest.raises(ValueError, match="No complete appearance checkpoint"):
        movies.main(args + ["--transfer-run", longer.name, "--transfer-update", "5000"])
    with pytest.raises(ValueError, match="missing_run"):
        movies.main(args + ["--transfer-run", "missing_run"])


def test_train_psnr_matched_views_and_finished_run_only(scene, tmp_path, monkeypatch, capsys):
    import probe_appearance_psnr as probe
    from nht_checkpoint_renderer import CheckpointRenderer

    a = fit.arguments(scene + ["--steps", "5000"])
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    scratch = a.output.parent / "continuous"
    ongoing = a.output.parent / "appearance_3dgs_30k"
    for run, update in [(a.output, 5000), (ongoing, 10000), (scratch, 120000)]:
        (run / "ckpts").mkdir(parents=True)
        torch.save(dict(step=update-1, features=torch.ones(1)), run / f"ckpts/ckpt_{update-1}_rank0.pt")
        fit.write_json(run / "cfg.yml", {"deferred_opt_feature_dim": 48} if run == scratch
                       else {"appearance_renderer": "ewa"})
    fit.write_json(a.output / "probe.json", photos.manifest(a, ply))
    fit.write_json(ongoing / "probe.json", {**photos.manifest(a, ply), "steps": 30000})
    transform = np.diag([.5, .5, .5, 1.])
    meta = dict(source_scene=str(a.source), lidar=dict(colmap_to_training=transform.tolist()),
                train_views=7, original_train_views=7, final_validation_views=2,
                validation_all_images=["0.png", "8.png"], stop_step=120000)
    fit.write_json(scratch / "probe.json", meta)
    args = ["orange_office", "--root", str(tmp_path)]
    with pytest.raises(ValueError, match="finished appearance"):
        probe.main(args + ["--check"])
    fit.write_json(a.output / "complete.json", dict(input_ply=str(ply), updates=5000, renderer="ewa"))
    probe.main(args + ["--check"])
    output = capsys.readouterr().out
    assert "ckpt_4999_rank0.pt" in output and "ckpt_119999_rank0.pt" in output and "30k" not in output
    assert not (a.output.parent / "comparisons").exists()

    # Exercise the older sample-only Continuous split format as well.
    del meta["validation_all_images"]
    meta.update(validation_indices=[0, 1], validation_images=["0.png", "8.png"], train_sample_images=["1.png", "7.png"])
    fit.write_json(scratch / "probe.json", meta)
    live = LiveScene("orange_office", tmp_path, appearance=True)
    models, train = probe.inputs(live)
    assert train == list(range(1, 8))
    calls = [[], [], []]

    def output_for(method, pose, K, w, h):
        i = len(calls[method]) + 1
        assert (w, h) == (16, 16) and K[0, 0] == 28.
        assert pose[0, 3] == pytest.approx(.025*i if method == 2 else 1. + .1*i, abs=1.e-6)
        calls[method].append(i)
        target = torch.tensor([60.+i, 99., 180.]) / 255.
        return (target + i*(method+1)*.5/255.).expand(h, w, 3), torch.ones(h, w)

    def rasterization(**kw):
        rgb, alpha = output_for(0, kw["viewmats"][0].inverse(), kw["Ks"][0], kw["width"], kw["height"])
        return rgb[None], alpha[None, ..., None], {}

    def native_render(splats, viewmat, K, width, height):
        rgb, alpha = output_for(2, viewmat.inverse(), K, width, height)
        return rgb[None], alpha[None, ..., None], {}

    monkeypatch.setitem(sys.modules, "gsplat.rendering", SimpleNamespace(rasterization=rasterization))
    original = load_sh(models[0], device="cpu")
    transfer = SimpleNamespace(render_float=lambda *args: output_for(1, *args))
    native = CheckpointRenderer.__new__(CheckpointRenderer)
    native.device, native.appearance_renderer = "cpu", "native"
    native.splats, native.renderer = {}, SimpleNamespace(render=native_render)
    monkeypatch.setattr(probe, "load_renderers", lambda models: (original, transfer, native))
    probe.main(args)
    assert calls == [train, train, train]
    folder, = (a.output.parent / "comparisons/train_psnr").iterdir()
    info = json.loads((folder / "summary.json").read_text())
    assert info["views"] == 7 and info["excluded_validation"] == 2
    with (folder / "per_view.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["image"] for r in rows] == [f"{i}.png" for i in train]
    for m, key in enumerate(probe.METHODS):
        expected = -20*np.log10(np.arange(1, 8)*(m+1)*.5/255.)
        np.testing.assert_allclose([float(r[f"{key}_psnr_db"]) for r in rows], expected, atol=.0001)
        assert info["models"][key]["psnr_db"] == pytest.approx(expected.mean(), abs=.0001)
    assert info["models"]["nht_transfer"]["delta_vs_3dgs_db"] == pytest.approx(-6.0206, abs=.0001)
    fit.write_json(scratch / "probe.json", {**meta, "train_sample_images": ["0.png", "7.png"]})
    with pytest.raises(ValueError, match="train_sample_images"):
        probe.inputs(live)


@pytest.mark.parametrize("rgb,alpha", [(float("inf"), 1.), (.5, 0.), (.5, float("nan"))])
def test_psnr_rejects_invalid_views(scene, rgb, alpha):
    import probe_appearance_psnr as probe
    a = fit.arguments(scene)
    cameras = fit.Photos(a, fit.choose_ply(a)).cams
    model = SimpleNamespace(transform=np.eye(4))
    renderer = SimpleNamespace(device="cpu", render_float=lambda *args: (
        torch.full((16, 16, 3), rgb), torch.full((16, 16), alpha)))
    with pytest.raises(FloatingPointError, match=r"3dgs .*1.png"):
        probe.score(cameras, [1], [model]*3, [renderer]*3)


def test_resume_keeps_optimizer_and_pins_ply(scene, kernels):
    a = fit.arguments(scene)
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    model_args = fit.load_ply(ply, "cpu")
    raw, coeffs, _ = model_args
    app_model = app.Appearance(raw, app.dc_features(coeffs[:, 0]), app.create_shader("cpu"))
    assert {id(p) for g in app_model.optimizer.param_groups for p in g["params"]} == {
        id(app_model.features), id(app_model.shader.backbone.params)}
    batch = fit.frame(photos[1], "cpu")
    app_model.update(*batch, 0, 3)
    fit.save(a.output, app_model, 1, 3, photos.signature)
    fit.write_json(a.output / "probe.json", photos.manifest(a, ply))
    write_ply(a.source, 20000)
    assert fit.choose_ply(fit.arguments(scene + ["--resume"])) == ply
    with pytest.raises(ValueError):
        fit.restore(a.output / "resume.pt", "wrong", raw, app.create_shader("cpu"))
    restored, done = fit.restore(a.output / "resume.pt", photos.signature, raw, app.create_shader("cpu"))
    assert done == 1
    for model in (app_model, restored):
        model.update(*batch, 1, 3)
    assert torch.equal(app_model.features, restored.features)
    assert torch.equal(app_model.ema, restored.ema)
    assert torch.equal(app_model.shader.backbone.params, restored.shader.backbone.params)
    raw["means"].add_(1.)
    with pytest.raises(RuntimeError, match="Frozen"):
        restored.checkpoint(2)


def test_zero_updates_saves_initial_and_never_steps(scene, kernels, monkeypatch):
    a = fit.arguments(scene + ["--steps", "0"])
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    a.output.mkdir(parents=True)
    monkeypatch.setattr(app.Appearance, "update", lambda *args: pytest.fail("unexpected update"))
    fit.train(a, photos, ply, torch.device("cpu"))
    initial = torch.load(a.output / "ckpts/initial.pt", weights_only=True, mmap=True)
    assert initial["step"] == -1
    assert not list((a.output / "ckpts").glob("ckpt_*"))
    assert not (a.output / "resume.pt").exists()
    assert torch.equal(initial["deferred_module"]["backbone.params"], initial["deferred_ema"]["backbone.params"])
    _, coeffs, _ = fit.load_ply(ply, "cpu")
    expected = app.dc_features(coeffs[:, 0]).half().view(-1, 4, 12)[:, :, :3]
    assert torch.equal(initial["splats"]["features"].view(-1, 4, 12)[:, :, :3], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the NHT CUDA build")
@pytest.mark.parametrize("renderer", ["native", "ewa-bins", "ewa"])
def test_cuda_fit_and_inference(scene, renderer):
    from nht_checkpoint_renderer import CheckpointRenderer
    a = fit.arguments(scene + ["--renderer", renderer])
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    a.output.mkdir(parents=True)
    fit.train(a, photos, ply, torch.device("cuda:0"))
    ckpt = a.output / "ckpts/ckpt_2_rank0.pt"
    viewer = CheckpointRenderer(ckpt, load_config(a.output / "cfg.yml"))
    rgb, _ = viewer.render(photos.cams.camtoworlds[0], photos.cams.Ks[0], 16, 16)
    with Image.open(a.output / "renders/view_00000/nht_00003.png") as image:
        np.testing.assert_allclose(rgb, np.asarray(image), atol=2, rtol=0)


def test_fixed_geometry_recovers_changed_colors(scene, kernels):
    torch.manual_seed(42)
    a = fit.arguments(scene)
    raw, coeffs, _ = fit.load_ply(fit.choose_ply(a), "cpu")
    model = app.Appearance(raw, app.dc_features(coeffs[:, 0]), app.create_shader("cpu"))
    pose, K = torch.eye(4), torch.eye(3)
    with torch.no_grad():
        initial, _ = model.render(pose, K, 16, 16)
        target = initial.flip(-1)
        before = F.l1_loss(initial, target)
    for step in range(40):
        model.update(pose, K, target, step, 40)
    with torch.no_grad():
        result, _ = model.render(pose, K, 16, 16)
        assert F.l1_loss(result, target) < .5 * before
    model.checkpoint(40)


@pytest.mark.parametrize("failure", ["recovered", "alpha", "empty", "skipped"])
def test_retry_or_omit_only_gut_and_resume_before_first_update(scene, kernels, monkeypatch, failure):
    opts = ["--skip-3dgut"] if failure == "skipped" else []
    a = fit.arguments(scene + ["--resume"] + opts)
    ply = fit.choose_ply(fit.arguments(scene))
    photos = fit.Photos(a, ply)
    # Mimic a crash after writing probe.json but before validation or the first Adam step.
    fit.write_json(a.output / "probe.json", photos.manifest(a, ply))
    assert fit.choose_ply(a) == ply
    original = fit.render_sh
    calls = []

    def spherical_harmonics(degree, directions, coeffs):
        assert degree == 3 and coeffs.shape == (2, 16, 3)
        # Camera 8 has x = 1.8 in the source PLY frame.
        torch.testing.assert_close(directions[:, 0], torch.tensor([-1.8, -1.5]))
        return coeffs[:, 0] * app.C0

    def render(splats, coeffs, poses, ks, w, h, settings):
        gut = settings["with_ut"]
        assert settings["with_eval3d"] == gut
        if gut:
            calls.append(settings["tile_size"])
        if settings["tile_size"] == 8:
            assert gut and settings["active_degree"] is None
            assert coeffs.shape == (2, 3)
            torch.testing.assert_close(coeffs[0], torch.tensor([-.6, .5, 1.]) * app.C0 + .5)
            image = coeffs[0].expand(1, h, w, 3)
            alpha = torch.ones(1, h, w, 1)
            if failure == "alpha":
                alpha[0, 0, 0] = torch.inf
            elif failure == "empty":
                alpha.zero_()
            return image, alpha, {}
        rgb, alpha, meta = original(splats, coeffs, poses, ks, w, h, settings)
        if gut and poses[0, 0, 3] > 1.5:
            rgb[0, 0, 0, 0] = torch.nan
        return rgb, alpha, meta

    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(spherical_harmonics=spherical_harmonics))
    monkeypatch.setattr(fit, "render_sh", render)
    # Confirm that a real decoded registered photograph reaches the optimization step.
    inputs = []
    original_step = app.Appearance.update

    def update(self, pose, K, target, step, steps):
        inputs.append(target[0, 0].clone())
        return original_step(self, pose, K, target, step, steps)

    monkeypatch.setattr(app.Appearance, "update", update)
    fit.train(a, photos, ply, torch.device("cpu"))
    expected_indices = fit.order(photos.train, a.seed, 0, a.steps)
    torch.testing.assert_close(torch.stack(inputs),
                               torch.tensor([[60+i, 99, 180] for i in expected_indices])/255.)
    assert (a.output / "ckpts/ckpt_2_rank0.pt").is_file()
    assert calls == ([] if failure == "skipped" else [16, 16, 8])
    info = json.loads((a.output / "3dgut_status.json").read_text())
    metrics = json.loads((a.output / "metrics.json").read_text())
    for key in ("3dgs_sh", "nht_00000", "nht_00003"):
        assert [v["image"] for v in metrics[key]["views"]] == ["0.png", "8.png"]
    if failure == "skipped":
        assert info["status"] == "skipped" and not info["retried"]
    else:
        assert info["retried"] == ["8.png: 1 nonfinite RGB values"]
    if failure == "recovered":
        assert info["status"] == "ok" and not info["failed"]
        assert len(metrics["3dgut_sh"]["views"]) == 2
    else:
        assert "3dgut_sh" not in metrics
        if failure != "skipped":
            assert info["status"] == "unavailable" and "alpha" in info["failed"][0]


def test_invalid_nht_is_still_fatal(scene, kernels, monkeypatch):
    a = fit.arguments(scene)
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    a.output.mkdir(parents=True)
    original = app.Appearance.render

    def bad_render(self, *args, **kwargs):
        rgb, alpha = original(self, *args, **kwargs)
        if kwargs.get("evaluation"):
            rgb[0, 0, 0] = torch.inf
        return rgb, alpha

    monkeypatch.setattr(app.Appearance, "render", bad_render)
    with pytest.raises(FloatingPointError, match="nht_00000 .*0.png: 1 nonfinite RGB"):
        fit.train(a, photos, ply, torch.device("cpu"))
    assert not (a.output / "complete.json").exists()


@pytest.mark.parametrize("working", ["ewa-bins", "ewa", "none"])
def test_resume_empty_native_uses_one_renderer_and_preserves_cloud(scene, kernels, monkeypatch, working):
    a = fit.arguments(scene)
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    fit.write_json(a.output / "probe.json", photos.manifest(a, ply))
    a = fit.arguments(scene + ["--resume", "--skip-3dgut"])
    original = app.render
    calls = []

    def simulate(g, f, shader, params, pose, K, w, h, mode, aa, stats):
        rgb, alpha = original(g, f, shader, params, pose, K, w, h, "native")
        if len(f) == 1:  # The original synthetic CUDA check always succeeded.
            return rgb, alpha
        calls.append((mode, f.requires_grad))
        return rgb, alpha if mode == working else torch.zeros_like(alpha)

    monkeypatch.setattr(app, "render", simulate)
    monkeypatch.setattr(fit, "projection_info", lambda *args: dict(ut_tile_entries=0))
    if working == "none":
        with pytest.raises(FloatingPointError, match="empty or negligible"):
            fit.train(a, photos, ply, torch.device("cpu"))
        assert not (a.output / "ckpts/initial.pt").exists()
        assert not (a.output / "complete.json").exists()
        return
    fit.train(a, photos, ply, torch.device("cpu"))
    report = json.loads((a.output / "renderer.json").read_text())
    assert report["selected"] == working and report["attempts"][0]["ut_tile_entries"] == 0
    assert [v["renderer"] for v in report["attempts"]] == list(fit.MODES[:fit.MODES.index(working)+1])
    assert {mode for mode, train in calls if train} == {working}
    assert all(mode == working for mode, _ in calls[fit.MODES.index(working):])
    raw, coeffs, _ = fit.load_ply(ply, "cpu")
    checkpoint = torch.load(a.output / "ckpts/ckpt_2_rank0.pt", weights_only=True)
    assert checkpoint["appearance_renderer"] == working
    assert all(torch.equal(checkpoint["splats"][k], raw[k]) for k in app.FROZEN)
    model = app.Appearance(raw, app.dc_features(coeffs[:, 0]), app.create_shader("cpu"))
    model.renderer = working
    fit.save(a.output, model, 1, 3, photos.signature)
    restored, _ = fit.restore(a.output / "resume.pt", photos.signature, raw, app.create_shader("cpu"))
    assert restored.renderer == working


def test_empty_training_view_stops_before_optimizer(scene, kernels, monkeypatch):
    a = fit.arguments(scene)
    raw, coeffs, _ = fit.load_ply(fit.choose_ply(a), "cpu")
    model = app.Appearance(raw, app.dc_features(coeffs[:, 0]), app.create_shader("cpu"))
    original = model.render

    def empty(*args):
        rgb, alpha = original(*args)
        return rgb, torch.zeros_like(alpha)

    monkeypatch.setattr(model, "render", empty)
    with pytest.raises(FloatingPointError, match="mean alpha 0"):
        model.update(torch.eye(4), torch.eye(3), torch.ones(16, 16, 3), 0, 3)
    assert not model.optimizer.state and model.features.grad is None


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="CPU Triton interpreter")
def test_ewa_fit_with_real_phase_interpolation_and_ema(scene, kernels, monkeypatch):
    import nht_appearance_render as ar
    a = fit.arguments(scene + ["--renderer", "ewa", "--skip-3dgut"])
    ply = fit.choose_ply(a)
    photos = fit.Photos(a, ply)
    a.output.mkdir(parents=True)

    def projection(g, view, K, w, h, tile, aa, compact):
        # Reproduce the Gaussian footprints in the CPU control fixture.
        assert tile == 8 and w == h == 16 and compact
        uv = torch.full((2, 2), 8.)
        conics = torch.tensor([[2./7.5**2, 0., 2./7.5**2]]).repeat(2, 1)
        offsets = torch.tensor([[[0, 2], [4, 6]]], dtype=torch.int32)
        ids = torch.tensor([0, 1]*4, dtype=torch.int32)
        return offsets, ids, torch.arange(2), uv, g["means"][:, 2], conics, g["opacities"]

    monkeypatch.setattr(ar, "_project", projection)
    fit.train(a, photos, ply, torch.device("cpu"))
    report = json.loads((a.output / "renderer.json").read_text())
    assert report["attempts"][0]["alpha_mae_vs_3dgs"] < 1.e-6
    state = torch.load(a.output / "ckpts/ckpt_2_rank0.pt", weights_only=True)
    initial = torch.load(a.output / "ckpts/initial.pt", weights_only=True)
    assert (state["splats"]["features"] != initial["splats"]["features"]).any()
    assert not torch.equal(state["deferred_ema"]["backbone.params"], initial["deferred_ema"]["backbone.params"])

    # Run the live preview's actual loader and compare its EMA output to validation.
    import nht_checkpoint_renderer as viewer
    module = sys.modules["gsplat.nht"]
    monkeypatch.setattr(module, "NHTInferenceConfig", lambda **kw: kw, raising=False)
    monkeypatch.setattr(module, "NHTInferenceRenderer", lambda *args: None, raising=False)
    monkeypatch.setattr(viewer, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True), device=lambda _: torch.device("cpu"),
        as_tensor=torch.as_tensor, load=torch.load, float16=torch.float16,
        float32=torch.float32, uint8=torch.uint8))
    renderer = viewer.CheckpointRenderer(a.output / "ckpts/ckpt_2_rank0.pt", load_config(a.output / "cfg.yml"))
    rgb, alpha = renderer.render(photos.cams.camtoworlds[0], photos.cams.Ks[0], 16, 16)
    assert alpha.mean() > 0 and renderer.uses_ema
    with Image.open(a.output / "renders/view_00000/nht_00003.png") as image:
        np.testing.assert_allclose(rgb, np.asarray(image), atol=2, rtol=0)
