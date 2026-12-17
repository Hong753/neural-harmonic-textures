"""Tiny native Continuous checkpoint with known affine phases, no GPU required."""

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import omega_transfer as transfer
from omega_model import OmegaModel


def fixture(tmp_path):
    source = tmp_path / "original"
    data = SimpleNamespace(source=source, center=np.array([2e6, 3e6, .8]),
                           names=[f"{i}.png" for i in range(9)],
                           train=list(range(1, 8)), val=[0, 8])
    R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, :3] = R * 2.
    T[:3, 3] = [1., 2., 3.] - T[:3, :3] @ data.center
    meta = dict(source_scene=str(source), dataset_view=str(source),
                initialization="colmap_points3D", position_policy="warmup-split",
                lidar=dict(source_vertex_count=2, sampled_vertex_count=2,
                           colmap_to_training=T.tolist()),
                train_views=7, original_train_views=7, final_validation_views=2,
                validation_all_images=["0.png", "8.png"], stop_step=120000,
                schedule_max_steps=120000)
    # Tetrahedral feature values encode local x, y, z identically four times.
    tet = torch.tensor([[math.sqrt(6), -math.sqrt(2), -1.],
                        [-math.sqrt(6), -math.sqrt(2), -1.],
                        [0., 2*math.sqrt(2), -1.], [0., 0., 3.]])
    # The closest candidate is transparent. Its neighbor, rotated 90 degrees
    # around Z, has normalized-world center offset (0, -.02, 0).
    splats = dict(means=torch.tensor([[1., 2., 3.], [1., 1.98, 3.]]),
                  opacities=torch.tensor([-10., 1.5]),
                  features=torch.stack([torch.zeros(48), tet.repeat(1, 4).flatten()]).half(),
                  quats=torch.tensor([[1., 0., 0., 0.], [2., 0., 0., 2.]]),
                  scales=torch.tensor([[1., 1., 1.], [.04, .08, .02]]).log())
    state = dict(step=119999, splats=splats,
                 deferred_module_config=dict(feature_dim=48, primitive_type="3dgs",
                                             enable_view_encoding=True, view_encoding_type="sh"),
                 deferred_module={"weight": torch.ones(1, 1).half()},
                 deferred_ema={"weight": torch.full((1, 1), 2.).half()})
    # Center at the origin, legs 3 cm, one disk well outside the lookup radius.
    tri = torch.tensor([[-.01, -.01, 0.], [.02, -.01, 0.], [-.01, .02, 0.]])
    vertices = torch.cat([tri, tri + 10])
    model = OmegaModel(vertices, torch.arange(6).reshape(2, 3), torch.zeros_like(vertices),
                       torch.nn.Linear(1, 1, bias=False))
    return data, model, meta, state


def write_run(run, meta, state, step=119999):
    path = run / "ckpts" / f"ckpt_{step}_rank0.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    (run / "probe.json").write_text(json.dumps(meta))
    torch.save(state, path)
    return path


@pytest.mark.parametrize("scene,total,ntrain,nval,indices,train_rows", [
    ("orange4f", 3539, 3096, 443,
     [0, 29, 58, 88, 117, 147, 176, 206, 235, 265, 294, 324, 353, 383, 412, 442],
     [1, 236, 471, 708, 943, 1179, 1415, 1651, 1886, 2123, 2358, 2594, 2830, 3066, 3301, 3538]),
    ("orange_office", 3180, 2782, 398,
     [0, 26, 52, 79, 105, 132, 158, 185, 211, 238, 264, 291, 317, 344, 370, 397],
     [1, 212, 423, 636, 847, 1060, 1271, 1483, 1695, 1907, 2119, 2331, 2542, 2755, 2966, 3179]),
])
def test_legacy_a100_split(tmp_path, scene, total, ntrain, nval, indices, train_rows):
    data, model, meta, state = fixture(tmp_path)
    data.names = [f"{i:05d}.jpg" for i in range(total)]
    data.val = list(range(0, total, 8))
    data.train = [i for i in range(total) if i % 8]
    del meta["validation_all_images"]
    meta.update(train_views=ntrain, original_train_views=ntrain, final_validation_views=nval,
                validation_indices=indices, validation_images=[data.names[8*i] for i in indices],
                train_sample_images=[data.names[i] for i in train_rows])
    path = write_run(tmp_path/scene/"continuous", meta, state)
    assert transfer.shader_config(path, data) == state["deferred_module_config"]
    assert transfer.initialize(model, path, data)["matched"] == 1


@pytest.mark.parametrize("bad", [
    {"validation_images": ["1.png", "8.png"]},
    {"validation_indices": [0, 8]},
    {"validation_indices": [False, 1]},
    {"validation_images": []},
    {"train_sample_images": ["0.png", "7.png"]},
    {"train_sample_images": None},
    {"final_validation_views": 16},
    {"train_views": 6},
    {"validation_all_images": []},
    {"validation_all_images": ["8.png", "0.png"]},
])
def test_mismatched_splits_never_fall_back_to_counts(tmp_path, bad):
    data, _, meta, _ = fixture(tmp_path)
    del meta["validation_all_images"]
    meta.update(validation_images=["0.png", "8.png"], validation_indices=[0, 1],
                train_sample_images=["1.png", "7.png"])
    transfer._scene_frame(meta, data)
    with pytest.raises(ValueError, match=next(iter(bad))):
        transfer._scene_frame({**meta, **bad}, data)


def test_discovery_filters_partial_and_planar_and_honors_override(tmp_path):
    _, _, meta, state = fixture(tmp_path)
    scene = tmp_path / "orange4f"
    partial = write_run(scene / "nht/continuous", meta, state, step=6999)
    planar = write_run(scene / "nht/planar-moge_all",
                       dict(meta, planar_geometry="summary.json"), state)
    with pytest.raises(FileNotFoundError):
        transfer.find_continuous(scene)
    with pytest.raises(ValueError, match="120k"):
        transfer.find_continuous(scene, partial)
    with pytest.raises(ValueError, match="planar"):
        transfer.find_continuous(scene, planar)
    path = write_run(scene / "3dgs_finetuning/a100_nht_native120k/continuous_retry1", meta, state)
    assert transfer.find_continuous(scene) == path
    nested = write_run(scene / "nht/a100_nht_native120k/continuous_retry1", meta, state)
    assert transfer.find_continuous(scene) == nested
    latest = write_run(scene / "nht/continuous_retry1", meta, state)
    assert transfer.find_continuous(scene) == latest
    assert transfer.find_continuous(scene, path.parent.parent) == path
    assert transfer.find_continuous(scene, nested) == nested


def test_transfer_rotation_scale_ema_and_missing_faces(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "_CHUNK", 1)
    data, model, meta, state = fixture(tmp_path)
    path = write_run(tmp_path / "continuous", meta, state)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert transfer.shader_config(path) == state["deferred_module_config"]
    stats = transfer.initialize(model, path, data)
    assert stats["used_ema"] and stats["matched"] == stats["unmatched"] == 1
    assert stats["mean_distance_m"] == pytest.approx(.01, abs=1e-6)
    assert json.loads(json.dumps(stats))["checkpoint"] == transfer.signature(path)
    assert model.shader.weight.item() == 2.
    assert model.opacity[0].item() == 1.5
    assert model.opacity[1] == before["opacity"][1]
    assert torch.equal(model.phases[1], before["phases"][1])
    assert torch.equal(model.vertices, before["vertices"])
    assert torch.equal(model.shape, before["shape"])
    torch.testing.assert_close(model.ray_rotation, torch.tensor(
        [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]))
    sigma = .8 * .03 / (2. + math.sqrt(2))
    expected = torch.tensor([[.5, 0., 0.], [.5 + sigma*2/.04, 0., 0.],
                             [.5, sigma*2/.08, 0.]])
    torch.testing.assert_close(model.phases[0], expected.repeat(1, 4), atol=5e-4, rtol=0)


def test_bounds_and_no_ema(tmp_path):
    data, model, meta, state = fixture(tmp_path)
    del state["deferred_ema"]
    for k, v in state["splats"].items():
        state["splats"][k] = v[-1:]
    path = write_run(tmp_path / "continuous", meta, state)
    assert not transfer.initialize(model, path, data)["used_ema"]
    assert model.shader.weight.item() == 1.
    state["splats"]["scales"][0, 1] = math.log(.0001)
    path = write_run(tmp_path / "continuous", meta, state)
    with pytest.raises(ValueError, match="No supported"):
        transfer.initialize(model, path, data)


@pytest.mark.parametrize("bad", ["source", "validation", "scale", "step", "shader", "ema"])
def test_rejects_incompatible_teacher(tmp_path, bad):
    data, model, meta, state = fixture(tmp_path)
    if bad == "source":
        data.source = tmp_path / "another"
    elif bad == "validation":
        meta["validation_all_images"].reverse()
    elif bad == "scale":
        meta["lidar"]["colmap_to_training"][0][0] = 1.
    elif bad == "step":
        state["step"] = 6999
    elif bad == "shader":
        state["deferred_module_config"]["center_ray_encoding"] = True
    else:
        state["deferred_ema"] = {"unexpected": torch.ones(1)}
    path = write_run(tmp_path / "continuous", meta, state)
    with pytest.raises(ValueError):
        transfer.initialize(model, path, data)
