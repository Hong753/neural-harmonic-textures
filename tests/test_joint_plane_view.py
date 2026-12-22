"""Load real trainer snapshots and verified layout maps through the live preview."""
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from test_joint_layout import _Normals
from test_joint_training import tiny
from joint_plane_spawn import _deficit
from joint_plane_view import ViewPlanes, _warp, _rays
import joint_model as jm
import milo_model as mm
import train_joint_nht as trainer
import view_milo_nht as view


@pytest.fixture
def live(tiny, tmp_path, monkeypatch):
    a, data, baseline = tiny
    a.output = tmp_path / "new_run"
    layout = trainer.Layout(data, trainer.resolve_root(tmp_path), a.output/"layout", normals=_Normals())
    a.wm_spawn, a.spawn_early, a.spawn_late = True, [18000, 24000, 30000], [57000]
    a.mesh, a.steps = 45000, 128000
    config = trainer.configuration(a, data, layout)
    state = jm.fresh(a, data)
    jm.save(a, data, state, config)
    scene = view.MiloScene("orange4f", a.output)
    preview = view.MiloPreview(scene, 0)

    def restore(item):
        return preview._snapshot(item, view._load(item.path, item.stamp), torch.device("cpu"))

    def depth(self, K, pose, width, height):
        z = K.new_full((height, width), 2.)
        alpha = K.new_full(z.shape, .10)
        alpha[:, :6] = .99
        return z, alpha

    monkeypatch.setattr(preview, "_restore", restore)
    monkeypatch.setattr(mm.MiloModel, "depth", depth)
    monkeypatch.setattr(mm.MiloModel, "rgb",
                        lambda self, K, pose, w, h: (K.new_full((h, w, 3), .5), K.new_ones(h, w)))
    return a, data, layout, config, state, preview


def draw(preview, *kinds, i=4, x=0., yaw=0.):
    modes = {m["kind"]: m["id"] for m in preview.catalog()["models"]}
    keys = [modes["latest/" + kind] for kind in kinds]
    _, image, _ = preview.render(dict(ids=keys, index=i, width=128, yaw=yaw, pitch=0.,
                                     offset=[x, 0., 0.], lossless=True))
    return np.asarray(Image.open(io.BytesIO(image)))


def test_training_pose_matches_probe_and_held_out_never_loads_targets(live):
    a, data, layout, config, run, preview = live
    cat = preview.catalog()
    assert {m["kind"] for m in cat["models"] if "spawn" in m} == {
        "latest/plane_gaps", "latest/plane_activity", "latest/plane_births"}
    frame = data.frame(4)
    z, alpha = mm.MiloModel.depth(run.model, frame["K"], frame["c2w"], 48, 32)
    deficit = _deficit(layout.targets(4, frame), frame["lidar"], z, alpha)
    assert deficit.any()
    pair = draw(preview, "texture", "plane_activity")
    assert len(preview.cache) == 1 and (pair[:, :48] == 128).all()
    active = pair[:, 48:]
    np.testing.assert_array_equal(active[..., 0] > active[..., 1], deficit.numpy() > 0)
    np.testing.assert_array_equal(draw(preview, "plane_gaps"), active)
    # This test capture intentionally places the held-out pose 100 m away.
    other = draw(preview, "plane_activity", i=0)
    assert (other[..., 0] == other[..., 1]).all()
    planes = next(iter(preview.cache.values())).diagnostics.planes
    assert set(planes.cache).issubset(data.train)
    free = draw(preview, "plane_activity", x=.015, yaw=.01)
    assert (free[..., 0] > free[..., 1]).any()
    assert not np.array_equal(free, active)
    for i in data.train:
        planes.source(i)
    assert len(planes.cache) == 6
    preview.release()
    assert not preview.cache


def test_overlay_tracks_real_birth_locations_after_refresh(live):
    a, data, layout, config, state, preview = live
    preview.catalog()
    state.growth = None
    # At camera 4 the two saved positions project to x=21 and x=29.
    # Deliberately keep the current Gaussian means elsewhere.
    state.model.plane_anchors = torch.tensor([[-.05, .01, 2., 0., 0., -1.],
                                              [.11, .01, 2., 0., 0., -1.]])
    start = state.model.count - 2
    state.model._plane_start = start
    for step, n, total in ((18000, 1, 1), (24000, 1, 2)):
        trainer.log(a, step=step, plane_spawn={"born": n}, spawned_gaussians=n, gaussians=start+total)
    state.done = 26000
    jm.save(a, data, state, config)
    preview.next_scan = 0
    cat = preview.catalog()
    active = next(m for m in cat["models"] if m["kind"] == "latest/plane_activity")
    assert active["spawn"] == dict(total=2, recent=1, step=24000, earliest=18000)
    for mode in ("plane_activity", "plane_births"):
        image = draw(preview, mode)
        np.testing.assert_array_equal(image[16, 21], [41, 215, 221])
        np.testing.assert_array_equal(image[16, 29], [255, 235, 69])
    # Ground the markers in 3D. Translation by 8 cm moves the projection 4 px.
    orbit = draw(preview, "plane_activity", x=.08)
    np.testing.assert_array_equal(orbit[16, 25], [255, 235, 69])
    state.done = 30000
    trainer.log(a, step=state.done, plane_spawn={"born": 0}, spawned_gaussians=0,
                gaussians=state.model.count)
    jm.save(a, data, state, config)
    preview.next_scan = 0
    updated = draw(preview, "plane_activity")
    np.testing.assert_array_equal(updated[16, 29], [41, 215, 221])
    assert len(preview.cache) == 1
    assert not (updated == [255, 235, 69]).all(-1).any()


def test_verified_reprojection_and_raw_scan_fallback(live):
    a, data, layout, config, state, preview = live
    preview.catalog()
    (a.output/"initial.pt").unlink()
    planes = ViewPlanes(preview.scene, a.output, data.center, config, "cpu")
    torch.testing.assert_close(planes.points, data.scan()[0])
    src = planes.source(4)
    rays = _rays(src.K, 32, 48)
    projected = _warp(src, src.pose, src.K, rays)
    torch.testing.assert_close(projected["depth"], src.target["depth"])
    torch.testing.assert_close(projected["wm_weight"], src.target["wm_weight"])
    # A single-pixel crack cannot extend the plane over an excluded chair.
    assert not projected["plane_id"][:, 8:20].any()
    manifest = a.output/"layout"/"manifest.json"
    manifest.write_text(json.dumps({"identity": {}}))
    with pytest.raises(ValueError, match="manifest"):
        ViewPlanes(preview.scene, a.output, data.center, config, "cpu")


def test_post_mesh_foreground_hides_gaps_and_births(live, monkeypatch):
    a, data, layout, config, state, preview = live
    state.growth = None
    state.model.plane_anchors = torch.tensor([[-.05, .01, 2., 0., 0., -1.],
                                              [.11, .01, 2., 0., 0., -1.]])
    state.model._plane_start = state.model.count - 2
    state.model.attach(torch.tensor([0]))
    state.done = 45000
    jm.save(a, data, state, config)
    # A foreground rectangle at 1 m hides the left half of the 2 m plane.
    # Substitute only the extraction. Use the real triangle depth renderer.
    def rectangle(model):
        return (torch.tensor([[-1., -1., 1.], [0., -1., 1.], [-1., 1., 1.], [0., 1., 1.]]),
                torch.tensor([[0, 1, 2], [2, 1, 3]]))

    monkeypatch.setattr(mm.MiloModel, "mesh", rectangle)
    image = draw(preview, "plane_activity")
    assert (image[:, :24, 0] == image[:, :24, 1]).all()
    assert (image[:, 24:, 0] > image[:, 24:, 1]).any()
    # Without a verifiable per-round log all dots are marked as historical.
    np.testing.assert_array_equal(image[16, 29], [41, 215, 221])
    assert not (image == [255, 235, 69]).all(-1).any()


def test_checkpoint_only_keeps_markers_without_claiming_a_gap_map(live):
    a, data, layout, config, state, preview = live
    state.growth, state.done = None, 18000
    state.model.plane_anchors = torch.tensor([[.11, .01, 2., 0., 0., -1.]])
    state.model._plane_start = state.model.count - 1
    jm.save(a, data, state, config)
    (a.output/"layout").rename(a.output/"other")
    cat = preview.catalog()
    assert {m["kind"] for m in cat["models"] if "spawn" in m} == {
        "initial/plane_births", "latest/plane_births"}
    assert any("Layout cache missing" in note for note in cat["notices"])
    image = draw(preview, "plane_births")
    np.testing.assert_array_equal(image[16, 29], [255, 235, 69])
