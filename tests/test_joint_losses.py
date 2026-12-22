"""CPU gradient checks for the 128k scratch NHT, layout and MILo stages."""
import pytest
import torch

from test_milo_losses import sample
from joint_losses import WEIGHTS, WM_WEIGHT, joint_loss
from milo_losses import loss_terms


def case():
    b = sample()
    b["depth"] = b.pop("gs_depth")
    b["raw"] = {"scales": torch.full((5, 3), -2., requires_grad=True),
                "opacities": torch.zeros(5, requires_grad=True)}
    b["layout"] = dict(depth=b["frame"]["lidar"].clone(),
                       normal=b["frame"]["normal"].clone(), weight=torch.ones_like(b["alpha"]))
    return dict(b, geometry_weight=1., mesh_weight=1.)


@pytest.mark.parametrize("color_only", [False, True])
def test_appearance_stages_need_no_depth_or_prior(color_only):
    b = case()
    rgb = torch.full_like(b["rgb"], .2, requires_grad=True)
    terms = joint_loss(rgb, {"rgb": b["frame"]["rgb"]}, b["raw"], color_only=color_only,
                       geometry_weight=float(color_only), mesh_weight=float(color_only))
    scales = b["raw"]["scales"]
    expected = terms["rgb"] + (0 if color_only else .005 * scales.exp().mean())
    torch.testing.assert_close(terms["total"], expected)
    assert terms["rgb"] > 0 and terms["plane_pixels"] == 0
    terms["total"].backward()
    assert rgb.grad.abs().sum() > 0 and b["raw"]["opacities"].grad is None
    assert scales.grad is None if color_only else (scales.grad > 0).all()


def test_shared_terms_match_milo_and_update_both_surfaces_and_field():
    b = case()
    b["layout"] = None
    g = b["depth"]
    m, n, _ = b["surface"]
    with torch.no_grad():
        g.add_(.01)
        m.sub_(.01)
        n[..., 0], n[..., 2] = .6, -.8
        b["sdf"].fill_(.1)
        b["target"][[2, 8, 17]] = torch.tensor([-.2, -.2, .2])
        b["confidence"].fill_(1.)
    expected = loss_terms(b["rgb"], g, b["alpha"], b["surface"], b["frame"],
                          b["sdf"], b["target"], b["confidence"])
    t = joint_loss(**b)
    for key in expected.keys() - {"total"}:
        torch.testing.assert_close(t[key], expected[key])
    torch.testing.assert_close(t["total"], expected["total"] + WEIGHTS["scale"] * t["scale"])
    t["total"].backward()
    for tensor in (g, m, n, b["sdf"]):
        assert tensor.grad.isfinite().all() and tensor.grad.abs().sum() > 0


def test_gaussian_geometry_before_mesh_and_ray_plane_distance():
    b = case()
    b.update(mesh_weight=0., surface=None, geometry_weight=.3)
    b["frame"]["lidar"].zero_()
    # Oblique target n = (0.6, 0, -0.8) with n.X = -1.6.
    ref = b["layout"]["depth"]
    incidence = .8 - .6 * (torch.arange(ref.shape[1]) - 8.) / 40.
    ref[:] = 1.6 / incidence
    b["layout"]["normal"][..., 0], b["layout"]["normal"][..., 2] = .6, -.8
    b["depth"] = (1.62 / incidence).expand_as(ref).clone().requires_grad_()
    t = joint_loss(**b)
    assert t["plane_pixels"] > 0 and t["mesh_plane_pixels"] == 0
    assert t["plane_distance"].item() == pytest.approx(.02 - .005/2, abs=1.e-6)
    assert t["plane_normal"] < 1.e-6
    torch.testing.assert_close(t["total"], .005 * t["scale"] + .3 * .2 * t["plane_distance"])
    t["total"].backward()
    assert b["depth"].grad.sum() > 0 and b["sdf"].grad is None


@pytest.mark.parametrize("occluder", ["lidar", "gs", "mesh"])
def test_layout_gradients_skip_off_mask_including_foreground_and_normal_stencils(occluder):
    b = case()
    g = b["depth"]
    m, n, _ = b["surface"]
    mask = b["layout"]["weight"]
    mask[:, :4] = 0
    with torch.no_grad():
        g.add_(.01 + torch.arange(g.shape[1]) * .001)
        m.sub_(.02)
        n[..., 0], n[..., 2] = .6, -.8
        {"lidar": b["frame"]["lidar"], "gs": g, "mesh": m}[occluder][:, 9:11] = 1.9
    t = joint_loss(**b)
    assert 0 < t["plane_pixels"] == t["mesh_plane_pixels"] < mask.numel()
    assert t["plane_distance"] > 0 and t["plane_normal"] > 0
    (t["plane_distance"] + t["plane_normal"]).backward()
    for x in (g, m, n):
        assert x.grad.abs().sum() > 0 and x.grad.isfinite().all()
        assert not x.grad[:, :4].any() and not x.grad[:, 9:11].any()


def test_empty_masks_invalid_inputs_and_holes_are_finite():
    b = case()
    b["layout"]["weight"].zero_()
    b["layout"]["depth"].fill_(float("inf"))
    b["layout"]["normal"].fill_(float("nan"))
    with torch.no_grad():
        b["frame"]["lidar"].fill_(float("nan"))
        b["depth"].fill_(float("nan"))
        b["surface"][0].fill_(float("inf"))
        b["surface"][1].fill_(float("nan"))
    t = joint_loss(**b)
    assert all(v.ndim == 0 and v.isfinite() for v in t.values())
    assert t["plane_distance"] == t["plane_normal"] == t["plane_pixels"] == t["mesh_plane_pixels"] == 0
    t["total"].backward()
    for x in (b["depth"], *b["surface"][:2]):
        assert not x.grad.any()


def test_reject_misaligned_camera_or_absent_field():
    b = case()
    with pytest.raises(ValueError, match="signed-field"):
        joint_loss(**dict(b, target=None))
    b["layout"]["normal"] = b["layout"]["normal"][:-1]
    with pytest.raises(ValueError, match="aligned camera"):
        joint_loss(**b)


def add_wm(b, confidence=1.):
    n = b["layout"]["normal"].clone()
    n[..., 0], n[..., 2] = .28, -.96
    b["layout"].update(wm_normal=n, wm_weight=torch.full_like(b["depth"], confidence))


@pytest.mark.parametrize("mesh", [0., .4, 1.])
def test_wm_adds_only_normal_supervision_with_detached_targets_and_ramps(mesh):
    b = dict(case(), geometry_weight=.6, mesh_weight=mesh)
    before = joint_loss(**b)
    assert not any("wm" in key for key in (*WEIGHTS, *before))
    add_wm(b)
    b["alpha"].requires_grad_()
    for t in b["layout"].values():
        t.requires_grad_()
    t = joint_loss(**b)
    assert t.keys() - before.keys() == {"wm_normal", "wm_pixels", "mesh_wm_pixels"}
    assert t["wm_pixels"] > 0 and (t["mesh_wm_pixels"] > 0) == bool(mesh)
    assert 0 < t["wm_normal"] < .04  # robustified 1 - cos(theta)
    torch.testing.assert_close(t["total"], before["total"] + .6 * WM_WEIGHT * t["wm_normal"])
    for key in before.keys() - {"total"}:
        torch.testing.assert_close(t[key], before[key])
    t["wm_normal"].backward()
    # Depth gradients come from the GS stencil only. The mesh uses actual normals.
    m, mn, _ = b["surface"]
    assert b["depth"].grad.abs().sum() > 0 and m.grad is None
    assert mn.grad.abs().sum() > 0 if mesh else mn.grad is None
    assert all(x.grad is None for x in (*b["layout"].values(), b["alpha"], b["rgb"]))


def test_wm_honors_confidence_sign_and_mesh_ramp_without_per_pixel_lidar():
    b = case()
    b["frame"]["lidar"].zero_()
    add_wm(b)
    # Make the mesh match the target exactly so only the GS term remains.
    with torch.no_grad():
        b["surface"][1].copy_(b["layout"]["wm_normal"])
    original = joint_loss(**dict(b, mesh_weight=0.))
    assert original["wm_normal"] > 0
    b["layout"]["wm_weight"].fill_(.4)
    b["layout"]["wm_normal"].neg_()
    t = joint_loss(**dict(b, mesh_weight=.5))
    torch.testing.assert_close(t["wm_normal"], original["wm_normal"] * .4 / 1.5)


@pytest.mark.parametrize("reject", ["scan", "gs", "mesh", "scan_normal", "wm_normal",
                                    "wm_weight", "off_plane", "edge"])
def test_wm_gates_occlusions_edges_and_disagreement_before_stencil(reject):
    b = case()
    add_wm(b)
    col = 8
    with torch.no_grad():
        if reject in {"scan", "gs", "mesh"}:
            {"scan": b["frame"]["lidar"], "gs": b["depth"],
             "mesh": b["surface"][0]}[reject][:, col] = 1.
        elif reject in {"scan_normal", "wm_normal"}:
            n = b["frame"]["normal"] if reject == "scan_normal" else b["layout"]["wm_normal"]
            n[:, col] = torch.tensor([0., 1., 0.])
        elif reject == "edge":
            b["layout"]["normal"][:, col] = torch.tensor([-.28, 0., -.96])
        elif reject == "off_plane":
            b["layout"]["weight"][:, col] = 0.
        else:
            b["layout"]["wm_weight"][:, col] = 0.
    t = joint_loss(**b)
    t["wm_normal"].backward()
    for x in (b["depth"], b["surface"][1]):
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
        assert not x.grad[:, col].any()


def test_empty_and_nonfinite_wm_masks_are_inert():
    b = case()
    original = joint_loss(**b)
    add_wm(b)
    b["layout"]["wm_normal"][:, :5] = float("nan")
    b["layout"]["wm_normal"][:, 5:9] = 0.
    b["layout"]["wm_weight"][:, 9:] = float("inf")
    t = joint_loss(**b)
    assert all(v.ndim == 0 and v.isfinite() for v in t.values())
    assert t["wm_normal"] == t["wm_pixels"] == t["mesh_wm_pixels"] == 0
    torch.testing.assert_close(t["total"], original["total"])
    t["wm_normal"].backward()
    assert not b["depth"].grad.any() and not b["surface"][1].grad.any()


def test_wm_requires_both_maps_on_native_camera_grid():
    b = case()
    add_wm(b)
    b["layout"]["wm_weight"] = b["layout"]["wm_weight"][1:]
    with pytest.raises(ValueError, match="aligned camera-space WorldMirror"):
        joint_loss(**b)
    del b["layout"]["wm_normal"]
    with pytest.raises(ValueError, match="both wm_normal and wm_weight"):
        joint_loss(**b)
