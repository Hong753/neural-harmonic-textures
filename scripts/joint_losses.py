"""Losses for scratch NHT, scan/structural supervision and joint MILo training."""

import torch
import torch.nn.functional as F

from milo_losses import (WEIGHTS as MILO_WEIGHTS, _field_terms, _mean, _normal_error,
                         _scan_residual, _smooth)
from nht_disk_losses import ssim
from nht_prior_depth_render import depth_normals


WEIGHTS = dict(MILO_WEIGHTS, scale=.005, plane_distance=.2, plane_normal=.04)
# Optional, kept separate so existing scratch run configurations remain valid.
WM_WEIGHT = .025
_GEOMETRY = ("lidar_depth", "lidar_normal", "plane_distance", "plane_normal")
_MESH = ("depth", "normal", "erosion", "interior", "free_space", "anchor")


@torch.no_grad()
def _layout_targets(layout, K, scan, g, gs_valid, m, mesh_valid):
    """Project a validated structural plane onto unit-Z pixel rays.

    Only the layout provider assigns semantics. A foreground hit from either
    renderer or the scan vetoes a background constraint in both renderers.
    """
    ref, n, w = (layout[k].detach().float() for k in ("depth", "normal", "weight"))
    if ref.shape != g.shape or w.shape != g.shape or n.shape != (*g.shape, 3):
        raise ValueError("Expected aligned camera-space layout depth, normal and weight")
    ok = ((ref > 0) & ref.isfinite() & w.isfinite() & (w > 0)
          & n.isfinite().all(-1) & (n.square().sum(-1) > .25))
    ref = torch.where(ok, ref, 0.)
    n = F.normalize(torch.where(ok[..., None], n, 0.), dim=-1)
    h, width = g.shape
    y = (torch.arange(h, device=g.device)[:, None] + .5 - K[1, 2]) / K[1, 1]
    x = (torch.arange(width, device=g.device)[None] + .5 - K[0, 2] - K[0, 1]*y) / K[0, 0]
    dot = n[..., 0]*x + n[..., 1]*y + n[..., 2]
    n = n * -dot.sign()[..., None]
    incidence = dot.abs()
    band = .03 + .01 * ref
    ok &= (incidence > .08) & ((scan <= 0) | ((scan - ref).abs() <= band))
    ok &= ~(gs_valid & (g < ref - band))
    if m is not None:
        ok &= ~(mesh_valid & (m < ref - band))

    # A nearby parallel surface or a corner may share a semantic label.
    # Exclude discontinuities even when the semantic mask is continuous.
    interior = _smooth(ref)
    for dy, dx in ((1, 0), (0, 1)):
        a = (slice(dy, None), slice(dx, None))
        b = (slice(None, -dy or None), slice(None, -dx or None))
        same = (n[a]*n[b]).sum(-1) > .985
        interior[a] &= same
        interior[b] &= same
    return ref, n, torch.where(ok & interior, w.clamp(max=1), 0.), incidence


@torch.no_grad()
def _plane_weights(z, valid, ref, weight, normal_valid=None):
    # Keep every pixel of the normal stencil inside the eligible patch,
    # even across an invalid pixel or a missing triangle.
    support = valid & (weight > 0) & ((z - ref).abs() < .08 + .02*ref)
    interior = F.max_pool2d((~support)[None].float(), 3, 1, 1)[0] == 0
    if normal_valid is not None:
        interior &= normal_valid
    count = interior.sum()
    # Preserve the absolute evidence confidence. A tiny or uncertain
    # mask should have less influence than a fully supported surface.
    divisor = count.float().clamp_min(max(1., .01*z.numel()))
    return weight * interior, divisor, count


def _plane_terms(z, normal, valid, normal_valid, planes):
    """Measure signed point-to-plane error (metres) and angular mismatch."""
    ref, ref_normal, weight, incidence = planes
    w, divisor, count = _plane_weights(z, valid, ref, weight)
    # X(z) = z*r, so n dot (X(z)-X(ref)) = (z-ref)*(n dot r).
    distance = F.smooth_l1_loss((z-ref)*incidence, torch.zeros_like(ref),
                                beta=.005, reduction="none")
    angle = _normal_error(normal, ref_normal)
    return ((distance*w).sum()/divisor, (angle*w*normal_valid).sum()/divisor, count)


@torch.no_grad()
def _wm_targets(layout, planes, scan_normal, scan_n):
    """Orient WorldMirror with the LiDAR plane and veto conflicting returns."""
    ref, plane_normal, weight, _ = planes
    n, w = layout["wm_normal"].float(), layout["wm_weight"].float()
    if n.shape != plane_normal.shape or w.shape != ref.shape:
        raise ValueError("Expected aligned camera-space WorldMirror normal and weight")
    ok = (weight > 0) & w.isfinite() & (w > 0) & n.isfinite().all(-1)
    ok &= (n.square().sum(-1) > .25)
    n = F.normalize(torch.where(ok[..., None], n, 0.), dim=-1)
    dot = (n * plane_normal).sum(-1)
    n = n * dot.sign()[..., None]
    ok &= dot.abs() >= .94  # within ~20 degrees of the structural plane
    ok &= ~scan_n | ((n * F.normalize(scan_normal, dim=-1)).sum(-1) >= .90)
    return ref, n, torch.where(ok, w.clamp_max(1.) * weight, 0.)


def _wm_terms(z, normal, valid, normal_valid, targets):
    ref, n, weight = targets
    w, divisor, count = _plane_weights(z, valid, ref, weight, normal_valid)
    # Pseudo-Huber on the unit-vector chord with a ~14 degree transition.
    # Use the rationalized form for precision at small angular residuals.
    error = _normal_error(normal, n)
    robust = 2 * error / (1. + torch.sqrt(1. + 2 * error / .25**2))
    return (robust * w).sum()/divisor, count


def joint_loss(rgb, frame, raw, *, geometry_weight=0., depth=None, alpha=None,
               layout=None, surface=None, sdf=None, target=None, confidence=None,
               mesh_weight=0., color_only=False):
    """Return scalar losses for a single native-resolution training camera.

    Use camera Z in metres and camera-facing normal vectors. The input layout
    weight must be zero outside verified wall, floor and ceiling interiors.
    Optional wm_normal and wm_weight supply independent camera-space
    orientations and confidence on those interiors. LiDAR sets metric depth.
    Gaussian and mesh geometry receive separate gradients. All eligibility
    masks and targets are detached.
    """
    if not 0 <= geometry_weight <= 1 or not 0 <= mesh_weight <= 1:
        raise ValueError("Expected geometry and mesh ramps in [0, 1]")
    photo = frame["rgb"]
    if rgb.shape != photo.shape or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected aligned HxWx3 RGB images")
    rgb = rgb.float()
    terms = dict.fromkeys((*WEIGHTS, "plane_pixels", "mesh_plane_pixels"), rgb.new_zeros(()))
    use_wm = layout is not None and "wm_normal" in layout
    if layout is not None and use_wm != ("wm_weight" in layout):
        raise ValueError("WorldMirror requires both wm_normal and wm_weight")
    if use_wm:
        terms.update(dict.fromkeys(("wm_normal", "wm_pixels", "mesh_wm_pixels"), rgb.new_zeros(())))
    terms["rgb"] = .8 * (rgb - photo).abs().mean() + .2 * (1. - ssim(rgb, photo))
    if not color_only:
        terms["scale"] = raw["scales"].exp().mean()
    total = terms["rgb"] + WEIGHTS["scale"] * terms["scale"]
    if color_only or not (geometry_weight or mesh_weight):
        return dict(terms, total=total)

    shape = rgb.shape[:2]
    scan, scan_normal, K = frame["lidar"], frame["normal"], frame["K"]
    if (depth is None or alpha is None or depth.shape != shape or alpha.shape != shape
            or scan.shape != shape or scan_normal.shape != rgb.shape or K.shape != (3, 3)):
        raise ValueError("Expected calibrated Gaussian and scan images")
    with torch.no_grad():
        gs_valid = (alpha > .35) & alpha.isfinite() & depth.isfinite() & (depth > 0)
        observed = (scan > 0) & scan.isfinite()
        scan = torch.where(observed, scan, 0.)
        scan_n = observed & scan_normal.isfinite().all(-1) & (scan_normal.square().sum(-1) > .5)
        scan_normal = torch.where(scan_n[..., None], scan_normal, 0.)
        tolerance = .10 + .04 * scan
        gs_hit = observed & gs_valid & ((depth-scan).abs() < tolerance)
    g = torch.where(gs_valid, depth, 0.)
    gn, gs_n = depth_normals(g, K)
    gs_n = gs_n & _smooth(g)
    terms["lidar_depth"] = _mean(_scan_residual(g, scan), gs_hit)
    terms["lidar_normal"] = _mean(_normal_error(gn, scan_normal), gs_hit & gs_n & scan_n)

    m = mesh_valid = None
    if mesh_weight:
        if surface is None or sdf is None or target is None or confidence is None:
            raise ValueError("Mesh supervision requires a surface and signed-field observations")
        mesh_z, mesh_normal, ids = surface
        if mesh_z.shape != shape or mesh_normal.shape != rgb.shape or ids.shape != shape:
            raise ValueError("Expected first mesh hits on the calibrated camera grid")
        with torch.no_grad():
            mesh_valid = (ids >= 0) & (mesh_z > 0) & mesh_z.isfinite()
            mesh_n = mesh_valid & mesh_normal.isfinite().all(-1) & (mesh_normal.square().sum(-1) > .5)
            mesh_hit = observed & mesh_valid & ((mesh_z-scan).abs() < tolerance)
            shared = gs_valid & mesh_valid & (~observed | (gs_hit & mesh_hit))
            shared &= (g - mesh_z).abs() < .2 + .05*g.minimum(mesh_z)
        m = torch.where(mesh_valid, mesh_z, 0.)
        mn = torch.where(mesh_n[..., None], mesh_normal, 0.)
        terms["depth"] = _mean(torch.log1p((g-m).abs()), shared)
        terms["normal"] = _mean(_normal_error(gn, mn), shared & gs_n & mesh_n)
        terms.update(_field_terms(sdf, target, confidence))
        total = total + mesh_weight * sum(WEIGHTS[k] * terms[k] for k in _MESH)
        terms["lidar_depth"] += mesh_weight * _mean(_scan_residual(m, scan), mesh_hit)
        terms["lidar_normal"] += mesh_weight * _mean(_normal_error(mn, scan_normal), mesh_hit & mesh_n & scan_n)

    if layout is not None and geometry_weight:
        planes = _layout_targets(layout, K, scan, g, gs_valid, m, mesh_valid)
        opaque = gs_valid & (alpha >= .5)
        terms["plane_distance"], terms["plane_normal"], terms["plane_pixels"] = _plane_terms(
            g, gn, opaque, gs_n, planes)
        if mesh_weight:
            distance, angle, terms["mesh_plane_pixels"] = _plane_terms(m, mn, mesh_valid, mesh_n, planes)
            terms["plane_distance"] += mesh_weight * distance
            terms["plane_normal"] += mesh_weight * angle
        if use_wm:
            wm = _wm_targets(layout, planes, scan_normal, scan_n)
            loss, terms["wm_pixels"] = _wm_terms(g, gn, opaque, gs_n, wm)
            if mesh_weight:
                mesh_loss, terms["mesh_wm_pixels"] = _wm_terms(
                    m, mn, mesh_valid, mesh_n & _smooth(m), wm)
                loss = loss + mesh_weight * mesh_loss
            terms["wm_normal"] = loss / (1. + mesh_weight)
            total = total + geometry_weight * WM_WEIGHT * terms["wm_normal"]

    # As mesh constraints ramp in, preserve the total supervision weight.
    for key in _GEOMETRY:
        terms[key] = terms[key] / (1. + mesh_weight)
    terms["total"] = total + geometry_weight * sum(WEIGHTS[k] * terms[k] for k in _GEOMETRY)
    return terms
