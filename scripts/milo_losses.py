"""Joint RGB, mesh, Gaussian and LiDAR losses for the Continuous MILo experiment.

The mesh consistency and center penalties follow MILo (arXiv:2506.24096,
Sec. 5). Occupancy supervision here uses confidence-weighted fused labels.
"""
import torch
import torch.nn.functional as F

from nht_disk_losses import ssim
from nht_prior_depth_render import depth_normals


WEIGHTS = dict(rgb=1., depth=.05, normal=.05, lidar_depth=.2, lidar_normal=.05,
               erosion=.005, interior=.005, free_space=.001, anchor=.002)


def _mean(error, weight):
    """Masked mean including an empty-set zero, without host synchronization."""
    return (error * weight).sum() / weight.sum(dtype=torch.float32).clamp_min(1.)


def _normal_error(a, b):
    # Equivalent to 1 - dot on unit normals. Zero gradient at exact agreement.
    return .5 * (a - b).square().sum(-1)


@torch.no_grad()
def _smooth(z):
    """Exclude finite-difference normals spanning holes or multiple layers."""
    high = F.max_pool2d(z[None], 3, 1, 1)[0]
    low = -F.max_pool2d(-z[None], 3, 1, 1)[0]
    return (low > 0) & (high - low < .04 + .03 * z)


def _scan_residual(z, scan):
    # Smooth the cusp at 5 mm and reduce influence near layer boundaries.
    d = F.smooth_l1_loss(z, scan, beta=.005, reduction="none")
    return d / (1. + d / (.08 + .02 * scan))


def _field_terms(sdf, target, confidence):
    """SDF > 0 means free space. Each block contains eight corners and a center."""
    if sdf.ndim != 1 or sdf.numel() % 9 or target.shape != sdf.shape or confidence.shape != sdf.shape:
        raise ValueError("Expected aligned flat fields with nine pivots per Gaussian")
    with torch.no_grad():
        known = torch.isfinite(target) & torch.isfinite(confidence) & (confidence > 0)
        strength = torch.where(known, confidence, 0.).clamp_max(1.)
        ref = torch.where(known, target, 0.)
        # Reserve a narrow band around the zero crossing for the value loss.
        inside = strength * (ref < -.05)
        outside = strength * ((ref > .1) & (strength >= .5))
        center = strength[8::9] * (outside[8::9] == 0)
    # The interior label has occupancy 1 with logit -sdf. Strong measured
    # exterior evidence overrides the center prior to avoid sealing free space.
    return dict(erosion=_mean(sdf[8::9].relu(), center),
                interior=_mean(F.softplus(sdf), inside),
                free_space=_mean(F.softplus(-sdf), outside),
                anchor=_mean(F.smooth_l1_loss(sdf, ref, beta=.1, reduction="none"), strength))


def loss_terms(rgb, gs_depth, alpha, surface, frame, sdf, target, confidence):
    """Return scalar losses and their weighted total.

    Input depths are axial metres. Normals face the camera. Visibility masks
    are detached while both predictions receive depth and normal gradients.
    """
    mesh_depth, mesh_normal, face_ids = surface
    scan, scan_normal, photo = frame["lidar"], frame["normal"], frame["rgb"]
    if (gs_depth.ndim != 2 or any(x.shape != gs_depth.shape for x in
                                  (mesh_depth, face_ids, scan, alpha))
            or any(x.shape != (*gs_depth.shape, 3) for x in (rgb, photo, mesh_normal, scan_normal))):
        raise ValueError("Expected calibrated HxW depth and HxWx3 normal and RGB images")
    with torch.no_grad():
        gs_valid = (alpha > .35) & (gs_depth > 0) & gs_depth.isfinite()
        mesh_valid = (face_ids >= 0) & (mesh_depth > 0) & mesh_depth.isfinite()
        observed = (scan > 0) & scan.isfinite()
        scan = torch.where(observed, scan, 0.)
        # A near scan return and a distant wall may share a pixel. Never
        # pull the wall forward to compensate for a missing foreground sheet.
        tolerance = .10 + .04 * scan
        gs_hit = observed & gs_valid & ((gs_depth - scan).abs() < tolerance)
        mesh_hit = observed & mesh_valid & ((mesh_depth - scan).abs() < tolerance)
        shared = gs_valid & mesh_valid & (~observed | (gs_hit & mesh_hit))
        shared &= (gs_depth - mesh_depth).abs() < .2 + .05 * gs_depth.minimum(mesh_depth)
        scan_n = observed & scan_normal.isfinite().all(-1) & (scan_normal.square().sum(-1) > .5)
        scan_normal = torch.where(scan_n[..., None], scan_normal, 0.)
        mesh_n = mesh_valid & mesh_normal.isfinite().all(-1) & (mesh_normal.square().sum(-1) > .5)

    g = torch.where(gs_valid, gs_depth, 0.)
    m = torch.where(mesh_valid, mesh_depth, 0.)
    gn, gs_n = depth_normals(g, frame["K"])
    gs_n = gs_n & _smooth(g)
    mn = torch.where(mesh_n[..., None], mesh_normal, 0.)

    terms = dict(
        rgb=.8 * (rgb.float() - photo).abs().mean() + .2 * (1. - ssim(rgb, photo)),
        depth=_mean(torch.log1p((g - m).abs()), shared),
        normal=_mean(_normal_error(gn, mn), shared & gs_n & mesh_n),
        lidar_depth=.5 * (_mean(_scan_residual(g, scan), gs_hit)
                          + _mean(_scan_residual(m, scan), mesh_hit)),
        lidar_normal=.5 * (_mean(_normal_error(gn, scan_normal), gs_hit & gs_n & scan_n)
                           + _mean(_normal_error(mn, scan_normal), mesh_hit & mesh_n & scan_n)),
        **_field_terms(sdf, target, confidence),
    )
    terms["total"] = sum(WEIGHTS[k] * v for k, v in terms.items())
    return terms
