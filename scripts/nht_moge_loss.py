"""Direct depth and surface-normal supervision from a calibrated MoGe-3 training view."""

import math

import torch
import torch.nn.functional as F

from nht_prior_depth_render import depth_normals


def geometry_ramp(step, start=1000, ramp=2000, stop=None):
    """Warm in geometry supervision; step is zero-based and stop is exclusive."""
    if start < 0 or ramp < 0:
        raise ValueError("Geometry warmup lengths must be nonnegative")
    if step < start or (stop is not None and step >= stop):
        return 0.0
    return min(1.0, (step - start + 1) / max(ramp, 1))


def _image(value):
    if value.ndim == 4 and value.shape[0] == value.shape[-1] == 1:
        return value[0, ..., 0]
    if value.ndim == 3 and value.shape[-1] == 1:
        return value[..., 0]
    if value.ndim == 3 and value.shape[0] == 1:
        return value[0]
    if value.ndim == 2:
        return value
    raise ValueError("Expected one HxW depth, alpha or mask image")


def _interior(valid, target_depth, target_normals, rendered_depth):
    """Return interior gradient stencils that lie on a locally continuous surface."""
    center = (slice(1, -1), slice(1, -1))
    good = valid[center].clone()
    center_z = target_depth[center]
    render_z = rendered_depth[center]
    center_n = target_normals[center]
    # Reject a silhouette in either geometry source, or a target crease even
    # when adjacent surfaces intersect at the same depth. Sign is immaterial.
    for dy, dx in [(slice(None, -2), center[1]), (slice(2, None), center[1]),
                   (center[0], slice(None, -2)), (center[0], slice(2, None))]:
        neighbor_z = target_depth[dy, dx]
        neighbor_r = rendered_depth[dy, dx]
        good &= valid[dy, dx]
        good &= (neighbor_z - center_z).abs() <= .10 * torch.minimum(neighbor_z, center_z)
        good &= (neighbor_r - render_z).abs() <= .10 * torch.minimum(neighbor_r, render_z)
        good &= (target_normals[dy, dx] * center_n).sum(-1).abs() >= math.cos(math.radians(45))
    return good


def moge_geometry_loss(depth, alpha, target_depth, target_normal, valid, K, *,
                       depth_weight=.02, normal_weight=.01, min_alpha=.5, min_pixels=32):
    """Return (weighted scalar or None, detached metrics) for one sampled training view.

    All depths are positive optical-axis distances in the same training units.
    K describes this grid in pixels. Normals use OpenCV camera coordinates.
    Alpha contributes a detached coverage gate, so lowering opacity cannot directly
    reduce a pixel's geometry penalty. Confidence masks and targets are constants.
    """
    if (not all(math.isfinite(w) and w >= 0 for w in (depth_weight, normal_weight))
            or not 0 <= min_alpha <= 1 or min_pixels < 1):
        raise ValueError("Invalid geometry loss weights or pixel gates")
    depth = _image(depth).float()
    alpha = _image(alpha).detach()
    target_depth = _image(torch.as_tensor(target_depth, device=depth.device)).detach().float()
    target_normal = torch.as_tensor(target_normal, device=depth.device).detach().float()
    valid = _image(torch.as_tensor(valid, device=depth.device)).detach().bool()
    if valid.shape != depth.shape or alpha.shape != depth.shape or target_depth.shape != depth.shape:
        raise ValueError("Rendered and measured depth, alpha and validity must share the camera grid")
    if target_normal.shape != (*depth.shape, 3):
        raise ValueError("Expected HxWx3 camera-space target normals")

    finite_depth = torch.isfinite(depth.detach()) & (depth.detach() > 0)
    depth_mask = (valid & torch.isfinite(target_depth) & (target_depth > 0) & finite_depth
                  & torch.isfinite(alpha) & (alpha >= min_alpha))
    depth_pixels = depth_mask.sum()
    zero = depth.new_zeros(())
    stats = dict(depth_pixels=depth_pixels, normal_pixels=depth_pixels.new_zeros(()),
                 depth_loss=zero, normal_loss=zero)
    if depth_pixels.item() < min_pixels or not (depth_weight or normal_weight):
        return None, stats

    loss = None
    if depth_weight:
        # Huber on log camera-z penalizes a fractional error consistently with
        # distance and keeps the LiDAR-calibrated scale. There is no per-frame re-fit.
        prediction = depth[depth_mask].log()
        reference = target_depth[depth_mask].log()
        z_loss = F.smooth_l1_loss(prediction, reference, beta=.05)
        stats["depth_loss"] = z_loss.detach()
        loss = depth_weight * z_loss

    if normal_weight and min(depth.shape) >= 3:
        with torch.no_grad():
            lengths = torch.linalg.vector_norm(target_normal, dim=-1)
            has_normal = torch.isfinite(lengths) & (lengths > .25)
            unit = torch.where(has_normal[..., None], target_normal / lengths.clamp_min(1e-8)[..., None], 0.)
            interior = _interior(depth_mask & has_normal, target_depth, unit, depth.detach())
        camera = torch.as_tensor(K, device=depth.device, dtype=depth.dtype).detach()
        if camera.shape != (3, 3):
            raise ValueError("Expected a single 3x3 intrinsic matrix on the geometry grid")
        safe_depth = torch.where(finite_depth, depth, 0.)
        normals, usable = depth_normals(safe_depth, camera)
        normal_mask = interior & usable.detach()[1:-1, 1:-1]
        normal_pixels = normal_mask.sum()
        stats["normal_pixels"] = normal_pixels
        if normal_pixels.item() >= min_pixels:
            pred_n = normals[1:-1, 1:-1][normal_mask]
            ref_n = unit[1:-1, 1:-1][normal_mask]
            n_loss = (1 - (pred_n * ref_n).sum(-1).abs().clamp_max(1)).mean()
            stats["normal_loss"] = n_loss.detach()
            loss = normal_weight * n_loss if loss is None else loss + normal_weight * n_loss
    return loss, stats
