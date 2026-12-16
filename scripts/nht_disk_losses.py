"""Photometry on the splats, metric supervision on visible mesh intersections."""

import torch
import torch.nn.functional as F

try:
    from fused_ssim import fused_ssim
except ImportError:
    fused_ssim = None


def ssim(rgb, target):
    """Mean valid-window SSIM on one pair of HWC RGB images in [0, 1]."""
    x, y = (v.float().permute(2, 0, 1)[None].contiguous() for v in (rgb, target))
    if x.is_cuda and fused_ssim is not None and min(rgb.shape[:2]) >= 11:
        return fused_ssim(x, y, padding="valid")
    # The CPU oracle also handles the tiny images used in renderer tests.
    radius = min(5, (min(rgb.shape[:2]) - 1) // 2)
    offset = torch.arange(-radius, radius + 1, device=x.device)
    window = torch.softmax(-.5 * (offset / 1.5).square(), dim=0)
    kernel = window.view(1, 1, 1, -1).expand(3, 1, 1, -1)

    def blur(v):
        v = F.conv2d(v, kernel, groups=3)
        return F.conv2d(v, kernel.transpose(2, 3), groups=3)

    u, v = blur(x), blur(y)
    luminance = (2 * u * v + .01**2) / (u.square() + v.square() + .01**2)
    covariance = blur(x * y) - u * v
    variance_sum = blur(x.square() + y.square()) - (u.square() + v.square())
    return (luminance * ((2 * covariance + .03**2) / (variance_sum + .03**2))).mean()


def _average(error, mask):
    # No host synchronization for empty masks. Keep a differentiable zero.
    return torch.where(mask, error, 0.).sum() / mask.sum(dtype=torch.float32).clamp_min(1.)


def _robust(residual, scale):
    """Metres, quadratic near zero with bounded influence at occlusion edges."""
    distance = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none", beta=.005)
    return distance / (1. + distance / scale)


def _angular(a, b):
    return (1. - (a * b).sum(dim=-1)).clamp_min(0.)


@torch.no_grad()
def _incidence(normal, K):
    """Absolute dot between camera-plane normal and the ray with axial Z=1."""
    h, w = normal.shape[:2]
    y = (torch.arange(h, device=normal.device)[:, None] + .5 - K[1, 2]) / K[1, 1]
    x = (torch.arange(w, device=normal.device) + .5 - K[0, 2] - y * K[0, 1]) / K[0, 0]
    return (normal[..., 0] * x + normal[..., 1] * y + normal[..., 2]).abs()


@torch.no_grad()
def _face_stats(ids, count, texture, z, scan, depth, angular, has_normal, shortage):
    # Keep geometry and appearance denominators independent. Missing supervision
    # must never count as either good geometry or a reason to remove a face.
    ref = torch.where(scan > 0, scan, depth)
    valid = ids >= 0
    evidence = valid & ((ref > 0) | has_normal)
    axial = torch.where(ref > 0, (z - ref).abs() / (.06 + .01 * ref), 0.)
    angle = torch.where(has_normal, angular / .134, 0.)  # 30 degrees
    geometry = torch.maximum(axial, angle).clamp_max(1.)
    # A closer observation may indicate an occluder. Only a mesh *in front*
    # of a farther return violates the corresponding free-space measurement.
    conflict = torch.where(scan > 0, scan - z > .10 + .05 * scan, depth - z > .20 + .08 * depth)
    # Spread background writes instead of making millions of threads update
    # one counter. Their contributions are all zero.
    if count == 0:
        return {key: z.new_zeros(0, dtype=torch.float32) for key in
                ("hits", "texture", "evidence", "geometry", "conflict", "shortage")}
    pad = torch.arange(ids.numel(), device=ids.device) % count
    index = torch.where(valid.flatten(), ids.flatten().long(), pad)

    def add(values):
        out = z.new_zeros(count, dtype=torch.float32)
        return out.scatter_add_(0, index, values.float().reshape(-1))

    return dict(hits=add(valid), texture=add(texture * valid), evidence=add(evidence),
                shortage=add(shortage & evidence),
                geometry=add(geometry * evidence), conflict=add(conflict & evidence))


def loss_terms(frame, rgb, alpha, disk_z, disk_normal, mesh_z, mesh_normal, face_ids, face_count,
               *, missing_surface=None):
    """Return unweighted scalar losses and detached per-face sums for adaptation.

    All depths are axial metres, all normals are camera-facing unit vectors.
    Inputs use the zero-invalid convention of DiskData. The planar target
    already contains an analytic intersection and normal for each fitted
    plane, including distinct fits within a single semantic segmentation.
    """
    target = frame["rgb"]
    scan, depth, normal = frame["lidar"], frame["depth"], frame["normal"]
    if (any(v.shape != alpha.shape for v in (scan, depth, frame["plane"], disk_z, mesh_z, face_ids))
            or any(v.shape != (*alpha.shape, 3) for v in (rgb, target, normal, disk_normal, mesh_normal))):
        raise ValueError("Mesh, disks and observations must share a calibrated HxW pixel grid")
    l1 = (rgb.float() - target).abs().mean(dim=-1)
    losses = {"rgb": .8 * l1.mean() + .2 * (1. - ssim(rgb, target))}

    valid = (face_ids >= 0) & (mesh_z > 0)
    if missing_surface is not None:
        # A missing foreground reveals a different surface, often a wall.
        # Don't drag it toward the missing object or force the disk to match it.
        valid &= ~missing_surface
    # Measured returns take precedence over predicted axial depth. Use the
    # normal and plane fit there only if they describe the measured surface.
    agrees = (scan <= 0) | ((depth - scan).abs() < .04 + .04 * scan)
    local = (depth <= 0) | ((mesh_z.detach() - depth).abs() < .12 + .08 * depth)
    has_normal = agrees & (normal.square().sum(-1) > .5)
    angle = _angular(mesh_normal, normal)
    losses["lidar"] = _average(_robust(mesh_z - scan, .08 + .03 * scan), valid & (scan > 0))
    losses["depth"] = _average(_robust(mesh_z - depth, .12 + .04 * depth),
                               valid & (depth > 0) & (scan <= 0))
    losses["normal"] = _average(angle, valid & has_normal & local)

    plane = valid & has_normal & local & (depth > 0) & (frame["plane"] > 0)
    offset = (mesh_z - depth) * _incidence(normal, frame["K"])
    losses["planar"] = _average(_robust(offset, .08) + .1 * angle, plane)

    # Prevent broad, transparent disks from pulling the mesh through the
    # consistency term. Mesh vertices still receive gradients through their
    # attached disks as well as the direct geometry terms above.
    shared = valid & (alpha.detach() > .2) & (disk_z.detach() > 0)
    delta = _robust(disk_z - mesh_z.detach(), .08)
    losses["consistency"] = _average(delta + .1 * _angular(disk_normal, mesh_normal.detach()), shared)
    supported = torch.where(scan > 0, (mesh_z.detach() - scan).abs() < .06 + .04 * scan,
                            (depth > 0) & local)
    losses["coverage"] = _average((.98 - alpha).clamp_min(0.), valid & supported)
    ids = face_ids if missing_surface is None else face_ids.masked_fill(missing_surface, -1)
    stats = _face_stats(ids, face_count, l1, mesh_z, scan, depth, angle, has_normal,
                        (alpha.detach() < .8) & supported)
    return losses, stats

