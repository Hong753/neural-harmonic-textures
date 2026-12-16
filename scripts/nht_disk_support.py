"""Shared visibility diagnostics for the metric mesh and the NHT disks."""

import torch

ALPHA_MIN = .5


@torch.no_grad()
def support_masks(mesh_z, face_ids, alpha, disk_z):
    """Partition high-opacity disagreement in camera Z (metres).

    A disk depth is an opacity-weighted mean. At translucent edges a
    disagreement is diagnostic, not by itself a reason to insert a face.
    """
    missing = (face_ids < 0) | ~(mesh_z > 0)
    high = alpha >= ALPHA_MIN
    common = high & ~missing & (disk_z > 0)
    tol = (.02 * mesh_z).clamp_min(.03)
    return dict(missing=missing, spill=missing & high,
                front=common & (disk_z < mesh_z - tol),
                behind=common & (disk_z > mesh_z + tol))


@torch.no_grad()
def observed_gaps(mesh_z, face_ids, scan, depth):
    """Find missing surfaces even when a farther triangle hides the hole.

    This coarse score selects training views. It is not sufficient evidence to
    insert a triangle: proposals recheck local support and other camera rays.
    """
    ref = torch.where(scan > 0, scan, depth)
    observed = (ref > .05) & (ref < 20.)
    empty = (face_ids < 0) | (mesh_z <= 0)
    foreground = ~empty & (mesh_z > ref + .05 + .03 * ref)
    return observed & (empty | foreground), ref


def support_loss(mesh_z, face_ids, alpha, disk_z, gap, ref):
    """Penalize unsupported opacity, without multiplying displayed RGB by a mask.

    Never pull a disk depicting a missing foreground layer toward a distant
    background face. In such regions use measured depth or the joint prior.
    Normalize by all pixels so a few edge pixels cannot dominate training.
    """
    no_hit = (face_ids < 0) | (mesh_z.detach() <= 0)
    target = torch.where(gap, ref, mesh_z.detach())
    # Soft penalty outside the depth tolerance. Saturate the influence of
    # gross outliers, e.g. gaps at glass, where no exact depth is available.
    tolerance = (.02 * target).clamp_min(.03)
    error = ((disk_z - target).abs() - tolerance).relu()
    disagreement = error / (error + tolerance)
    reliable = (target > 0) & (disk_z.detach() > 0)
    z_loss = torch.where(reliable, disagreement * alpha.detach(), 0.)
    # Avoid rewarding empty renders. Keep RGB and the gradient for the
    # supported part of each disk, allow modest overlap for antialiasing.
    spill = torch.where(no_hit, (alpha - .15).relu().square(), 0.)
    return (spill + .4 * z_loss).mean()


@torch.no_grad()
def diagnostics(mesh_z, face_ids, alpha, disk_z):
    masks = support_masks(mesh_z, face_ids, alpha, disk_z)
    return {f"{k}_fraction": v.float().mean() for k, v in masks.items()}
