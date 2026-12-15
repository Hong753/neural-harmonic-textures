"""Filter monocular camera-Z maps using neighboring depth and normal predictions."""

from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass
class View:
    pose: np.ndarray  # OpenCV camera to centered COLMAP world, float64
    K: np.ndarray
    z: torch.Tensor  # invalid pixels are zero
    normal: torch.Tensor  # unit camera-space normals
    typical_z: float


def camera_rays(K, height, width, device):
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                          torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack(((x + .5 - K[0, 2]) / K[0, 0], (y + .5 - K[1, 2]) / K[1, 1],
                        torch.ones_like(x)), dim=-1)


def dot(a, b):
    return (a * b).sum(dim=-1)


@torch.no_grad()
def refine(view, peers, voxel, *, min_support=1, relative=.05, normal_degrees=30.):
    """Intersect the source ray with agreeing peer tangent planes, then robustly average Z.

    Peer observations in front may be occluders. A farther surface contradicts
    the source because the peer saw through its proposed location.
    """
    z = view.z
    rays = camera_rays(view.K, *z.shape, z.device)
    incidence = dot(rays, view.normal).abs()
    valid = (z > 0) & (incidence.square() >= .12**2 * dot(rays, rays))
    yes, no = torch.zeros_like(z, dtype=torch.int16), torch.zeros_like(z, dtype=torch.int16)
    numerator, denominator = z.clone(), torch.ones_like(z)
    min_cos = math.cos(math.radians(normal_degrees))
    for other in peers:
        # Subtract potentially large survey coordinates in double precision.
        R = other.pose[:3, :3].T
        rotate = z.new_tensor(R @ view.pose[:3, :3])
        origin = z.new_tensor(R @ (view.pose[:3, 3] - other.pose[:3, 3]))
        direction = rays @ rotate.T
        xyz = direction * z[..., None] + origin
        q = xyz[..., 2]
        K = other.K
        h, w = other.z.shape
        x = (xyz[..., 0] * K[0, 0] / q.clamp_min(1.e-6) + K[0, 2]).floor().long()
        y = (xyz[..., 1] * K[1, 1] / q.clamp_min(1.e-6) + K[1, 2]).floor().long()
        inside = valid & (q > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x.clamp_(0, w - 1)
        y.clamp_(0, h - 1)
        peer_z, normal = other.z[y, x], other.normal[y, x]
        seen = inside & (peer_z > 0)
        tolerance = (relative * torch.minimum(q, peer_z)).clamp_min(1.5 * voxel)
        close = (q - peer_z).abs() <= tolerance
        cosine = dot(view.normal @ rotate.T, normal).abs().clamp_max_(1)
        compatible = cosine >= min_cos
        # Plane through the center of the observed peer pixel, normal n.
        # n . (origin + t * direction) = n . (peer_z * peer_ray).
        ray_dot = (normal[..., 0] * (x.float() + .5 - K[0, 2]) / K[0, 0]
                   + normal[..., 1] * (y.float() + .5 - K[1, 2]) / K[1, 1] + normal[..., 2])
        denom = dot(direction, normal)
        stable = denom.square() >= .12**2 * dot(direction, direction)
        t = (peer_z * ray_dot - dot(origin, normal)) / torch.where(stable, denom, 1.)
        residual = (t - z).abs() / (relative * z).clamp_min(1.5 * voxel)
        agree = seen & close & compatible & stable & (t > 0) & (residual <= 1)
        conflict = seen & ((peer_z > q + tolerance) | (close & ~compatible))
        yes += agree
        no += conflict
        weight = torch.where(agree, cosine.square() / (1 + 4 * residual.square()), 0.)
        numerator += weight * torch.where(agree, t, 0.)
        denominator += weight
    keep = valid & (yes >= min_support) & (yes > no)
    depth = torch.where(keep, numerator / denominator, 0.)
    values = torch.stack([(z > 0).sum(), valid.sum(), (yes > 0).sum(), (no > 0).sum(), keep.sum()])
    stats = dict(zip(("valid_pixels", "front_facing", "with_support", "with_conflict", "integrated"),
                     values.cpu().tolist()))
    return depth.cpu().numpy(), stats


@torch.no_grad()
def project_scan(points, pose, K, shape, max_depth):
    """Nearest measured Z, used only to estimate a single scale for this view."""
    h, w = shape
    buf = points.new_full((h * w,), torch.inf)
    rotation = points.new_tensor(pose[:3, :3])
    center = points.new_tensor(pose[:3, 3])
    for chunk in points.split(2_000_000):
        x, y, z = ((chunk - center) @ rotation).unbind(-1)
        u = K[0, 0] * x / z.clamp_min(1.e-6) + K[0, 2]
        v = K[1, 1] * y / z.clamp_min(1.e-6) + K[1, 2]
        mask = (z > 0) & (z < max_depth) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        rows = mask.nonzero().flatten()
        indices = v[rows].long() * w + u[rows].long()
        buf.scatter_reduce_(0, indices, z[rows], reduce="amin")
    return buf.view(h, w).cpu().numpy()


def scale_estimate(z, valid, scan):
    """Use equally weighted spatial cells so a dense patch cannot set the whole scale."""
    y, x = np.nonzero(valid & (z > 0) & np.isfinite(scan) & (scan > 0))
    if len(y) < 64:
        return None
    ratios = np.log(scan[y, x].astype(float)) - np.log(z[y, x].astype(float))
    tile = 4 * (4 * y // z.shape[0]) + 4 * x // z.shape[1]
    cells = np.array([np.median(ratios[tile == i]) for i in range(16) if (tile == i).sum() >= 4])
    if len(cells) < 4:
        return None
    center = np.median(cells)
    if (np.median(np.abs(cells - center)) > math.log(1.10)
            or (np.abs(ratios - center) < math.log(1.12)).mean() < .6):
        return None
    return float(np.exp(center))
