"""Pick Gaussian owners of MILo pivots once, without pruning the NHT scene.

The scan supplies metric surface evidence. A few training-camera z-buffers
approximate visibility, avoiding a Gaussian-by-camera table or an RGB pass.
"""

import os

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from omega_lidar import _project


_CHUNK = 262_144


def _views(data, scan):
    """Use a bounded sample of training cameras, never held-out views."""
    train = data.train
    views = []
    for pos in np.linspace(0, len(train)-1, min(32, len(train)), dtype=int):
        K, pose, h, w = data.camera(train[pos])
        factor = min(1., 640 / max(h, w))
        height, width = max(1, round(h*factor)), max(1, round(w*factor))
        K = K.float().clone().contiguous()
        K[0] *= width/w
        K[1] *= height/h
        pose = pose.float().contiguous()
        z, _ = _project(scan, K, pose, height, width)
        views.append((K, pose, z))
    return views


def _visibility(xyz, views):
    """Reward repeated line of sight, with a floor for rarely visited spaces."""
    if not views:
        return xyz.new_ones(len(xyz))
    hits = xyz.new_zeros(len(xyz))
    for K, pose, depth in views:
        h, w = depth.shape
        x, y, z = ((xyz - pose[:3, 3]) @ pose[:3, :3]).unbind(1)
        u = (K[0, 0]*x + K[0, 1]*y) / z.clamp_min(.01) + K[0, 2]
        v = K[1, 1]*y / z.clamp_min(.01) + K[1, 2]
        inside = (z > .01) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        d = depth[v.long().clamp_(0, h-1), u.long().clamp_(0, w-1)]
        # A missing scan return is weaker evidence than an unoccluded hit.
        hits += inside * torch.where(d > 0, (z <= d + .04 + .02*d).float(), .3)
    return .25 + .75 * hits / (hits + 1.)


def _score(xyz, sigma, quat, alpha, scan, normals, tree, views):
    # One nearest return per Gaussian. Search only in a 10 cm neighborhood.
    _, idx = tree.query(xyz.cpu().numpy(), distance_upper_bound=.10,
                        workers=min(8, os.cpu_count() or 1))
    row = torch.as_tensor(idx, device=xyz.device)
    found = row < len(scan)
    row = row.clamp_max(len(scan)-1)
    delta = xyz - scan[row]
    n = F.normalize(normals[row].float(), dim=1)

    # Transform the unoriented PCA normal into the local Gaussian frame.
    w, v = F.normalize(quat, dim=1).split((1, 3), 1)
    cross = 2 * torch.linalg.cross(v, n)
    local = n + torch.linalg.cross(v, cross) - w * cross
    thickness = (sigma * local).norm(dim=1)
    small, mid, large = sigma.sort(1).values.unbind(1)
    alignment = (small / thickness.clamp_min(1e-9)).clamp_max(1.)
    offset = (delta*n).sum(1) / (.01 + thickness.clamp_max(.01))
    plane = (.55 + .45*alignment) * torch.exp(-.5*offset.square())
    # Thin poles and edges can have good returns but no confident PCA normal.
    support = found * torch.exp(-.5 * (delta/.045).square().sum(1))
    support *= torch.where(n.square().sum(1) > .5, plane, .85)

    # Keep both small details and broad surfaces. Suppress large diffuse
    # ellipsoids that would generate very long Delaunay edges.
    footprint = (mid * large).sqrt()
    size = (.6 + .4*footprint/(footprint + .015)) / (1. + (large/.15).square())
    score = alpha.sqrt() * size * _visibility(xyz, views) * (.06 + .94*support)
    return score, (support >= .15) & (alpha >= .01) & (large <= .30)


def _representatives(xyz, score, rows, quota):
    """Cover coarse cells first, then take the strongest remaining finer cells."""
    if len(rows) <= quota:
        return rows
    low = xyz.amin(0).float()
    span = (xyz.amax(0).float() - low).max().item()
    # Three nonnegative coordinates, each at most 21 bits. The size grows
    # with a power of two, so the next pass only needs the previous winners.
    pitch = max(.01, span / (1 << 20))
    for level in range(22):
        cell = ((xyz[rows].float() - low) / pitch).long()
        key = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
        del cell
        bins, inverse = torch.unique(key, return_inverse=True)
        del key
        s = score[rows]
        best = score.new_zeros(len(bins)).scatter_reduce_(0, inverse, s, "amax")
        # Smallest original row breaks ties reproducibly on the same device.
        ranks = torch.where(s == best[inverse], rows, len(xyz))
        winners = rows.new_full((len(bins),), len(xyz)).scatter_reduce_(0, inverse, ranks, "amin")
        del bins, inverse, best, ranks
        if len(winners) <= quota:
            if level == 0 or len(winners) == quota:
                return winners
            # One extra representative per finer cell. Large smooth walls
            # cannot consume all remaining slots just by being densely sampled.
            used = torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
            used[winners] = True
            s[used[rows]] = -1
            extra = rows[s.topk(quota - len(winners), sorted=False).indices]
            return torch.cat((winners, extra))
        rows = winners
        pitch *= 2
    raise ValueError("Cannot bound the pivot sample grid. Check metric coordinates.")


@torch.no_grad()
def select(means, scales, quats, opacity, data, budget, seed=42):
    """Return sorted original indices of up to budget Gaussian pivot owners.

    Inputs are centered metric XYZ, positive scales, WXYZ quaternions and
    opacity probabilities. All geometry remains available to the RGB renderer.
    The nearest-neighbor index lives on CPU and only one score per Gaussian
    and a sparse set of cell winners persist between passes on the GPU.
    """
    count = len(means)
    device = means.device
    if (means.shape != (count, 3) or scales.shape != means.shape or quats.shape != (count, 4)
            or opacity.numel() != count or not count or not isinstance(budget, int) or budget < 1
            or any(x.device != device for x in (scales, quats, opacity))):
        raise ValueError("Expected a positive Gaussian budget and matching Gaussian arrays")
    alpha = opacity.reshape(-1).float()
    if (not torch.isfinite(means).all() or not torch.isfinite(scales).all()
            or not torch.isfinite(quats).all() or (scales <= 0).any()
            or not ((alpha >= 0) & (alpha <= 1)).all()):
        raise ValueError("Expected finite geometry, positive scales and opacity probabilities")
    total = int((alpha > 0).sum())
    if not total:
        raise ValueError("No positive-opacity Gaussians for MILo")
    if total <= budget:
        return (alpha > 0).nonzero().flatten()

    scan, normals = data.scan()
    if (not len(scan) or scan.shape != normals.shape or scan.device != device
            or normals.device != device):
        raise ValueError("Expected a nonempty LiDAR scan and normals on the Gaussian device")
    scan = scan.float().contiguous()
    print(f"Scoring {count:,} Gaussians against {len(scan):,} LiDAR returns", flush=True)
    views = _views(data, scan)
    tree = cKDTree(scan.cpu().numpy())
    score = torch.empty_like(alpha)
    covered = torch.empty_like(alpha, dtype=torch.bool)
    for start in range(0, count, _CHUNK):
        sl = slice(start, start+_CHUNK)
        score[sl], covered[sl] = _score(means[sl].float(), scales[sl].float(), quats[sl].float(),
                                       alpha[sl], scan, normals, tree, views)
    del tree, views
    candidates = covered.nonzero().flatten()
    quota = max(1, 3*budget//4)
    keep = (candidates if len(candidates) <= quota else
            _representatives(means, score, candidates, quota))
    del candidates
    # A weighted draw without replacement fills the remaining slots. The
    # exponential race also works above torch.multinomial's 2**24-row limit.
    if len(keep) < budget:
        generator = torch.Generator(device=device).manual_seed(seed)
        noise = torch.empty_like(score).exponential_(generator=generator)
        rank = score.square() / noise.clamp_min_(1e-30)
        rank[alpha == 0] = -1
        rank[keep] = -1
        rest = rank.topk(budget-len(keep), sorted=False).indices
        keep = torch.cat((keep, rest))
    print(f"Selected {len(keep):,} Gaussian pivot owners, "
          f"{int(covered[keep].sum()):,} with strong scan support", flush=True)
    return keep.sort().values
