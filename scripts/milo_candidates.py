"""Choose extra MILo pivot owners from defects seen in training cameras."""

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from milo_sampling import _representatives
from nht_disk_surface import render_surface
from omega_lidar import _project


_CHUNK = 1_048_576


def _cameras(data, views, seed):
    train = list(data.train)
    if len(set(train)) != len(train) or set(train).intersection(data.val):
        raise ValueError("Training cameras must be unique and separate from validation")
    if not views or views >= len(train):
        return train
    # Shift the sample between rounds, keeping one camera per interval.
    phase = np.random.default_rng(seed).random()
    return [train[int((i + phase) * len(train) / views)] for i in range(views)]


def _evidence(surface, gaussian, scan, scan_normal, layout=None):
    """Score the front surface at each pixel. Depth is camera Z in metres."""
    mesh, normal, face = surface
    depth, alpha = gaussian
    measured = (scan > 0) & scan.isfinite()
    opaque = (alpha >= .85) & (depth > 0) & depth.isfinite()
    hit = (face >= 0) & (mesh > 0) & mesh.isfinite()
    z = torch.where(measured, scan, torch.where(opaque, depth, 0.))
    tolerance = (.012 + .006*z).clamp_max(.05)
    # A sparse scanner can miss the foreground. Do not add pivots to the
    # wall behind an existing triangle or a nearer opaque Gaussian layer.
    visible = (z > 0) & ~(hit & (mesh < z - tolerance))
    visible &= ~(measured & opaque & (depth < z - tolerance))
    z = torch.where(visible, z, 0.)
    missing = ~hit | (mesh > z + .05 + .03*z)
    mismatch = hit & ((mesh - z).abs() > tolerance * .65)
    # The PCA normals are unoriented. Missing normals on thin objects do
    # not invalidate evidence from depth, gaps or the near side of an edge.
    angle = (normal * scan_normal).sum(-1).abs()
    tilted = measured & hit & (scan_normal.square().sum(-1) > .5) & (angle < .87)
    far = F.max_pool2d(z[None], 3, stride=1, padding=1)[0]
    edge = far > z + .04 + .025*z
    score = torch.maximum(4.*missing, torch.maximum(2.*mismatch, 1.*tilted)) + .75*edge
    if layout is not None:
        # Upweight gaps and subtle ripples on measured structural patches.
        # A mask alone never creates a vote at an unobserved depth.
        plane_z, plane_n = layout["depth"], layout["normal"]
        support = (layout["weight"] > 0) & ((z-plane_z).abs() <= tolerance)
        support &= ~((alpha > .35) & (depth > 0) & (depth < plane_z - tolerance))
        support &= ~(hit & (mesh < plane_z - tolerance))
        rough = hit & (((normal*plane_n).sum(-1).abs() < .985)
                       | ((mesh-plane_z).abs() > .01 + .002*z))
        bonus = torch.where(missing, 1.5, rough.float())
        score = score + torch.where(support, bonus*layout["weight"], 0.)
    score = torch.where(visible, score * torch.where(measured, 1., .25), 0.)
    return torch.stack((z, tolerance, score, measured), dim=-1).reshape(-1, 4)


def _vote(xyz, evidence, pose, K, h, w, votes):
    """One vote per candidate per camera. No dynamic index lists per chunk."""
    for start in range(0, len(xyz), _CHUNK):
        sl = slice(start, start + _CHUNK)
        x, y, z = ((xyz[sl] - pose[:3, 3]) @ pose[:3, :3]).unbind(-1)
        u = (K[0, 0]*x + K[0, 1]*y) / z.clamp_min(.001) + K[0, 2]
        v = K[1, 1]*y / z.clamp_min(.001) + K[1, 2]
        inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        px = v.long().clamp_(0, h-1)*w + u.long().clamp_(0, w-1)
        ref, band, weight, measured = evidence[px].unbind(-1)
        offset = (z - ref).abs() / band
        valid = inside & (weight > 0) & (offset < 1.)
        votes[0, sl] += valid
        votes[1, sl] += valid * measured
        votes[2, sl] += torch.where(valid, weight * (1. - .5*offset), 0.)


@torch.no_grad()
def choose(model, data, limit, views, seed, layout=None):
    """Return up to limit additional Gaussian indices. Zero views uses all train poses."""
    if limit < 0 or views < 0:
        raise ValueError("Expected nonnegative limits for growth and training cameras")
    cameras = _cameras(data, views, seed)
    if not limit or len(cameras) < 2 or len(model.selected) == model.count:
        return model.selected[:0]
    means, scales = model.metric()[:2]
    opacity = model.base_opacities.sigmoid().reshape(-1)
    size = scales.amax(-1)
    eligible = (opacity >= .01) & (size <= .30)
    eligible[model.selected] = False
    rows = eligible.nonzero().flatten()
    if not len(rows):
        return rows
    xyz = means[rows]
    quality = (.5 + .5 * opacity[rows].sqrt()) / (1. + (size[rows]/.15).square())
    del means, scales, opacity, size, eligible
    votes = xyz.new_zeros((3, len(rows)))
    points, normals = data.scan()
    vertices, faces = model.mesh()
    raw = model.splats()
    for i in tqdm(cameras, desc="Finding mesh gaps and detail", unit="view"):
        K, pose, h, w = data.camera(i)
        scale = min(1., 800 / max(h, w))
        height, width = max(1, round(h*scale)), max(1, round(w*scale))
        K = K.clone().contiguous()
        K[0] *= width / w
        K[1] *= height / h
        scan, ids = _project(points, K, pose, height, width)
        scan_normal = F.normalize(normals[ids].float() @ pose[:3, :3], dim=-1)
        gs = model.depth(K, pose, width, height, raw)
        surface = render_surface(vertices, faces, K, pose, width, height)
        planes = None if layout is None else layout.targets(i, dict(K=K, c2w=pose, lidar=scan))
        evidence = _evidence(surface, gs, scan, scan_normal, planes)
        _vote(xyz, evidence, pose, K, height, width, votes)
    del raw, vertices, faces

    count, measured, strength = votes
    candidates = (count >= 2).nonzero().flatten()
    limit = min(limit, len(candidates))
    if not limit:
        return rows[:0]
    # Saturate repeated observations to avoid allocating all pivots to a
    # frequently photographed wall. Reserve spatial coverage for scan hits.
    score = quality * strength / (count + 2.)
    supported = candidates[measured[candidates] > 0]
    cover = _representatives(xyz, score, supported, max(1, limit*2//3))
    if len(cover) < limit:
        score[cover] = -1
        best = score[candidates].topk(limit - len(cover), sorted=False).indices
        cover = torch.cat((cover, candidates[best]))
    tqdm.write(f"Mesh growth selected {len(cover):,}/{len(candidates):,} multiview candidates, "
               f"{int((measured[cover] > 0).sum()):,} supported by LiDAR")
    return rows[cover].sort().values
