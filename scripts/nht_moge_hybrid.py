"""Complete visible scan depths using multiview MoGe-3 Z and surface normals."""

import math

import torch
from torch.nn import functional as F

from nht_moge_fusion import camera_rays, dot


# Screened log-depth solve on the image grid. Measured samples are fixed.
ITERATIONS = 32
DATA_WEIGHT = .04
ANCHOR_EDGE_WEIGHT = 8.


def _supported(scan, voxel):
    """At least two *other* returns on the same depth layer in a 5x5 neighborhood."""
    h, w = scan.shape
    padded = F.pad(scan, (2, 2, 2, 2))
    tolerance = (.015 * scan).clamp_min(1.5 * voxel)
    votes = torch.zeros_like(scan, dtype=torch.int16)
    for y in range(5):
        for x in range(5):
            if (x, y) != (2, 2):
                other = padded[y:y+h, x:x+w]
                votes += (other > 0) & ((other - scan).abs() <= tolerance)
    return (votes >= 2) & (scan > 0)


def _behind_crack(scan, coherent, voxel):
    """A return through a narrow crack in a closer scan layer is unreliable."""
    front = torch.where(coherent, scan, torch.inf)
    # Opposite sides must agree. A one-sided edge may be a real silhouette.
    across = torch.zeros_like(coherent)
    for axis, padding in ((0, (0, 0, 2, 2)), (1, (2, 2, 0, 0))):
        window = F.pad(front, padding, value=torch.inf).unfold(axis, 5, 1)
        a = torch.minimum(window[..., 0], window[..., 1])
        b = torch.minimum(window[..., 3], window[..., 4])
        level = torch.minimum(a, b)
        across |= ((torch.maximum(a, b) <= level + (.025 * level).clamp_min(2 * voxel))
                   & (scan > level + (.08 * level).clamp_min(3 * voxel)))
    return across


def _slope(n, r0, r1):
    # A common tangent plane imposes z1 / z0 = (n.r0) / (n.r1).
    a, b = dot(n, r0), dot(n, r1)
    safe = ((a * b > 0) & (a.square() >= .12**2 * dot(r0, r0))
            & (b.square() >= .12**2 * dot(r1, r1)))
    slope = torch.log(a.abs().clamp_min(1.e-6)) - torch.log(b.abs().clamp_min(1.e-6))
    return slope, safe


def _complete(view, z, prior, fixed, active, voxel, normal_degrees):
    """Approximately minimize a screened normal-integration energy in log camera-Z.

    For each undirected edge p -> q, penalize (x_q - x_p - g_pq)^2,
    with g_pq from both predicted tangent planes. Measured pixels use
    Dirichlet conditions. Give a tangent passing through a measured
    location higher weight than a tangent between two predictions.
    """
    rays = camera_rays(view.K, *z.shape, z.device)
    n = view.normal
    min_cosine = math.cos(math.radians(normal_degrees))
    m = prior.clamp_min(1.e-6).log()
    rhs = DATA_WEIGHT * m
    diagonal = torch.full_like(z, DATA_WEIGHT)
    weights = []
    for axis in (0, 1):
        a, b = [slice(None)] * 2, [slice(None)] * 2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        g0, ok0 = _slope(n[a], rays[a], rays[b])
        g1, ok1 = _slope(n[b], rays[a], rays[b])
        g = .5 * (g0 + g1)
        cosine = dot(n[a], n[b]).abs().clamp_max(1.)
        # Test *predicted* depth differences after accounting for surface
        # slant. An anchor correction must be able to propagate into a gap.
        error = (m[b] - m[a] - g).abs()
        tolerance = (voxel / torch.minimum(prior[a], prior[b]).clamp_min(1.e-6)).clamp(.015, .04)
        connect = (active[a] & active[b] & ok0 & ok1 & (cosine >= min_cosine)
                   & (error <= tolerance) & ((g0 - g1).abs() <= .02))
        weight = torch.where(connect, cosine.square() / (1 + (error / tolerance).square()), 0.)
        weight *= torch.where(fixed[a] ^ fixed[b], ANCHOR_EDGE_WEIGHT, 1.)
        rhs[a] -= weight * g
        rhs[b] += weight * g
        diagonal[a] += weight
        diagonal[b] += weight
        weights.append(weight)
    vertical, horizontal = weights
    x = z.clamp_min(1.e-6).log()
    update = active & ~fixed
    for _ in range(ITERATIONS):
        num = rhs.clone()
        num[:-1].addcmul_(vertical, x[1:])
        num[1:].addcmul_(vertical, x[:-1])
        num[:, :-1].addcmul_(horizontal, x[:, 1:])
        num[:, 1:].addcmul_(horizontal, x[:, :-1])
        x = torch.where(update, num / diagonal, x)
    # Never move a measurement. Bound the displacement of inferred samples
    # so a bad normal cannot create a new layer far from its verified depth.
    band = (.08 * prior).clamp_min(2 * voxel)
    corrected = torch.maximum(prior - band, torch.minimum(prior + band, x.exp()))
    return torch.where(update, corrected, z)


@torch.no_grad()
def hybrid_depth(view, confirmed, scan, voxel, far, *, normal_degrees=30., return_anchors=False):
    """Produce a single camera-Z observation per pixel for TSDF integration.

    The projected aggregate scan has no original scanner visibility. Use
    spatial support and the nearer surface in the other cameras to guard
    against see-through returns. A bad single foreground hit can veto a
    fill but cannot independently introduce a new surface.
    """
    scan = torch.as_tensor(scan, device=view.z.device, dtype=view.z.dtype)
    prior = torch.as_tensor(confirmed, device=scan.device, dtype=scan.dtype)
    measured = torch.isfinite(scan) & (scan > 0) & (scan < far)
    verified = torch.isfinite(prior) & (prior > 0) & (prior < far)
    scan = torch.where(measured, scan, 0.)
    prior = torch.where(verified, prior, 0.)
    coherent = _supported(scan, voxel)
    band = (.02 * prior).clamp_min(1.5 * voxel)
    matched = verified & ((scan - prior).abs() <= band)
    # Reject a wall seen through sparse samples of a nearer object. Avoid
    # using a small prediction bias to discard a coherent scan surface.
    separation = (.08 * prior).clamp_min(3 * voxel)
    through_gap = _behind_crack(scan, coherent, voxel)
    hidden = measured & ((verified & (scan > prior + separation)) | through_gap)
    anchors = measured & (coherent | matched) & ~hidden
    # A coherent foreground in the immediate neighborhood blocks a deeper
    # *inferred* surface, including through small holes in the projected scan.
    front = torch.where(anchors & coherent, scan, torch.inf)
    front = -F.max_pool2d(-front[None, None], 5, stride=1, padding=2)[0, 0]
    blocked = verified & ~anchors & (((scan + band < prior) & measured) | (front + separation < prior))
    fill = verified & ~anchors & ~blocked
    z = torch.where(anchors, scan, torch.where(fill, prior, 0.))
    # Only attach compatible scan samples to the normal graph. Scan-only
    # regions, even if entirely missing MoGe support, still enter the TSDF.
    reference = torch.where(verified, prior, view.z)
    attach = anchors & (reference > 0) & ((scan - reference).abs() <= (.08 * reference).clamp_min(3 * voxel))
    out = _complete(view, z, reference, anchors, attach | fill, voxel, normal_degrees)
    used = torch.isfinite(out) & (out > 0) & (out < far)
    out = torch.where(used, out, 0.)
    values = torch.stack([v.sum() for v in
                          (measured, anchors, anchors & ~verified, hidden, blocked,
                           fill & used, fill & used & ((out - prior).abs() > .001), used)])
    keys = ("projected_lidar", "lidar_anchors", "lidar_without_moge_support", "lidar_behind_foreground",
            "blocked_fills", "moge_fills", "fills_adjusted_over_1mm", "integrated")
    result = out.cpu().numpy(), dict(zip(keys, values.cpu().tolist()))
    if return_anchors:
        return (*result, anchors.cpu().numpy())
    return result
