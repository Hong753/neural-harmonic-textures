"""Propose conservative new surface patches in uncovered training pixels."""

import numpy as np
from scipy.ndimage import label
import torch
import torch.nn.functional as F


def _neighbors(data, index, origin, points):
    """Rank training views by overlap with the actual holes and useful parallax."""
    if not hasattr(data, "_gap_cameras"):
        rows = [data.camera(i) for i in data.train]
        K, poses, heights, widths = zip(*rows)
        sizes = origin.new_tensor(list(zip(widths, heights)))
        data._gap_cameras = torch.stack(K), torch.stack(poses), sizes
    K, poses, sizes = data._gap_cameras
    sample = points[::max(1, len(points) // 48)][:48]
    offsets = sample[None] - poses[:, None, :3, 3]
    projected = offsets @ (poses[:, :3, :3] @ K.transpose(1, 2))
    z = projected[..., 2:]
    uv = projected[..., :2]
    overlap = (z[..., 0] > .05) & ((uv >= 0) & (uv < z * sizes[:, None])).all(-1)
    cosine = (F.normalize(offsets, dim=-1) * F.normalize(sample - origin, dim=-1)).sum(-1)
    baseline = (poses[:, :3, 3] - origin).norm(dim=1)
    useful = overlap & (cosine < .9996) & (cosine > .5)
    scores = useful.float().mean(1) / (1. + (baseline - .4).abs())
    scores[baseline < .08] = 0
    vals, ids = scores.topk(min(len(scores), 2))
    return [data.train[j] for j, v in zip(ids.tolist(), vals.tolist())
            if v > 0 and data.train[j] != index]


def _check_view(other, xyz, normal, origin):
    pose = other["c2w"]
    ray = xyz - pose[:3, 3]
    uvz = (ray @ pose[:3, :3]) @ other["K"].T
    z = uvz[..., 2]
    x, y = (uvz[..., :2] / z.clamp_min(.05)[..., None]).floor().long().unbind(-1)
    h, w = other["depth"].shape
    visible = (z > .05) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
    prior, lidar = other["depth"][y, x], other["lidar"][y, x]
    n = other["normal"][y, x] @ pose[:3, :3].T
    cosine = (F.normalize(ray, dim=-1) * F.normalize(xyz - origin, dim=-1)).sum(-1)
    supported = (visible & (cosine < .9996) & (cosine > .5) & (prior > 0)
                 & ((prior - z).abs() < .018 + .015 * z) & ((normal * n).sum(-1) > .85))
    # A nearer observation can occlude our proposal. A farther one is evidence
    # that our proposed vertex would occupy observed free space.
    conflict = visible & ((prior > z + .04 + .03 * z) | (lidar > z + .025 + .02 * z))
    return supported, conflict


def _select_cells(mask, limit):
    """Prioritize large connected holes and reject isolated quads."""
    components, _ = label(mask.cpu().numpy())
    areas = np.bincount(components.ravel())
    areas[0] = 0
    size = areas[components.ravel()]
    cells = np.flatnonzero(size >= 2)
    order = np.argsort(-size[cells], kind="stable")
    return torch.as_tensor(cells[order[:limit]], dtype=torch.long, device=mask.device)


@torch.no_grad()
def propose_gaps(data, index, frame, mesh_z, face_ids, *, max_faces=2048, repair=False):
    """Return new centered XYZ, local triangle indices and initial RGB.

    Keep each patch separate from the existing mesh. A quad must clear every
    current first hit in its footprint. Its corners must be corroborated by
    nearby LiDAR or another training camera, with no free-space conflicts.
    """
    if index not in data.train:
        raise ValueError("Gap insertion requires a training camera")
    empty = (mesh_z.new_empty((0, 3), dtype=torch.float32),
             mesh_z.new_empty((0, 3), dtype=torch.long),
             mesh_z.new_empty((0, 3), dtype=torch.float32))
    z, lidar, K, pose = (frame[k] for k in ("depth", "lidar", "K", "c2w"))
    h, w = z.shape
    if max_faces < 2 or min(h, w) < 3:
        return empty
    if repair:
        return _repair(data, index, frame, mesh_z, face_ids, max_faces // 2, empty)
    valid = (z > .05) & (z < 20.) & torch.isfinite(frame["normal"]).all(-1)
    gap = ((face_ids < 0) & (mesh_z <= 0)) | (mesh_z > z + .05 + .03 * z)
    delta = (z - lidar).abs()
    valid &= gap & ((lidar == 0) | (delta < .025 + .02 * z))
    # A thin object may fall entirely between the sampled grid corners.
    valid[:, :-1] &= z.diff(dim=1).abs() < .012 + .006 * z[:, :-1]
    valid[:-1] &= z.diff(dim=0).abs() < .012 + .006 * z[:-1]
    if not valid.any():
        return empty
    # Aim for 4 cm edges while keeping grid memory bounded for large frames.
    stride_min = max(1, (max(w, h) + 219) // 220)
    sample = z[::stride_min, ::stride_min][valid[::stride_min, ::stride_min]]
    if not sample.numel():
        return empty
    step = round(float(.04 * K[0, 0] / sample.median()))
    step = min(max(stride_min, step), max(1, max(w, h) // 64))
    if step >= min(h, w):
        return empty

    def pool(t):
        return F.max_pool2d(t[None], step + 1, stride=step)[0]

    blocked = (~valid).float()
    cells = pool(blocked) == 0
    # Retry sparse holes at a finer pitch, still bounding the total grid size.
    while step > stride_min and cells.count_nonzero() < 32:
        step = max(stride_min, step // 2)
        cells = pool(blocked) == 0
    cells &= pool(z) + pool(-z) < .12
    if not cells.any():
        return empty
    y, x = torch.meshgrid(torch.arange(0, h, step, device=z.device),
                          torch.arange(0, w, step, device=z.device), indexing="ij")
    pix = torch.stack((x + .5, y + .5, torch.ones_like(x)), -1)
    origin = pose[:3, 3]
    xyz = ((pix @ torch.linalg.inv(K).T) * z[y, x, None]) @ pose[:3, :3].T + origin
    normals = frame["normal"][y, x] @ pose[:3, :3].T
    radius = min(4, step // 2)
    anchor = (lidar > 0) & (delta < .015 + .01 * z)
    support = F.max_pool2d(anchor[None].float(), 2 * radius + 1, step, radius)[0] > 0
    conflict = torch.zeros_like(support)
    for neighbor in _neighbors(data, index, origin, xyz[:-1, :-1][cells]):
        ok, bad = _check_view(data.frame(neighbor), xyz, normals, origin)
        support |= ok
        conflict |= bad
    cells &= F.max_pool2d((~support | conflict)[None].float(), 2, 1)[0] == 0

    # Winding faces the source camera. Disallow stretched or folded triangles
    # and triangles crossing a corner despite similar depths at their vertices.
    ids = torch.arange(x.numel(), device=x.device).view_as(x)
    quads = torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1)
    tri = quads[..., [[0, 1, 2], [0, 2, 3]]]
    a, b, c = xyz.reshape(-1, 3)[tri].unbind(-2)
    n = torch.linalg.cross(b - a, c - a)
    edge2 = torch.stack([(u-v).square().sum(-1) for u, v in ((a, b), (a, c), (b, c))]).amax(0)
    cells &= ((edge2 < .18**2) & (n.norm(dim=-1) > .08 * edge2)).all(-1)
    alignment = (normals.reshape(-1, 3)[tri] * F.normalize(n, dim=-1)[..., None, :]).sum(-1)
    cells &= (alignment > .80).all(dim=(-1, -2))
    keep = _select_cells(cells, max_faces // 2)
    if not keep.numel():
        return empty
    used, faces = torch.unique(tri.reshape(-1, 2, 3)[keep].reshape(-1, 3), return_inverse=True)
    rgb = frame["rgb"][y.reshape(-1)[used], x.reshape(-1)[used]]
    return xyz.reshape(-1, 3)[used].float(), faces, rgb.float()


@torch.no_grad()
def repair_depth(frame):
    """Evaluate each sampled local plane at the destination pixel center.

    Nearest Z forms frontoparallel steps on sloping surfaces. The same
    nearest sample still owns this pixel, including its mask and normal.
    Never interpolate across masks, depth breaks, or missing observations.
    """
    z = frame["depth"]
    h, w = z.shape
    sh, sw = frame.get("prior_hw", (h, w))
    if (h, w) == (sh, sw) or h < sh or w < sw:
        return z
    K = frame["K"]
    nx, ny, nz = frame["normal"].unbind(-1)

    def centers(src, dst):
        # Match the original nearest-exact sampling even at half-pixel ties.
        p = (torch.arange(src, device=z.device, dtype=z.dtype) + .5) * (dst / src)
        nearest = F.interpolate(p[None, None], size=dst, mode="nearest-exact")[0, 0]
        return nearest, torch.arange(dst, device=z.device, dtype=z.dtype) + .5

    sx, x = centers(sw, w)
    sy, y = centers(sh, h)

    def dot(u, v):
        ry = (v[:, None] - K[1, 2]) / K[1, 1]
        rx = (u - K[0, 2] - K[0, 1] * ry) / K[0, 0]
        return nx * rx + ny * ry + nz

    src, dst = dot(sx, sy), dot(x, y)
    valid = (z > .05) & (z < 20.) & (src * dst > 0) & (dst.abs() > .07)
    valid &= nx.square() + ny.square() + nz.square() > .5
    candidate = z * src / torch.where(valid, dst, 1.)
    valid &= (candidate - z).abs() <= (.02 * z).clamp_max(.06)
    valid &= (candidate > .05) & (candidate < 20.)
    # Do not let extrapolation move a sample away from an agreeing return.
    if "lidar" in frame:
        scan = frame["lidar"]
        valid &= (scan <= 0) | ((candidate - scan).abs() <= (z - scan).abs() + .01)
    return torch.where(valid, candidate, z)


def _proposal_depth(frame):
    """Recover missing prediction pixels only inside coherent scan neighborhoods."""
    prior, scan, normals = frame["depth"], frame["lidar"], frame["normal"]
    predicted = ((prior > .05) & (prior < 20.) & torch.isfinite(normals).all(-1)
                 & (normals.square().sum(-1) > .5))
    measured = (scan > .05) & (scan < 20.)
    actual = torch.where(measured, scan, 0.)

    # Require returns in *each* of the four off-center 2x2 quadrants of a 5x5
    # window. This excludes isolated points, lines and unsupported extrapolation.
    hit = F.max_pool2d(F.pad(measured[None].float(), (2, 2, 2, 2)), 2, 1)[0] > 0
    inside = hit[3:, 3:] & hit[3:, :-3] & hit[:-3, 3:] & hit[:-3, :-3]
    hi = F.max_pool2d(actual[None], 5, 1, 2)[0]
    lo = -F.max_pool2d(torch.where(measured, -scan, -torch.inf)[None], 5, 1, 2)[0]
    inside &= hi - lo < .012 + .008 * lo
    total = F.avg_pool2d(actual[None], 5, 1, 2)[0]
    count = F.avg_pool2d(measured[None].float(), 5, 1, 2)[0]
    recovered = torch.where(measured, actual, total / count.clamp_min(.04))
    z = torch.where(predicted, prior, torch.where(inside, recovered, 0.))

    # A nearby return can support a prediction only on the same depth layer.
    # Do not borrow a background measurement across a depth discontinuity.
    agree = (actual - z).abs()
    anchor = measured & (agree < .015 + .01 * z)
    close = F.max_pool2d(torch.where(anchor, actual, 0.)[None], 3, 1, 1)[0]
    support = anchor | (~predicted & inside) | ((close > 0) & ((z - close).abs() < .015 + .01 * z))
    valid = (z > .05) & (~measured | (agree < .025 + .02 * z))
    return z, valid, predicted, support


def _patch_candidates(valid, z, foreground, stride, budget):
    """Return nonoverlapping quads as flat image indices, coarse interiors first.

    A 1-pixel leaf spans a 2x2 pixel footprint. All pixels under a larger
    candidate must be eligible, including pixels between its corners.
    """
    limit = max(128, 4 * budget)
    w = valid.shape[1]
    low = -F.max_pool2d(-z[None], 2, 1)[0]
    high = F.max_pool2d(z[None], 2, 1)[0]
    leaves = (F.max_pool2d((~valid)[None].float(), 2, 1)[0] == 0)
    leaves &= high - low < .012 + .006 * low
    corners = torch.tensor([0, w, w + 1, 1], device=z.device)
    blocks = []
    while stride:
        if stride == 1:
            adjacent = torch.zeros_like(leaves)
            adjacent[1:] |= leaves[:-1]
            adjacent[:-1] |= leaves[1:]
            adjacent[:, 1:] |= leaves[:, :-1]
            adjacent[:, :-1] |= leaves[:, 1:]
            cells = leaves & adjacent
        else:
            cells = F.max_pool2d((~leaves)[None].float(), stride, stride)[0] == 0
            cells &= (F.max_pool2d(high[None], stride, stride)[0]
                      + F.max_pool2d(-low[None], stride, stride)[0]) < .12
            # Descend only into partial cells and uncovered border strips.
            ny, nx = cells.shape
            leaves[:ny*stride, :nx*stride].view(ny, stride, nx, stride).masked_fill_(
                cells[:, None, :, None], False)
        # Rank spatially coherent patches on-device. Bound the amount of
        # geometry backprojected and checked in neighboring cameras.
        y, x = cells.nonzero(as_tuple=True)
        if len(x):
            density = F.avg_pool2d(cells[None].float(), 8, 8, ceil_mode=True, divisor_override=1)[0]
            tile = (y // 8) * density.shape[1] + x // 8
            score = density.flatten()[tile]
            order = torch.argsort(score, descending=True, stable=True)
            front = foreground[y[order] * stride, x[order] * stride]
            # Reserve space for a missing foreground layer even if blank areas
            # of the image have more contiguous candidate cells.
            for group in (order[front], order[~front]):
                if len(group):
                    ids = group[:limit]
                    blocks.append(((y[ids] * w + x[ids])[:, None] + corners) * stride)
        stride //= 2
    if not blocks:
        return corners.new_empty((0, 4))
    # Reserve capacity for narrow structures even when large holes are present.
    quota = max(1, budget // len(blocks))
    return torch.cat([b[:quota] for b in blocks] + [b[quota:] for b in blocks])[:limit]


def _repair(data, index, frame, mesh_z, face_ids, budget, empty):
    frame = dict(frame, depth=repair_depth(frame))
    z, valid, predicted, anchored = _proposal_depth(frame)
    h, w = z.shape
    K, pose = frame["K"], frame["c2w"]
    foreground = mesh_z > z + .05 + .03 * z
    valid &= ((face_ids < 0) & (mesh_z <= 0)) | foreground
    if not valid.any():
        return empty
    # Approximate 2 cm spacing in broad gaps and recurse to one pixel on
    # narrow silhouettes. Do not miss a hole between the coarse sample sites.
    sample = z[::4, ::4][valid[::4, ::4]]
    target = float(.02 * K[0, 0] / sample.median()) if sample.numel() else 2.
    stride = 1
    while stride < 16 and stride*2 < min(h, w) and target >= 1.5 * stride:
        stride *= 2
    cells = _patch_candidates(valid, z, foreground, stride, budget)
    if not len(cells):
        return empty
    used, local = torch.unique(cells, return_inverse=True)
    y, x = used // w, used % w
    pix = torch.stack((x + .5, y + .5, torch.ones_like(x)), -1)
    origin = pose[:3, 3]
    xyz = ((pix @ torch.linalg.inv(K).T) * z[y, x, None]) @ pose[:3, :3].T + origin
    has_normal = predicted[y, x]
    n = torch.where(has_normal[:, None], frame["normal"][y, x], 0.) @ pose[:3, :3].T
    support = anchored[y, x]
    conflict = torch.zeros_like(support)
    for neighbor in _neighbors(data, index, origin, xyz):
        other = data.frame(neighbor)
        ok, bad = _check_view(dict(other, depth=repair_depth(other)), xyz, n, origin)
        del other
        support |= ok
        conflict |= bad

    tri = local[:, [[0, 1, 2], [0, 2, 3]]]
    good = (support & ~conflict)[local].all(-1)
    a, b, c = xyz[tri].unbind(-2)
    cross = torch.linalg.cross(b-a, c-a)
    norm = F.normalize(cross, dim=-1)
    edge2 = torch.stack([(u-v).square().sum(-1) for u, v in ((a, b), (a, c), (b, c))]).amax(0)
    good &= ((edge2 < .18**2) & (cross.norm(dim=-1) > .08 * edge2)).all(-1)
    # Require smooth, camera-facing geometry even for LiDAR-only corners,
    # where the predicted normal cannot provide the usual alignment check.
    good &= ((norm[:, 0] * norm[:, 1]).sum(-1) > .8)
    good &= ((norm * F.normalize(origin - a, dim=-1)).sum(-1) > .1).all(-1)
    agreement = (n[tri] * norm[..., None, :]).sum(-1)
    good &= ((agreement > .80) | ~has_normal[tri]).all(dim=(-1, -2))
    keep = good.nonzero().flatten()[:budget]
    if not len(keep):
        return empty
    chosen, faces = torch.unique(tri[keep].reshape(-1, 3), return_inverse=True)
    return xyz[chosen].float(), faces, frame["rgb"][y[chosen], x[chosen]].float()
