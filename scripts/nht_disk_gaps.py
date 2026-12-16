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
def propose_gaps(data, index, frame, mesh_z, face_ids, *, max_faces=2048):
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
