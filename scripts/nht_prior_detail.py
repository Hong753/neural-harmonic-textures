"""Unfused, high-resolution WorldMirror and LiDAR samples in a local sphere."""

import base64

import numpy as np
import torch

from nht_prior_cloud import MAX_POINTS, POINT, _sample


MAX_VIEWS = 24
MAX_SCAN = 100_000


def _validate(preview, index, indices, center, radius):
    ready = set(preview.status.get("available", ()))
    if (type(index) is not int or index not in ready or not isinstance(indices, list)
            or not 1 <= len(indices) <= MAX_VIEWS
            or any(type(i) is not int or i not in ready for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("Select one to 24 unique, available training cameras")
    if (not isinstance(center, list) or len(center) != 3
            or any(type(c) not in (int, float) or not abs(c) < 1.e6 for c in center)
            or type(radius) not in (int, float) or not .1 <= radius <= 5.):
        raise ValueError("Expected a finite camera-frame center and a radius of 0.1 to 5 metres")


def _balance(parts, rng):
    """Distribute spare capacity from sparse views to dense ones, keeping each view distinct."""
    remaining = MAX_POINTS
    for rank, i in enumerate(sorted(range(len(parts)), key=lambda i: len(parts[i]))):
        quota = remaining // (len(parts) - rank)
        if len(parts[i]) > quota:
            # A uniform subset of an earlier uniform subset stays uniform.
            # Quotas never increase when more views arrive, so we can bound
            # memory while reading just one full-resolution map at a time.
            parts[i] = parts[i][rng.choice(len(parts[i]), quota, replace=False)]
        remaining -= len(parts[i])


@torch.no_grad()
def _lidar(points, ref, center, radius):
    if points is None or not len(points):
        return None
    # The loaded scan and c2w poses both use the same centered world frame.
    world = points.new_tensor(ref[:3, :3] @ center + ref[:3, 3])
    keep = torch.empty(len(points), device=points.device, dtype=torch.bool)
    for start in range(0, len(points), 1_000_000):
        sl = slice(start, start + 1_000_000)
        keep[sl] = (points[sl] - world).square_().sum(1) <= radius * radius
    ids = keep.nonzero().flatten()
    if len(ids) == 0:
        return None
    if len(ids) > MAX_SCAN:
        pos = torch.arange(MAX_SCAN, device=ids.device)
        ids = ids[((2*pos + 1) * len(ids)) // (2*MAX_SCAN)]
    scan = np.zeros(len(ids), dtype=POINT)
    scan["xyz"] = (points[ids].cpu().numpy() - ref[:3, 3]) @ ref[:3, :3]
    scan["confidence"] = 255
    scan["rgb"] = [255, 143, 41]
    return base64.b64encode(scan.tobytes()).decode("ascii")


def detail(preview, index, indices, center, radius):
    """Inspect saved maps in a sphere specified in the reference OpenCV frame."""
    _validate(preview, index, indices, center, radius)
    center = np.asarray(center, dtype=np.float64)
    ref = np.asarray(preview.cams[preview.ids[index]]["c2w"], dtype=np.float64)
    rng = np.random.default_rng(37)
    views, parts = [], []
    for pos, i in enumerate(indices):
        cam = preview.cams[preview.ids[i]]
        ordinal = 0 if i == index else pos + 1
        # The square of the longest side guarantees a stride of one. Crop
        # before any thinning so a thin structure is present at full density
        # even when it falls between overview sample rays.
        raw, meta = _sample(cam, ref, preview.side, preview.side**2, ordinal)
        delta = raw["xyz"] - center
        inside = np.einsum("ij,ij->i", delta, delta) <= radius * radius
        parts.append(raw[inside])
        views.append(dict(**meta, index=i, ordinal=ordinal, available=len(parts[-1])))
        del raw, delta, inside
        if sum(map(len, parts)) > MAX_POINTS:
            _balance(parts, rng)
    offset = 0
    for meta, part in zip(views, parts):
        meta.update(start=offset, count=len(part))
        offset += len(part)
    payload = base64.b64encode(b"".join(p.tobytes() for p in parts)).decode("ascii")
    scan = _lidar(getattr(preview, "points", None), ref, center, radius)
    return dict(points=payload, views=views, pending=0, scan=scan)
