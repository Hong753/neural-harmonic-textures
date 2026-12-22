"""Carry verified, camera-facing layout planes into MILo's irregular field.

Once ordinary pruning ends, new Gaussian rows are append-only. Store only the
metric hit and normal for that suffix, never an anchor per original scan point.
"""

import torch

from milo_sampling import _representatives


@torch.no_grad()
def register(model, rows, planes):
    """Register a newly appended batch, or the complete suffix on restore."""
    n = len(rows)
    start = model.count - n
    prev = getattr(model, "plane_anchors", None)
    if (rows.ndim != 1 or rows.dtype != torch.long or rows.device != model.base_means.device
            or start < 0 or not torch.equal(rows, torch.arange(start, model.count, device=rows.device))
            or (hasattr(model, "_plane_start") and start - len(prev) != model._plane_start)):
        raise ValueError("Expected the contiguous suffix of spawned Gaussian rows")
    if (planes.shape != (n, 6) or planes.device != rows.device or planes.dtype != torch.float32
            or not planes.isfinite().all() or ((planes[:, 3:].norm(dim=1)-1.).abs() > 1.e-3).any()):
        raise ValueError("Plane anchors need metric positions and signed unit normals")
    if prev is None:
        model.plane_anchors = planes.detach().clone()
    elif n:
        model.plane_anchors = torch.cat((prev, planes))
    model._plane_start = model.count - len(model.plane_anchors)


def _near(xyz, anchor):
    # Both a normal offset and a lateral slide can leave a verified patch.
    delta = xyz - anchor[:, :3]
    return (delta.norm(dim=1) <= .05) & ((delta * anchor[:, 3:]).sum(1).abs() <= .012)


@torch.no_grad()
def site_factors(model, rows, factor):
    """Keep boxes around sparse plane births within the local SDF support.

    The usual global N/M compensation is appropriate for subsampled scan
    Gaussians. The new tangent disks already scale with pixel footprint.
    A distant floor disk can otherwise exceed the local fill radius at birth.
    """
    out = model.base_means.new_full((len(rows), 1), factor)
    birth = rows >= model.count - len(model.plane_anchors)
    sigma = model.base_scales[rows[birth]].amax(1).exp() / model.unit
    out[birth, 0] = (.09 / (3 * sigma.clamp_min(1.e-6))).clamp_max(factor)
    return out


@torch.no_grad()
def prioritize(model, rows, limit, initial=False):
    """Reserve some owners for holes invisible to conventional depth voting."""
    anchors = getattr(model, "plane_anchors", None)
    if anchors is None or not len(anchors) or limit <= 0:
        return rows[:max(0, limit)]
    start = model.count - len(anchors)
    xyz = ((model.base_means[start:] - model.shift) @ model.rotation) / model.unit
    alpha = model.base_opacities[start:].reshape(-1).sigmoid()
    size = model.base_scales[start:].amax(1).exp() / model.unit
    valid = _near(xyz, anchors) & (alpha >= .03) & (size <= .06)
    if not initial:
        used = model.selected
        valid[used[used >= start] - start] = False
    quota = max(1, limit // (5 if initial else 3))
    ids = _representatives(anchors[:, :3], alpha, valid.nonzero().flatten(), quota)
    if not len(ids):
        return rows[:limit]
    # select() and choose() return sorted, unique, previously unused indices.
    # Thin these uniformly across the scan rather than dropping its last rows.
    taken = torch.zeros(len(anchors), dtype=torch.bool, device=rows.device)
    taken[ids] = True
    others = rows[(rows < start) | ~taken[(rows-start).clamp_min(0)]]
    left = limit - len(ids)
    if not left:
        return (ids+start).sort().values
    if len(others) > left:
        pos = torch.arange(left, device=rows.device)
        others = others[((2*pos+1)*len(others)) // (2*left)]
    return torch.cat((others, ids+start)).sort().values


@torch.no_grad()
def supplement(model, data, rows, sites, target, weight):
    """Initialize only unobserved sites of small, locally supported boxes.

    Called after LiDAR and rendered-depth fusion, with the corresponding
    Gaussian indices in box order. Positive field values are on the camera
    side. A contradictory depth anywhere in the box vetoes the entire fill.
    """
    anchors = getattr(model, "plane_anchors", None)
    if anchors is None or not len(anchors):
        return target, weight
    start = model.count - len(anchors)
    xyz, radii = sites
    boxes = xyz.view(len(rows), 9, 3)
    radius = radii.view(len(rows), 9)
    values, conf = target.view(len(rows), 9), weight.view(len(rows), 9)
    # Use the same metric truncation band as milo_fusion.fuse.
    base = min(.05, max(.02, .002 * float(data.scene_scale)))
    candidates = (rows >= start).nonzero().flatten()
    for idx in candidates.split(65536):
        ref = anchors[rows[idx] - start]
        points, r = boxes[idx], radius[idx]
        ok = _near(points[:, -1], ref) & (r.amax(1) <= .10)
        distance = ((points - ref[:, None, :3]) * ref[:, None, 3:]).sum(2)
        signed = (distance / r.clamp(min=base, max=.08)).clamp(-1., 1.)
        ok &= (signed.amin(1) < 0.) & (signed.amax(1) > 0.)
        measured, w = values[idx], conf[idx]
        # Unknown pivots are initialized to -1 with zero confidence. Zero
        # confidence alone may indicate disagreement across observations.
        unknown = (w == 0.) & (measured == -1.)
        opposed = (signed * measured < 0.) & (measured.abs() > .20)
        conflict = opposed | ((measured - signed).abs() > .50)
        ok &= ~(~unknown & conflict).any(1)
        fill = unknown & ok[:, None]
        # Below the confidence of even one depth sample from the renderer.
        values[idx] = torch.where(fill, signed, measured)
        conf[idx] = torch.where(fill, .10, w)
    return target, weight
