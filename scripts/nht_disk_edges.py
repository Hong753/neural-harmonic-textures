"""Conforming midpoint bisection for the surface-repair trainer."""
import torch


def _keys(a, b, n):
    return a.minimum(b) * n + a.maximum(b)


def _measure(tri):
    edges = tri - tri.roll(-1, 1)
    area2 = torch.linalg.cross(edges[:, 0], edges[:, 1]).norm(dim=1)
    lengths = edges.square().sum(-1)
    longest, side = lengths.max(dim=1)
    return side, longest, area2, lengths


def plan(vertices, faces, keep, eligible, error, budget, welded):
    """Select compatible edges. An edge and *all* its incident faces fit or none do.

    Return the affected face IDs, endpoint pairs for the new vertices, the
    local edge slot for each affected face and its index into the midpoint list.
    External boundary vertices reused by a new patch must not leave T-junctions.
    """
    empty = faces.new_empty(0)
    none = empty, faces.new_empty((0, 2)), empty, empty
    if budget <= 0:
        return none
    candidates = eligible.nonzero().flatten()
    if not len(candidates):
        return none
    # Keep the geometry arithmetic sparse even when much of the model needs work.
    limit = min(max(1, len(faces)//100), budget)
    if len(candidates) > 4 * limit:
        candidates = candidates[error[candidates].topk(4 * limit).indices]
    rows = faces[candidates]
    side, longest, area2, _ = _measure(vertices[rows])
    # A 2 cm-grid triangle has area ~2 cm^2. Use edge length, not an area
    # threshold that would prevent subdivision even at the initial resolution.
    valid = (longest > .012**2) & (area2 > .18 * longest)
    corners = torch.arange(2, device=faces.device)
    ends = rows.gather(1, (side[:, None] + corners) % 3)
    if welded is not None:
        seam = keep.new_zeros(len(vertices))
        seam[welded[welded >= 0]] = True
        valid &= ~seam[ends].all(1)
    best = valid.nonzero().flatten()
    if not len(best):
        return none
    score = error[candidates[best]] * area2[best].sqrt()
    ends = ends[best[score.topk(min(limit, len(best))).indices]]
    n = len(vertices)
    keys, inv = _keys(ends[:, 0], ends[:, 1], n).unique(return_inverse=True)
    rank = keys.new_full(keys.shape, len(ends))
    rank.scatter_reduce_(0, inv, torch.arange(len(ends), device=faces.device), "amin")
    # Locate *all* incident faces, including those outside the current view.
    # Only references to a candidate edge survive the chunked scan.
    matches = []
    for start in range(0, len(faces), 524288):
        f = faces[start:start+524288]
        edges = _keys(f, f.roll(-1, 1), n)
        pos = torch.searchsorted(keys, edges).clamp_max_(len(keys) - 1)
        hit = (keys[pos] == edges) & keep[start:start+len(f), None]
        i, j = hit.nonzero(as_tuple=True)
        priority = torch.where(hit, rank[pos], len(ends))
        matches.append((i + start, j, pos[i, j], priority[i, j] == priority.amin(1)[i]))
    ids, side, index, ok = (torch.cat(items) for items in zip(*matches))
    # Do not split a face twice or split a short edge of a skinny neighbor.
    # Defer the lower priority edge as a whole to the next refinement.
    _, max2, area2, lengths = _measure(vertices[faces[ids]])
    ok &= (area2 > .12 * max2) & (lengths.gather(1, side[:, None])[:, 0] >= .25 * max2)
    counts = torch.zeros_like(keys).scatter_add_(0, index, torch.ones_like(index))
    allowed = (counts > 0) & (counts <= 2)
    allowed[index[~ok]] = False
    order = rank.argsort()
    order = order[allowed[order]]
    chosen = order[counts[order].cumsum(0) <= budget]
    if not len(chosen):
        return none
    chosen_id = torch.full_like(keys, -1)
    chosen_id[chosen] = torch.arange(len(chosen), device=faces.device)
    mid = chosen_id[index]
    used = mid >= 0
    return ids[used], ends[rank[chosen]], side[used], mid[used]


def bisect(tri, mid, side):
    """Keep face winding on both children regardless of the parent edge slot."""
    col = torch.arange(3, device=tri.device)
    a, b, c = tri.gather(1, (side[:, None] + col) % 3).unbind(1)
    return torch.stack([a, mid, c, mid, b, c], 1).reshape(-1, 3)


def redistribute(bary, side):
    """Choose the containing child and express the same point in its basis."""
    col = torch.arange(3, device=bary.device)
    a, b, c = bary.gather(1, (side[:, None] + col) % 3).unbind(1)
    right = a < b
    local = torch.stack((torch.where(right, 2*a, a-b), torch.where(right, b-a, 2*b), c), 1)
    return right.long(), local
