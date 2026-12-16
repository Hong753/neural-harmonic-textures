"""Conservative registration of proposed patches to open mesh edges, in metres."""

import numpy as np
from scipy.spatial import cKDTree
import torch


_RADIUS = .012  # maximum endpoint separation, also bounded by edge length


def _rims(faces, n):
    """Keys, oriented endpoints and opposite corner of every one-sided edge."""
    tri = np.concatenate([faces, faces[:, [1, 2, 0]], faces[:, [2, 0, 1]]])
    a, b = tri[:, 0], tri[:, 1]
    keys = np.minimum(a, b) * n + np.maximum(a, b)
    keys, pos, count = np.unique(keys, return_index=True, return_counts=True)
    return keys[count == 1], tri[pos[count == 1]]


def _near_vertices(vertices, query):
    # Shortlist occupied cells on device. A hash collision only adds candidates
    # to the exact Euclidean search. No full-scene vertex tree on the CPU.
    def key(cell):
        x, y, z = cell.unbind(-1)
        return (x * 73856093) ^ (y * 19349663) ^ (z * 83492791)
    axis = torch.arange(-1, 2, device=query.device)
    offsets = torch.cartesian_prod(axis, axis, axis)
    cells = (query / .03).floor().long()
    keys = key(cells[:, None] + offsets).unique()
    nearby = []
    for start in range(0, len(vertices), 524288):
        q = key((vertices[start:start+524288] / .03).floor().long())
        i = torch.searchsorted(keys, q).clamp_max_(len(keys) - 1)
        nearby.append((keys[i] == q).nonzero().flatten() + start)
    return torch.cat(nearby)


def _normal(tri):
    a, b, c = tri.transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    area2 = np.linalg.norm(cross, axis=-1)
    return cross / np.maximum(area2[:, None], 1.e-12), area2


@torch.no_grad()
def stitch(vertices, faces, gv, gf):
    """Map a pair of patch vertices to both ends of a compatible open edge.

    Uncertain seams stay separate. Independent edge pairs prevent pinching
    and ensure that no third face can be attached to a two-sided edge.
    """
    result = np.full(len(gv), -1, np.int64)
    def output():
        return torch.from_numpy(result).to(gv.device)

    if not len(gf) or not len(faces):
        return output()
    patch = gf.cpu().numpy().astype(np.int64, copy=False)
    _, rim = _rims(patch, len(gv))
    q = np.unique(rim[:, :2])
    if not len(q):
        return output()
    points = gv.cpu().numpy()
    ids = _near_vertices(vertices, gv[torch.as_tensor(q, device=gv.device)])
    if not len(ids):
        return output()
    tree = cKDTree(vertices[ids].cpu().numpy())
    dist, near = tree.query(points[q], distance_upper_bound=_RADIUS)
    dest = result.copy()
    ok = np.isfinite(dist)
    dest[q[ok]] = ids.cpu().numpy()[near[ok]]
    a, b = dest[rim[:, :2]].T
    pairs = (a >= 0) & (b >= 0) & (a != b)
    if not pairs.any():
        return output()
    a, b, rim = a[pairs], b[pairs], rim[pairs]
    # Every incident face on any candidate edge contains both endpoints.
    # Restrict edge counting to those faces, regardless of visibility.
    n = len(vertices)
    marked = torch.zeros(n, dtype=torch.bool, device=faces.device)
    marked[torch.as_tensor(np.unique([a, b]), device=faces.device)] = True
    relevant = []
    for rows in faces.split(524288):
        p, q, r = marked[rows].unbind(1)
        relevant.append(rows[(p & q) | (q & r) | (r & p)])
    local = torch.cat(relevant).cpu().numpy().astype(np.int64, copy=False)
    keys, old = _rims(local, n)
    if not len(keys):
        return output()
    request = np.minimum(a, b) * n + np.maximum(a, b)
    pos = np.minimum(np.searchsorted(keys, request), len(keys) - 1)
    found = keys[pos] == request
    if not found.any():
        return output()
    rim = rim[found]
    match = np.stack((a[found], b[found], old[pos[found], 2]), 1)
    old_tri = vertices[torch.as_tensor(match, device=vertices.device)].cpu().numpy()
    new_tri = points[rim]
    normal, _ = _normal(old_tri)
    snapped = new_tri.copy()
    snapped[:, :2] = old_tri[:, :2]
    other, _ = _normal(snapped)
    diff = snapped[:, :2] - new_tri[:, :2]
    error = np.linalg.norm(diff, axis=2).max(1)
    length = np.linalg.norm(snapped[:, 0] - snapped[:, 1], axis=1)
    # Both normals use the same edge order. The third corners must lie on
    # opposite sides. Reject a neighboring parallel sheet even when close.
    valid = ((normal * other).sum(1) < -.9) & (error < .55 * length)
    valid &= np.abs((diff * normal[:, None]).sum(2)).max(1) <= .002
    if not valid.any():
        return output()
    # Keep one ring between distinct snaps. Every changed triangle then
    # belongs to exactly one pair whose motion can be checked atomically.
    links = np.concatenate([patch, patch[:, [1, 2, 0]], patch[:, [2, 0, 1]]])
    links = links[np.argsort(links[:, 0])]
    ptr = np.r_[0, np.bincount(links[:, 0], minlength=len(gv)).cumsum()]
    blocked = np.zeros(len(gv), bool)
    used = set()
    accepted = []
    for j in np.argsort(error, kind='stable'):
        if not valid[j]:
            continue
        u, v = rim[j, :2]
        i, k = match[j, :2]
        if blocked[u] or blocked[v] or i in used or k in used:
            continue
        accepted.append(j)
        used.update((i, k))
        for x in (u, v):
            blocked[links[ptr[x]:ptr[x+1]]] = True
    pair = rim[accepted, :2]
    moved = points.copy()
    moved[pair] = old_tri[accepted, :2]
    before, area0 = _normal(points[patch])
    after, area1 = _normal(moved[patch])
    bad = ((before * after).sum(1) < .9) | (area1 < .25 * area0) | (area1 > 3 * area0)
    unsafe = np.zeros(len(gv), bool)
    unsafe[patch[bad]] = True
    take = ~unsafe[pair].any(1)
    result[pair[take]] = match[accepted, :2][take]
    return output()
