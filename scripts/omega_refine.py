"""OMeGa refinement of a LiDAR mesh with face-bound NHT disks.

Mesh rounds use normal-gradient ranking and conforming midpoint subdivision.
Splat rounds keep the local parameterization and growth rules of OMeGa. A
surviving LiDAR face keeps at least one disk, including between camera visits.
Only new or reparameterized rows start with zero optimizer moments.
"""

import math

import torch

from nht_disk_refine import _replace, _winner


_CHUNK = 262144


def _measure(vertices, faces, owner, shape, ids):
    """Maximum tangent sigma in metres, in bounded batches."""
    out = vertices.new_empty(len(ids))
    for start in range(0, len(ids), _CHUNK):
        idx = ids[start:start + _CHUNK]
        a, b, c = vertices[faces[owner[idx]]].unbind(1)
        perimeter = (b - a).norm(dim=-1) + (c - b).norm(dim=-1) + (a - c).norm(dim=-1)
        radius = torch.linalg.cross(b - a, c - a).norm(dim=-1) / perimeter.clamp_min(1e-12)
        out[start:start+len(idx)] = radius * (.1 + 1.4 * shape[idx, 2:4].amax(-1).sigmoid())
    return out


def _edges(vertices, faces, score, keep, budget):
    """Find selected edges and *all* their kept incident faces on device.

    A split edge costs exactly one extra face per incident triangle. Charge
    the complete fan before allocating a midpoint, even on the last round.
    """
    empty = faces.new_empty(0)
    none = empty, faces.new_empty((0, 3)), faces.new_empty((0, 2))
    if budget <= 0:
        return none
    k = max(1, math.ceil(.02 * len(faces)))
    values, ids = score.masked_fill(~keep | ~score.isfinite(), 0.).topk(k)
    seed = faces[ids[values > 0]]
    if not len(seed):
        return none
    n = len(vertices)
    other = seed.roll(-1, 1)
    long = (vertices[seed] - vertices[other]).square().sum(-1) > .01**2
    src = (torch.minimum(seed, other) * n + torch.maximum(seed, other))[long]
    if not len(src):
        return none
    keys, inv = torch.unique(src, return_inverse=True)
    rank = keys.new_full(keys.shape, len(src))
    rank.scatter_reduce_(0, inv, torch.arange(len(src), device=faces.device), "amin")

    matches = []
    for start in range(0, len(faces), _CHUNK):
        tri = faces[start:start + _CHUNK]
        end = tri.roll(-1, 1)
        query = torch.minimum(tri, end) * n + torch.maximum(tri, end)
        idx = torch.searchsorted(keys, query).clamp_max_(len(keys)-1)
        i, j = ((keys[idx] == query) & keep[start:start+len(tri), None]).nonzero(as_tuple=True)
        matches.append((i + start, j, idx[i, j]))
    rows, col, index = (torch.cat(v) for v in zip(*matches))
    counts = torch.zeros_like(keys).scatter_add_(0, index, torch.ones_like(index))
    order = rank.argsort()
    order = order[(counts[order] > 0) & (counts[order] <= 2)]
    chosen = order[counts[order].cumsum(0) <= budget]
    if not len(chosen):
        return none
    ids = torch.full_like(keys, -1)
    ids[chosen] = torch.arange(len(chosen), device=faces.device) + n
    mid = ids[index]
    used = mid >= 0
    parent, local = torch.unique_consecutive(rows[used], return_inverse=True)
    mids = faces.new_full((len(parent), 3), -1)
    mids[local, col[used]] = mid[used]
    edge = torch.stack((keys[chosen] // n, keys[chosen] % n), 1)
    return parent, mids, edge


def _children(tri, mids, vertices):
    """Subdivide faces with one, two or three marked edges, preserving winding.

    The first k + 1 rows per parent are valid when k edges were marked.
    Missing edges always have ID -1. All midpoints are shared across seams.
    """
    count = (mids >= 0).sum(1)
    out = tri.new_full((len(tri), 4, 3), -1)
    for k in (1, 2, 3):
        which = (count == k).nonzero().flatten()
        if not len(which):
            continue
        v, m = tri[which], mids[which]
        if k != 3:
            # Rotate so that AB (and BC for the two-edge case) is split.
            start = m.argmax(1) if k == 1 else m.argmin(1) + 1
            slots = (start[:, None] + torch.arange(3, device=tri.device)) % 3
            v, m = v.gather(1, slots), m.gather(1, slots)
        a, b, c = v.unbind(1)
        ab, bc, ca = m.unbind(1)
        if k == 1:
            patch = (a, ab, c, ab, b, c)
        elif k == 2:
            # Keep the shorter diagonal of the remaining quadrilateral.
            first = ((vertices[a]-vertices[bc]).square().sum(1) <=
                     (vertices[ab]-vertices[c]).square().sum(1))
            patch = (ab, b, bc, a, ab, torch.where(first, bc, c),
                     torch.where(first, a, ab), bc, c)
        else:
            patch = (a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca)
        out[which, :k+1] = torch.stack(patch, 1).view(-1, k+1, 3)
    return out


def _sources(model, parent, children, xyz):
    """Nearest retired center per child, restricted to the correct parent sheet."""
    local = parent.new_full((len(model.faces),), -1)
    local[parent] = torch.arange(len(parent), device=parent.device)
    changed = local[model.owner]
    disks = (changed >= 0).nonzero().flatten()
    pid = changed[disks]
    valid = children[:, :, 0] >= 0
    if len(disks) == len(parent):
        # Common case for a high resolution scan.
        dest = torch.empty_like(parent)
        dest[pid] = disks
        return dest[:, None].expand_as(valid)[valid]
    from omega_model import transform
    centers = xyz.new_empty((len(disks), 3))
    for start in range(0, len(disks), _CHUNK):
        idx = disks[start:start+_CHUNK]
        tri = model.vertices[model.faces[model.owner[idx]]]
        centers[start:start+len(idx)] = transform(tri, model.shape[idx])[0]
    nearest = []
    for j in range(4):
        target = xyz[children[:, j].clamp_min(0)].mean(1)
        d2 = (target[pid] - centers).square().sum(1)
        nearest.append(disks[_winner(pid, -d2, len(parent))])
    return torch.stack(nearest, 1)[valid]


def _phases(old_tri, old_shape, phases, tri, shape):
    """Restrict the old affine phase field to the new local disk frame."""
    from omega_model import transform
    p, u, v = transform(old_tri, old_shape)
    q, x, y = transform(tri, shape)
    axes = torch.stack((u, v), 1)
    dual = axes / axes.square().sum(-1, keepdim=True).clamp_min(1e-14)
    offsets = torch.stack((q-p, q-p+x, q-p+y), 1)
    xy = offsets @ dual.transpose(1, 2)
    return phases[:, :1] + xy @ (phases[:, 1:] - phases[:, :1])


def _disks(model, optimizer, retained, sources, owners, new_shape, vertices, faces, transport):
    """Gather one tensor at a time. Avoid two copies of the full phase table."""
    # The saved projected points and their gradients still index the old rows.
    model.screen = None
    source = torch.cat((retained, sources))
    moments = source.clone()
    moments[len(retained):] = -1
    vals = model.phases[source]
    for pos in range(0, transport, _CHUNK):
        end = min(transport, pos + _CHUNK)
        sl = slice(len(retained)+pos, len(retained)+end)
        ids = sources[pos:end]
        vals[sl] = _phases(model.vertices[model.faces[model.owner[ids]]], model.shape[ids],
                           vals[sl], vertices[faces[owners[sl]]], new_shape[pos:end])
    _replace(model, optimizer, "phases", vals, moments)
    _replace(model, optimizer, "opacity", model.opacity[source], moments)
    shape = model.shape[source]
    shape[len(retained):] = new_shape
    _replace(model, optimizer, "shape", shape, moments)
    model.owner = owners


def _splat(model, optimizer, stats, max_faces, max_disks, scene_scale, report):
    owner = model.owner
    nf, nd = len(model.faces), len(owner)
    p = model.opacity.sigmoid().flatten()
    alive = (p >= .05) | (stats["seen"] <= 0)
    if nd == nf:
        alive.fill_(True)
    else:
        alive[_winner(owner, p, nf)] = True
    dead = nd - int(alive.sum())
    grow = alive & (stats["seen"] > 0) & (stats["grad"] > .0002)
    # Keep room to seed children on subsequent mesh rounds.
    reserve = min(max_faces - nf, max_disks // 10)
    free = max(0, max_disks - nd + dead - reserve)
    ids = grow.nonzero().flatten()
    if not free:
        ids = ids[:0]
    elif len(ids) > free:
        ids = ids[stats["grad"][ids].topk(free).indices]
    if not dead and not len(ids):
        return
    large = _measure(model.vertices, model.faces, owner, model.shape, ids) > .01 * scene_scale
    split, clone = ids[large], ids[~large]
    alive[split] = False
    retained = alive.nonzero().flatten()
    sources = torch.cat((split, split, clone))
    shape = model.shape[sources]
    end = 2 * len(split)
    if end:
        uv = shape[:end, :2].sigmoid() + .05 * torch.randn_like(shape[:end, :2])
        shape[:end, :2] = torch.logit(uv, eps=1e-6)
        shape[:end, 2:4] = torch.logit(shape[:end, 2:4].sigmoid() / 1.6, eps=1e-6)
    owners = torch.cat((owner[retained], owner[sources]))
    _disks(model, optimizer, retained, sources, owners, shape, model.vertices, model.faces, end)
    report.update(duplicated_disks=len(clone), split_disks=len(split), pruned_disks=dead)


def _mesh(model, optimizer, stats, max_faces, max_disks, prune_mesh, report):
    nf, nd = len(model.faces), len(model.owner)
    keep = model.faces.new_ones(nf, dtype=torch.bool)
    if prune_mesh:
        maximum = model.opacity.new_zeros(nf)
        maximum.scatter_reduce_(0, model.owner, model.opacity.sigmoid().flatten(), "amax")
        # A missing scanner return is never evidence of free space.
        bad = (stats["conflict"] >= 4) & (stats["support"] == 0) & (maximum < .05)
        if bad.all():
            bad[maximum.argmax()] = False
        keep &= ~bad
    removed = nf - int(keep.sum())
    alive = keep[model.owner]
    free = min(max_faces - nf + removed, max_disks - int(alive.sum()))
    parent, mids, edges = _edges(model.vertices, model.faces, stats["score"], keep, free)
    if not removed and not len(parent):
        return

    def extend(values):
        return torch.cat((values, values[edges].mean(1)), 0) if len(edges) else values

    vertices = extend(model.vertices)
    children = _children(model.faces[parent], mids, vertices)
    sources = _sources(model, parent, children, vertices)
    children = children[children[:, :, 0] >= 0]
    keep[parent] = False
    retained = keep[model.owner].nonzero().flatten()
    unchanged = keep.nonzero().flatten()
    remap = keep.long().cumsum(0) - 1
    owners = torch.cat((remap[model.owner[retained]],
                        torch.arange(len(unchanged), len(unchanged)+len(children), device=parent.device)))
    faces = torch.cat((model.faces[unchanged], children))
    shape = model.shape.new_tensor([math.log(2.), 0., 0., 0., 1., 0.]).expand(len(sources), -1)
    model.invalidate()
    _disks(model, optimizer, retained, sources, owners, shape, vertices, faces, len(sources))
    refs, colors = extend(model.reference), extend(model.colors)
    vertex_src = torch.arange(len(vertices), device=parent.device)
    vertex_src[len(model.vertices):] = -1
    if removed:
        used = faces.new_full((len(vertices),), -1)
        used[faces] = 0
        selected = (used == 0).nonzero().flatten()
        used[selected] = torch.arange(len(selected), device=parent.device)
        faces = used[faces]
        vertices, refs, colors = vertices[selected], refs[selected], colors[selected]
        vertex_src = vertex_src[selected]
    _replace(model, optimizer, "vertices", vertices, vertex_src)
    model.faces, model.reference, model.colors = faces, refs, colors
    report.update(removed_faces=removed, split_faces=len(parent), added_faces=len(children)-len(parent),
                  pruned_disks=nd-len(retained), seeded_disks=len(sources))


@torch.no_grad()
def refine(model, optimizer, stats, *, mesh: bool, max_faces: int, max_disks: int,
           scene_scale: float, prune_mesh: bool):
    """Apply one OMeGa topology edit after an optimizer update.

    Stats are interval means (face score and disk grad) and observation counts
    (face conflict/support and disk seen). Aggregate over the relevant interval
    before calling, then reset the affected accumulators in the caller.
    """
    nf, nd = len(model.faces), len(model.owner)
    if not (0 < nf <= max_faces and nf <= nd <= max_disks and scene_scale > 0.):
        raise ValueError("Invalid OMeGa population or limits")
    report = dict(removed_faces=0, split_faces=0, added_faces=0, duplicated_disks=0,
                  split_disks=0, pruned_disks=0, seeded_disks=0)
    if mesh:
        _mesh(model, optimizer, stats, max_faces, max_disks, prune_mesh, report)
    else:
        _splat(model, optimizer, stats, max_faces, max_disks, scene_scale, report)
    return report
