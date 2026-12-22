"""Direct LiDAR supervision inside the live MILo tetrahedral field.

The two sites straddling a laser hit need not form a Delaunay edge. Search
the tetrahedra incident on either site for cells containing the hit. Keep
at most two such cells per pair. A point separated from both incident stars
has no direct loss until another rebuild. The signed samples still contribute
to the surface on their own.
"""

import torch
import torch.nn.functional as F


_CHUNK = 131_072  # Up to four incidences per cell, independent of scene size.
_BATCH = 16_384


@torch.no_grad()
def _coordinates(points, radii, pair):
    """Barycentric weights, inverse edge matrix and support of each LiDAR hit."""
    a, b, c = (points[:, 1:] - points[:, :1]).unbind(1)
    adj = torch.stack((torch.linalg.cross(b, c), torch.linalg.cross(c, a),
                       torch.linalg.cross(a, b)), dim=1)
    det = (a * adj[:, 0]).sum(-1)

    # Require all six edges to be local, even when no surface yet crosses
    # this cell. In particular, avoid teaching a normal across a doorway.
    longest2 = torch.zeros_like(det)
    valid = (radii > 0).all(1)
    for i in range(3):
        for j in range(i + 1, 4):
            d2 = (points[:, i] - points[:, j]).square().sum(-1)
            longest2 = torch.maximum(longest2, d2)
            valid &= d2 <= (radii[:, i] + radii[:, j]).square()
    length = longest2.sqrt()
    valid &= (length <= 2 * pair[:, 7]) & (length > 1.e-6)
    # Scale-independent quality test. Slivers have an unstable field gradient.
    valid &= det.abs() > .002 * longest2 * length
    inverse = adj / torch.where(valid, det, 1.)[:, None, None]
    offset = pair[:, :3] - points[:, 0]
    tail = (inverse * offset[:, None]).sum(-1)
    weights = torch.cat((1. - tail.sum(1, keepdim=True), tail), dim=1)
    valid &= (weights >= -1.e-4).all(1)
    return (valid, torch.where(valid[:, None], weights, 0.),
            torch.where(valid[:, None, None], inverse, 0.))


@torch.no_grad()
def build(model, xyz=None, radii=None):
    """Return int32 [pair ID, cell ID] links after a triangulation rebuild.

    A hit on a shared edge can have many incident cells. Selecting the first
    and last valid cell IDs deterministically bounds the memory and avoids
    weighting dense neighborhoods in proportion to their valence.
    """
    cells, pairs = model.cells, model.lidar_pairs
    if pairs is None or not len(pairs) or not len(cells):
        return cells.new_empty((0, 2), dtype=torch.int32)
    if xyz is None:
        xyz, radii = model.sites()
    start = len(model.field)
    if len(xyz) != start + 2 * len(pairs) or radii is None or len(radii) != len(xyz):
        raise ValueError("Expected Gaussian sites followed by two sites per LiDAR return")
    first = cells.new_full((len(pairs),), len(cells), dtype=torch.int32)
    last = torch.full_like(first, -1)
    for base in range(0, len(cells), _CHUNK):
        block = cells[base:base+_CHUNK]
        rows, slots = (block >= start).nonzero(as_tuple=True)
        if not len(rows):
            continue
        owner = (block[rows, slots].long() - start) // 2
        ids = block[rows]
        valid, _, _ = _coordinates(xyz[ids], radii[ids], pairs[owner])
        index = rows.int() + base
        first.scatter_reduce_(0, owner, torch.where(valid, index, len(cells)), "amin")
        last.scatter_reduce_(0, owner, torch.where(valid, index, -1), "amax")

    def links(index, keep):
        owner = keep.nonzero().flatten().int()
        return torch.stack((owner, index[owner]), dim=1)

    return torch.cat((links(first, last >= 0), links(last, last > first)))


def loss(model, links, step, xyz, sdf, radii):
    """Supervise the zero level and the field's outward normal at laser hits.

    Work on a rotating subset. The original sites can move between rebuilds,
    so recompute containment from the current coordinates. Only signed values
    receive gradients through these terms. Mesh rendering separately trains
    the Gaussian positions, scales and rotations.
    """
    if links is None or not len(links):
        zero = sdf[:0].sum()
        return zero, zero, sdf.new_zeros((), dtype=torch.long)
    stride = (len(links) + _BATCH - 1) // _BATCH
    owner, cell = links[step % stride::stride].unbind(1)
    ids = model.cells[cell]
    pair = model.lidar_pairs[owner]
    valid, bary, inverse = _coordinates(xyz.detach()[ids], radii.detach()[ids], pair)
    values = sdf[ids]
    value = (values * bary).sum(-1)
    count = valid.sum()
    surface = F.smooth_l1_loss(value, torch.zeros_like(value), reduction="sum", beta=.05)

    # For edge matrix E=[p1-p0,p2-p0,p3-p0], grad f = E^{-T}(f[1:]-f[0]).
    # Flat cells have no normal. Gate near-zero gradients in dimensionless
    # units using the distance between the two signed sites as a reference.
    gradient = ((values[:, 1:] - values[:, :1])[:, :, None] * inverse).sum(1)
    scaled = gradient * (2. * pair[:, 6:7])
    directed = valid & (scaled.detach().square().sum(-1) >= .01**2)
    normal = F.normalize(scaled, dim=-1, eps=.01)
    cosine = (normal * pair[:, 3:6]).sum(-1).clamp(-1., 1.)
    angle = ((1. - cosine) * directed).sum() / directed.sum().clamp_min(1)
    return surface / count.clamp_min(1), angle, count
