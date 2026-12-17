"""Differentiable MILo pivot geometry and zero-isosurface extraction.

Positive signed distance is outside. Delaunay connectivity is refreshed on a
slower clock than the crossing edges. Large meshes can stream the crossing cases
instead of caching all edges. All metric quantities use the same frame.
"""
from dataclasses import dataclass
from itertools import combinations, product
import math

import numpy as np
import torch
from torch.nn import functional as F


_CORNERS = tuple(product((-1., 1.), repeat=3))
_PAIRS = tuple(combinations(range(4), 2))
_BLOCK = 1_048_576


def pivots(means, scales, quats, factor=1.):
    """Interleave eight oriented three-sigma box corners and the Gaussian center.

    Scales are activated axis sigmas. Input quaternions have w,x,y,z order.
    The usual compensation for selecting M out of N splats is factor=(N/M)**(1/3).
    Each corner and its center share a radius for filtering unsupported edges.
    """
    m = len(means)
    if (means.shape != (m, 3) or scales.shape != (m, 3) or quats.shape != (m, 4)
            or not 0 < factor < math.inf):
        raise ValueError("Expected Mx3 means/scales, Mx4 quaternions and positive pivot factor")
    w, x, y, z = F.normalize(quats, dim=-1, eps=1e-12).unbind(-1)
    rot = torch.stack((1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
                       2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
                       2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)), -1).view(m, 3, 3)
    extent = scales * (3. * factor)
    offsets = means.new_tensor(_CORNERS) * extent[:, None, :]
    corners = means[:, None] + torch.bmm(offsets, rot.transpose(1, 2))
    xyz = torch.cat((corners, means[:, None]), dim=1).reshape(-1, 3)
    return xyz, extent.amax(1).repeat_interleave(9)


@torch.no_grad()
def triangulate(positions, backend="auto"):
    """Return zero-based int32 tetrahedra. Preserve every original pivot index."""
    if positions.ndim != 2 or positions.size(1) != 3 or not 4 <= len(positions) < 2**31:
        raise ValueError("Need at least four 3D pivots within int32 range")
    if backend not in ("auto", "tetgenpy", "scipy"):
        raise ValueError(f"Unknown Delaunay backend {backend}")
    xyz = positions.detach().cpu().double().contiguous().numpy()
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite pivots before Delaunay triangulation")
    if backend != "scipy":
        try:
            import tetgenpy
        except ImportError:
            if backend == "tetgenpy":
                raise
            backend = "scipy"
        else:
            backend = "tetgenpy"
    print(f"Delaunay ({backend}) on {len(xyz):,} pivots", flush=True)
    if backend == "tetgenpy":
        # Plain, unconstrained Delaunay. No Steiner points. J keeps the input
        # numbering even for duplicate pivots. Copy before native buffers die.
        source = tetgenpy.TetgenIO()
        source.setup_points(xyz)
        mesh = tetgenpy.tetrahedralize("QzJ", source)
        if not np.array_equal(xyz, mesh.points()):
            raise RuntimeError("Delaunay backend changed the Gaussian pivot coordinates or order")
        cells = np.array(mesh.tetrahedra(), dtype=np.int32, order="C", copy=True)
    else:
        from scipy.spatial import Delaunay
        cells = np.ascontiguousarray(Delaunay(xyz).simplices, dtype=np.int32)
    if (not cells.size or cells.ndim != 2 or cells.shape[1] != 4
            or cells.min() < 0 or cells.max() >= len(xyz)):
        raise RuntimeError("Invalid Delaunay tetrahedra")
    return torch.from_numpy(cells).to(positions.device)


def _crossings(bits):
    """Clip a tetrahedron against a sign mask. Produce cyclic triangle/quad edges."""
    a = [i for i in range(4) if (bits >> i) & 1]
    b = [i for i in range(4) if not ((bits >> i) & 1)]
    if not a or not b:
        return (0, 0, 0, 0, 0)
    edges = [_PAIRS.index((min(i, j), max(i, j))) for i in a for j in b]
    # For a quad, split between the middle two edges of the 2x2 product.
    # For a triangle, the repeated final index makes the second triangle empty.
    return (*edges[:3], edges[-1], a[0])


_TABLE = tuple(_crossings(bits) for bits in range(16))


@dataclass(frozen=True)
class _Topology:
    size: int
    cells: torch.Tensor
    edges: torch.Tensor
    cell_edges: torch.Tensor
    cases: torch.Tensor


@torch.no_grad()
def prepare(cells, n):
    """Index shared edges once. Working sorts are bounded by one block or the union.

    A 35M-tetrahedron mesh needs 210M edge references but only about 40M
    distinct edges. Sorting all 210M int64 keys and inverse maps at every
    update would dominate both training time and peak memory.
    """
    if (cells.ndim != 2 or cells.size(1) != 4 or cells.dtype not in (torch.int32, torch.int64)
            or not 0 <= n < 2**31):
        raise ValueError("Expected Tx4 integer tetrahedra and int32-addressable pivot count")
    if len(cells) and (cells.min() < 0 or cells.max() >= n):
        raise ValueError("Tetrahedron index out of range")
    ordered = cells.new_empty(cells.shape, dtype=torch.int32)
    refs = ordered.new_empty((len(cells), 6))
    local_keys = []
    # Canonical vertex order produces a consistent diagonal for the same
    # four vertices, regardless of permutation or winding from the backend.
    for start in range(0, len(cells), _BLOCK):
        sl = slice(start, start + _BLOCK)
        block = cells[sl].int().sort(dim=1).values
        ordered[sl] = block
        keys = cells.new_empty((len(block), 6), dtype=torch.int64)
        for j, (u, v) in enumerate(_PAIRS):
            keys[:, j] = block[:, u].long() * n + block[:, v]
        local, inverse = torch.unique(keys, return_inverse=True)
        refs[sl] = inverse
        del keys, inverse
        local_keys.append(local)
    # Merge sorted key sets in balanced rounds. Re-sorting the accumulated
    # global edge table for every additional block becomes quadratic.
    level = local_keys
    while len(level) > 1:
        merged = [torch.unique(torch.cat((level[i], level[i+1])))
                  for i in range(0, len(level)-1, 2)]
        if len(level) % 2:
            merged.append(level[-1])
        level = merged
    unique = level[0] if level else cells.new_empty(0, dtype=torch.int64)
    if len(unique) >= 2**31:
        raise ValueError("Too many distinct Delaunay edges for int32 topology")
    if len(local_keys) > 1:
        for start, local in zip(range(0, len(cells), _BLOCK), local_keys):
            sl = slice(start, start + _BLOCK)
            remap = torch.searchsorted(unique, local, out_int32=True)
            refs[sl] = remap[refs[sl]]
    del local_keys
    edges = torch.stack(((unique // max(n, 1)).int(), (unique % max(n, 1)).int()), dim=-1)
    return _Topology(n, ordered, edges, refs, cells.new_tensor(_TABLE, dtype=torch.long))


@torch.no_grad()
def _cut_edges(positions, edges, sdf, radii, inside, *, crossings_only=False):
    if crossings_only:
        cut = torch.arange(len(edges), device=edges.device)
        pairs = edges
    else:
        a, b = edges.unbind(-1)
        cut = (inside[a] != inside[b]).nonzero().flatten()
        pairs = edges[cut]
    if radii is not None:
        # Suppress crossings on edges longer than their combined local support.
        supported = cut.new_empty(len(cut), dtype=torch.bool)
        for start in range(0, len(cut), _BLOCK):
            sl = slice(start, start + _BLOCK)
            i, j = pairs[sl].unbind(-1)
            supported[sl] = (positions[i] - positions[j]).square().sum(-1) <= (radii[i] + radii[j]).square()
        keep = supported.nonzero().flatten()
        cut, pairs = cut[keep], pairs[keep]
    refs = edges.new_full((len(edges),), -1)
    rows = torch.arange(len(cut), dtype=torch.int32, device=positions.device)
    # An isosurface through a pivot intersects several edges at exactly the
    # same endpoint. Weld those crossings by pivot ID, preserving topology.
    a, b = pairs.unbind(-1)
    endpoint = torch.where(inside[a], b, a)
    hits = (sdf[endpoint] == 0).nonzero().flatten()
    if len(hits):
        zeros = endpoint[hits].long()
        canonical = edges.new_full((len(positions),), len(cut))
        canonical.scatter_reduce_(0, zeros, rows[hits], "amin")
        rows[hits] = canonical[zeros]
    refs[cut] = rows
    return pairs, refs


@torch.no_grad()
def _orient(indices, anchors, refs, xyz, positions):
    """Form a triangle or split quad, discarding invalid faces and orienting outward."""
    p, q, r, s = refs[indices].unbind(1)
    faces = torch.stack((p, q, r, q, s, r), dim=1).view(-1, 3)
    a, b, c = faces.unbind(1)
    good = (a >= 0) & (b >= 0) & (c >= 0) & (a != b) & (b != c) & (a != c)
    rows = good.nonzero().flatten()
    tri = faces[rows]
    anchor = positions[anchors[rows >> 1]]
    x, y, z = xyz[tri].unbind(1)
    normal = torch.linalg.cross(y-x, z-x)
    # The negative endpoint lies on the interior side of both triangles.
    flip = ((anchor-x)*normal).sum(-1) > 0
    tri = torch.where(flip[:, None], tri.flip(1), tri)
    return tri[normal.square().sum(-1) > 0]


@torch.no_grad()
def _connect(topology, inside, refs, xyz, positions):
    cells = topology.cells
    # Only the sign code and edge indices depend on the discrete topology.
    mask = inside.to(torch.uint8)
    bits = mask[cells[:, 0]]
    for i in (1, 2, 3):
        bits |= mask[cells[:, i]] << i
    active = ((bits != 0) & (bits != 15)).nonzero().flatten()
    parts = []
    for start in range(0, len(active), _BLOCK):
        ids = active[start:start + _BLOCK]
        case = topology.cases[bits[ids].long()]
        indices = topology.cell_edges[ids].gather(1, case[:, :4])
        parts.append(_orient(indices, cells[ids, case[:, 4]], refs, xyz, positions))
    if not parts:
        return cells.new_empty((0, 3))
    return torch.cat(parts)


def extract(positions, cells, sdf, radii=None):
    """March the current signed values on raw cells or a cached prepare() result.

    Returned faces are compact zero-based int64 indices. The discrete case,
    orientation and long-edge decisions are detached. Faces with a crossing
    edge longer than its two endpoint radii combined are removed. Intersection positions
    keep gradients through both signed values and both Gaussian pivot endpoints.
    """
    topo = cells if isinstance(cells, _Topology) else prepare(cells, len(positions))
    if (positions.shape != (topo.size, 3) or sdf.numel() != topo.size
            or (radii is not None and radii.numel() != topo.size)):
        raise ValueError("Positions, distances and radii must describe the same set of pivots")
    sdf = sdf.reshape(-1)
    if radii is not None:
        radii = radii.reshape(-1)
    inside = sdf < 0
    pairs, refs = _cut_edges(positions, topo.edges, sdf, radii, inside)
    xyz = _interpolate(positions, sdf, pairs)
    faces = _connect(topo, inside, refs, xyz, positions)
    return _compact(xyz, faces)


def _interpolate(positions, sdf, pairs):
    a, b = pairs.unbind(1)
    da, db = sdf[a], sdf[b]
    t = da / (da - db)
    return torch.lerp(positions[a], positions[b], t[:, None])


def _compact(xyz, faces):
    with torch.no_grad():
        used = faces.new_zeros(len(xyz), dtype=torch.bool)
        used[faces] = True
        selected = used.nonzero().flatten()
        rank = used.cumsum(dim=0, dtype=torch.int32) - 1
        triangles = rank[faces].long()
    return xyz[selected], triangles


# For each sign case, the two endpoints of each of the four crossing slots
# followed by an interior anchor. Slot 4 repeats slot 3 for a triangular case.
_SLOTS = tuple(tuple(_PAIRS[e][side] for side in (0, 1) for e in case[:4]) + case[4:]
               for case in _TABLE)


def _merge_crossings(blocks, indices):
    """Weld crossing keys across blocks in disjoint sorted ranges.

    Each block contains unique, sorted int64 keys. A regular sample bounds the
    size of a merge sort even when most crossings involve one small region of
    pivot IDs. Search each boundary with side=left, so equal keys from different
    blocks always go to the same range. The resulting vertex order also matches
    the cached path, including its deterministic tie break at exact zeros.
    """
    if len(blocks) == 1:
        return blocks.pop()
    # For k blocks a partition spans k samples plus at most k ties at its
    # left boundary and a partial stride per block. At production sizes this
    # bounds a merge sort by 3*_BLOCK keys even under extreme key skew.
    stride = max(1, _BLOCK // len(blocks))
    sample = torch.cat([block[stride-1::stride] for block in blocks]).sort().values
    cuts = sample[len(blocks)-1::len(blocks)].contiguous()
    ends = torch.stack([torch.searchsorted(block, cuts, out_int32=True)
                        for block in blocks], dim=1).cpu().tolist()
    ends.append([len(block) for block in blocks])
    begin = [0] * len(blocks)
    maps = [[] for _ in blocks]
    ranges = []
    offset = 0
    for end in ends:
        if begin == end:
            continue
        part = torch.cat([block[a:b] for block, a, b in zip(blocks, begin, end) if a < b])
        keys, inverse = torch.unique(part, return_inverse=True)
        ranges.append(keys)
        offsets = inverse.int().add_(offset)
        offset += len(keys)
        pos = 0
        for target, a, b in zip(maps, begin, end):
            if a < b:
                target.append(offsets[pos:pos+b-a])
                pos += b-a
        begin = end
        del part, inverse
    blocks.clear()
    for i, chunks in enumerate(maps):
        sl = slice(i*_BLOCK, (i+1)*_BLOCK)
        indices[sl] = torch.cat(chunks)[indices[sl]]
        chunks.clear()
    return torch.cat(ranges)


@torch.no_grad()
def _stream_crossings(cells, inside):
    """Retain four crossing slots and one anchor per active tetrahedron only."""
    n = len(inside)
    pieces = []
    for start in range(0, len(cells), 8*_BLOCK):
        rows = cells[start:start+8*_BLOCK]
        first = inside[rows[:, 0]]
        active = first != inside[rows[:, 1]]
        for j in (2, 3):
            active |= first != inside[rows[:, j]]
        pieces.append(active.nonzero().flatten().int().add_(start))
    if not pieces:
        return cells.new_empty((0, 2)), cells.new_empty((0, 4)), cells.new_empty(0)
    ids = torch.cat(pieces)
    del pieces, first, active
    indices = ids.new_empty((len(ids), 4))
    anchors = ids.new_empty(len(ids))
    if not len(ids):
        return ids.new_empty((0, 2)), indices, anchors
    if len(ids) >= 2**29:
        raise ValueError("Too many active tetrahedra for 32-bit edge indices")
    blocks = []
    columns = ids.new_tensor(_SLOTS, dtype=torch.long)
    weights = ids.new_tensor([1, 2, 4, 8], dtype=torch.uint8)
    for start in range(0, len(ids), _BLOCK):
        sl = slice(start, start + _BLOCK)
        # Use the same canonical diagonal as prepare() without storing a
        # second copy of the entire sorted tetrahedralization.
        rows = cells[ids[sl]].int().sort(dim=1).values
        codes = (inside[rows] * weights).sum(1)
        slots = rows.gather(1, columns[codes])
        anchors[sl] = slots[:, 8]
        keys = slots[:, :4].long() * n + slots[:, 4:8]
        block, inverse = torch.unique(keys, return_inverse=True)
        indices[sl] = inverse
        blocks.append(block)
        del keys, inverse, slots, rows, codes
    del ids
    keys = _merge_crossings(blocks, indices)
    edges = torch.stack(((keys // n).int(), (keys % n).int()), dim=1)
    return edges, indices, anchors


def extract_streamed(positions, cells, sdf, radii=None):
    """March raw tetrahedra without building the full, persistent edge index.

    Vertex positions, winding, long-edge rejection and derivatives follow
    extract(). This trades per-update sorting of surface crossings for a
    smaller memory footprint. Sorting workspaces are block-sized. Only the raw
    tetrahedra, surface-sized connectivity and point attributes span blocks.
    """
    n = len(positions)
    if (positions.shape != (n, 3) or n >= 2**31 or sdf.numel() != n
            or (radii is not None and radii.numel() != n)):
        raise ValueError("Positions, distances and radii must describe the same set of pivots")
    if (cells.ndim != 2 or cells.shape[1] != 4 or len(cells) >= 2**31
            or cells.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected Tx4 integer tetrahedra within int32 range")
    if len(cells):
        lo, hi = torch.aminmax(cells)
        if lo < 0 or hi >= n:
            raise ValueError("Tetrahedron index out of range")
    sdf = sdf.reshape(-1)
    if radii is not None:
        radii = radii.reshape(-1)
    inside = sdf < 0
    edges, indices, anchors = _stream_crossings(cells, inside)
    pairs, refs = _cut_edges(positions, edges, sdf, radii, inside, crossings_only=True)
    del edges, inside
    xyz = _interpolate(positions, sdf, pairs)
    parts = []
    for start in range(0, len(indices), _BLOCK):
        sl = slice(start, start + _BLOCK)
        parts.append(_orient(indices[sl], anchors[sl], refs, xyz, positions))
    del indices, anchors, refs
    faces = torch.cat(parts) if parts else pairs.new_empty((0, 3))
    del parts
    return _compact(xyz, faces)
