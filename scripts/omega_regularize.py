"""OMeGa mesh constraints with sampled one-rings and shared-edge hinges.

Rebuild MeshTerms when the triangle indices change. Only integer topology is
cached. All positions and normals participating in the loss are differentiable.
"""

import torch


@torch.no_grad()
def _edges(faces, n_vertices):
    """Group each undirected edge with the corners on its opposite sides."""
    # The flat index of a key is the flat index of the opposite corner in
    # faces. Construct keys in chunks to avoid three full copies of the mesh.
    keys = torch.empty_like(faces, dtype=torch.int64, memory_format=torch.contiguous_format)
    for start in range(0, len(faces), 524288):
        block = faces[start:start + 524288].long()
        for j in range(3):
            u, v = block[:, (j + 1) % 3], block[:, (j + 2) % 3]
            keys[start:start + len(block), j] = u.minimum(v) * n_vertices + u.maximum(v)
    keys, order = keys.flatten().sort()
    unique, counts = torch.unique_consecutive(keys, return_counts=True)
    del keys
    stride = max(1, n_vertices)
    lo = torch.div(unique, stride, rounding_mode="floor").int()
    hi = (unique % stride).int()
    del unique
    paired = (counts == 2).nonzero().flatten()
    last = counts.cumsum(0)[paired] - 1
    del counts
    opposite = faces.reshape(-1)
    c, d = opposite[order[last - 1]].int(), opposite[order[last]].int()
    del order, last
    # A coincident duplicate is not a hinge. Treat nonmanifold edges and
    # open edges as boundaries, where a one-ring would have a one-sided bias.
    distinct = c != d
    exposed = torch.ones(len(lo), dtype=torch.bool, device=faces.device)
    exposed[paired] = ~distinct
    boundary = torch.zeros(n_vertices, dtype=torch.bool, device=faces.device)
    boundary[lo[exposed]] = True
    boundary[hi[exposed]] = True
    interior_edges = paired[distinct]
    hinges = torch.stack((lo[interior_edges], hi[interior_edges], c[distinct], d[distinct]), dim=1)
    return lo, hi, boundary, hinges


def _sample(rows, count):
    if len(rows) <= count:
        return rows
    return rows[torch.randint(len(rows), (count,), device=rows.device)]


class MeshTerms:
    """Uniform Laplacian and adjacent-normal losses for a single mesh.

    Each term samples independently, uniformly with replacement for large
    meshes and exactly on small meshes. The Laplacian acts at interior
    vertices to avoid pulling open LiDAR silhouettes into the mesh.
    """

    @torch.no_grad()
    def __init__(self, faces, n_vertices):
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected an integer triangle array of shape (F,3)")
        if n_vertices < 0 or max(n_vertices, 6 * len(faces)) >= 2**31:
            raise ValueError("Mesh exceeds the 32-bit adjacency index range")
        if len(faces) and (faces.min() < 0 or faces.max() >= n_vertices):
            raise ValueError("Face references a nonexistent vertex")
        a, b, c = faces.unbind(1)
        repeated = (a == b) | (b == c) | (a == c)
        if repeated.any():
            faces = faces[~repeated]
        lo, hi, boundary, self.hinges = _edges(faces, n_vertices)
        # Store both directions of each unique edge in a compressed sparse
        # row structure. Avoid padding the entire mesh to its largest valence.
        row = torch.cat((lo, hi))
        degree = torch.bincount(row, minlength=n_vertices)
        self.interior = ((degree >= 3) & ~boundary).nonzero().flatten().int()
        self.ptr = row.new_zeros(n_vertices + 1)
        self.ptr[1:] = degree.cumsum(0, dtype=torch.int32)
        self.neighbor = torch.cat((hi, lo))[row.argsort()]

    def __call__(self, vertices, samples=65536):
        """Return (mean distance to neighbor centroid, mean 1 - cos dihedral)."""
        if vertices.shape != (len(self.ptr) - 1, 3) or vertices.device != self.ptr.device:
            raise ValueError("Vertex array must match mesh topology and device")
        if samples < 1:
            raise ValueError("Expected a positive mesh sample count")
        center = _sample(self.interior, samples)
        hinges = _sample(self.hinges, samples)
        start = self.ptr[center]
        degree = self.ptr[center + 1] - start
        rows = torch.repeat_interleave(degree)
        offset = start + degree - degree.cumsum(0, dtype=torch.int32)
        slots = offset[rows] + torch.arange(len(rows), device=vertices.device, dtype=torch.int32)
        # A single gather gives autograd just one dense vertex gradient to
        # allocate, even for a many-million-vertex scan.
        xyz = vertices[torch.cat((center, self.neighbor[slots], hinges.flatten()))]
        points, neighbors, corners = xyz.split((len(center), len(rows), hinges.numel()))
        zero = xyz[:0].sum()
        laplacian = normal_consistency = zero
        if len(center):
            delta = torch.zeros_like(points).index_add_(0, rows, neighbors - points[rows])
            laplacian = (delta / degree[:, None]).norm(dim=-1).mean()
        if len(hinges):
            a, b, c, d = corners.view(-1, 4, 3).unbind(1)
            # Induce consistent winding locally. Reversed face order costs
            # nothing on a plane but a geometric fold still incurs 1 - cos.
            left = torch.linalg.cross(b - a, c - a)
            right = torch.linalg.cross(d - a, b - a)
            l, r = left.norm(dim=-1), right.norm(dim=-1)
            valid = (l > 1.e-10) & (r > 1.e-10)
            unit_l = left / l.clamp_min(1.e-10)[:, None]
            unit_r = right / r.clamp_min(1.e-10)[:, None]
            penalty = .5 * (unit_l - unit_r).square().sum(dim=-1)
            normal_consistency = (penalty * valid).sum() / valid.sum().clamp_min(1)
        return laplacian, normal_consistency
