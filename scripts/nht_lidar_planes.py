"""Fit connected planar patches to native LiDAR rows in normalized training coordinates."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _voxel_moments(sample, voxel_size):
    # Give each occupied voxel one vote during fitting. Keep its within-voxel
    # covariance so two nearby parallel surfaces cannot masquerade as a clean
    # single plane just because their centroids line up.
    origin = np.median(sample, axis=0)
    grid = np.floor((sample - origin) / voxel_size)
    if np.any(np.abs(grid) >= np.iinfo(np.int64).max):
        raise ValueError("LiDAR extent exceeds the grid coordinate range")
    _, inverse = np.unique(grid.astype(np.int64), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    weight = np.bincount(inverse)
    centers = np.column_stack([np.bincount(inverse, weights=x) / weight for x in sample.T])
    delta = sample - centers[inverse]
    cov = np.empty((len(weight), 3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(i + 1):
            component = np.bincount(inverse, weights=delta[:, i] * delta[:, j]) / weight
            cov[:, i, j] = cov[:, j, i] = component
    return centers, cov, weight


def _local_spectrum(locations, cov, valid):
    weight = valid / np.maximum(1, valid.sum(axis=1, keepdims=True))
    delta = locations - np.einsum("nk,nki->ni", weight, locations)[:, None, :]
    covariance = np.einsum("nk,nki,nkj->nij", weight, delta, delta)
    covariance += np.einsum("nk,nkij->nij", weight, cov)
    values, axes = np.linalg.eigh(covariance)
    return np.maximum(values, 0.), axes[:, :, 0]


def _local_planes(centers, cov, occupancy, tree, voxel, tolerance, workers):
    normals = np.zeros_like(centers, dtype=np.float32)
    confidence = np.zeros(len(centers), dtype=np.float32)
    spacing = np.empty(len(centers), dtype=np.float32)
    diagnostics = dict(insufficient_neighbors=0, line_like=0, too_thick=0, high_curvature=0)
    for start in range(0, len(centers), 8192):
        rows = slice(start, start + 8192)
        dist, ids = tree.query(centers[rows], k=min(24, len(centers)), workers=workers)
        # A 2-D square grid's eighth neighbor is sqrt(2) spacings away.
        # Sample density can differ substantially across the same scan. A
        # fixed support radius after subsampling misses whole sparse surfaces.
        # Bound the extension and keep the physical plane tolerance fixed.
        eighth = dist[:, min(8, dist.shape[1] - 1)]
        spacing[rows] = np.clip(eighth / np.sqrt(2.), voxel, 4. * voxel)
        valid = dist <= 3.25 * spacing[rows, None]
        counts = valid.sum(axis=1)
        locations = centers[ids]
        values, axes = _local_spectrum(locations, cov[ids], valid)
        # A neighboring shelf or tabletop underside can spoil a broad PCA.
        # Only try a thinner neighborhood when the raw points in this voxel
        # independently resolve a 2D tangent; never fit an arbitrary slab
        # through a scattered or line-like cloud.
        inner, frames = np.linalg.eigh(cov[rows])
        refine = ((values[:, 0] > (.7 * tolerance) ** 2) & (occupancy[rows] >= 5)
                  & (inner[:, 1] >= .008 * voxel ** 2) & (inner[:, 0] < .04 * inner[:, 1]))
        if np.any(refine):
            local = frames[refine, :, 0]
            delta = locations[refine] - centers[rows][refine, None]
            slab = valid[refine] & (np.abs(np.einsum("ni,nki->nk", local, delta)) <= 1.5 * tolerance)
            refined_values, refined_axes = _local_spectrum(locations[refine], cov[ids[refine]], slab)
            values[refine], axes[refine], counts[refine] = refined_values, refined_axes, slab.sum(axis=1)
        thickness = np.sqrt(values[:, 0])
        shape = values[:, 1] / np.maximum(values[:, 2], 1e-30)
        diagnostics["insufficient_neighbors"] += int(np.count_nonzero(counts < 7))
        diagnostics["line_like"] += int(np.count_nonzero(shape < .14))
        diagnostics["too_thick"] += int(np.count_nonzero(thickness >= tolerance))
        diagnostics["high_curvature"] += int(np.count_nonzero(values[:, 0] > .045 * values[:, 1]))
        accepted = ((counts >= 7) & (shape >= .14) & (thickness < tolerance)
                    & (values[:, 0] <= .045 * values[:, 1]))
        normals[rows] = axes
        confidence[rows] = np.where(accepted, (1 - (thickness / tolerance) ** 2)
                                    * np.minimum(shape / .4, 1.), 0.)
    return normals, confidence, spacing, diagnostics


def _connected_patches(centers, normals, confidence, spacing, tolerance, min_cells, workers):
    active = np.flatnonzero(confidence > .15)
    labels = np.full(len(centers), -1, dtype=np.int32)
    planes, support = [], []
    diagnostics = dict(components=0, components_at_least_min_cells=0, spatial_seed_used=0,
                       rejected_consensus=0, rejected_extent=0, rejected_final_fit=0)
    if len(active) < min_cells:
        return labels, planes, support, diagnostics
    points, axes = centers[active], normals[active]
    widths = spacing[active]
    tree = cKDTree(points)
    sources, targets = [], []
    # Bound the graph degree. Connect only nearby compatible local tangent
    # patches and check the offset in both tangent frames at each edge.
    for start in range(0, len(active), 8192):
        rows = np.arange(start, min(start + 8192, len(active)))
        dist, ids = tree.query(points[rows], k=min(12, len(active)), workers=workers)
        delta = points[ids] - points[rows, None]
        valid = ((ids != rows[:, None]) & (dist <= 2.0 * np.minimum(widths[rows, None], widths[ids]))
                 & (np.abs(np.einsum("ni,nki->nk", axes[rows], axes[ids])) >= np.cos(np.deg2rad(9)))
                 & (np.abs(np.einsum("ni,nki->nk", axes[rows], delta)) <= tolerance)
                 & (np.abs(np.einsum("nki,nki->nk", axes[ids], delta)) <= tolerance))
        a, b = np.nonzero(valid)
        sources.append(rows[a].astype(np.int32))
        targets.append(ids[a, b].astype(np.int32))
    a, b = np.concatenate(sources), np.concatenate(targets)
    graph = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(len(active), len(active))).tocsr()
    _, component = connected_components(graph, directed=False)
    sizes = np.bincount(component)
    diagnostics["components"] = len(sizes)
    diagnostics["components_at_least_min_cells"] = int(np.count_nonzero(sizes >= min_cells))
    order = np.argsort(component, kind="stable")
    starts = np.r_[0, np.cumsum(sizes)]
    for i in np.flatnonzero(sizes >= min_cells):
        group = active[order[starts[i]:starts[i + 1]]]
        xyz, local_axes = centers[group], normals[group]
        # A small bias in local normals accumulates a large offset across a
        # long wall. Also try a plane estimated from the connected XYZ support.
        # Both seeds face the same residual, orientation and extent checks.
        _, vectors = np.linalg.eigh(local_axes.T @ local_axes)
        normal = vectors[:, -1].astype(np.float64)
        proj = xyz @ normal
        keep = np.abs(proj - np.median(proj)) <= 1.5 * tolerance
        if keep.sum() < max(min_cells, .8 * len(group)):
            centered = xyz - xyz.mean(axis=0)
            _, spatial_axes = np.linalg.eigh(centered.T @ centered)
            proj = centered @ spatial_axes[:, 0]
            keep = np.abs(proj - np.median(proj)) <= 1.5 * tolerance
            if keep.sum() < max(min_cells, .8 * len(group)):
                diagnostics["rejected_consensus"] += 1
                continue
            diagnostics["spatial_seed_used"] += 1
        chosen = xyz[keep]
        origin = chosen.mean(axis=0)
        delta = chosen - origin
        variance, vectors = np.linalg.eigh(delta.T @ delta / len(chosen))
        # Finite support must span two dimensions: strips and scanner lines abstain.
        if variance[1] < (1.15 * np.median(spacing[group[keep]])) ** 2:
            diagnostics["rejected_extent"] += 1
            continue
        normal = vectors[:, 0]
        normal *= np.sign(normal[np.argmax(abs(normal))])
        offset = -np.median(chosen @ normal)
        keep = ((np.abs(xyz @ normal + offset) <= tolerance)
                & (np.abs(local_axes @ normal) >= np.cos(np.deg2rad(14))))
        count = int(keep.sum())
        if count < max(min_cells, .8 * len(group)):
            diagnostics["rejected_final_fit"] += 1
            continue
        labels[group[keep]] = len(planes)
        planes.append(np.r_[normal, offset])
        support.append(count)
    return labels, planes, support, diagnostics


def fit_lidar_planes(points, *, scene_scale, seed=42, voxel_fraction=.006,
                     tolerance_fraction=.0012, max_fit_points=1_000_000, min_cells=24, workers=4):
    """Return per-native-row plane labels and confidence, plus world-space planes.

    Distances are fractions of the trainer's camera scene scale. Fitting uses
    a bounded, stratified sample of native rows, followed by a chunked pass over
    every original point. Labels of -1 (confidence zero) have no planar prior.
    Each plane is [nx, ny, nz, d] in n·x + d = 0, with a unit normal.
    """
    xyz = np.asarray(points)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in "fiu":
        raise ValueError("Expected an N x 3 numeric native LiDAR point array")
    if (not np.isfinite([scene_scale, voxel_fraction, tolerance_fraction]).all()
            or scene_scale <= 0 or not 0 < tolerance_fraction < voxel_fraction
            or max_fit_points < 7 or min_cells < 7 or workers < 1):
        raise ValueError("Invalid LiDAR plane sampling or distance settings")
    voxel, tolerance = float(scene_scale * voxel_fraction), float(scene_scale * tolerance_fraction)
    n = len(xyz)
    for start in range(0, n, 262144):
        if not np.isfinite(xyz[start:start + 262144]).all():
            raise ValueError("Non-finite native LiDAR coordinates")
    labels = np.full(n, -1, dtype=np.int32)
    confidence = np.zeros(n, dtype=np.float16)
    planes = np.empty((0, 4), np.float32)
    support = []
    if n > max_fit_points:
        # At most one native row per disjoint stratum; fixed memory even if
        # the COLMAP model stores tens of millions of rows.
        edges = np.linspace(0, n, max_fit_points + 1, dtype=np.int64)
        rows = np.random.default_rng(seed).integers(edges[:-1], edges[1:])
        sample = xyz[rows].astype(np.float64, copy=False)
    else:
        sample = np.asarray(xyz, dtype=np.float64)
    diagnostics = dict(sampled_points=len(sample), occupied_voxels=0, candidate_voxels=0,
                       spacing_cap_in_voxel_widths=4)
    if len(sample) >= min_cells:
        centers, cov, occupancy = _voxel_moments(sample, voxel)
        diagnostics["occupied_voxels"] = len(centers)
        if len(centers) >= min_cells:
            tree = cKDTree(centers)
            axes, quality, spacing, rejected = _local_planes(centers, cov, occupancy, tree, voxel, tolerance, workers)
            local_labels, coefficients, support, components = _connected_patches(
                centers, axes, quality, spacing, tolerance, min_cells, workers)
            diagnostics.update(candidate_voxels=int(np.count_nonzero(quality > .15)),
                               spacing_in_voxel_widths_p50_p90=(np.quantile(spacing, [.5, .9]) / voxel).tolist(),
                               local_rejections_nonexclusive=rejected, patches=components)
            planes = np.asarray(coefficients, dtype=np.float32).reshape(-1, 4)
            if len(planes):
                for start in range(0, n, 65536):
                    rows = np.arange(start, min(start + 65536, n))
                    batch = xyz[rows]
                    dist, nearest = tree.query(batch, k=2, workers=workers)
                    first, second = nearest.T
                    patch = local_labels[first]
                    # A second similarly close yet disagreeing patch/unknown
                    # indicates an edge. Unlabelled gaps cannot be extrapolated
                    # from an infinite plane equation alone.
                    certain = ((patch >= 0) & (dist[:, 0] < 1.5 * spacing[first])
                               & ((patch == local_labels[second]) | (dist[:, 0] < .70 * dist[:, 1])))
                    rows, batch, patch, first = rows[certain], batch[certain], patch[certain], first[certain]
                    coeff = planes[patch]
                    residual = np.abs(np.einsum("ij,ij->i", batch, coeff[:, :3]) + coeff[:, 3])
                    score = quality[first] * np.exp(-.5 * (residual / (.65 * tolerance)) ** 2)
                    certain = (residual <= tolerance) & (score >= .15)
                    labels[rows[certain]] = patch[certain]
                    confidence[rows[certain]] = score[certain]
    return {"labels": labels, "planes": planes, "confidence": confidence, "tolerance": tolerance,
            "voxel_size": voxel, "support_voxels": np.asarray(support, dtype=np.int32),
            "fit_diagnostics": diagnostics}
