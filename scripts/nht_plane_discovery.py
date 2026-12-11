"""Discover finite LiDAR planes from repeated training-view segmentation proposals."""

import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from tqdm import tqdm

from nht_plane_image_evidence import _load_caches, _visible


_KEY = np.dtype([("x", "i8"), ("y", "i8"), ("z", "i8")])
_COS = np.cos(np.deg2rad(12.0))


def _keys(points, origin, width):
    grid = np.floor((points - origin) / width).astype(np.int64)
    return np.ascontiguousarray(grid).view(_KEY).ravel()


def _fit(points, width):
    center = points.mean(axis=0)
    delta = points - center
    values, axes = np.linalg.eigh(delta.T @ delta / len(points))
    if values[1] < (.8 * width) ** 2 or values[1] < .01 * values[2]:
        return None
    normal = axes[:, 0]
    normal *= np.sign(normal[np.argmax(np.abs(normal))])
    return np.r_[normal, -np.median(points @ normal)]


def _mask_planes(ids, xyz, tol, width, rng):
    # Fit several surfaces inside one semantic "wall" mask. Each candidate
    # must explain a material fraction of the remaining measured returns.
    for _ in range(4):
        if len(ids) < 40:
            break
        pool = xyz[ids if len(ids) <= 768 else rng.choice(ids, 768, replace=False)]
        triplets = pool[rng.integers(len(pool), size=(128, 3))]
        normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
        length = np.linalg.norm(normals, axis=1)
        good = length > .25 * width ** 2
        if not good.any():
            break
        normals = normals[good] / length[good, None]
        offsets = -np.einsum("ij,ij->i", normals, triplets[good, 0])
        distance = np.abs(np.einsum("ij,kj->ik", pool, normals) + offsets)
        counts = (distance <= tol).sum(axis=0)
        winner = counts.argmax()
        if counts[winner] < .28 * len(pool):
            break
        plane = _fit(pool[distance[:, winner] <= tol], width)
        if plane is None:
            break
        inside = np.abs(xyz[ids] @ plane[:3] + plane[3]) <= tol
        inliers = ids[inside]
        if len(inliers) < max(32, .25 * len(ids)):
            break
        plane = _fit(xyz[inliers if len(inliers) <= 4096 else rng.choice(inliers, 4096, replace=False)], width)
        if plane is None:
            break
        inside = np.abs(xyz[ids] @ plane[:3] + plane[3]) <= tol
        if inside.sum() < max(32, .25 * len(ids)):
            break
        yield plane, ids[inside]
        ids = ids[~inside]


def _mask_groups(segments, rows, x, y):
    if segments.ndim != 2 or segments.dtype.kind not in "iu" or not segments.size:
        raise ValueError("Expected a nonempty integer per-image plane segmentation")
    h, w = segments.shape
    labels = segments[y, x]
    interior = labels > 0
    # Erode near mixed mask boundaries before lifting LiDAR samples.
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        interior &= labels == segments[np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)]
    labels, rows = labels[interior], rows[interior]
    if not len(rows):
        return
    order = np.argsort(labels, kind="stable")
    _, starts, counts = np.unique(labels[order], return_index=True, return_counts=True)
    for group in np.argsort(-counts, kind="stable")[:48]:
        if counts[group] < 40:
            break
        yield rows[order[starts[group]:starts[group] + counts[group]]]


def _compatible(a, b, x, tol):
    dot = np.einsum("ij,ij->i", a[:, :3], b[:, :3])
    diff = a - b * np.where(dot >= 0, 1., -1.)[:, None]
    return (np.abs(dot) >= _COS) & (np.abs(np.einsum("ij,ij->i", diff[:, :3], x) + diff[:, 3]) <= 2 * tol)


def _components(grid, q, centers, tol):
    # Only share IDs across adjacent, mutually compatible support cells.
    tree = cKDTree(grid)
    pairs = tree.query_pairs(np.sqrt(3.) + 1e-6, output_type="ndarray")
    edges = []
    for start in range(0, len(pairs), 65536):
        pair = pairs[start:start + 65536]
        i, j = pair.T
        a, b = q[i], q[j]
        ok = _compatible(a, b, centers[i], tol) & _compatible(a, b, centers[j], tol)
        edges.append(pair[ok])
    edges = np.concatenate(edges) if edges else np.empty((0, 2), dtype=int)
    graph = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(grid), len(grid))).tocsr()
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.cumsum(np.bincount(labels))[:-1])


def _measure_stations(parser, stations, caches, xyz, cells, centers, tol, width, stats):
    """One local plane vote per camera station, even when two models agree."""
    ref = np.zeros((len(centers), 4))
    yes = np.zeros(len(centers), np.int32)
    no = np.zeros_like(yes)
    first_camera = np.full(len(centers), -1, dtype=np.int32)
    camera_centers = parser.camtoworlds[:, :3, 3]
    rng = np.random.default_rng(426)
    for _, members in tqdm(stations, desc="Lifting training-view plane masks", unit="station",
                           disable=len(stations) < 8):
        vote = np.zeros_like(ref)
        source_camera = np.full(len(centers), -1, dtype=np.int32)
        seen = np.zeros(len(centers), bool)
        conflict = np.zeros(len(centers), bool)
        for i in members:
            name, cid, c2w = parser.image_names[i], parser.camera_ids[i], parser.camtoworlds[i]
            if Path(name).is_absolute() or ".." in Path(name).parts or len(parser.params_dict[cid]):
                raise ValueError(f"Expected a relative filename and undistorted pinhole camera: {name}")
            projections = {}
            for root, names in caches.items():
                if name not in names:
                    continue
                with np.load(root / (name + ".npz"), allow_pickle=False) as data:
                    if "segments" not in data:
                        continue
                    seg = data["segments"]
                if seg.ndim != 2 or not seg.size or seg.dtype.kind not in "iu":
                    raise ValueError(f"Invalid plane mask in {root / name}")
                if seg.shape not in projections:
                    projections[seg.shape] = _visible(xyz, c2w, parser.Ks_dict[cid],
                                                      parser.imsize_dict[cid], seg.shape)[:3]
                stats["mask_images_read"] += 1
                for region in _mask_groups(seg, *projections[seg.shape]):
                    stats["mask_regions_tested"] += 1
                    for coeff, hits in _mask_planes(region, xyz, tol, width, rng):
                        keys, counts = np.unique(cells[hits], return_counts=True)
                        keys = keys[counts >= 2]
                        if len(keys) < 4:
                            continue
                        stats["per_view_plane_fits"] += 1
                        old = keys[seen[keys]]
                        if len(old):
                            accept = _compatible(vote[old], np.broadcast_to(coeff, (len(old), 4)),
                                                 centers[old], tol)
                            conflict[old[~accept]] = True
                        fresh_keys = keys[~seen[keys]]
                        vote[fresh_keys] = coeff
                        source_camera[fresh_keys] = i
                        seen[keys] = True
        fresh = seen & ~conflict & (yes == 0)
        repeated = np.flatnonzero(seen & ~conflict & (yes > 0))
        ref[fresh] = vote[fresh]
        first_camera[fresh] = source_camera[fresh]
        yes[fresh] = 1
        if len(repeated):
            # Station representatives can straddle a grouping boundary.
            # Require a physical baseline between the actual contributors.
            delta = camera_centers[source_camera[repeated]] - camera_centers[first_camera[repeated]]
            repeated = repeated[np.linalg.norm(delta, axis=1) >= width]
            accept = _compatible(ref[repeated], vote[repeated], centers[repeated], tol)
            yes[repeated[accept]] += 1
            no[repeated[~accept]] += 1
        no[conflict] += 1
    confirmed = np.flatnonzero((yes >= 2) & (yes >= 2 * no))
    return confirmed, ref[confirmed]


def _existing_overlaps(group_for_cell, cell_ids, sample_labels):
    """Count spatially distinct overlapping cells, independent of point density."""
    mask = (sample_labels >= 0) & (group_for_cell[cell_ids] >= 0)
    if not np.any(mask):
        return {}
    cells, label = np.unique(np.column_stack([cell_ids[mask], sample_labels[mask]]), axis=0).T
    pairs, counts = np.unique(np.column_stack([group_for_cell[cells], label]), axis=0, return_counts=True)
    result = {}
    for (group, label), count in zip(pairs, counts):
        result.setdefault(int(group), []).append((int(count), int(label)))
    return result


def discover_from_images(prior, parser, training_parser_indices, *, evidence_dir):
    """Assign new local plane supports to previously unknown *measured* rows."""
    caches = _load_caches(evidence_dir, parser)
    # Pure geometry caches still participate in the separate cross-view verifier.
    manifests = {r: json.loads((r / "manifest.json").read_text()) for r in caches}
    caches = {r: caches[r] for r in sorted(caches, key=lambda r: manifests[r].get("backend") != "sam3")
              if manifests[r].get("backend") != "moge3"}
    ids = np.unique(np.asarray(training_parser_indices, dtype=np.int64))
    if np.any((ids < 0) | (ids >= len(parser.image_names))) or np.any(ids % parser.test_every == 0):
        raise ValueError("Plane discovery requires the actual training split's parser indices")
    selected = [i for i in ids if any(parser.image_names[i] in names for names in caches.values())]
    if not selected:
        raise ValueError("Image plane discovery needs segmentation maps from selected training images")
    selected = np.asarray(selected)[np.linspace(0, len(selected) - 1, min(len(selected), 128), dtype=int)]
    points, tol, voxel = parser.points, float(prior["tolerance"]), float(prior["voxel_size"])
    labels, weights = prior["labels"], prior["confidence"]
    old_planes = np.asarray(prior["planes"])
    stats = dict(cache_dirs=[str(r) for r in caches], selected_train_views=len(selected),
                 camera_stations=0, mask_images_read=0, mask_regions_tested=0, per_view_plane_fits=0,
                 corroborated_cells=0, new_planes=0, extended_planes=0, newly_labeled_rows=0)
    result = {**prior, "image_discovery": stats}
    if not len(points):
        return result
    count = min(len(points), 500_000)
    edges = np.arange(count + 1, dtype=np.int64) * len(points) // count
    sample = edges[:-1] + np.random.default_rng(87).integers(np.diff(edges))
    xyz = np.asarray(points[sample], dtype=np.float64)
    origin = np.median(xyz, axis=0)
    width = 4 * voxel
    keys, cells = np.unique(_keys(xyz, origin, width), return_inverse=True)
    cells = cells.ravel()
    grid = keys.view(np.int64).reshape(-1, 3)
    centers = origin + (grid + .5) * width
    stations = []
    for i in selected:
        pos = parser.camtoworlds[i, :3, 3]
        for anchor, members in stations:
            if np.linalg.norm(pos - anchor) < width:
                members.append(i)
                break
        else:
            stations.append((pos, [i]))
    stats.update(camera_stations=len(stations), cell_width=width, sampled_lidar_rows=count)
    if len(stations) < 2:
        return result
    confirmed, q = _measure_stations(parser, stations, caches, xyz, cells, centers, tol, width, stats)
    stats["corroborated_cells"] = int(len(confirmed))
    if len(confirmed) < 4:
        return result

    center = centers[confirmed]
    distance = np.einsum("ij,ij->i", center, q[:, :3]) + q[:, 3]
    support = center - distance[:, None] * q[:, :3]
    regions, equations = [], []
    group_for_cell = np.full(len(keys), -1, dtype=np.int32)
    for region in _components(grid[confirmed], q, center, tol):
        if len(region) < 4:
            continue
        coeff = _fit(support[region], width)
        if coeff is None:
            continue
        agree = _compatible(q[region], np.broadcast_to(coeff, (len(region), 4)), support[region], tol)
        if agree.sum() < max(4, .8 * len(region)):
            continue
        region = region[agree]
        group_for_cell[confirmed[region]] = len(regions)
        regions.append(region)
        equations.append(coeff)
    if not regions:
        return result

    overlap = _existing_overlaps(group_for_cell, cells, labels[sample])
    target_for_cell = np.full(len(keys), -1, dtype=np.int32)
    planes = list(old_planes)
    for group, (region, coeff) in enumerate(zip(regions, equations)):
        plane_id = len(planes)
        for hits, previous in sorted(overlap.get(group, []), reverse=True):
            other = np.broadcast_to(old_planes[previous], (len(region), 4))
            matches = _compatible(other, np.broadcast_to(coeff, other.shape), support[region], tol)
            if hits >= 3 and np.all(matches):
                plane_id = previous
                break
        if plane_id == len(planes):
            planes.append(coeff)
        target_for_cell[confirmed[region]] = plane_id

    # Only transfer within a cell where two distinct stations measured a
    # compatible plane, and only to raw scan points within the fitted slab.
    # Never extrapolate an infinite wall through a neighboring object or room.
    planes = np.asarray(planes, dtype=np.float32)
    new_labels, new_weights = labels.copy(), weights.copy()
    assigned_per_id = np.zeros(len(planes), np.int64)
    for start in range(0, len(labels), 131072):
        rows = start + np.flatnonzero(labels[start:start + 131072] < 0)
        if not len(rows):
            continue
        cell_keys = _keys(np.asarray(points[rows], dtype=np.float64), origin, width)
        idx = np.searchsorted(keys, cell_keys).clip(max=len(keys) - 1)
        target = target_for_cell[idx]
        match = (cell_keys == keys[idx]) & (target >= 0)
        rows, target = rows[match], target[match]
        coeff = planes[target]
        residual = np.abs(np.einsum("ij,ij->i", points[rows], coeff[:, :3]) + coeff[:, 3])
        match = residual <= tol
        new_labels[rows[match]] = target[match]
        new_weights[rows[match]] = .9 * np.exp(-.5 * (residual[match] / tol) ** 2)
        assigned_per_id += np.bincount(target[match], minlength=len(planes))
    # Drop newly proposed IDs that assigned no rows (for example, prior
    # fragmentation can cover all rows of a candidate already).
    keep = assigned_per_id > 0
    keep[:len(old_planes)] = True
    if not keep.all():
        mapping = np.r_[np.cumsum(keep) - 1, -1].astype(np.int32)
        for start in range(0, len(labels), 131072):
            block = new_labels[start:start + 131072]
            block[:] = mapping[block]
    new_cell_counts = np.bincount(target_for_cell[target_for_cell >= len(old_planes)],
                                   minlength=len(planes))[len(old_planes):]
    result.update(labels=new_labels, confidence=new_weights, planes=planes[keep],
                  support_voxels=np.r_[prior["support_voxels"], new_cell_counts[keep[len(old_planes):]]].astype(np.int32))
    stats.update(new_planes=int(keep[len(old_planes):].sum()),
                 extended_planes=int(np.count_nonzero(assigned_per_id[:len(old_planes)])),
                 newly_labeled_rows=int(assigned_per_id.sum()))
    return result
