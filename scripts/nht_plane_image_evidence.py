"""Cross-check LiDAR planar support against training-view geometry predictions."""

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm


def _cells(xyz, labels, origin, width):
    # Structured keys preserve (plane, voxel) identity without depending on any
    # particular coordinate range or hash. A plane can be trusted on only part of a wall.
    keys = np.empty(len(xyz), dtype=[("plane", "i4"), ("voxel", "i8", (3,))])
    keys["plane"] = labels
    keys["voxel"] = np.floor((xyz - origin) / width).astype(np.int64)
    return keys


def _load_caches(evidence_dir, parser):
    dirs = [evidence_dir] if isinstance(evidence_dir, (str, Path)) else list(evidence_dir)
    caches = {}
    signatures = {}
    for folder in dirs:
        root = Path(folder).resolve()
        with (root / "manifest.json").open() as stream:
            m = json.load(stream)
        if m.get("version") != 1 or m.get("camera_convention") != "opencv":
            raise ValueError(f"Unsupported plane evidence format in {root}")
        if Path(m["source_scene"]).resolve() != Path(parser.data_dir).resolve():
            raise ValueError(f"Evidence from a different scene: {root}")
        if m.get("test_every") != parser.test_every:
            raise ValueError(f"Evidence split disagrees with trainer in {root}")
        if m.get("depth_convention", "camera_z_metres") != "camera_z_metres":
            raise ValueError(f"Expected camera-z metric depths in {root}")
        if "inputs_sha256" in m:
            from prepare_nht_plane_evidence import select_inputs

            n = len(m["images"])
            if n not in signatures:
                inputs, digest = select_inputs(Path(parser.data_dir), n)
                signatures[n] = ([name for name, _, _ in inputs], digest)
            if signatures[n] != (m["images"], m["inputs_sha256"]):
                raise ValueError(f"Images or calibration changed since evidence export in {root}")
        caches[root] = set(m["images"])
    return caches


def _evidence_views(parser, training_parser_indices, caches, *, view_limit):
    ids = np.unique(np.asarray(training_parser_indices, dtype=np.int64))
    if np.any((ids < 0) | (ids >= len(parser.image_names))) or np.any(ids % parser.test_every == 0):
        raise ValueError("Expected camera indices from the actual training split")
    selected = np.asarray([i for i in ids if any(parser.image_names[i] in names for names in caches.values())],
                          dtype=np.int64)
    if not len(selected):
        raise ValueError("No cached evidence for the selected training images")
    if view_limit is not None and len(selected) > view_limit:
        selected = selected[np.linspace(0, len(selected) - 1, view_limit, dtype=int)]
    return selected


def _camera_stations(parser, selected, min_baseline):
    """Group a camera with the first station whose anchor is within the baseline."""
    positions = parser.camtoworlds[:, :3, 3]
    anchors = np.empty((len(selected), 3), dtype=positions.dtype)
    stations = []
    for camera_id in selected:
        position = positions[camera_id]
        offsets = anchors[:len(stations)] - position
        nearby = np.flatnonzero(np.einsum("ij,ij->i", offsets, offsets) < min_baseline ** 2)
        if len(nearby):
            stations[nearby[0]].append(camera_id)
        else:
            anchors[len(stations)] = position
            stations.append([camera_id])
    return stations


def _visible(xyz, c2w, K, size, shape):
    """Keep the closest sampled LiDAR hit in each coarse image cell, including nonplanar occluders."""
    h, w = shape
    width, height = size
    if abs(w / width - h / height) > 1.1 / min(width, height):
        raise ValueError(f"Evidence map {w}x{h} does not match calibrated image aspect {width}x{height}")
    rot = np.asarray(c2w[:3, :3], dtype=np.float32)
    pos = np.asarray(c2w[:3, 3], dtype=np.float32)
    cam = np.einsum("ij,jk->ik", xyz - pos, rot)
    valid = np.flatnonzero(cam[:, 2] > 1e-6)
    rays = cam[valid, :2] / cam[valid, 2:3]
    u = ((K[0, 0] * rays[:, 0] + K[0, 1] * rays[:, 1] + K[0, 2]) * w / width)
    v = ((K[1, 0] * rays[:, 0] + K[1, 1] * rays[:, 1] + K[1, 2]) * h / height)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    valid = valid[inside]
    x, y = u[inside].astype(int), v[inside].astype(int)
    z = cam[valid, 2]
    tile = max(1, int(round(max(h, w) / 320)))
    screen_cell = x // tile + ((w + tile - 1) // tile) * (y // tile)
    order = np.lexsort((z, screen_cell))
    pick = order[np.r_[True, np.diff(screen_cell[order]) != 0]] if len(order) else order
    return valid[pick], x[pick], y[pick], z[pick]


def _mask_interior(segments, x, y, planes):
    """Identify clean supports using agreement within *this* image's instance IDs."""
    segment = segments[y, x]
    rows = np.flatnonzero(segment > 0)
    trusted = np.zeros(len(planes), bool)
    boundary = np.zeros(len(planes), bool)
    if not len(rows):
        return trusted, boundary
    h, w = segments.shape
    r = max(1, int(round(max(h, w) / 400)))
    border = np.zeros(len(rows), bool)
    for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r)):
        neighbor = segments[np.clip(y[rows] + dy, 0, h - 1), np.clip(x[rows] + dx, 0, w - 1)]
        border |= neighbor != segment[rows]
    boundary[rows] = border
    # If one image mask spans multiple measured planes, it must not merge them.
    _, group = np.unique(segment[rows], return_inverse=True)
    group = group.ravel()
    _, pair, counts = np.unique(np.column_stack((group, planes[rows])), axis=0,
                                return_inverse=True, return_counts=True)
    totals = np.bincount(group)[group]
    trusted[rows] = (~border) & (totals >= 5) & (counts[pair.ravel()] >= .8 * totals)
    return trusted, boundary


def _vote_one_file(path, xyz, labels, cells, n_cells, planes, tolerance, c2w, K, size, projections):
    with np.load(path, allow_pickle=False) as file:
        depth, normal = file["depth"], file["normal"]
        valid = file["valid"] if "valid" in file.files else np.ones(depth.shape, bool)
        seg = file["segments"] if "segments" in file.files else None
    if (depth.ndim != 2 or not depth.size or normal.shape != (*depth.shape, 3)
            or valid.shape != depth.shape or (seg is not None and
            (seg.shape != depth.shape or seg.dtype.kind not in "iu"))):
        raise ValueError(f"Inconsistent evidence map shapes or labels: {path}")
    if depth.shape not in projections:
        projections[depth.shape] = _visible(xyz, c2w, K, size, depth.shape)
    rows, x, y, z = projections[depth.shape]
    pred = depth[y, x].astype(np.float64)
    ok = valid[y, x].astype(bool) & (pred > 0) & np.isfinite(pred)
    if ok.sum() < 64:
        return None
    # Metric depth is in metres, while the normalized training frame has its
    # own scale. Use an outlier-resistant per-view scale, no depth offset.
    ratios = np.log(z[ok] / pred[ok])
    center = np.median(ratios)
    if np.median(np.abs(ratios - center)) > np.log(1.15):
        return None
    aligned = np.exp(center) * pred
    agree_z = np.abs(z - aligned) <= np.maximum(.1 * z, 3 * tolerance)
    use = ok & agree_z & (cells[rows] >= 0)
    rows, x, y = rows[use], x[use], y[use]
    sample_normal = normal[y, x].astype(np.float32)
    magnitude = np.linalg.norm(sample_normal, axis=1)
    use = np.isfinite(magnitude) & (magnitude > .25)
    rows, x, y = rows[use], x[use], y[use]
    if not len(rows):
        return None
    sample_normal = sample_normal[use] / magnitude[use, None]
    lidar_normal = planes[labels[rows], :3] @ c2w[:3, :3]
    cos = np.abs(np.einsum("ij,ij->i", sample_normal, lidar_normal))
    clear = cos >= np.cos(np.deg2rad(20))
    conflict = cos < np.cos(np.deg2rad(38))
    if seg is not None:
        interior, boundary = _mask_interior(seg, x, y, labels[rows])
        # Boundary pixels only challenge moderate normal disagreement. A
        # picture or poster can introduce an image boundary on one true plane.
        conflict |= boundary & (cos < np.cos(np.deg2rad(25)))
        clear &= interior | (seg[y, x] == 0)
    g = np.bincount(cells[rows[clear]], minlength=n_cells)
    b = np.bincount(cells[rows[conflict]], minlength=n_cells)
    # Each cell contributes at most one vote per camera and model.
    return (g >= 2) & (g >= 2 * b), (b >= 2) & (b >= 2 * g)


def refine_with_images(prior, parser, training_parser_indices, *, evidence_dir, all_evidence_views=False):
    """Reduce LiDAR confidence only in cells contradicted across multiple training views.

    Positive masks are per-image plane instances. Their IDs never propagate
    across images. Unknown, occluded and uncalibrated supports abstain.
    """
    caches = _load_caches(evidence_dir, parser)
    selected = _evidence_views(parser, training_parser_indices, caches,
                               view_limit=None if all_evidence_views else 96)
    points, labels, weights = parser.points, prior["labels"], prior["confidence"]
    stats = {"cache_dirs": [str(p) for p in caches], "selected_train_views": len(selected),
             "voting_views": 0, "rejected_or_empty_predictions": 0, "cells_with_votes": 0,
             "attenuated_cells": 0, "attenuated_lidar_rows": 0}
    result = {**prior, "image_evidence": stats}
    count = min(len(points), 500_000)
    edges = np.arange(count + 1, dtype=np.int64) * len(points) // count
    # One random representative per disjoint range of native IDs. Bound CPU work
    # independently of the 17M-row cloud, while keeping unlabelled occluders.
    sample = edges[:-1] + np.random.default_rng(42).integers(np.diff(edges))
    xyz = np.asarray(points[sample], dtype=np.float32)
    labs = labels[sample]
    planar = (labs >= 0) & (weights[sample] > 0)
    if not np.any(planar):
        print("Image evidence: no sampled LiDAR plane support; original confidence retained.", flush=True)
        return result
    tol = float(prior["tolerance"])
    extent = np.linalg.norm(np.percentile(xyz, 90, axis=0) - np.percentile(xyz, 10, axis=0))
    width = max(10 * tol, .008 * extent)
    origin = np.median(xyz, axis=0)
    keys, inv = np.unique(_cells(xyz[planar], labs[planar], origin, width), return_inverse=True)
    cell = np.full(count, -1, dtype=int)
    cell[planar] = inv.ravel()
    yes, no = np.zeros(len(keys), np.int32), np.zeros(len(keys), np.int32)
    # Group physically adjacent frames before accumulating evidence. A camera
    # pan at one station can see several regions, but it cannot independently
    # confirm the same region twice without another geometric baseline.
    min_baseline = max(3 * tol, .1 * width)
    stations = _camera_stations(parser, selected, min_baseline)
    for members in tqdm(stations, desc="Verifying training-view plane geometry", unit="station",
                        disable=len(stations) < 8):
        station_good, station_bad = np.zeros(len(keys), bool), np.zeros(len(keys), bool)
        for image_id in members:
            name = parser.image_names[image_id]
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Invalid relative COLMAP image name {name!r}")
            c2w, cid = parser.camtoworlds[image_id], parser.camera_ids[image_id]
            if len(parser.params_dict[cid]):
                raise ValueError(f"Plane evidence expects undistorted pinhole images: {name}")
            good, bad = np.zeros(len(keys), bool), np.zeros(len(keys), bool)
            projections = {}
            for root, names in caches.items():
                if name not in names:
                    continue
                vote = _vote_one_file(root / (name + ".npz"), xyz, labs, cell, len(keys), prior["planes"],
                                      tol, c2w, parser.Ks_dict[cid], parser.imsize_dict[cid], projections)
                if vote is None:
                    stats["rejected_or_empty_predictions"] += 1
                    continue
                good |= vote[0]
                bad |= vote[1]
            if np.any(good ^ bad):
                stats["voting_views"] += 1
                station_good |= good & ~bad
                station_bad |= bad & ~good
        yes += station_good & ~station_bad
        no += station_bad & ~station_good
    stats["camera_stations"] = len(stations)
    veto = (no >= 2) & (no >= 2 * yes)
    stats["cells_with_votes"] = int(np.count_nonzero(yes + no))
    stats["attenuated_cells"] = int(veto.sum())
    if veto.any():
        # Transfer only within the same measured plane/local 3D cell. Keep
        # unobserved and unsupported regions at their original confidence.
        rejected = keys[veto]
        adjusted = weights.copy()
        for start in range(0, len(points), 250_000):
            stop = min(start + 250_000, len(points))
            rows = start + np.flatnonzero((labels[start:stop] >= 0) & (weights[start:stop] > 0))
            search = _cells(points[rows], labels[rows], origin, width)
            index = np.searchsorted(rejected, search)
            match = (index < len(rejected)) & (rejected[index.clip(max=len(rejected) - 1)] == search)
            adjusted[rows[match]] *= .25
            stats["attenuated_lidar_rows"] += int(match.sum())
        result["confidence"] = adjusted
    print(f"Image evidence: {stats['voting_views']}/{len(selected)} training views voted; "
          f"{stats['attenuated_cells']:,}/{stats['cells_with_votes']:,} observed cells weakened, "
          f"{stats['attenuated_lidar_rows']:,} LiDAR rows affected.", flush=True)
    return result
