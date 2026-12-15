#!/usr/bin/env python3
"""Compare unfused geometry predictors or two WorldMirror view groupings on matching LiDAR rays."""
import argparse
from copy import copy
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
import torch
from tqdm import tqdm

from extract_moge_mesh import input_paths, read_cameras
from nht_mesh_lidar import _read_xyz
from nht_moge_fusion import project_scan
from prepare_nht_plane_evidence import write_atomic


MODELS = ("moge3", "worldmirror")
GROUPS = ("baseline", "candidate")
METRICS = ("median_cm", "p90_cm", "edge_median_cm", "within_5cm_pct", "coverage_pct")


def prediction(path, shape, joint, *, details=False):
    with np.load(path, allow_pickle=False) as data:
        depth, valid = data["depth"].astype(np.float64), data["valid"]
        if joint:
            # Undo the stored scan-derived scale. Both models receive only
            # the calibration tiles below for this shape comparison.
            scale = float(data["group_scale"])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Bad joint scale in {path}")
            depth /= scale
        if details:
            normal = data["normal"].astype(np.float32) if "normal" in data else None
            if normal is not None and normal.shape != (*depth.shape, 3):
                raise ValueError(f"Invalid normals in {path}")
    if depth.ndim != 2 or valid.shape != depth.shape or valid.dtype != np.bool_:
        raise ValueError(f"Invalid map in {path}")
    depth[~valid | ~np.isfinite(depth) | (depth <= 0)] = 0.
    if depth.shape != shape:
        grid = np.ix_(*[((np.arange(m) + .5) * n / m).astype(int) for m, n in zip(shape, depth.shape)])
        depth = depth[grid]
        if details and normal is not None:
            normal = normal[grid]
    if details:
        return depth, scale if joint else 1., normal
    return depth


def masks(shape):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (y // 32 + x // 32) % 2 == 0


def _normal_errors(scan, K, score, normals):
    """Check unoriented camera normals against well-supported planar 9x9 LiDAR patches."""
    if any(n is None for n in normals):
        return 0, (None, None)
    # Uniformly subsample across the ordered scoring pixels, independent of
    # either predicted normal. Avoid crossing the image border.
    y, x = np.nonzero(score[4:-4, 4:-4])
    if len(x) < 32:
        return 0, (None, None)
    selected = np.linspace(0, len(x) - 1, min(2048, len(x)), dtype=int)
    x, y = x[selected] + 4, y[selected] + 4
    dy, dx = np.mgrid[-4:5, -4:5].reshape(2, -1)
    yy, xx = y[:, None] + dy, x[:, None] + dx
    z = scan[yy, xx].astype(float)
    hit = np.isfinite(z) & (z > 0)
    # Reject occluding contours rather than fitting a plane across a step.
    depth = scan[y, x]
    close = np.abs(z - depth[:, None]) < np.maximum(.05, .03 * depth[:, None])
    supported = (hit.sum(1) >= 20) & (~hit | close).all(1)
    if not supported.any():
        return 0, (None, None)
    x, y, xx, yy = x[supported], y[supported], xx[supported], yy[supported]
    hit = hit[supported]
    z = np.where(hit, z[supported], 0.)
    xyz = np.stack(((xx + .5 - K[0, 2]) / K[0, 0] * z,
                    (yy + .5 - K[1, 2]) / K[1, 1] * z, z), axis=-1)
    count = hit.sum(1)[:, None, None]
    centered = xyz - hit[..., None] * (xyz.sum(1, keepdims=True) / count)
    values, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / count)
    # Reject line-like or noisy support. Require a common normal mask.
    keep = ((values[:, 1] > .15 * values[:, 2]) & (values[:, 0] < .04 * values[:, 1])
            & (values[:, 0] < .005 ** 2))
    samples = [normal[y, x] for normal in normals]
    for n in samples:
        keep &= np.isfinite(n).all(1) & (np.linalg.norm(n, axis=1) > 1.e-5)
    nvalid = int(keep.sum())
    if nvalid < 32:
        return nvalid, (None, None)
    result = []
    for n in samples:
        direction = n[keep].astype(float)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        cosine = np.abs((direction * axes[keep, :, 0]).sum(1))
        result.append(float(np.median(np.degrees(np.arccos(np.clip(cosine, 0., 1.))))))
    return nvalid, result


def paired(scan, maps, *, exported=None, normals=None, K=None):
    hit = np.isfinite(scan) & (scan > 0)
    common = hit & (maps[0] > 0) & (maps[1] > 0)
    calibrate = masks(scan.shape)
    fit, score = common & calibrate, common & ~calibrate
    if min(fit.sum(), score.sum()) < 64:
        return None
    # A 5x5 window around a measured step bigger than 10 cm or
    # 5% of the nearest depth. Missing returns alone cannot form an edge.
    low = minimum_filter(np.where(hit, scan, np.inf), size=5)
    high = maximum_filter(np.where(hit, scan, 0.), size=5)
    edge = high[score] - low[score] > np.maximum(.1, .05 * low[score])
    rays = hit & ~calibrate
    row = dict(common_rays=int(score.sum()), scan_rays=int(rays.sum()), edge_rays=int(edge.sum()))
    keys = GROUPS if exported is not None else MODELS
    truth = scan[score]

    def metrics(z, factor):
        errors = np.abs(z[score] * factor - truth)
        median, p90 = np.quantile(errors, [.5, .9])
        return dict(scale=factor, median_cm=float(100 * median), p90_cm=float(100 * p90),
                    within_5cm_pct=float(100 * np.mean(errors <= .05)),
                    coverage_pct=float(100 * np.mean(z[rays] > 0)),
                    edge_median_cm=float(100 * np.median(errors[edge])) if edge.sum() >= 32 else None)

    for key, z in zip(keys, maps):
        row[key] = metrics(z, float(np.median(scan[fit] / z[fit])))
    if exported is not None:
        row["scan_consistency"] = {key: metrics(z, factor)
                                   for key, z, factor in zip(keys, maps, exported)}
        row["normal_samples"], angles = _normal_errors(scan, K, score, normals)
        for key, angle in zip(keys, angles):
            row[key]["normal_median_deg"] = angle
    return row


def _summary(rows, keys, metrics):
    summary = {}
    for key in keys:
        summary[key] = {}
        for metric in metrics:
            values = [r[key][metric] for r in rows if r[key][metric] is not None]
            summary[key][metric] = float(np.mean(values)) if values else None
    return summary


def compare(args):
    parent = args.root.expanduser().resolve() / args.scene
    groups = getattr(args, "compare_groups", False)
    opt = copy(args)
    opt.prepare_missing = False
    opt.model, opt.cache = MODELS[0], getattr(args, "moge_cache", None)
    if groups:
        opt.model = "worldmirror"
        opt.cache = getattr(args, "baseline_cache", None) or parent / "nht/priors/worldmirror_all"
    source, cache, first = input_paths(opt, parent)
    cams, inverse, _ = read_cameras(source, cache, first)
    opt.source, opt.model, opt.cache = source, MODELS[1], getattr(args, "joint_cache", None)
    if groups and not opt.cache:
        opt.cache = parent / "nht/priors/worldmirror_covis32"
    _, other, second = input_paths(opt, parent)
    if groups:
        if cache.samefile(other):
            raise ValueError("Select two different WorldMirror exports")
        if any(first.get(k) != second.get(k) for k in ("model", "revision", "max_side")):
            raise ValueError("To compare groupings, use matching WorldMirror weights and resolution")
    joint, _, _ = read_cameras(source, other, second)
    sparse = source / "sparse/0"
    if not sparse.is_dir():
        sparse = source / "sparse"
    points = _read_xyz(sparse / "points3D.bin", None)
    points -= inverse[:3, 3]
    xyz = torch.as_tensor(points, device=args.device, dtype=torch.float32)
    del points
    side = min(first["max_side"], second["max_side"])
    rows, skipped = [], []
    for i, camera in tqdm(cams.items(), desc="Comparing unfused geometry", unit="view"):
        w, h = camera["size"]
        scale = min(1., side / max(w, h))
        shape = round(h * scale), round(w * scale)
        K = np.diag([shape[1] / w, shape[0] / h, 1.]) @ camera["K"]
        scan = project_scan(xyz, camera["c2w"], K, shape, 20.)
        if groups:
            maps, scales, normals = zip(*(prediction(path, shape, True, details=True)
                                           for path in (camera["path"], joint[i]["path"])))
            row = paired(scan, maps, exported=scales, normals=normals, K=K)
        else:
            row = paired(scan, (prediction(camera["path"], shape, False), prediction(joint[i]["path"], shape, True)))
        if row is None:
            skipped.append(camera["name"])
        else:
            rows.append(dict(image=camera["name"], **row))
    if not rows:
        raise ValueError("No views had 64 common LiDAR samples on both the scale and scoring tiles")
    summary = _summary(rows, GROUPS, METRICS + ("normal_median_deg",)) if groups else _summary(rows, MODELS, METRICS)
    report = dict(scene=args.scene, views=len(rows), skipped=skipped, max_side=side,
                  edge_views=sum(r["edge_rays"] >= 32 for r in rows),
                  caches=[str(cache), str(other)], models=[first["model"], second["model"]],
                  protocol="Mean of per-view statistics for unfused depth on shared LiDAR pixels. "
                           "One fresh median scale per model and view on alternating 32px tiles. "
                           "Score on opposite tiles. Coverage uses all scoring returns in included views. "
                           "This measures depth shape, not absolute scale, final meshes or independent ground truth.",
                  summary=summary, frames=rows)
    output = parent / "nht/geometry_comparison.json"
    if groups:
        output = parent / "nht/geometry_groups_comparison.json"
        report["groups"] = {key: dict(cache=str(folder), grouping=spec.get("grouping"), group_size=spec["group_size"])
                            for key, folder, spec in zip(GROUPS, (cache, other), (first, second))}
        report["normal_views"] = sum(r["normal_samples"] >= 32 for r in rows)
        report["normal_protocol"] = ("Median unoriented angle to planar 9x9 camera-space LiDAR patches in degrees. "
                                     "Up to 2048 scoring centers per frame, at least 32 common normals required.")
        report["scan_consistency"] = _summary([r["scan_consistency"] for r in rows], GROUPS, METRICS)
        report["scan_protocol"] = ("Same scoring pixels using each exported group scale. "
                                   "The full scan informed these multipliers, so this measures scan consistency only.")
    write_atomic(output, lambda f: f.write((json.dumps(report, allow_nan=False, indent=2) + "\n").encode()))
    print(f"{len(rows)}/{len(cams)} paired views, {report['edge_views']} with edge measurements")
    if groups:
        print(json.dumps(report["groups"], indent=2))
        print(f"Fresh scale fit per view, {report['normal_views']} views with reliable LiDAR normals")
    print(json.dumps(summary, indent=2))
    if groups:
        print("As-exported scan consistency (group scales use the full scan)")
        print(json.dumps(report["scan_consistency"], indent=2))
    print(f"Saved {output}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("orange4f", "orange_office"))
    parser.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--moge-cache", type=Path)
    parser.add_argument("--compare-groups", action="store_true",
                        help="Compare WorldMirror worldmirror_all and worldmirror_covis32 exports")
    parser.add_argument("--baseline-cache", type=Path, help="Reference WorldMirror export with --compare-groups")
    parser.add_argument("--joint-cache", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.compare_groups and args.moge_cache:
        parser.error("Use --baseline-cache to choose the reference WorldMirror export")
    if not args.compare_groups and args.baseline_cache:
        parser.error("--baseline-cache requires --compare-groups")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.gpu < 0 or not torch.cuda.is_available():
        parser.error("Choose an available GPU")
    args.device = "cuda:0"
    torch.set_num_threads(min(6, torch.get_num_threads()))
    compare(args)
