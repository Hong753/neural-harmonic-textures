#!/usr/bin/env python3
"""Compare the shape of both learned depth predictions against matching LiDAR rays before fusion."""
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


def prediction(path, shape, joint):
    with np.load(path, allow_pickle=False) as data:
        depth, valid = data["depth"].astype(np.float64), data["valid"]
        if joint:
            # Undo the stored scan-derived scale. Both models receive only
            # the calibration tiles below for this shape comparison.
            scale = float(data["group_scale"])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Bad joint scale in {path}")
            depth /= scale
    if depth.ndim != 2 or valid.shape != depth.shape or valid.dtype != np.bool_:
        raise ValueError(f"Invalid map in {path}")
    depth[~valid | ~np.isfinite(depth) | (depth <= 0)] = 0.
    if depth.shape == shape:
        return depth
    grid = [((np.arange(m) + .5) * n / m).astype(int) for m, n in zip(shape, depth.shape)]
    return depth[np.ix_(*grid)]


def masks(shape):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (y // 32 + x // 32) % 2 == 0


def paired(scan, maps):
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
    for key, z in zip(MODELS, maps):
        factor = float(np.median(scan[fit] / z[fit]))
        errors = np.abs(z[score] * factor - scan[score])
        median, p90 = np.quantile(errors, [.5, .9])
        row[key] = dict(scale=factor, median_cm=float(100 * median), p90_cm=float(100 * p90),
                        within_5cm_pct=float(100 * np.mean(errors <= .05)),
                        coverage_pct=float(100 * np.mean(z[rays] > 0)),
                        edge_median_cm=float(100 * np.median(errors[edge])) if edge.sum() >= 32 else None)
    return row


def compare(args):
    parent = args.root.expanduser().resolve() / args.scene
    opt = copy(args)
    opt.prepare_missing = False
    opt.model, opt.cache = MODELS[0], getattr(args, "moge_cache", None)
    source, cache, first = input_paths(opt, parent)
    cams, inverse, _ = read_cameras(source, cache, first)
    opt.source, opt.model, opt.cache = source, MODELS[1], getattr(args, "joint_cache", None)
    _, other, second = input_paths(opt, parent)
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
        row = paired(scan, (prediction(camera["path"], shape, False), prediction(joint[i]["path"], shape, True)))
        if row is None:
            skipped.append(camera["name"])
        else:
            rows.append(dict(image=camera["name"], **row))
    if not rows:
        raise ValueError("No views had 64 common LiDAR samples on both the scale and scoring tiles")
    summary = {}
    for key in MODELS:
        summary[key] = {}
        for metric in ("median_cm", "p90_cm", "edge_median_cm", "within_5cm_pct", "coverage_pct"):
            values = [r[key][metric] for r in rows if r[key][metric] is not None]
            summary[key][metric] = float(np.mean(values)) if values else None
    report = dict(scene=args.scene, views=len(rows), skipped=skipped, max_side=side,
                  edge_views=sum(r["edge_rays"] >= 32 for r in rows),
                  caches=[str(cache), str(other)], models=[first["model"], second["model"]],
                  protocol="Mean of per-view statistics for unfused depth on shared LiDAR pixels. "
                           "One fresh median scale per model and view on alternating 32px tiles. "
                           "Score on opposite tiles. Coverage uses all scoring returns in included views. "
                           "This measures depth shape, not absolute scale, final meshes or independent ground truth.",
                  summary=summary, frames=rows)
    output = parent / "nht/geometry_comparison.json"
    write_atomic(output, lambda f: f.write((json.dumps(report, allow_nan=False, indent=2) + "\n").encode()))
    print(f"{len(rows)}/{len(cams)} paired views, {report['edge_views']} with edge measurements")
    print(json.dumps(summary, indent=2))
    print(f"Saved {output}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("orange4f", "orange_office"))
    parser.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--moge-cache", type=Path)
    parser.add_argument("--joint-cache", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.gpu < 0 or not torch.cuda.is_available():
        parser.error("Choose an available GPU")
    args.device = "cuda:0"
    torch.set_num_threads(min(6, torch.get_num_threads()))
    compare(args)
