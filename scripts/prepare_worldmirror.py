#!/usr/bin/env python3
"""Joint posed RGB inference for every Orange training view, with groupwise metric scale."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from extract_moge_mesh import read_cameras
from nht_mesh_lidar import _read_xyz
from nht_moge_fusion import project_scan, scale_estimate
from nht_view_groups import VERSIONS, add_group_options, configure_groups, group_tag, plan
from nht_worldmirror import MODEL_ID, MODEL_REVISION, SUBFOLDER, _model_dir
from prepare_nht_plane_evidence import select_inputs, write_atomic


def groups(cameras, size):
    """Estimate frustum overlap at three depths. Share context, assign each target once."""
    keys = list(cameras)
    if len(keys) < 2 or size < 2:
        raise ValueError("Joint inference needs at least two training views")
    count = min(len(keys), size)
    poses = np.array([cameras[k]["c2w"] for k in keys])
    centers, rotations = poses[:, :3, 3], poses[:, :3, :3]
    sizes = np.array([cameras[k]["size"] for k in keys])
    K = np.array([cameras[k]["K"] for k in keys])
    K[:, :2] /= sizes[..., None]
    remaining = np.ones(len(keys), bool)
    # Project a sampling of the first view's frustum into nearby candidates.
    x, y, z = np.meshgrid([.15, .5, .85], [.15, .5, .85], [1., 2.5, 5.])
    probes = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    while remaining.any():
        a = int(np.flatnonzero(remaining)[0])
        d = np.linalg.norm(centers - centers[a], axis=1)
        angle = rotations[:, :, 2] @ rotations[a, :, 2]
        shortlist = np.argsort(d + 2. * (1 - angle), kind="stable")[:max(128, count)]
        world = ((probes @ np.linalg.inv(K[a]).T) * z.reshape(-1, 1)) @ rotations[a].T + centers[a]
        xyz = (world - centers[shortlist, None]) @ rotations[shortlist]
        uvz = xyz @ K[shortlist].transpose(0, 2, 1)
        overlap = ((uvz[..., :2] >= 0) & (uvz[..., :2] < uvz[..., 2:])).all(2).mean(1)
        quality = overlap * np.maximum(angle[shortlist], 0.) / (1 + .18 * d[shortlist])
        targets = [a]
        for b in np.argsort(-quality, kind="stable"):
            i = int(shortlist[b])
            if len(targets) >= max(1, count // 2):
                break
            if i != a and remaining[i] and quality[b] >= .48:
                targets.append(i)
        remaining[targets] = False
        chosen = list(targets)
        # Favor baseline diversity among the extra sources. Unrelated views
        # across a turn of the camera should not fill a fixed-size batch.
        while len(chosen) < count:
            sep = np.linalg.norm(centers[shortlist, None] - centers[chosen], axis=-1).min(1)
            score = quality * (.15 + .85 * np.minimum(sep / .25, 1.))
            score[np.isin(shortlist, chosen)] = -1
            j = int(np.argmax(score))
            if quality[j] < .06 and len(chosen) >= 2:
                break
            chosen.append(int(shortlist[j]))
        yield [keys[i] for i in chosen], [keys[i] for i in targets]


def camera_grid(cam, side):
    width, height = cam["size"]
    factor = min(1., side / max(width, height))
    output = max(1, round(width * factor)), max(1, round(height * factor))
    # Rescale both axes and K together. Keep the complete FOV, including edge pixels.
    network = tuple(max(14, round(k / 14) * 14) for k in output)
    return output, network, np.diag([network[0] / width, network[1] / height, 1.]) @ cam["K"]


def scale_vote(depth, valid, scan):
    """First try the strict scale estimator, then a spatially robust log fit."""
    mask = valid & np.isfinite(scan) & (scan > 0)
    strong = scale_estimate(depth, valid, scan)
    if strong is not None:
        return strong, True
    y, x = np.nonzero(mask)
    if len(y) < 64:
        return None, False
    tile = 4 * (4 * y // depth.shape[0]) + 4 * x // depth.shape[1]
    log_ratio = np.log(scan[y, x].astype(float)) - np.log(depth[y, x].astype(float))
    votes = [np.median(log_ratio[tile == t]) for t in range(16) if (tile == t).sum() >= 4]
    if len(votes) < 4:
        return None, False
    center = np.median(votes)
    if np.median(np.abs(np.array(votes) - center)) > np.log(1.35):
        return None, False
    return float(np.exp(center)), False


def predict_group(model, cameras, ids, targets, points, side):
    photos, matrices, poses, outputs = [], [], [], []
    for i in ids:
        cam = cameras[i]
        out, grid, K = camera_grid(cam, side)
        if photos and grid != (photos[0].shape[1], photos[0].shape[0]):
            raise ValueError("WorldMirror groups require matching image aspect ratios")
        with Image.open(cam["photo"]) as photo:
            photos.append(np.asarray(photo.convert("RGB").resize(grid, Image.Resampling.LANCZOS)))
        poses.append(cam["c2w"])
        matrices.append(K)
        outputs.append(out)
    # One network call across the complete posed group. No scan or validation photos enter it.
    pred = model(np.stack(photos), np.stack(matrices), np.stack(poses))
    z = np.asarray(pred["depth"], dtype=np.float32)
    n = np.asarray(pred["normal"], dtype=np.float32)
    conf = np.asarray(pred["confidence"], dtype=np.float32)
    if z.shape != (len(ids), *photos[0].shape[:2]) or n.shape != (*z.shape, 3) or conf.shape != z.shape:
        raise ValueError("Unexpected WorldMirror output shape")
    normal_conf = pred.get("normal_confidence")
    if normal_conf is not None:
        normal_conf = np.asarray(normal_conf, dtype=np.float32)
        if normal_conf.shape != z.shape:
            raise ValueError("Unexpected WorldMirror normal confidence shape")
    length = np.linalg.norm(n, axis=-1)
    valid = (np.isfinite(z) & (z > 0) & np.isfinite(length) & (length > 1.e-5)
             & np.isfinite(conf) & (conf > 0))
    # The model normalizes translations, so its raw scale is group-dependent.
    # Fit one scalar for the entire joint prediction to preserve relative depths.
    good, weak = [], []
    for j in range(len(ids)):
        scan = project_scan(points, poses[j], matrices[j], z[j].shape, 20.)
        factor, strict = scale_vote(z[j], valid[j], scan)
        if factor is not None:
            (good if strict else weak).append(factor)
    if not (good or weak):
        raise ValueError(f"No reliable metric scale for group {ids}. Check registered scan overlap.")
    scale = float(np.exp(np.median(np.log(good or weak))))
    for i in targets:
        j = ids.index(i)
        # Nearest-pixel transfer avoids blending normals/depth across silhouettes.
        w, h = outputs[j]
        y = ((np.arange(h) + .5) * z.shape[1] / h).astype(int)
        x = ((np.arange(w) + .5) * z.shape[2] / w).astype(int)
        grid = np.ix_(y, x)
        mask = valid[j][grid]
        depth = np.where(mask, z[j][grid], 0.).astype(np.float32)
        normals = np.zeros((h, w, 3), np.float32)
        np.divide(n[j][grid], length[j][grid][..., None], out=normals, where=mask[..., None])
        arrays = dict(depth=depth * np.float32(scale), normal=normals.astype(np.float16), valid=mask,
                      depth_confidence=np.where(mask, conf[j][grid], 0.).astype(np.float32),
                      group_scale=np.float64(scale), scale_strict_views=np.int32(len(good)),
                      scale_fallback_views=np.int32(len(weak)), joint_camera_indices=np.array(ids, np.int32))
        # Optional per-map field. Resuming an older export keeps completed maps intact.
        if normal_conf is not None:
            score = normal_conf[j][grid]
            arrays["normal_confidence"] = np.where(mask & np.isfinite(score) & (score > 0), score, 0.)
        yield i, arrays


def export(args, factory=None):
    parent = args.root.expanduser().resolve() / args.scene
    policy = getattr(args, "grouping", "local")
    plan_only = getattr(args, "plan_only", False)
    directory = "worldmirror_" + group_tag(args) if hasattr(args, "grouping") else "worldmirror_all"
    output = (args.output or parent / "nht/priors" / directory).expanduser().resolve()
    source = args.source or (Path("/data/colmap_scenes") / args.scene)
    if not args.source and args.scene == "orange4f" and not (source / "images").is_dir():
        source = Path("/data/gh_workspace/data/orange_4F_first_gs_input")
    source = source.expanduser().resolve()
    if output.is_relative_to(source):
        raise ValueError("Choose a separate output directory outside the capture")
    sparse = source / "sparse/0"
    if not sparse.is_dir():
        sparse = source / "sparse"
    scan_file = sparse / "points3D.bin"
    print(f"Checking all training images under {source}…", flush=True)
    inputs, digest = select_inputs(source, 0)
    def checksum(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    checkpoint = _model_dir(args.checkpoint).resolve() if args.checkpoint else None
    revision = (MODEL_REVISION if checkpoint is None else
                {name: checksum(checkpoint / name) for name in ("model.safetensors", "config.json")})
    spec = dict(version=1, source_scene=str(source), camera_convention="opencv", depth_convention="camera_z_metres",
                backend="worldmirror", model=f"{MODEL_ID}/{SUBFOLDER}", revision=revision,
                checkpoint=str(checkpoint) if checkpoint else None,
                poses_sha256=checksum(sparse / "images.bin"), scan_sha256=checksum(scan_file),
                inputs_sha256=digest, max_side=args.max_side, group_size=args.group_size,
                test_every=8, images=[row[0] for row in inputs], conditioning=["joint RGB", "poses", "intrinsics"],
                scale="one LiDAR multiplier per joint group", grouping=VERSIONS[policy])
    cams, inverse, _ = read_cameras(source, output, spec, allow_missing=True, checked_inputs=(inputs, digest))
    output.mkdir(parents=True, exist_ok=True)
    manifest, config = output / "manifest.json", output / ".config.json"
    encoded = (json.dumps(spec, indent=2) + "\n").encode()
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for existing in (manifest, config):
            if existing.exists() and json.loads(existing.read_text()) != spec:
                raise ValueError(f"Incompatible camera set, scan, model or group settings in {existing}. Use --output.")
        if not config.exists() and not manifest.exists() and any(output.rglob("*.npz")):
            raise ValueError(f"Untracked predictions in {output}. Use another --output.")
        write_atomic(config, lambda f: f.write(encoded))
        remaining = {i for i, c in cams.items() if not c["path"].is_file()}
        print(f"{len(cams):,} training views | {len(remaining):,} remaining | joint groups up to {args.group_size}"
              f" | {output}", flush=True)
        if remaining or plan_only:
            xyz = _read_xyz(scan_file, output)
            points = torch.empty((len(xyz), 3), dtype=torch.float32, device=args.device)
            for start in range(0, len(xyz), 500_000):
                s = slice(start, start + 500_000)
                points[s] = torch.as_tensor(xyz[s] - inverse[:3, 3], device=args.device, dtype=torch.float32)
            del xyz
            if policy == "local":
                batches = list(groups(cams, args.group_size))
            else:
                batches = plan(cams, points, output, spec, encoded, groups)
            if plan_only:
                print(f"Planned {len(batches):,} groups. Stopping before model loading.", flush=True)
                return
            if factory is None:
                from nht_worldmirror import WorldMirror
                factory = WorldMirror
            model = factory(args.device, spec["checkpoint"])
            with tqdm(total=len(cams), initial=len(cams)-len(remaining), desc="WorldMirror 2.0", unit="view") as bar:
                for ids, targets in batches:
                    todo = [i for i in targets if i in remaining]
                    if not todo:
                        continue
                    for i, arrays in predict_group(model, cams, ids, todo, points, args.max_side):
                        write_atomic(cams[i]["path"], lambda f: np.savez_compressed(f, **arrays))
                        remaining.remove(i)
                        bar.update()
        if remaining:
            raise RuntimeError("Incomplete joint inference")
        write_atomic(manifest, lambda f: f.write(encoded))
        print(f"Published {manifest}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=("orange4f", "orange_office"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    ap.add_argument("--source", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--max-side", type=int, default=784)
    add_group_options(ap)
    ap.add_argument("--plan-only", action="store_true", help="Audit camera groups before loading network weights")
    args = ap.parse_args()
    configure_groups(args, ap)
    if not (112 <= args.max_side <= 1400 and args.gpu >= 0):
        ap.error("Check resolution (112–1400) and GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if not torch.cuda.is_available():
        ap.error("Activate nht-worldmirror and choose an available GPU")
    args.device = "cuda:0"
    torch.set_num_threads(min(6, torch.get_num_threads()))
    try:
        export(args)
    except torch.cuda.OutOfMemoryError:
        sys.exit("WorldMirror ran out of GPU memory. Use --group-size with a smaller cap and a fresh output "
                 "folder. Already saved views are preserved for this configuration.")
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Joint geometry export stopped: {exc}")


if __name__ == "__main__":
    main()
