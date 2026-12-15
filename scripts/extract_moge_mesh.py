#!/usr/bin/env python3
"""Build a colored mesh from MoGe-3 or WorldMirror with optional direct LiDAR constraints."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from extract_nht_surface_mesh import finish_mesh, integrate, lidar_test_rays, new_volume
from nht_view_groups import VERSIONS, add_group_options, configure_groups, group_tag
from nht_moge_fusion import View, project_scan, refine, scale_estimate
from nht_moge_hybrid import ANCHOR_EDGE_WEIGHT, DATA_WEIGHT, ITERATIONS, hybrid_depth
from nht_moge_targets import _read_prediction
from nht_surface_targets import _CameraNeighbors
from nht_trajectory_dataset import _cameras, _registered_images
from prepare_nht_plane_evidence import select_inputs


def input_paths(args, parent, *, allow_partial=False):
    """Find the all-view predictions from either layout. Keep new files in the NHT tree."""
    roots = [parent / part for part in ("nht", "nht/a100_nht_native120k", "3dgs_finetuning/a100_nht_native120k")]
    folders = [root / "priors" / group / "moge3" for group in ("planargs_all", "layout_all") for root in roots]
    default = parent / "nht/priors/moge3_all"
    folders.append(default)
    cache = args.cache or next((p for p in folders if (p / "manifest.json").is_file()), default)
    backend = getattr(args, "model", "moge3")
    if backend == "worldmirror":
        cache = args.cache or parent / "nht/priors/worldmirror_all"
    cache = cache.expanduser().resolve()
    manifest, partial = cache / "manifest.json", cache / ".config.json"
    config = manifest if manifest.is_file() else partial
    spec = json.loads(config.read_text()) if config.is_file() else {}
    if spec and spec.get("backend") != backend:
        raise ValueError(f"Expected a {backend} export in {cache}")
    if backend == "worldmirror" and spec and getattr(args, "explicit_groups", False):
        if spec.get("grouping") != VERSIONS[args.grouping] or spec.get("group_size") != args.group_size:
            raise ValueError(f"View grouping mismatch in {cache}. Select a different export directory.")
    source = args.source
    if source is None and spec.get("source_scene") and Path(spec["source_scene"]).is_dir():
        source = Path(spec["source_scene"])
    if source is None:
        source = Path("/data/colmap_scenes") / args.scene
        if args.scene == "orange4f" and not (source / "images").is_dir():
            source = Path("/data/gh_workspace/data/orange_4F_first_gs_input")
    source = source.expanduser().resolve()
    if not (source / "images").is_dir():
        raise ValueError(f"Missing raw images in {source}. Set --source to the registered capture.")
    print(f"Raw capture: {source}\n{backend} maps: {cache}", flush=True)
    if allow_partial and partial.is_file() and not manifest.is_file():
        return source, cache, spec
    missing = not manifest.is_file()
    if not missing and args.prepare_missing:
        for name in spec.get("images", []):
            if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Invalid frame path in {manifest}")
            if not (cache / (name + ".npz")).is_file():
                missing = True
                break
    if missing:
        if not args.prepare_missing:
            raise FileNotFoundError(f"Missing {manifest}. Add --prepare-missing to export all training views.")
        if backend == "worldmirror":
            if args.cpu:
                raise ValueError("WorldMirror inference needs an available CUDA device")
            print("Preparing joint predictions in nht-worldmirror…", flush=True)
            cmd = [os.environ.get("CONDA_EXE", "conda"), "run", "--no-capture-output", "-n", "nht-worldmirror",
                   "python", "-u", str(Path(__file__).with_name("prepare_worldmirror.py").resolve()),
                   args.scene, "--source", str(source), "--output", str(cache), "--gpu", str(args.gpu)]
            if spec:
                modes = {version: mode for mode, version in VERSIONS.items()}
                cmd.extend(["--max-side", str(spec["max_side"]), "--group-size", str(spec["group_size"]),
                            "--grouping", modes[spec["grouping"]]])
                if spec.get("checkpoint"):
                    cmd.extend(["--checkpoint", spec["checkpoint"]])
            elif getattr(args, "explicit_groups", False):
                cmd.extend(["--grouping", args.grouping, "--group-size", str(args.group_size)])
            subprocess.run(cmd, check=True)
            return source, cache, json.loads(manifest.read_text())
        print("Preparing MoGe-3 predictions in nht-moge3…", flush=True)
        cmd = [os.environ.get("CONDA_EXE", "conda"), "run", "--no-capture-output", "-n", "nht-moge3",
               "python", "-u", str(Path(__file__).with_name("prepare_nht_plane_evidence.py").resolve()),
               "--backend", "moge3", "--source", str(source), "--output", str(cache), "--views", "0",
               "--device", "cpu" if args.cpu else "cuda"]
        model = spec.get("model") or os.environ.get("MOGE_CHECKPOINT")
        if model:
            cmd.extend(["--model", model])
        if spec:
            cmd.extend(["--max-side", str(spec["max_side"]), "--num-tokens", str(spec["num_tokens"])])
        subprocess.run(cmd, check=True)
    return source, cache, json.loads(manifest.read_text())


def read_cameras(source, cache, spec, *, allow_missing=False, checked_inputs=None):
    """Verify every training filename and the RGB/intrinsics fingerprint used by the exporter."""
    if (spec.get("version") != 1 or spec.get("backend") not in ("moge3", "worldmirror") or not spec.get("model")
            or spec.get("camera_convention") != "opencv" or spec.get("depth_convention") != "camera_z_metres"
            or spec.get("test_every") != 8 or not isinstance(spec.get("max_side"), int) or spec["max_side"] < 3):
        raise ValueError("Expected a compatible training depth and normal manifest")
    print("Verifying training images and camera calibration…", flush=True)
    inputs, digest = checked_inputs if checked_inputs is not None else select_inputs(source, 0)
    if spec.get("images") != [row[0] for row in inputs] or spec.get("inputs_sha256") != digest:
        raise ValueError("Expected the complete matching training export. Check --source and --cache.")
    sparse = source / "sparse/0"
    if not sparse.is_dir():
        sparse = source / "sparse"
    intrinsics = _cameras(sparse / "cameras.bin")
    registered = _registered_images(sparse / "images.bin")
    if spec["backend"] == "worldmirror":
        with (sparse / "images.bin").open("rb") as f:
            pose_hash = hashlib.file_digest(f, "sha256").hexdigest()
        if pose_hash != spec.get("poses_sha256"):
            raise ValueError("Registered poses changed since the joint geometry export")
        if not allow_missing:
            with (sparse / "points3D.bin").open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != spec.get("scan_sha256"):
                    raise ValueError("LiDAR changed since the joint geometry export")
    train = [(i, name, cid, pose) for i, (name, cid, pose) in enumerate(registered) if i % 8 != 0]
    if len(train) < 2:
        raise ValueError("Multiview fusion needs at least two training cameras")
    poses = np.linalg.inv(np.stack([row[3] for row in train]))
    center = np.median(poses[:, :3, 3], axis=0)
    poses[:, :3, 3] -= center  # subtract in double before projecting on the GPU
    cameras = {}
    for (i, name, cid, _), pose, (filename, photo, K) in zip(train, poses, inputs):
        path = cache / (name + ".npz")
        if name != filename or (not allow_missing and not path.is_file()):
            raise ValueError(f"Incomplete or mismatched geometry prediction: {path}")
        cameras[i] = dict(name=name, path=path, photo=photo, c2w=pose, K=K, size=intrinsics[cid][1])
    inverse = np.eye(4)
    inverse[:3, 3] = center
    return cameras, inverse, len(registered)


def read_maps(cam, export_side, max_side, *, preserve_edges=False):
    z, normal, valid = _read_prediction(cam["path"], cam["size"], export_side, max_side,
                                        preserve_edges=preserve_edges)
    h, w = z.shape
    nw, nh = cam["size"]
    K = np.diag([w / nw, h / nh, 1.]) @ cam["K"]
    return z, normal, valid, K


def scales_from_lidar(source, work, cameras, inverse, export_side, args, device, *, hybrid=False, joint=False):
    """Compute view scales. Retain the original points for full-grid hybrid reprojection."""
    from nht_mesh_lidar import _read_xyz
    path = source / "sparse/0/points3D.bin"
    if not path.is_file():
        path = source / "sparse/points3D.bin"
    purpose = "scale and direct geometry" if hybrid else "scale estimation only"
    print(f"Reading LiDAR for {purpose}: {path}", flush=True)
    xyz = _read_xyz(path, work)
    points = torch.empty((len(xyz), 3), dtype=torch.float32, device=device)
    for start in range(0, len(xyz), 500_000):
        ids = slice(start, start + 500_000)
        points[ids] = torch.as_tensor(xyz[ids] - inverse[:3, 3], device=device, dtype=torch.float32)
    del xyz
    if joint:
        # Keep relative depths inside each joint inference intact. The
        # worldmirror export already computed its shared metric multiplier.
        summary = dict(point_count=len(points), scale="saved group calibration", per_view_refit=False)
        return {i: 1. for i in cameras}, set(), summary, points if hybrid else None
    estimates = {}
    for i, cam in tqdm(cameras.items(), unit="view", desc="Estimating MoGe-3 depth scales"):
        depth, _, valid, K = read_maps(cam, export_side, min(args.max_side, 512))
        scan = project_scan(points, cam["c2w"], K, depth.shape, args.max_depth)
        estimates[i] = scale_estimate(depth, valid, scan)
    usable = [s for s in estimates.values() if s is not None]
    if not usable and not hybrid:
        raise ValueError("No reliable LiDAR scale. Check capture registration and units, or use --scale-mode metric.")
    median = float(np.median(usable)) if usable else 1.
    if not usable:
        print("No reliable scale fits. Using MoGe-3 metric units with direct LiDAR anchors.", flush=True)
    scales = {i: s if s is not None else median for i, s in estimates.items()}
    summary = dict(point_count=len(points), directly_scaled=len(usable), fallback_views=len(scales) - len(usable),
                   fallback="scene median of reliable scales" if usable else "metric units", median_scale=median)
    print(f"LiDAR scales: {len(usable)}/{len(scales)} direct, scene median {median:.4g}", flush=True)
    return scales, {i for i, s in estimates.items() if s is None}, summary, points if hybrid else None


def add_frame(o3d, volume, cam, depth, K, far, oriented=None):
    h, w = depth.shape
    with Image.open(cam["photo"]) as photo:
        rgb = np.asarray(photo.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    if oriented is not None:
        normals, measured = oriented
        volume.integrate(depth, normals, rgb, measured, K, cam["c2w"])
    else:
        integrate(o3d, volume, rgb, depth, K, cam["c2w"], far)


def fuse(o3d, stage, cameras, inverse, scales, fallback, spec, args, device, points=None):
    hybrid = points is not None
    adaptive = getattr(args, "fusion", "") == "adaptive"
    # Keep the established multiview gates independent of the local mesh pitch.
    filter_voxel = .02 if adaptive else args.voxel_size
    if adaptive:
        from nht_adaptive import AdaptiveVolume
        volume = AdaptiveVolume(stage.parent, args.voxel_size)
    else:
        volume = new_volume(o3d, args.voxel_size, depth_sampling_stride=1 if hybrid else 2)
    qc_samples, rng = [], np.random.default_rng(42)
    neighbors = _CameraNeighbors(cameras)
    totals = Counter()
    counts = Counter()
    integrated = 0

    @lru_cache(maxsize=32)
    def load(i):
        cam = cameras[i]
        z, n, valid, K = read_maps(cam, spec["max_side"], args.max_side, preserve_edges=adaptive)
        z *= scales[i]
        valid &= (z > 0) & (z < args.max_depth) & np.isfinite(z)
        z[~valid] = 0
        n[~valid] = 0
        typical = float(np.median(z[valid])) if valid.any() else 0.
        return View(cam["c2w"], K, torch.as_tensor(z, device=device), torch.as_tensor(n, device=device), typical)

    # A single CPU worker owns Open3D integration, with at most one frame in flight.
    with ThreadPoolExecutor(max_workers=1) as pool, (stage / "views.jsonl").open("w") as log:
        job = None
        title = "Preparing adaptive samples" if adaptive else ("Fusing LiDAR and depth" if hybrid else "Fusing depth")
        bar = tqdm(cameras.items(), desc=title, unit="view")
        for i, cam in bar:
            view = load(i)
            peers = neighbors.choose(cam, view.typical_z, args.neighbors) if view.typical_z > 0 else []
            row = dict(index=i, camera=cam["name"], scale=scales[i], scale_fallback=i in fallback, peers=peers)
            if len(peers) < args.min_support:
                depth, stats = None, {}
                status = "empty_map" if view.typical_z == 0 else "no_separated_neighbors"
            else:
                depth, stats = refine(view, (load(j) for j in peers), filter_voxel, min_support=args.min_support,
                                      relative=args.depth_tolerance, normal_degrees=args.normal_degrees)
                status = "no_confirmed_pixels"
            oriented = None
            if hybrid:
                # Reproject all native returns at the actual fusion resolution.
                # Upsampling the scale-fit grid would replicate measurements.
                scan = project_scan(points, view.pose, view.K, view.z.shape, args.max_depth)
                qc_samples.append(lidar_test_rays(scan, view.K, view.pose, args.max_depth, 64, rng))
                stats["moge_confirmed"] = stats.pop("integrated", 0)
                result = hybrid_depth(
                    view, depth if depth is not None else torch.zeros_like(view.z), scan,
                    filter_voxel, args.max_depth, normal_degrees=args.normal_degrees, return_anchors=adaptive)
                depth, hybrid_stats = result[:2]
                if adaptive:
                    oriented = (view.normal.cpu().numpy(), result[2])
                stats.update(hybrid_stats)
            row.update(stats)
            totals.update(stats)
            if stats.get("integrated", 0):
                if job is not None:
                    job.result()
                job = pool.submit(add_frame, o3d, volume, cam, depth, view.K, args.max_depth, oriented)
                integrated += 1
                status = "integrated"
            counts[status] += 1
            row["status"] = status
            log.write(json.dumps(row) + "\n")
            bar.set_postfix(used=integrated, refresh=False)
        if job is not None:
            job.result()
    load.cache_clear()
    if not integrated:
        raise ValueError(f"No supported depth maps ({dict(counts)}). Check scale, baseline and camera conventions.")
    if hybrid and not totals["lidar_anchors"]:
        raise ValueError("No usable LiDAR anchors. Check the points3D registration, units and depth limit.")
    print(f"Extracting triangles from {integrated:,}/{len(cameras):,} training views…", flush=True)
    simplify = dict(tolerance=args.simplify_tolerance, target_ratio=args.target_ratio) if adaptive else None
    mesh = finish_mesh(o3d, volume, inverse, stage, args.min_component_area, voxel_size=filter_voxel,
                       qc_samples=qc_samples, simplify_options=simplify)
    if adaptive:
        mesh["adaptive"] = volume.report
    if not hybrid:
        mesh.pop("lidar_first_hit_consistency", None)
    return dict(integrated_cameras=integrated, camera_status=dict(counts), pixels=dict(totals), **mesh)


def extract(args):
    if not args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Install Open3D with python -m pip install open3d-cpu==0.19.0") from exc
    parent = args.root.expanduser().resolve() / args.scene
    adaptive = getattr(args, "fusion", "moge") == "adaptive"
    hybrid = adaptive or getattr(args, "fusion", "moge") == "hybrid"
    scale_mode = "lidar" if hybrid else args.scale_mode
    suffix = "_adaptive" if adaptive else ("_hybrid" if hybrid else ("_lidar" if scale_mode == "lidar" else ""))
    backend = getattr(args, "model", "moge3")
    method = backend + "_direct"
    if backend == "worldmirror" and getattr(args, "explicit_groups", False) and group_tag(args) != "all":
        suffix += "_" + group_tag(args)
    output = (args.output or parent / "nht/meshes" / (method + suffix)).expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"Preserving existing result {output}. Choose another --output for a new version.")
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError(f"GPU {args.gpu} unavailable. Activate nht-a100 or use --cpu.")
    if adaptive:
        from nht_adaptive import native
        native()
    device = "cpu" if args.cpu else "cuda:0"
    torch.set_num_threads(min(6, torch.get_num_threads()))
    source, cache, spec = input_paths(args, parent)
    cameras, inverse, registered = read_cameras(source, cache, spec)
    print(f"{args.scene} | {len(cameras):,} train, {registered - len(cameras):,} held out | "
          f"scale={scale_mode} | direct LiDAR={hybrid} | {args.voxel_size:g} voxel | {output}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".moge-mesh-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        if scale_mode == "lidar":
            scales, fallback, calibration, points = scales_from_lidar(
                source, tmp, cameras, inverse, spec["max_side"], args, device, hybrid=hybrid,
                joint=backend == "worldmirror")
        else:
            scales, fallback, calibration, points = {i: 1. for i in cameras}, set(), None, None
        signature = hashlib.sha256()
        for cam in cameras.values():
            signature.update(cam["name"].encode())
            signature.update((inverse @ cam["c2w"]).astype("<f8").tobytes())
        stats = fuse(o3d, stage, cameras, inverse, scales, fallback, spec, args, device, points)
        report = dict(method=method, scene=args.scene, source_scene=str(source),
                      coordinate_frame="original COLMAP world", scale_mode=scale_mode,
                      fusion="adaptive" if adaptive else ("hybrid" if hybrid else "moge"),
                      lidar_calibration=calibration, cache=str(cache), model=spec["model"],
                      inputs_sha256=spec["inputs_sha256"], train_poses_sha256=signature.hexdigest(),
                      training_cameras=len(cameras), held_out_cameras=registered - len(cameras),
                      max_side=args.max_side, voxel_size_source_units=args.voxel_size,
                      truncation_source_units=4 * args.voxel_size, max_depth_source_units=args.max_depth,
                      min_component_area=args.min_component_area, geometry="MoGe-3 camera-Z and normal maps",
                      colors="registered training photographs", integration="Open3D scalable TSDF",
                      filters=dict(neighbors=args.neighbors, min_support=args.min_support,
                                   relative_depth_tolerance=args.depth_tolerance, min_tolerance_voxels=1.5,
                                   normal_degrees=args.normal_degrees, min_incidence_cos=.12,
                                   rule="agreements exceed contradictions, closer occluders abstain"),
                      **stats)
        if hybrid:
            report["geometry"] = "Projected LiDAR anchors and multiview MoGe-3 depth with normal integration"
            report["completion"] = dict(solver="screened log-depth Jacobi", iterations=ITERATIONS,
                                        anchor_edge_weight=ANCHOR_EDGE_WEIGHT,
                                        data_weight=DATA_WEIGHT, lidar_constraint="fixed per camera before TSDF",
                                        scan_support="two neighbors in 5x5 or agreement with verified depth",
                                        qc_rays_per_view=64, depth_sampling_stride=1)
        if adaptive:
            report.pop("truncation_source_units")
            report["integration"] = "Adaptive directional point-to-plane TSDF"
            report["completion"].pop("depth_sampling_stride")
            report["filters"].update(fusion_gate_reference_metres=.02, preserve_depth_edges=True)
        if backend == "worldmirror":
            report["geometry"] = report["geometry"].replace("MoGe-3", "WorldMirror 2.0")
            report["prediction_scale"] = "one robust LiDAR scale per joint group before fusion"
            report["model_revision"] = spec.get("revision")
            report["group_size"] = spec["group_size"]
            report["grouping"] = spec["grouping"]
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    print(f"Mesh: {output / 'mesh.ply'} | {stats['triangles']:,} triangles | "
          f"{stats['integrated_cameras']:,}/{len(cameras):,} views integrated", flush=True)
    if hybrid:
        pixels, qc = stats["pixels"], stats["lidar_first_hit_consistency"]
        print(f"Pixel observations: {pixels['lidar_anchors']:,} LiDAR anchors + {pixels['moge_fills']:,} learned fills")
        if qc["mesh_hits"]:
            print(f"Training scan check: {qc['hit_fraction']:.1%} hit, median |Z error| "
                  f"{100 * qc['median_abs_z']:.2f} cm, P90 {100 * qc['p90_abs_z']:.2f} cm")
        else:
            print("Warning: no mesh hits on the sampled training scan rays.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("orange4f", "orange_office"))
    parser.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    parser.add_argument("--source", type=Path, help="Raw registered capture if it has moved")
    parser.add_argument("--model", choices=("moge3", "worldmirror"), default="moge3")
    add_group_options(parser)
    parser.add_argument("--cache", type=Path, help="Geometry prediction folder with manifest.json")
    parser.add_argument("--prepare-missing", action="store_true",
                        help="Export all missing training maps in the selected model's environment")
    parser.add_argument("--output", type=Path)
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--gpu", type=int, default=0)
    devices.add_argument("--cpu", action="store_true")
    parser.add_argument("--fusion", choices=("moge", "hybrid", "adaptive"), default="moge",
                        help="hybrid and adaptive integrate LiDAR. Adaptive uses three pitches and directional fusion")
    parser.add_argument("--scale-mode", choices=("metric", "lidar"), help="MoGe-only mode defaults to metric")
    parser.add_argument("--voxel-size", type=float, help="Finest pitch in metres (adaptive .005, fixed .02)")
    parser.add_argument("--max-depth", type=float, default=20.)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--min-component-area", type=float, help="m² (adaptive .0004, fixed .01, 0 disables cleanup)")
    parser.add_argument("--target-ratio", type=float, default=.25, help="Adaptive soft triangle fraction, 1 disables")
    parser.add_argument("--simplify-tolerance", type=float, default=.0025, help="Adaptive plane tolerance in metres")
    parser.add_argument("--neighbors", type=int, default=6)
    parser.add_argument("--min-support", type=int, default=1)
    parser.add_argument("--normal-degrees", type=float, default=30.)
    parser.add_argument("--depth-tolerance", type=float, default=.05)
    args = parser.parse_args()
    configure_groups(args, parser)
    if args.fusion != "moge" and args.scale_mode == "metric":
        parser.error("LiDAR fusion includes scale calibration. Omit --scale-mode metric.")
    args.scale_mode = args.scale_mode or ("metric" if args.fusion == "moge" else "lidar")
    if args.voxel_size is None:
        args.voxel_size = .005 if args.fusion == "adaptive" else .02
    if args.min_component_area is None:
        args.min_component_area = .0004 if args.fusion == "adaptive" else .01
    if not 0 < args.target_ratio <= 1 or not 0 <= args.simplify_tolerance < float("inf"):
        parser.error("Invalid simplification parameters")
    if (args.gpu < 0 or not 1 <= args.min_support <= args.neighbors <= 32 or args.max_side < 3
            or not np.isfinite([args.voxel_size, args.max_depth, args.min_component_area]).all()
            or not 0 < args.voxel_size < args.max_depth / 4 or args.min_component_area < 0
            or not 0 < args.normal_degrees < 90 or not 0 < args.depth_tolerance < 1):
        parser.error("Invalid device, fusion grid or multiview thresholds")
    try:
        extract(args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Mesh extraction stopped: {exc}\n")


if __name__ == "__main__":
    main()
