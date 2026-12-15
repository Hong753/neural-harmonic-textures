"""Fuse a checkpoint's rendered depths, optionally assisted by calibrated surface targets."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from tqdm import tqdm

from diagnose_local_run import load_config
from nht_checkpoints import select_checkpoint


def similarity(transform):
    """Scale into the training world and rigid transform from centered scan units back to COLMAP."""
    transform = np.asarray(transform, np.float64)
    if (transform.shape != (4, 4) or not np.all(np.isfinite(transform))
            or not np.allclose(transform[3], (0, 0, 0, 1))):
        raise ValueError("Missing COLMAP-to-training similarity")
    scale = float(np.cbrt(np.linalg.det(transform[:3, :3])))
    if scale <= 0 or not np.allclose(transform[:3, :3].T @ transform[:3, :3],
                                     np.eye(3) * scale**2, rtol=1e-5, atol=1e-9 * scale**2):
        raise ValueError("The run must have a positive, isotropic scene normalization")
    centered_to_source = transform.copy()
    centered_to_source[:3] /= scale
    return scale, np.linalg.inv(centered_to_source)


def grid(camera_size, native_K, max_side):
    w, h = map(int, camera_size)
    ratio = min(1., max_side / max(w, h))
    width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
    K = np.asarray(native_K, np.float64).copy()
    K[0] *= width / w
    K[1] *= height / h
    return width, height, K


def scene_depth_limit(metadata, accepted, train_scale):
    # Cover long corridors in source units and discount a few anomalous camera estimates.
    coverage = metadata.get("coverage", {})
    quantiles = np.asarray([coverage.get(str(i), {}).get("confirmed_p995_depth_training", 0)
                            for i in accepted], dtype=np.float64)
    good = quantiles[np.isfinite(quantiles) & (quantiles > 0)]
    return max(12., 1.1 * float(np.quantile(good, .99)) / train_scale) if good.size else 12.


def depth_edges(z, tolerance):
    """Mark both sides of sharp, observed jumps. Missing coverage alone is not a jump."""
    edges = np.zeros(z.shape, bool)
    for axis in (0, 1):
        low, high = (slice(None, -1), slice(1, None))
        lo = (low, slice(None)) if axis == 0 else (slice(None), low)
        hi = (high, slice(None)) if axis == 0 else (slice(None), high)
        a, b = z[lo], z[hi]
        bad = (a > 0) & (b > 0) & (np.abs(a - b) > np.maximum(tolerance, .04 * np.minimum(a, b)))
        edges[lo] |= bad
        edges[hi] |= bad
    return edges


def neighbor_indices(poses, train_ids, min_baseline, max_distance, count=3):
    """Find overlapping independent train stations; repeated frames at one pose count once."""
    poses = np.asarray(poses)[train_ids]
    centers, forward = poses[:, :3, 3], poses[:, :3, 2]
    result = {}
    for local, index in enumerate(train_ids):
        distance = np.linalg.norm(centers - centers[local], axis=1)
        candidates = np.flatnonzero((distance >= min_baseline) & (distance <= max_distance)
                                    & (forward @ forward[local] > .55))
        picked = []
        for j in candidates[np.argsort(distance[candidates])]:
            if all(np.linalg.norm(centers[j] - centers[k]) >= min_baseline for k in picked):
                picked.append(j)
                if len(picked) == count:
                    break
        result[index] = [train_ids[j] for j in picked]
    return result


def render_support(depth, K, pose, references, voxel_size):
    """Check candidate depths in other training cameras. Nearer occluders carry no vote."""
    y, x = np.nonzero(depth > 0)
    support = np.zeros(depth.shape, bool)
    if not y.size:
        return support
    z = depth[y, x]
    points = np.column_stack(((x + .5 - K[0, 2]) * z / K[0, 0],
                              (y + .5 - K[1, 2]) * z / K[1, 1], z)).astype(np.float32)
    agrees = np.zeros(len(y), np.int16)
    free_space = np.zeros_like(agrees)
    for ref_depth, ref_K, ref_pose in references:
        move = np.linalg.solve(ref_pose, pose).astype(np.float32)
        camera = points @ move[:3, :3].T + move[:3, 3]
        indices = np.flatnonzero(camera[:, 2] > 1e-5)
        xyz = camera[indices]
        u = np.floor(ref_K[0, 0] * xyz[:, 0] / xyz[:, 2] + ref_K[0, 2]).astype(np.int64)
        v = np.floor(ref_K[1, 1] * xyz[:, 1] / xyz[:, 2] + ref_K[1, 2]).astype(np.int64)
        inside = (u >= 0) & (u < ref_depth.shape[1]) & (v >= 0) & (v < ref_depth.shape[0])
        indices = indices[inside]
        observed, predicted = ref_depth[v[inside], u[inside]], camera[indices, 2]
        band = np.maximum(2 * voxel_size, .025 * predicted)
        agrees[indices] += (observed > 0) & (np.abs(observed - predicted) <= band)
        free_space[indices] += observed > predicted + band
    support[y, x] = (agrees > 0) & (agrees > free_space)
    return support


def fuse_depth(rendered, alpha, support, target, weight, lidar, voxel_size, max_depth, lidar_support=None):
    """Choose one visible surface per pixel in scan units; never average conflicting layers."""
    reliable = (alpha >= .8) & (rendered > 0) & (rendered < max_depth)
    prior = (weight >= .35) & (target > 0) & (target < max_depth)
    both = reliable & prior
    band = np.maximum(2 * voxel_size, .025 * np.minimum(rendered, target))
    matched = both & (np.abs(rendered - target) <= band)
    # A partially opaque foreground can be a desk in front of an inferred wall.
    blocked = (alpha >= .25) & (rendered > 0) & (rendered + band < target)
    prior_only = prior & ~reliable & ~blocked
    render_only = reliable & ~prior & support
    z = np.zeros(rendered.shape, np.float32)
    z[prior_only] = target[prior_only]
    z[render_only] = rendered[render_only]
    amount = weight[matched] / (weight[matched] + alpha[matched])
    z[matched] = rendered[matched] + amount * (target[matched] - rendered[matched])

    measured = (lidar > 0) & (lidar < max_depth)
    lidar_band = np.maximum(1.5 * voxel_size, .02 * lidar)
    on_render = reliable & (np.abs(lidar - rendered) <= lidar_band)
    on_prior = prior & (np.abs(lidar - target) <= lidar_band)
    occluded = (((alpha >= .25) & (rendered > 0) & (rendered + lidar_band < lidar))
                | (prior & (target + lidar_band < lidar)))
    anchor = measured & ~occluded & (on_render | on_prior | (False if lidar_support is None else lidar_support))
    z[anchor] = lidar[anchor]
    # A closer measured return vetoes filling this pixel with a background plane.
    closer_return = measured & (lidar + lidar_band < z)
    z[closer_return] = 0
    edges = depth_edges(z, 2 * voxel_size)
    z[edges] = 0
    good = z > 0
    use_photo = good & (prior_only | (anchor & ~on_render))
    metrics = dict(pixels=good.size, integrated=int(good.sum()), prior_only=int((prior_only & good).sum()),
                   render_only=int((render_only & good).sum()), joint=int((matched & good).sum()),
                   measured=int((anchor & good).sum()), conflict=int((both & ~matched).sum()),
                   render_candidates=int((reliable & ~prior).sum()), render_corroborated=int(render_only.sum()),
                   blocked_prior=int((blocked & prior & ~reliable).sum()), measured_veto=int(closer_return.sum()),
                   discontinuity_veto=int(edges.sum()))
    return z, use_photo, metrics


def prior_grid(view, width, height, K, pose, scale, *, include_sparse_returns=True):
    shape = (height, width)
    if view is None:
        zero = np.zeros(shape, np.float32)
        return zero, zero, zero
    h, w = view.depth.shape
    intrinsics = view.K.copy()
    intrinsics[0] *= width / w
    intrinsics[1] *= height / h
    if not np.allclose(view.c2w, pose, atol=1e-5) or not np.allclose(intrinsics, K, rtol=1e-5, atol=1e-4):
        raise ValueError(f"Surface target camera differs from the run: {view.name}")
    # Re-evaluate the local tangent plane at the finer pixel center instead of
    # interpolating z through a segmentation edge or producing fronto-parallel stairs.
    yy, xx = np.indices(shape, np.float32)
    u = np.minimum(((xx + .5) * w / width).astype(int), w - 1)
    v = np.minimum(((yy + .5) * h / height).astype(int), h - 1)
    z = view.depth[v, u].astype(np.float32) / scale
    n = view.normal[v, u]
    source_dot = n[..., 0] * (u + .5 - view.K[0, 2]) / view.K[0, 0]
    source_dot += n[..., 1] * (v + .5 - view.K[1, 2]) / view.K[1, 1] + n[..., 2]
    x, y = (xx + .5 - K[0, 2]) / K[0, 0], (yy + .5 - K[1, 2]) / K[1, 1]
    dest_dot = n[..., 0] * x + n[..., 1] * y + n[..., 2]
    frontal = np.abs(dest_dot) / np.sqrt(1 + x*x + y*y)
    planar = (view.plane_id[v, u] > 0) & (frontal > .15)
    z[planar] *= (source_dot[planar] / dest_dot[planar]).astype(np.float32)
    confidence = np.where((frontal > .15) & np.isfinite(z) & (z > 0), view.weight[v, u], 0)
    if not include_sparse_returns:
        return z, confidence, None
    # Each sparse return is one observation; nearest upsampling would replicate it.
    measured = np.zeros(shape, np.float32)
    y0, x0 = np.nonzero(view.lidar_depth > 0)
    y1 = np.minimum(((y0 + .5) * height / h).astype(int), height - 1)
    x1 = np.minimum(((x0 + .5) * width / w).astype(int), width - 1)
    measured.fill(np.inf)
    np.minimum.at(measured, (y1, x1), view.lidar_depth[y0, x0] / scale)
    measured[~np.isfinite(measured)] = 0
    return z, confidence, measured


def integrate(o3d, volume, color, depth, K, pose, max_depth):
    h, w = depth.shape
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2] - .5, K[1, 2] - .5)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.ascontiguousarray(color, dtype=np.uint8)),
        o3d.geometry.Image(np.ascontiguousarray(depth, dtype=np.float32)), depth_scale=1., depth_trunc=max_depth,
        convert_rgb_to_intensity=False)
    volume.integrate(rgbd, intrinsic, np.linalg.inv(pose))


def new_volume(o3d, voxel_size, *, depth_sampling_stride=2):
    return o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size, sdf_trunc=4 * voxel_size,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8, depth_sampling_stride=depth_sampling_stride)


def lidar_test_rays(z, K, pose, max_depth, count, rng):
    """Sample measured camera-z at observed pixel centers in centered scan units."""
    ids = np.flatnonzero(np.isfinite(z) & (z > 0) & (z < max_depth))
    if len(ids) > count:
        ids = rng.choice(ids, count, replace=False)
    y, x = np.unravel_index(ids, z.shape)
    dirs = np.column_stack(((x + .5 - K[0, 2]) / K[0, 0],
                            (y + .5 - K[1, 2]) / K[1, 1], np.ones(len(ids))))
    rays = np.column_stack((np.broadcast_to(pose[:3, 3], dirs.shape), dirs @ pose[:3, :3].T))
    return rays.astype(np.float32), z[y, x].astype(np.float32)


def lidar_mesh_agreement(o3d, mesh, samples, voxel_size):
    """First mesh-hit camera-z residual, including measured rays where the mesh has a hole."""
    metric = dict(interpretation="training scan consistency at sampled projected scan pixel centers",
                  units="original COLMAP coordinate units; camera-z")
    samples = [(rays, depth) for rays, depth in samples if depth.size]
    if not samples:
        return dict(**metric, queries=0, mesh_hits=0)
    caster = o3d.t.geometry.RaycastingScene()
    caster.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices), dtype=o3d.core.Dtype.Float32),
                         o3d.core.Tensor(np.asarray(mesh.triangles), dtype=o3d.core.Dtype.UInt32))
    rays = np.concatenate([r for r, _ in samples])
    observed = np.concatenate([d for _, d in samples])
    hit = caster.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    valid = np.isfinite(hit) & (hit > 0)
    result = dict(**metric, queries=len(hit), mesh_hits=int(valid.sum()), hit_fraction=float(valid.mean()))
    if valid.any():
        delta = hit[valid] - observed[valid]
        absolute = np.abs(delta)
        band = np.maximum(2 * voxel_size, .02 * observed[valid])
        result.update(median_abs_z=float(np.median(absolute)), p90_abs_z=float(np.quantile(absolute, .9)),
                      median_signed_z=float(np.median(delta)),
                      nearer_than_band=int((delta < -band).sum()), farther_than_band=int((delta > band).sum()),
                      within_band_per_measured_ray=float((absolute <= band).sum() / len(hit)))
    return result


def finish_mesh(o3d, volume, inverse, directory, min_area, *, qc_samples=(), voxel_size=.02, simplify_options=None):
    mesh = volume.extract_triangle_mesh()
    if not len(mesh.triangles):
        raise ValueError("TSDF produced no triangles. Inspect depth agreement, voxel size and camera coverage.")
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    if min_area > 0:
        cluster, _, areas = mesh.cluster_connected_triangles()
        mesh.remove_triangles_by_mask(np.asarray(areas)[np.asarray(cluster)] < min_area)
    mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):
        raise ValueError("All mesh components fell below the requested minimum area.")
    extra = {}
    if simplify_options is not None:
        from nht_mesh_simplify import simplify
        print(f"Simplifying {len(mesh.triangles):,} triangles, protecting edges and seams…", flush=True)
        mesh, extra["simplification"] = simplify(mesh, **simplify_options)
    qc = lidar_mesh_agreement(o3d, mesh, qc_samples, voxel_size)
    mesh.transform(inverse)
    mesh.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(directory / "mesh.ply"), mesh, write_vertex_colors=True):
        raise OSError("Open3D failed to write the colored mesh")
    return {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles), "area": mesh.get_surface_area(),
            "lidar_first_hit_consistency": qc, **extra}


def extract(args):
    import torch
    from nht_checkpoint_renderer import CheckpointRenderer
    from nht_prior_depth_render import render_prior_depth
    from nht_trajectory_dataset import load_recorded_cameras
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Install mesh support in nht-a100: python -m pip install open3d-cpu==0.19.0") from exc
    run = args.run.expanduser().resolve()
    step, checkpoint = select_checkpoint(run, args.update)
    rendered_only = args.targets is None
    parent = run / "meshes"
    if rendered_only:
        parent /= "rendered_depth"
    output = args.output or parent / f"update_{step}"
    if output.exists():
        raise FileExistsError(f"Mesh destination already exists. Use --output to choose another: {output}")
    probe = json.loads((run / "probe.json").read_text())
    cfg = load_config(run / "cfg.yml")
    transform = np.asarray(probe["lidar"]["colmap_to_training"], np.float64)
    scale, inverse = similarity(transform)
    cameras = load_recorded_cameras(run)
    views = {}
    meta = {}
    if not rendered_only:
        from nht_surface_targets import SurfaceTargets
        targets = SurfaceTargets(args.targets)
        meta, views = targets.metadata, targets.views
        if probe.get("surface_targets") and Path(probe["surface_targets"]).resolve() != args.targets.resolve():
            raise ValueError("Use the same surface targets that were recorded in probe.json")
        if (Path(meta["source_scene"]).resolve() != Path(probe["source_scene"]).resolve()
                or not np.allclose(meta["colmap_to_training"], transform, rtol=1e-6, atol=1e-7)):
            raise ValueError("Surface targets belong to a different scene or normalization")
    auto_depth = args.max_depth is None
    if auto_depth:
        args.max_depth = 20. if rendered_only else scene_depth_limit(meta, views, scale)
    if args.max_depth <= 4 * args.voxel_size:
        raise ValueError("Depth range must exceed the four-voxel TSDF truncation band")
    train_ids = [i for i in range(len(cameras.names)) if i % cfg.get("test_every", 8)]
    subset = run / "training_subset.json"
    if subset.is_file():
        train_ids = json.loads(subset.read_text())["parser_indices"]
    if (not train_ids or (not rendered_only and train_ids != list(meta["train_indices"]))
            or len(set(train_ids)) != len(train_ids)
            or any(not 0 <= i < len(cameras.names) or not i % cfg.get("test_every", 8) for i in train_ids)):
        raise ValueError("Target training split does not match the run")
    if rendered_only:
        if len(train_ids) != probe.get("train_views", len(train_ids)):
            raise ValueError("The training camera count disagrees with probe.json")
        held_out = set(probe.get("validation_all_images", []))
        if any(cameras.names[i] in held_out for i in train_ids):
            raise ValueError("Refusing to fuse a held-out camera")
    renderer = CheckpointRenderer(checkpoint, cfg)
    if renderer.step + 1 != step:
        raise ValueError("Checkpoint payload update does not match its filename")
    poses = cameras.camtoworlds.copy()
    poses[:, :3, 3] /= scale
    neighbors = neighbor_indices(poses, train_ids, max(.06, 3 * args.voxel_size), .5 * args.max_depth)
    volume = new_volume(o3d, args.voxel_size)
    output.parent.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def render_z(i, size):
        w, h, K = grid(cameras.sizes[i], cameras.Ks[i], size)
        pose = torch.as_tensor(cameras.camtoworlds[i], device=renderer.device)
        z, alpha = render_prior_depth(renderer.splats, pose, torch.as_tensor(K, device=renderer.device),
                                      width=w, height=h, near_plane=cfg.get("near_plane", .01),
                                      far_plane=cfg.get("far_plane", 1e10))
        z = z.float().cpu().numpy() / scale
        z[~np.isfinite(z) | (z < 0) | (z >= args.max_depth)] = 0
        return z, alpha.float().cpu().numpy(), K

    # The sparse TSDF remains in RAM. References for cross-view checks live in a
    # temporary directory and contain only a low-resolution verified-opacity depth.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".nht-mesh-") as tmp:
        tmp = Path(tmp)
        scan = None
        if not rendered_only and args.lidar_source == "native":
            from nht_mesh_lidar import MeshLiDAR
            scan_dir = tmp / "scan"
            scan_dir.mkdir()
            scan = MeshLiDAR.from_colmap(Path(probe["source_scene"]), work_dir=scan_dir)
        refs = tmp / "reference_depth"
        refs.mkdir()
        for i in tqdm(sorted({n for adjacent in neighbors.values() for n in adjacent}), desc="Reference depths", unit="view"):
            z, alpha, _ = render_z(i, min(args.max_side, 320))
            z[(alpha < .8) | depth_edges(z, 2 * args.voxel_size)] = 0
            np.save(refs / f"{i}.npy", z, allow_pickle=False)

        @lru_cache(maxsize=16)
        def reference(i):
            _, _, K = grid(cameras.sizes[i], cameras.Ks[i], min(args.max_side, 320))
            return np.load(refs / f"{i}.npy", allow_pickle=False), K, poses[i]

        stage = tmp / "mesh"
        stage.mkdir()
        totals = Counter()
        accepted = 0
        qc_samples = []
        rng = np.random.default_rng(42)
        with (stage / "views.jsonl").open("w") as log:
            for i in tqdm(train_ids, desc="Fusing training cameras", unit="view"):
                view = views[i] if i in views else None
                if view is not None and view.name != cameras.names[i]:
                    raise ValueError(f"Target camera identity differs at index {i}")
                z, alpha, K = render_z(i, args.max_side)
                h, w = z.shape
                target, weight, lidar = prior_grid(view, w, h, K, cameras.camtoworlds[i], scale,
                                                   include_sparse_returns=scan is None)
                if scan is not None:
                    lidar = scan.depth(K, inverse @ poses[i], h, w, depth_max=args.max_depth)
                render_only = (alpha >= .8) & ~((weight >= .35) & (target > 0) & (target < args.max_depth))
                support = render_support(np.where(render_only, z, 0), K, poses[i],
                                         (reference(n) for n in neighbors[i]), args.voxel_size)
                lidar_support = None
                if not rendered_only:
                    measured_band = np.maximum(1.5 * args.voxel_size, .02 * lidar)
                    affirmed = (((alpha >= .8) & (np.abs(z - lidar) <= measured_band))
                                | ((weight >= .35) & (np.abs(target - lidar) <= measured_band)))
                    blocked = (((alpha >= .25) & (z > 0) & (z + measured_band < lidar))
                               | ((weight >= .35) & (target > 0) & (target + measured_band < lidar)))
                    lidar_support = render_support(np.where(affirmed | blocked, 0, lidar), K, poses[i],
                                                   (reference(n) for n in neighbors[i]), args.voxel_size)
                if not rendered_only and args.qc_lidar_per_view:
                    qc_samples.append(lidar_test_rays(lidar, K, poses[i], args.max_depth, args.qc_lidar_per_view, rng))
                depth, use_photo, metrics = fuse_depth(z, alpha, support, target, weight, lidar,
                                                       args.voxel_size, args.max_depth, lidar_support)
                metrics.update(projected_scan_pixels=int((lidar > 0).sum()),
                               crossview_scan_support=0 if lidar_support is None else int(lidar_support.sum()))
                totals.update(metrics)
                accepted += int(metrics["integrated"] > 0)
                log.write(json.dumps(dict(index=i, camera=cameras.names[i], **metrics)) + "\n")
                if metrics["integrated"]:
                    with torch.no_grad():
                        rgb, _ = renderer.render(cameras.camtoworlds[i], K, w, h)
                    if use_photo.any():
                        with Image.open(cameras.paths[i]) as photo:
                            rgb[use_photo] = np.asarray(photo.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))[use_photo]
                    integrate(o3d, volume, rgb, depth, K, poses[i], args.max_depth)
        mesh_stats = finish_mesh(o3d, volume, inverse, stage, args.min_component_area,
                                 qc_samples=qc_samples, voxel_size=args.voxel_size)
        report = dict(checkpoint=str(checkpoint), update=step, source_scene=probe["source_scene"],
                      targets=None if rendered_only else str(args.targets.resolve()), coordinate_frame="original COLMAP world",
                      voxel_size_source_units=args.voxel_size, truncation_source_units=4 * args.voxel_size,
                      max_depth_source_units=args.max_depth, max_side=args.max_side,
                      depth_limit_selection=("explicit" if not auto_depth else "fixed 20 source units" if rendered_only
                                             else "p99 of camera p99.5 confirmed z, 10% margin, floor 12 source units"),
                      qc_lidar_per_view=0 if rendered_only else args.qc_lidar_per_view,
                      lidar_source="none" if rendered_only else args.lidar_source,
                      native_scan_rows=int(scan.count) if scan is not None else None,
                      native_scan_file=str(scan.source_path) if scan is not None else None,
                      filters=dict(min_render_alpha=.8, min_prior_weight=.35, min_occluder_alpha=.25,
                                   joint_agreement="max(2 voxels, 2.5% of closer z)",
                                   render_only="at least one agreeing train camera and more agreements than free-space contradictions",
                                   lidar_mesh_qc_band="max(2 voxels, 2% of measured z)"),
                      training_units_per_source_unit=scale, training_cameras=len(train_ids), integrated_cameras=accepted,
                      min_component_area=args.min_component_area,
                      colors="NHT RGB" if rendered_only else "NHT RGB; training photos for prior-only samples",
                      totals=dict(totals), **mesh_stats)
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    print(f"Mesh: {output / 'mesh.ply'} | {mesh_stats['triangles']:,} triangles | {accepted}/{len(train_ids)} training cameras")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--targets", type=Path, help="Dense targets used to train this scene")
    source.add_argument("--render-only", action="store_true",
                        help="Fuse only multiview-supported checkpoint depths. No scan or surface targets at extraction.")
    ap.add_argument("--update", type=int, help="One-based checkpoint update (default: latest completed)")
    ap.add_argument("--output", type=Path, help="Defaults to RUN/meshes/[rendered_depth/]update_N")
    ap.add_argument("--voxel-size", type=float, default=.02, help="TSDF cell size in original LiDAR/COLMAP units")
    ap.add_argument("--max-depth", type=float, help="Maximum camera-z in COLMAP units. Default 20 with --render-only, otherwise inferred from targets.")
    ap.add_argument("--max-side", type=int, default=1024, help="Longest render dimension, capped at native resolution")
    ap.add_argument("--lidar-source", choices=("native", "targets"), default="native",
                    help="Project all native points3D or reuse the sparse returns in surface targets")
    ap.add_argument("--qc-lidar-per-view", type=int, default=32,
                    help="Sample this many projected training scan returns per target camera for mesh consistency (0 disables)")
    ap.add_argument("--min-component-area", type=float, default=0., help="Optional connected-component cutoff in squared source units")
    args = ap.parse_args()
    if (not np.isfinite([args.voxel_size, args.min_component_area]).all() or args.voxel_size <= 0
            or (args.max_depth is not None and (not np.isfinite(args.max_depth) or args.max_depth <= 4 * args.voxel_size))
            or args.max_side < 3 or args.min_component_area < 0 or args.qc_lidar_per_view < 0):
        ap.error("Expected positive voxel size, max depth > four voxels, max-side >= 3, and nonnegative component area")
    extract(args)


if __name__ == "__main__":
    main()
