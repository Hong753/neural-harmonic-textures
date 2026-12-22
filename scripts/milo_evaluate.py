"""Held-out RGB metrics, projected scan coverage, and metric MILo mesh export."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from nht_disk_losses import ssim
from nht_disk_surface import render_surface
from omega_lidar import _project
from train_disk_nht import accumulate_color, scan_counts, write_json


def _sample(indices, count):
    if not len(indices) or count < 0:
        raise ValueError("Expected nonempty camera split and nonnegative view count")
    locations = np.linspace(0, len(indices) - 1, min(count or len(indices), len(indices)), dtype=int)
    return [int(indices[j]) for j in locations]


def _scan_summary(counts):
    total, overlap, cm3, cm5, front, gap = counts.tolist()
    return dict(projected_returns=total, overlap=overlap/total if total else None,
                within_3cm=cm3/total if total else None, within_5cm=cm5/total if total else None,
                in_front_over_10cm=front/total if total else None, gap_fraction=gap/total if total else None)


def _compare(z, scan):
    # A wall visible through a missing desk still produces a depth value.
    gap = (scan > 0) & ((z <= 0) | (z > scan + .05 + .03*scan))
    return torch.cat((scan_counts(z, scan), gap.sum().reshape(1))), gap


def _covered_gaps(scan, depth, opacity, gap):
    """How much measured geometry is missing even where splats match the scan?"""
    covered = (scan > 0) & (opacity >= .65) & (depth > 0) & ((depth-scan).abs() <= .03)
    return torch.stack((covered.sum(), (covered & gap).sum()))


def _covered_stats(counts):
    total, missing = counts.tolist()
    return dict(covered_returns=total, missing=missing, gap_fraction=missing/total if total else None)


def _preview(path, gt, rgb, normal, valid, gap):
    normals = torch.where(valid[..., None], .5 + .5*normal, 0.)
    overlay = torch.where(gap[..., None], gt.new_tensor([1., .04, .08]), gt * .55)
    grid = torch.cat((gt, rgb, normals, overlay), dim=1)
    array = (grid.clamp(0., 1.) * 255).round().byte().cpu().numpy()
    Image.fromarray(array).save(path, quality=94, subsampling=0)


def _lpips(device):
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    return LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(device).eval()


@torch.no_grad()
def evaluate(a, data, model, step):
    """Evaluate the same 16 views during training, then every held-out image."""
    old_mode = model.training
    model.eval()
    try:
        return _evaluate(a, data, model, step)
    finally:
        model.train(old_mode)


def _evaluate(a, data, model, step):
    final = step == a.steps
    sample = _sample(data.val, 16)
    indices = _sample(data.val, 0) if final else sample
    dest = a.output / "renders" / f"{step:06d}"
    dest.mkdir(exist_ok=True, parents=True)
    vertices, faces = model.mesh()
    raw = model.splats()
    metric = _lpips(data.device) if final and not a.no_lpips else None
    metrics, counts, covered = [], [], []
    desc = "All held-out views" if final else "Validation sample"
    for i in tqdm(indices, desc=desc, leave=False):
        frame = data.frame(i, supervision=False)
        gt, K, pose = frame["rgb"], frame["K"], frame["c2w"]
        h, w = gt.shape[:2]
        rgb, alpha = model.rgb(K, pose, w, h, raw)
        rgb = rgb.float().clamp(0., 1.)
        depth, opacity = model.depth(K, pose, w, h, raw)
        z, normal, ids = render_surface(vertices, faces, K, pose, w, h)
        scan, _ = _project(data.scan()[0], K, pose, h, w)
        # Use the same opacity threshold as the depth fusion stage.
        gs_hit = (opacity >= .5) & (depth > 0) & depth.isfinite()
        mesh_hit = (ids >= 0) & (z > 0) & z.isfinite()
        gs_counts, _ = _compare(torch.where(gs_hit, depth, 0.), scan)
        mesh_counts, gap = _compare(torch.where(mesh_hit, z, 0.), scan)
        counts.append(torch.stack((mesh_counts, gs_counts)))
        covered.append(_covered_gaps(scan, depth, opacity, gap))
        mse = (rgb - gt).square().mean()
        row = dict(psnr=-10 * mse.clamp_min(1e-12).log10(), ssim=ssim(rgb, gt),
                   mesh_pixel_fraction=mesh_hit.float().mean(), gs_pixel_fraction=gs_hit.float().mean(),
                   mean_alpha=alpha.mean())
        if metric is not None:
            row["lpips"] = metric(rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]).reshape(())
        metrics.append(torch.stack(list(row.values())))
        if i in sample:
            _preview(dest / f"{i:06d}.jpg", gt, rgb, normal, mesh_hit, gap)

    # Average image metrics per camera and weight geometric recall by return count.
    values, hits = torch.stack(metrics).cpu(), torch.stack(counts).cpu()
    covered = torch.stack(covered).cpu()
    cameras = [dict(index=i, filename=data.names[i], **dict(zip(row, v.tolist())),
                    mesh_scan=_scan_summary(c[0]), gs_scan=_scan_summary(c[1]),
                    mesh_gap_on_covered_gs=_covered_stats(g))
               for i, v, c, g in zip(indices, values, hits, covered)]
    mesh, gs = hits.sum(0)
    stage = "val" if final else "val_subset"
    stem = f"{stage}_step{step-1}" if step else "val_initial"
    stats = dict(step=step, stage=stage, views=len(indices), vertices=len(vertices),
                 triangles=len(faces), num_GS=model.count, **dict(zip(row, values.mean(0).tolist())),
                 reference="Input LiDAR projected into held-out cameras",
                 mesh_scan=_scan_summary(mesh), gs_scan=_scan_summary(gs),
                 mesh_gap_on_covered_gs=_covered_stats(covered.sum(0)))
    if hasattr(model, "selected"):
        stats.update(pivot_owners=len(model.selected), sites=model.site_count,
                     tetrahedra=len(model.cells),
                     observed_fraction=(model.confidence > 0).float().mean().item())
        if getattr(a, "adaptive_lidar", False):
            stats.update(lidar_pairs=0 if model.lidar_pairs is None else len(model.lidar_pairs))
    if metric is not None:
        stats["lpips_net"] = "vgg"
    write_json(a.output / "stats" / f"{stem}_cameras.json", cameras)
    write_json(a.output / "stats" / f"{stem}.json", stats)
    tqdm.write(json.dumps(stats))
    return stats


@torch.no_grad()
def export(a, data, model):
    """Paint only from visible training observations and restore raw COLMAP coordinates."""
    from nht_disk_init import export_mesh

    views = _sample(data.train, a.paint_views)
    vertices, faces = model.mesh()
    mesh = SimpleNamespace(vertices=vertices)
    paint = None
    for i in tqdm(views, desc="Painting mesh from training views", leave=False):
        frame = data.frame(i, supervision=False)
        K, pose = frame["K"], frame["c2w"]
        h, w = frame["rgb"].shape[:2]
        frame["lidar"], _ = _project(data.scan()[0], K, pose, h, w)
        surface = render_surface(vertices, faces, K, pose, w, h)
        paint = accumulate_color(paint, mesh, frame, surface)
    painted = paint[:, 3:] > 0
    colors = torch.where(painted, paint[:, :3] / paint[:, 3:].clamp_min(1e-9), .5)
    export_mesh(a.output / "mesh.ply", vertices.cpu().numpy(), faces.cpu().numpy(),
                colors.cpu().numpy(), data.center)
    report = dict(scene=a.scene, source_scene=str(data.source), step=a.steps,
                  coordinate_frame="original COLMAP world", vertices=len(vertices),
                  triangles=len(faces), num_GS=model.count, paint_views=len(views),
                  painted_fraction=painted.float().mean().item(), neural_appearance="final.pt",
                  vertex_colors="Training photos with neutral gray on unobserved vertices")
    write_json(a.output / "report.json", report)
    tqdm.write(f"Saved {a.output / 'mesh.ply'} ({report['painted_fraction']:.1%} of vertices painted)")
    return report
