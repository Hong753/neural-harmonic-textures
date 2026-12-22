"""Birth NHT Gaussians in gaps on independently verified LiDAR layout planes.

All depths are optical-axis distances in metres. WorldMirror supplies normals
only. The measured plane intersection sets the actual new center.
"""

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from nht_disk_surface import render_surface
from nht_population import resize_population
from nht_surface_growth import Proposals, _birth_values, _deduplicate, _nearest_live
from omega_lidar import _project
from prepare_nht_plane_evidence import LAYOUT_PROMPTS


def _deficit(target, lidar, z, alpha, mesh_z=None):
    ref, planes, classes = target["depth"], target["plane_id"], target["class_id"]
    normal, wm = target["normal"], target["wm_normal"]
    agreement = (F.normalize(normal, dim=-1) * F.normalize(wm, dim=-1)).sum(-1)
    confidence = target["weight"] * target["wm_weight"] * agreement
    valid = ((planes > 0) & (classes >= 1) & (classes <= len(LAYOUT_PROMPTS))
             & (target["weight"] > 0) & ref.isfinite() & (ref > 0)
             & z.isfinite() & (z >= 0) & alpha.isfinite() & (alpha >= 0) & (alpha <= 1.001)
             & lidar.isfinite() & ((lidar == 0) | ((lidar-ref).abs() <= .025 + .003*ref)))
    # Mesh gaps alone do not imply missing Gaussian coverage. Both renderers,
    # however, can veto occluded rays.
    margin = .03 + .01*ref
    valid &= ~((z > 0) & (z < ref-margin))
    if mesh_z is not None:
        valid &= mesh_z.isfinite() & ((mesh_z == 0) | (mesh_z >= ref-margin))

    # Erode the labeled regions and the occluder-free mask together. Never
    # bridge a corner even if both plane IDs are semantically "wall".
    code = torch.where(valid, 4*planes.long() + classes.long(), 0)
    padded = F.pad(code, (1, 1, 1, 1))
    for y, x in ((0, 1), (1, 0), (1, 2), (2, 1), (0, 0), (0, 2), (2, 0), (2, 2)):
        valid &= padded[y:y+ref.shape[0], x:x+ref.shape[1]] == code
    valid &= confidence.isfinite() & (confidence > 0) & (agreement >= .92)
    low_alpha = (1-alpha/.65).clamp(0, 1)
    behind = ((z-ref-2*margin)/(2*margin)).clamp(0, 1)
    return torch.where(valid, confidence * torch.maximum(low_alpha, behind), 0.)


def _sample(score, count, rng):
    """One confidence-weighted ray per randomly shifted image tile."""
    w = score.shape[1]
    flat = score.cpu().numpy().reshape(-1)
    ids = np.flatnonzero(flat > 0)
    if len(ids) <= count:
        return ids, len(ids)
    side = max(1, min(8, int(math.sqrt(len(ids)/count))))
    y, x = np.divmod(ids, w)
    dy, dx = rng.integers(side, size=2)
    tile = ((y+dy)//side) * (w//side+2) + (x+dx)//side
    # Weighted, deterministic without consuming the trainer's random stream.
    rank = rng.exponential(size=len(ids))/flat[ids]
    best = np.full(tile.max()+1, np.inf)
    np.minimum.at(best, tile, rank)
    winners = np.flatnonzero(rank == best[tile])
    if len(winners) > count:
        winners = winners[np.argpartition(rank[winners], count-1)[:count]]
    return ids[winners], len(ids)


def _probe(model, data, layout, i, mesh, count, rng):
    K, pose, h0, w0 = data.camera(i)
    factor = min(1., 768/max(h0, w0))
    h, w = max(1, round(h0*factor)), max(1, round(w0*factor))
    K = K * K.new_tensor([w/w0, h/h0, 1.])[:, None]
    lidar, _ = _project(data.scan()[0], K, pose, h, w)
    target = layout.targets(i, dict(K=K, c2w=pose, lidar=lidar))
    z, alpha = model.depth(K, pose, w, h)
    mesh_z = None if mesh is None else render_surface(*mesh, K, pose, w, h)[0]
    score = _deficit(target, lidar, z, alpha, mesh_z)
    ids, holes = _sample(score, count, rng)
    if not len(ids):
        return None, holes

    pixels = torch.as_tensor(ids, device=K.device)
    v, u = pixels // w, pixels % w
    y = (v+.5-K[1, 2])/K[1, 1]
    x = (u+.5-K[0, 2]-y*K[0, 1])/K[0, 0]
    ray = torch.stack((x, y, torch.ones_like(x)), -1)
    depth, normal = target["depth"][v, u], F.normalize(target["normal"][v, u], dim=-1)
    xyz = (ray * depth[:, None]) @ pose[:3, :3].T + pose[:3, 3]
    # Match a few pixels of tangent-plane area, broadening at grazing angles.
    dot = (F.normalize(ray, dim=-1)*normal).sum(1)
    normal = torch.where(dot[:, None] > 0, -normal, normal)
    radius = (2.5 * depth / (K[0, 0]*K[1, 1]*dot.abs().clamp(.18, 1.)).sqrt()).clamp(.008, .06)
    normals = normal @ pose[:3, :3].T
    return tuple(t.cpu().numpy() for t in (
        xyz, normals, radius, score[v, u], target["class_id"][v, u])), holes


def _select(batch, classes, available, unit, limit, rng):
    """Share births across classes and physical area, not projected pixel count."""
    ids = np.flatnonzero(available)
    if not len(ids):
        return ids
    cells = np.floor(batch.xyz[ids]/(.25*unit)).astype(np.int64)
    groups = np.column_stack((classes[ids], cells))
    tiles, index, freq = np.unique(groups, axis=0, return_inverse=True, return_counts=True)
    areas = np.bincount(tiles[:, 0])
    weighted = batch.take(ids)
    # Repeated views of one piece of wall should not starve small floor gaps.
    weighted.score /= freq[index.reshape(-1)] * np.sqrt(areas[classes[ids]])
    return ids[_deduplicate(weighted, np.ones(len(ids), bool), limit, rng)]


def _room(model, extra):
    if not model.base_means.is_cuda:
        return True
    # resize_population builds a full replacement, including both Adam
    # moments, before releasing the previous tensors. Leave scratch space.
    size = sum(p[0].numel()*p.element_size() for p in model.gaussians.values())
    required = 3 * (model.count+extra) * size + (2 << 30)
    device = model.base_means.device
    if torch.cuda.mem_get_info(device)[0] < required:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    return torch.cuda.mem_get_info(device)[0] >= required


@torch.no_grad()
def spawn(run, data, layout, indices, limit, seed):
    """Append missing splats between updates.

    Returns appended row IDs, telemetry and centered metric XYZ + camera-facing
    world unit normals in the same order, ready for MILo field initialization.
    """
    model = run.model
    n, device = model.count, model.base_means.device
    empty = torch.empty(0, device=device, dtype=torch.long)
    planes = torch.empty((0, 6), device=device, dtype=torch.float32)
    views = list(dict.fromkeys(map(int, indices)))
    if limit < 0 or not set(views).issubset(data.train):
        raise ValueError("Plane births need a nonnegative limit and training-only cameras")
    stats = dict(views=len(views), deficit_pixels=0, proposed=0, too_close=0, born=0,
                 by_class=dict.fromkeys(LAYOUT_PROMPTS, 0), population=n)
    if not views or not limit:
        return empty, stats, planes
    rng = np.random.default_rng(seed)
    probes = []
    mesh = model.mesh() if len(model.selected) else None
    for i in tqdm(views, desc="Checking structural coverage", unit="view", disable=len(views) < 10):
        proposal, holes = _probe(model, data, layout, i, mesh, math.ceil(4*limit/len(views)), rng)
        stats["deficit_pixels"] += holes
        if proposal is not None:
            probes.append(proposal)
    del mesh
    if not probes:
        return empty, stats, planes
    xyz, normals, radius, score, classes = (np.concatenate(items) for items in zip(*probes))
    stats["proposed"] = len(xyz)
    # Match centers, orientations and radii against the normalized NHT frame.
    rot, shift = model.rotation.cpu().numpy(), model.shift.cpu().numpy()
    batch = Proposals(model.unit * (xyz @ rot.T) + shift, normals @ rot.T,
                      radius*model.unit, score, np.ones(len(xyz), bool))
    distance, donors = _nearest_live(model.gaussians, batch, chunk=1 << 21)
    available = distance > .65 * batch.radius
    stats["too_close"] = int((~available).sum())
    chosen = _select(batch, classes, available, model.unit, limit, rng)
    if not len(chosen):
        return empty, stats, planes
    if not _room(model, len(chosen)):
        stats["skipped"] = "insufficient CUDA memory for population and Adam resize"
        tqdm.write(f"Skipping {len(chosen):,} Gaussian births · {stats['skipped']}")
        return empty, stats, planes
    adapter = SimpleNamespace(splats=model.gaussians, optimizers=run.opts, cfg=SimpleNamespace(
        deferred_features_init_min=-math.pi/2, deferred_features_init_max=math.pi/2))
    values = _birth_values(adapter, batch.take(chosen), donors[chosen], distance[chosen], rng)
    planes = torch.as_tensor(np.column_stack((xyz[chosen], normals[chosen])), device=device,
                             dtype=torch.float32)
    # Do not move existing MILo corners as a side effect of changing count.
    if len(model.selected) and model.site_factor is None:
        model.site_factor = model.base_means.new_full((len(model.selected), 1), model.factor)
    keep = torch.ones(n, dtype=torch.bool, device=device)
    resize_population(adapter, keep, empty, birth_values=values)
    stats.update(population=model.count, born=len(chosen), by_class={
        name: int((classes[chosen] == j).sum()) for j, name in enumerate(LAYOUT_PROMPTS, 1)})
    return torch.arange(n, model.count, device=device), stats, planes
