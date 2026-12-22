"""Propose independent signed site pairs at multiview defects on the native scan."""

import os

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from tqdm import tqdm

from milo_sampling import _representatives
from nht_disk_surface import render_surface
from omega_lidar import _project


def _large_faces(vertices, faces):
    """Flag long edges in bounded batches. Append a false entry for background ID -1."""
    large = torch.zeros(len(faces)+1, dtype=torch.bool, device=vertices.device)
    for start in range(0, len(faces), 262144):
        a, b, c = vertices[faces[start:start+262144]].unbind(1)
        large[start:start+len(a)] = ((a-b).square().sum(1) > .10**2) | (
            (b-c).square().sum(1) > .10**2) | ((c-a).square().sum(1) > .10**2)
    return large


def _vote(votes, scan, K, pose, size, surface, gaussian, large, cameras, view):
    """One observation per exact frontmost scan row. Distances are metric camera Z."""
    xyz, normals = scan
    z, ids = _project(xyz, K, pose, *size)
    depth, alpha = gaussian
    mesh, face_normal, face = surface
    hit = (face >= 0) & mesh.isfinite() & (mesh > 0)
    band = (.012 + .006*z).clamp_max(.05)
    valid = (z > .01) & z.isfinite() & alpha.isfinite() & depth.isfinite()
    valid &= ~(hit & (mesh < z - band))
    valid &= ~((alpha > .35) & (depth > 0) & (depth < z - band))
    # Avoid background returns through sparse silhouettes, retaining the
    # foreground side for fine-scale refinement.
    near = -F.max_pool2d(torch.where(z > 0, -z, -torch.inf)[None], 3, 1, 1)[0]
    far = F.max_pool2d(z[None], 3, 1, 1)[0]
    valid &= z - near <= 2*band
    y, x = valid.nonzero(as_tuple=True)
    rows = ids[y, x]
    n = normals[rows].float()
    incidence = (n * F.normalize(pose[:3, 3] - xyz[rows], dim=1)).sum(1)
    # Unstable local PCA fits in the scan cache carry zero normals.
    reliable = (n.square().sum(1) > .5) & (incidence.abs() >= .18)
    angle = ((n @ pose[:3, :3]) * face_normal[y, x]).sum(1).abs()
    tilted = hit[y, x] & (angle < .87)
    gap = ~hit[y, x] | (mesh[y, x] > z[y, x] + 2*band[y, x])
    mismatch = (mesh[y, x] - z[y, x]).abs() > .65*band[y, x]
    detail = tilted | (far[y, x] - z[y, x] > 2*band[y, x])
    coarse = large[face[y, x]]
    defect = reliable & (gap | mismatch | tilted | coarse)
    # Each return projects to exactly one pixel, so rows in this view are
    # unique. Empty pixels with the placeholder ID 0 were excluded above.
    observed, side, count, holes, fine, strength, first, baseline = votes
    observed[rows] += reliable.float()
    side[rows] += torch.where(reliable, incidence.sign(), 0.)
    idx = rows[defect]
    count[idx] += 1
    holes[idx] += gap[defect].float()
    fine[idx] += detail[defect].float()
    strength[idx] += (4.*gap + 2.*mismatch + tilted + .5*detail + .25*coarse)[defect]
    # Repeated frames at one camera center do not constitute two viewpoints.
    first[idx] = torch.where(count[idx] == 1, view, first[idx])
    separate = (cameras[first[idx].long()] - pose[:3, 3]).square().sum(1) >= .01**2
    baseline[idx] += separate.float()


def _thin(xyz, rows, fine, score, installed, limit):
    """Keep measured positions and cover disjoint defects after repeat suppression."""
    # Compare actual distances across grid boundaries. Exclude installed
    # centers before ranking them so they cannot repeatedly win their voxels.
    if len(installed):
        tree = cKDTree(installed[:, :3].cpu().numpy())
        keep = []
        for sl in rows.split(262144):
            distance, _ = tree.query(xyz[sl].cpu().numpy(), distance_upper_bound=.014,
                                     workers=min(8, os.cpu_count() or 1))
            keep.append(sl[torch.from_numpy(distance).to(sl.device) >
                           torch.where(fine[sl], .010, .014)])
        rows = torch.cat(keep)
    if not len(rows):
        return rows
    # Bound greedy suppression work even if most of the scan is uncovered.
    rows = _representatives(xyz, score, rows, 3*limit)
    centers = xyz[rows].cpu().numpy()
    tree = cKDTree(centers)
    spacing = np.where(fine[rows].cpu().numpy(), .010, .014)
    order = np.argsort(-score[rows].cpu().numpy(), kind="stable")
    blocked = np.zeros(len(rows), dtype=bool)
    winners = []
    for i in order:
        if not blocked[i]:
            winners.append(i)
            blocked[tree.query_ball_point(centers[i], spacing[i])] = True
    rows = rows[torch.as_tensor(winners, device=xyz.device)]
    return _representatives(xyz, score, rows, limit)


@torch.no_grad()
def propose(model, data, indices, limit, installed, seed):
    """Return [xyz, camera-facing world normal, epsilon, support radius] per pair.

    Only measured locations can become anchors. Visibility and defects are
    checked independently of Gaussian coverage. No predicted depth is used
    to place points. No view-by-point table is allocated.
    """
    indices = list(dict.fromkeys(map(int, indices)))
    if not set(indices).issubset(data.train) or set(indices).intersection(data.val):
        raise ValueError("LiDAR refinement requires training cameras only")
    if limit < 0 or installed.ndim != 2 or installed.shape[1] != 8:
        raise ValueError("Expected a nonnegative pair budget and [P,8] installed pairs")
    empty = installed.new_empty((0, 8), dtype=torch.float32)
    stats = dict(views=len(indices), candidates=0, selected=0, gaps=0, detail=0)
    if limit == 0 or len(indices) < 2:
        return empty, stats
    xyz, normals = data.scan()
    if not len(xyz):
        return empty, stats
    vertices, faces = model.mesh()
    raw = model.splats()
    large = _large_faces(vertices, faces)
    votes = xyz.new_zeros(8, len(xyz))
    cameras = xyz.new_empty(len(indices), 3)
    for view, i in enumerate(tqdm(indices, desc="LiDAR mesh defects", unit="view")):
        K, pose, h, w = data.camera(i)
        cameras[view] = pose[:3, 3]
        scale = min(1., 960/max(h, w))
        height, width = max(1, round(h*scale)), max(1, round(w*scale))
        K = K.clone().contiguous()
        K[0] *= width/w
        K[1] *= height/h
        gs = model.depth(K, pose, width, height, raw)
        surface = render_surface(vertices, faces, K, pose, width, height)
        _vote(votes, (xyz, normals), K, pose, (height, width), surface, gs, large, cameras, view)
    del raw, vertices, faces, large, surface, gs, cameras
    observed, side, count, holes, fine, strength, _, baseline = votes
    # Reject two-sided conflicts (e.g. through glass) and isolated defects
    # contradicted by many correct mesh observations.
    ok = (count >= 2) & (baseline > 0) & (count*4 >= observed) & (side.abs() == observed)
    rows = ok.nonzero().flatten()
    stats["candidates"] = len(rows)
    if not len(rows):
        return empty, stats
    # Saturate the effect of many nearly identical views. Seeded jitter
    # breaks score ties without consuming the training RNG.
    score = strength / (observed+1.)
    rng = torch.Generator(device=xyz.device).manual_seed(seed)
    score[rows] += 1.e-5 * torch.rand(len(rows), device=xyz.device, generator=rng)
    fine = fine >= 2
    rows = _thin(xyz, rows, fine, score, installed, limit)
    oriented = F.normalize(normals[rows].float(), dim=1) * side[rows, None].sign()
    detail = fine[rows]
    epsilon = torch.where(detail, .003, .006)
    radius = torch.where(detail, .018, .035)
    pairs = torch.cat((xyz[rows], oriented, epsilon[:, None], radius[:, None]), 1)
    stats.update(selected=len(rows), gaps=int((holes[rows] >= 2).sum()), detail=int(detail.sum()))
    return pairs, stats
