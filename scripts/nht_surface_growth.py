"""Seed verified image-space planes in holes of the *current* NHT surface."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree
import torch
from tqdm import tqdm

from nht_prior_depth_render import render_prior_depth


def _array(value):
    return value.detach().float().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _local_surface(view):
    """Reject discontinuities and unstable normals outside accepted plane masks."""
    depth, normals = view.depth, view.normal
    interior = ((view.plane_id[1:-1, 1:-1] == 0) & (view.weight[1:-1, 1:-1] >= .63))
    for neighbors in (np.s_[:-2, 1:-1], np.s_[2:, 1:-1], np.s_[1:-1, :-2], np.s_[1:-1, 2:]):
        interior &= ((view.plane_id[neighbors] == 0) & (view.weight[neighbors] > 0)
                     & (abs(depth[neighbors] - depth[1:-1, 1:-1]) <= .05 * depth[1:-1, 1:-1])
                     & (abs(np.einsum("ijk,ijk->ij", normals[neighbors], normals[1:-1, 1:-1])) >= .94))
    result = np.zeros_like(depth, dtype=bool)
    result[1:-1, 1:-1] = interior
    return result


def coverage_deficit(view, rendered_z, alpha, *, include_nonplanar=False):
    """Score trusted pixels with too little opacity or a missing front surface."""
    z, alpha = _array(rendered_z), _array(alpha)
    ref, labels = view.depth, view.plane_id
    if z.shape != ref.shape or alpha.shape != ref.shape:
        raise ValueError("Coverage and prior must be on the same camera grid")
    finite_z = np.isfinite(z) & (z > 0)
    reliable = ((view.weight > 0) & np.isfinite(view.weight) & np.isfinite(ref)
                & (ref > 0) & np.isfinite(alpha) & np.isfinite(view.normal).all(axis=-1)
                & (np.square(view.normal).sum(axis=-1) > .5))
    # Avoid bridging adjacent planes and mask boundaries.
    region = ((labels > 0) & (minimum_filter(labels, size=3, mode="constant", cval=0) == labels)
              & (maximum_filter(labels, size=3, mode="constant", cval=0) == labels))
    if include_nonplanar:
        region |= _local_surface(view)
    reliable &= region
    front = finite_z & (alpha >= .05) & (z < .95 * ref)
    lidar = view.lidar_depth
    front |= np.isfinite(lidar) & (lidar > 0) & (lidar < .95 * ref)
    ratio = np.divide(z, ref, where=reliable & finite_z, out=np.ones_like(ref, dtype=np.float32))
    behind = ((ratio - 1.05) / .10).clip(0, 1)
    low_alpha = (1 - alpha / .55).clip(0, 1)
    deficit = np.maximum(low_alpha, behind) * view.weight
    return np.where(reliable & ~front, deficit, 0).astype(np.float32)


@dataclass
class Proposals:
    xyz: np.ndarray
    normals: np.ndarray
    radius: np.ndarray
    score: np.ndarray
    planar: np.ndarray

    def take(self, ids):
        return Proposals(self.xyz[ids], self.normals[ids], self.radius[ids], self.score[ids], self.planar[ids])


def _proposals(view, deficit, count, scene_scale, rng):
    pixels = np.flatnonzero(deficit)
    if not len(pixels) or count == 0:
        return None
    if len(pixels) > count:
        weights = deficit.ravel()[pixels].astype(np.float64)
        pixels = rng.choice(pixels, count, replace=False, p=weights / weights.sum())
    v, u = np.unravel_index(pixels, deficit.shape)
    K, c2w = view.K, view.c2w
    rays = np.stack(((u + .5 - K[0, 2]) / K[0, 0], (v + .5 - K[1, 2]) / K[1, 1],
                     np.ones(len(u))), axis=1)
    z = view.depth[v, u]
    xyz = (rays * z[:, None]) @ c2w[:3, :3].T + c2w[:3, 3]
    n_cam = view.normal[v, u].astype(np.float64)
    n_cam /= np.linalg.norm(n_cam, axis=1, keepdims=True)
    normals = n_cam @ c2w[:3, :3].T
    incidence = abs((rays * n_cam).sum(1)) / np.linalg.norm(rays, axis=1)
    radius = 2 * z / np.sqrt(K[0, 0] * K[1, 1] * incidence.clip(.2, 1.))
    radius = radius.clip(scene_scale * .00025, scene_scale * .02)
    return Proposals(xyz.astype(np.float32), normals.astype(np.float32),
                     radius.astype(np.float32), deficit[v, u], view.plane_id[v, u] > 0)


def _nearest_live(splats, proposals, chunk=262144):
    """Nearest appreciably opaque center. Bound host memory independently of the native scan."""
    n = len(proposals.xyz)
    distance, row = np.full(n, np.inf), np.full(n, -1, dtype=np.int64)
    for start in range(0, len(splats["means"]), chunk):
        section = slice(start, start + chunk)
        xyz = _array(splats["means"][section])
        logits = _array(splats["opacities"][section]).reshape(-1)
        live = np.flatnonzero(np.isfinite(xyz).all(axis=1) & (logits > math.log(.035 / .965)))
        if not len(live):
            continue
        points = xyz[live]
        search = 6 * float(proposals.radius.max())
        near_box = ((proposals.xyz >= points.min(0) - search)
                    & (proposals.xyz <= points.max(0) + search)).all(1)
        query_rows = np.flatnonzero(near_box & (distance > 0))
        if not len(query_rows):
            continue
        d, local_id = cKDTree(points).query(proposals.xyz[query_rows], distance_upper_bound=search, workers=4)
        closer = d < distance[query_rows]
        updated = query_rows[closer]
        row[updated] = start + live[local_id[closer]]
        distance[updated] = d[closer]
    return distance, row


def _deduplicate(proposals, eligible, limit, rng):
    """Suppress cross-camera repeats in world space in confidence-weighted order."""
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return ids
    # Exponential race samples this weighted order without replacement.
    order = np.argsort(rng.exponential(size=len(ids)) / proposals.score[ids])
    xyz, radii = proposals.xyz[ids], proposals.radius[ids]
    tree = cKDTree(xyz)
    taken = np.zeros(len(ids), dtype=bool)
    chosen = np.zeros(len(ids), dtype=bool)
    result = []
    for j in order:
        if taken[j]:
            continue
        neighbors = tree.query_ball_point(xyz[j], float(radii[j]))
        if chosen[neighbors].any():
            continue
        result.append(ids[j])
        chosen[j] = True
        if len(result) == limit:
            break
        taken[neighbors] = True
    return np.asarray(result, dtype=np.int64)


@torch.no_grad()
def _birth_values(runner, proposals, donor, distance, rng):
    splats = runner.splats
    xyz = torch.as_tensor(proposals.xyz).to(splats["means"])
    normal = torch.nn.functional.normalize(torch.as_tensor(proposals.normals).to(xyz), dim=1)
    normal = torch.where(normal[:, 2:] < 0, -normal, normal)
    q = torch.stack((1 + normal[:, 2], -normal[:, 1], normal[:, 0], torch.zeros_like(normal[:, 0])), 1)
    q = torch.nn.functional.normalize(q, dim=1)
    radius = torch.as_tensor(proposals.radius).to(xyz)
    scales = torch.stack((.8 * radius, .8 * radius, .12 * radius), dim=1).log()
    alpha = torch.as_tensor(.20 + .15 * proposals.score.clip(0., 1.)).to(splats["opacities"])
    logits = torch.logit(alpha).reshape(len(alpha), *splats["opacities"].shape[1:])
    feature = splats["features"]
    cfg = runner.cfg
    # NHT stores learned harmonic phases; raw image RGB is not a valid latent code.
    features = torch.as_tensor(rng.uniform(cfg.deferred_features_init_min, cfg.deferred_features_init_max,
                                           size=(len(xyz), *feature.shape[1:])).astype(np.float32)).to(feature)
    plausible = np.flatnonzero((donor >= 0) & (distance <= 6 * proposals.radius))
    if len(plausible):
        idx = torch.as_tensor(plausible, device=xyz.device)
        src = torch.as_tensor(donor[plausible], device=xyz.device)
        delta = splats["means"][src] - xyz[idx]
        # Reject opposite surfaces of thin walls when inheriting an appearance code.
        same_plane = (delta * normal[idx]).sum(1).abs() <= .35 * radius[idx]
        features[idx[same_plane]] = feature[src[same_plane]]
    return dict(means=xyz, quats=q.to(splats["quats"]), scales=scales.to(splats["scales"]),
                opacities=logits, features=features)


class SurfaceGrowth:
    def __init__(self, targets, *, scene_scale, near_plane, far_plane,
                 max_initial=131072, max_births=16384, refine_views=24, seed=527, stats_dir=None):
        if (not np.isfinite(scene_scale) or scene_scale <= 0 or not 0 < near_plane < far_plane
                or min(max_initial, max_births, refine_views) < 1 or not len(targets.views)):
            raise ValueError("Invalid scene, camera bounds or per-event surface budget")
        self.targets, self.scene_scale = targets, scene_scale
        self.near_plane, self.far_plane = near_plane, far_plane
        self.max_initial, self.max_births, self.refine_views = max_initial, max_births, refine_views
        self.rng = np.random.default_rng(seed)
        self.camera_ids, self.observed = {}, {}
        self.stats_dir = stats_dir
        self.events = []

    def observe(self, step, view, rendered_z, alpha):
        """Remember cameras with missed trusted surface area since the last event."""
        deficit = coverage_deficit(view, rendered_z, alpha, include_nonplanar=True)
        self.observed[view.name] = float(deficit.mean())

    @torch.no_grad()
    def _grow(self, runner, ids, limit, update, candidate_ids):
        proposals = []
        # Divide a fixed reservoir across views, including when the number of cameras exceeds it.
        total_proposals = 4 * limit
        each, extra = divmod(total_proposals, len(ids)) if len(ids) else (0, 0)
        bonus = set(self.rng.choice(len(ids), extra, replace=False).tolist()) if extra else set()
        visited, missing = 0, 0
        visits = tqdm(ids, desc="Plane-guided initial coverage", unit="view") if update == 0 else ids
        for offset, camera_id in enumerate(visits):
            view = self.targets.views[camera_id]
            self.camera_ids[view.name] = camera_id
            h, w = view.depth.shape
            z, alpha = render_prior_depth(runner.splats, torch.as_tensor(view.c2w), torch.as_tensor(view.K),
                                          width=w, height=h, near_plane=self.near_plane, far_plane=self.far_plane)
            deficit = coverage_deficit(view, z, alpha, include_nonplanar=update > 0)
            visited += 1
            missing += np.count_nonzero(deficit)
            group = _proposals(view, deficit, each + (offset in bonus), self.scene_scale, self.rng)
            if group is not None:
                proposals.append(group)
        count, candidates, plane_count = 0, 0, 0
        if proposals:
            batch = Proposals(*(np.concatenate([getattr(p, name) for p in proposals])
                                for name in ("xyz", "normals", "radius", "score", "planar")))
            candidates = len(batch.xyz)
            distance, donor = _nearest_live(runner.splats, batch)
            selected = _deduplicate(batch, distance > .8 * batch.radius, limit, self.rng)
            if len(selected):
                values = _birth_values(runner, batch.take(selected), donor[selected], distance[selected], self.rng)
                runner.lidar_growth.add_surface_seeds(runner, values)
                count = len(selected)
                plane_count = int(batch.planar[selected].sum())
        event = dict(update=int(update), rendered_views=visited, deficit_pixels=int(missing),
                     proposed=candidates, born=count, plane_births=plane_count, nonplanar_births=count-plane_count,
                     population=len(runner.splats["means"]))
        self.events.append(event)
        stats = self.stats_dir if self.stats_dir is not None else getattr(runner, "stats_dir", None)
        if stats is not None:
            directory = Path(stats)
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "surface_growth.jsonl").open("a") as output:
                output.write(json.dumps(dict(**event, candidate_camera_ids=list(map(int, candidate_ids)),
                                             selected_camera_ids=list(map(int, ids)))) + "\n")
        print(f"Update {update}: surface births {count:,} ({plane_count:,} planar) from {missing:,} undercovered pixels "
              f"in {visited:,} cameras. Population: {len(runner.splats['means']):,}.", flush=True)
        return count

    def initialize(self, runner):
        if self.events:
            raise RuntimeError("Surface bootstrap already ran")
        ids = sorted(self.targets.views)
        return self._grow(runner, ids, self.max_initial, 0, ids)

    def refine(self, runner, update):
        if not self.events:
            raise RuntimeError("Surface bootstrap must precede refinement")
        positive = [name for name, score in self.observed.items() if score > 0]
        candidate_ids = [self.camera_ids[name] for name in positive]
        if len(positive) > self.refine_views:
            scores = np.asarray([self.observed[name] for name in positive])
            picked = self.rng.choice(len(positive), self.refine_views, replace=False, p=scores / scores.sum())
            positive = [positive[i] for i in picked]
        ids = [self.camera_ids[name] for name in positive]
        count = self._grow(runner, ids, self.max_births, update, candidate_ids)
        self.observed.clear()
        return count

    def metadata(self):
        return dict(max_initial_births=self.max_initial, max_births_per_refinement=self.max_births,
                    max_refine_views=self.refine_views, proposed_per_birth=4, events=list(self.events),
                    source="verified_camera_planes_and_locally_consistent_multiview_depth",
                    initial_plane_only=True, nonplanar_min_weight=.63, nonplanar_max_local_depth_change=.05,
                    nonplanar_min_local_normal_cosine=.94, live_opacity_threshold=.035,
                    measurements_file="stats/surface_growth.jsonl")
