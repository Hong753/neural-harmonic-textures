"""Camera-space supervision of verified surfaces and planar regions during continuous NHT training."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nht_moge_loss import _interior, geometry_ramp
from nht_prior_depth_render import depth_normals, render_prior_depth


@torch.no_grad()
def _rendered_plane_depth(x, y, rendered_z, ids, weight, min_pixels):
    """Robustly fit 1/Z = ax + by + c per region on calibrated camera rays.

    This is the perspective ray/plane intersection equation. Fit a detached
    target each step so the loss is a point-to-plane residual for the current
    geometry. The separate calibrated depth term constrains scale and offset.
    """
    unique, group = torch.unique(ids, return_inverse=True)
    groups = len(unique)
    inverse_z = rendered_z.reciprocal()
    counts = torch.bincount(group, minlength=groups)

    def sums(columns):
        return columns.new_zeros((groups, columns.shape[1])).index_add_(0, group, columns)

    def fit(weights):
        total = torch.zeros_like(counts, dtype=weights.dtype).index_add_(0, group, weights).clamp_min(1e-8)
        coords = torch.stack((x, y, inverse_z), dim=-1)
        means = sums(coords * weights[:, None]) / total[:, None]
        cx, cy, cz = (coords - means[group]).unbind(1)
        moments = torch.stack((cx.square(), cy.square(), cx * cy, cx * cz, cy * cz), dim=-1)
        xx, yy, xy, xz, yz = (sums(weights[:, None] * moments) / total[:, None]).unbind(1)
        det = xx * yy - xy.square()
        # Neglect tiny or line-like patches whose 2D support cannot define a plane.
        usable = (counts >= min_pixels) & (det > 1e-4 * (xx + yy).square()) & (det > 0)
        divisor = torch.where(usable, det, 1.)
        a, b = (xz * yy - yz * xy) / divisor, (yz * xx - xz * xy) / divisor
        pred = means[group, 2] + a[group] * cx + b[group] * cy
        ok = usable[group] & pred.isfinite() & (pred > 0)
        return torch.where(ok, pred, inverse_z), ok

    provisional, ok = fit(weight)
    relative_error = (provisional * rendered_z - 1.).abs()
    robust = (.03 / relative_error.clamp_min(.03)) * ok
    fitted, usable = fit(weight * robust)
    return fitted.reciprocal(), usable & ok


def _weighted_loss(values, weights):
    # Divide by the pixel count: uniformly low-confidence regions contribute
    # less even when they are the only geometry in a training view.
    return (values * weights).mean()


def surface_geometry_loss(depth, alpha, view, K, *, depth_weight=.08, normal_weight=.02,
                          plane_weight=.04, lidar_weight=.025, min_pixels=24):
    """Compare rendered camera-z and its normals to a calibrated, multi-view verified target."""
    if depth.ndim != 2 or alpha.shape != depth.shape or min_pixels < 3:
        raise ValueError("Expected aligned HxW depth and alpha and at least three pixels per plane")
    if any(not math.isfinite(w) or w < 0 for w in (depth_weight, normal_weight, plane_weight, lidar_weight)):
        raise ValueError("Surface supervision weights must be finite and nonnegative")
    depth = depth.float()
    device = depth.device
    ref_z = torch.as_tensor(view.depth, device=device).detach().float()
    ref_n = torch.as_tensor(view.normal, device=device).detach().float()
    weight = torch.as_tensor(view.weight, device=device).detach().float()
    plane_ids = torch.as_tensor(view.plane_id, device=device).detach()
    K = torch.as_tensor(K, device=device).detach().float()
    if (ref_z.shape != depth.shape or weight.shape != depth.shape or plane_ids.shape != depth.shape
            or ref_n.shape != (*depth.shape, 3) or K.shape != (3, 3)):
        raise ValueError("Surface targets and renderer must share the same calibrated pixel grid")
    lidar = getattr(view, "lidar_depth", None)
    if lidar is not None:
        lidar = torch.as_tensor(lidar, device=device).detach().float()
        if lidar.shape != depth.shape:
            raise ValueError("Projected LiDAR and surface targets must use the same camera grid")

    with torch.no_grad():
        valid = ref_z.isfinite() & (ref_z > 0) & weight.isfinite() & (weight > 0)
        weight = weight.clamp(max=1)
        planar = valid & (plane_ids > 0)
        finite = depth.isfinite() & (depth > 0)
        opaque = finite & alpha.isfinite() & (alpha >= .5)
        # Coverage categories partition verified planar pixels. A nearer opaque
        # splat may be a real occluder and is counted separately from holes.
        match = opaque & ((depth - ref_z).abs() <= .05 * ref_z)
        front = opaque & (depth < .95 * ref_z)
        covered = (planar & match).sum()
        front_count = (planar & front).sum()
        plane_pixels = planar.sum()
        # A stable opaque foreground can cross an uncertain plane boundary.
        # Farther surfaces still receive a metric correction toward the target.
        occluder = (alpha >= .8) & finite & (depth < .9 * ref_z)
        anchored = torch.zeros_like(valid) if lidar is None else (
            valid & opaque & lidar.isfinite() & (lidar > 0) & ((lidar - ref_z).abs() <= .04 * ref_z))
        # A visible return corroborated by independent cameras can correct a
        # floating foreground layer. Ignore LiDAR where the image prior disagrees.
        usable = valid & opaque & (~occluder | anchored)
        depth_pixels = usable.sum()
        stats = dict(trusted_plane_pixels=plane_pixels, nonplanar_pixels=(valid & ~planar).sum(),
                     plane_at_target_depth_pixels=covered, plane_front_occluded_pixels=front_count,
                     plane_undercovered_pixels=plane_pixels - covered - front_count,
                     plane_coverage_fraction=covered / plane_pixels.clamp_min(1),
                     lidar_pixels=anchored.sum(), depth_pixels=depth_pixels, normal_pixels=depth_pixels.new_zeros(()),
                     coplanarity_pixels=depth_pixels.new_zeros(()))

    terms = []
    if depth_pixels.item() < min_pixels:
        return None, stats
    if depth_weight:
        fit = F.smooth_l1_loss(depth[usable].log(), ref_z[usable].log(), beta=.04, reduction="none")
        term = _weighted_loss(fit, weight[usable])
        terms.append(depth_weight * term)
        stats["depth_loss"] = term.detach()
    if lidar_weight and stats["lidar_pixels"].item() >= min_pixels:
        measurement = F.smooth_l1_loss(depth[anchored].log(), lidar[anchored].log(), beta=.025, reduction="none")
        term = _weighted_loss(measurement, weight[anchored])
        terms.append(lidar_weight * term)
        stats["lidar_loss"] = term.detach()

    if normal_weight and min(depth.shape) >= 3:
        with torch.no_grad():
            lengths = torch.linalg.vector_norm(ref_n, dim=-1)
            has_normal = lengths.isfinite() & (lengths > .25)
            unit = torch.where(has_normal[..., None], ref_n / lengths.clamp_min(1e-8)[..., None], 0.)
            interior = _interior(usable & has_normal, ref_z, unit, depth.detach())
            middle = plane_ids[1:-1, 1:-1]
            for neighbor in (plane_ids[:-2, 1:-1], plane_ids[2:, 1:-1],
                             plane_ids[1:-1, :-2], plane_ids[1:-1, 2:]):
                interior &= middle == neighbor
        normals, stencil = depth_normals(torch.where(finite, depth, 0.), K)
        mask = interior & stencil[1:-1, 1:-1]
        stats["normal_pixels"] = mask.sum()
        if stats["normal_pixels"].item() >= min_pixels:
            dot = (normals[1:-1, 1:-1][mask] * unit[1:-1, 1:-1][mask]).sum(-1)
            term = _weighted_loss(1. - dot.abs().clamp_max(1.), weight[1:-1, 1:-1][mask])
            terms.append(normal_weight * term)
            stats["normal_loss"] = term.detach()

    if plane_weight:
        # Disconnected background visible through a gap must not tilt the fit.
        support = planar & usable & (depth.detach() <= 1.20 * ref_z)
        row, col = torch.where(support)
        if len(row) >= min_pixels:
            x = (col + .5 - K[0, 2]) / K[0, 0]
            y = (row + .5 - K[1, 2]) / K[1, 1]
            z = depth[row, col]
            conf = weight[row, col]
            fitted, good = _rendered_plane_depth(x, y, z.detach(), plane_ids[row, col], conf, min_pixels)
            stats["coplanarity_pixels"] = good.sum()
            if stats["coplanarity_pixels"].item() >= min_pixels:
                distance = F.smooth_l1_loss(z[good].log(), fitted[good].log(), beta=.02, reduction="none")
                term = _weighted_loss(distance, conf[good])
                terms.append(plane_weight * term)
                stats["coplanarity_loss"] = term.detach()

    return sum(terms) if terms else None, stats


class SurfaceSupervision:
    def __init__(self, targets, *, directory, near_plane, far_plane, geometry_stop,
                 every=4, start=1000, ramp=3000, depth_weight=.08, normal_weight=.02,
                 plane_weight=.04, lidar_weight=.025, growth=None):
        self.targets = targets
        self.views = np.asarray(sorted(targets.views))
        if not len(self.views) or every < 1 or start < 0 or ramp < 0 or not 0 < near_plane < far_plane:
            raise ValueError("Expected surface targets, valid rendering bounds and a geometry schedule")
        self.rng = np.random.default_rng(142)
        self.stats_file = Path(directory) / "stats/surface_updates.jsonl"
        self.stats_file.parent.mkdir(parents=True, exist_ok=True)
        self.near_plane, self.far_plane, self.stop = near_plane, far_plane, geometry_stop
        self.start, self.ramp, self.every = start, ramp, every
        self.weights = dict(depth_weight=depth_weight, normal_weight=normal_weight, plane_weight=plane_weight,
                            lidar_weight=lidar_weight)
        self.growth = growth
        self.attempts = self.applied = 0

    def metadata(self):
        return dict(start_step=self.start, ramp_steps=self.ramp, stop_step_exclusive=self.stop,
                    every=self.every, accepted_views=len(self.views), observed_updates=self.attempts,
                    applied_updates=self.applied, measurements_file="stats/surface_updates.jsonl",
                    coverage_depth_relative_tolerance=.05, coverage_min_alpha=.5, **self.weights)

    def loss(self, step, splats):
        ramp_weight = geometry_ramp(step, self.start, self.ramp, self.stop)
        if ramp_weight == 0 or (step - self.start) % self.every:
            return None
        # Shuffle without replacement on a private RNG so the RGB sampler and
        # population policy are independent of this auxiliary camera sequence.
        offset = self.attempts % len(self.views)
        if offset == 0:
            self.rng.shuffle(self.views)
        view = self.targets.views[int(self.views[offset])]
        self.attempts += 1
        h, w = view.depth.shape
        device = splats["means"].device
        K = torch.as_tensor(view.K, device=device, dtype=torch.float32)
        c2w = torch.as_tensor(view.c2w, device=device, dtype=torch.float32)
        depth, alpha = render_prior_depth(splats, c2w, K, width=w, height=h,
                                          near_plane=self.near_plane, far_plane=self.far_plane)
        loss, stats = surface_geometry_loss(depth, alpha, view, K, **self.weights)
        if self.growth is not None:
            with torch.no_grad():
                self.growth.observe(step, view, depth.detach(), alpha.detach())
        if loss is not None:
            loss = ramp_weight * loss
            self.applied += 1
        record = {key: value.item() for key, value in stats.items()}
        record.update(update=step + 1, image=view.name, geometry_ramp=ramp_weight,
                      weighted_loss=loss.detach().item() if loss is not None else None)
        with self.stats_file.open("a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        if self.attempts == 1 or self.attempts % len(self.views) == 0:
            print(f"Surface update {step + 1}: {self.applied}/{self.attempts} geometry gradients; "
                  f"{view.name} | {record['plane_at_target_depth_pixels']:,}/{record['trusted_plane_pixels']:,} "
                  f"plane pixels covered | {record['plane_front_occluded_pixels']:,} in front", flush=True)
        return loss
