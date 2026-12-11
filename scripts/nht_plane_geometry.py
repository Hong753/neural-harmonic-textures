"""Soft LiDAR plane constraints for continuous NHT geometry in the training frame."""

import math

import numpy as np
import torch
from torch.nn import functional as F


def _local_normal(quats, normals):
    """Apply the inverse of the splat's wxyz rotation to a world-space normal."""
    q = F.normalize(quats, dim=-1)
    v = -q[:, 1:]
    t = 2 * torch.cross(v, normals, dim=-1)
    return normals + q[:, :1] * t + torch.cross(v, t, dim=-1)


class PlanarGeometry:
    def __init__(self, prior, *, device, seed=42, native_points=None, sample_size=32768,
                 center_weight=0.002, normal_weight=0.003, thickness_weight=0.001,
                 target_aspect=0.35):
        self.labels = np.asarray(prior["labels"])
        self.confidence = np.asarray(prior["confidence"])
        self.tolerance = float(prior["tolerance"])
        planes = np.asarray(prior["planes"], dtype=np.float32)
        if self.labels.ndim != 1 or self.labels.dtype.kind != "i" or self.confidence.shape != self.labels.shape:
            raise ValueError("Expected one signed plane ID and confidence value per native LiDAR row")
        if planes.ndim != 2 or planes.shape[1] != 4 or not np.isfinite(planes).all():
            raise ValueError("Expected finite plane coefficients [nx, ny, nz, d]")
        if len(self.labels) and (self.labels.min() < -1 or self.labels.max() >= len(planes)):
            raise ValueError("Plane ID out of bounds")
        if (not np.isfinite(self.confidence).all() or np.any(self.confidence < 0)
                or np.any(self.confidence > 1)):
            raise ValueError("Plane confidence must be in [0,1]")
        norms = np.linalg.norm(planes[:, :3], axis=1)
        if not np.allclose(norms, 1., atol=0.005) or not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("Expected unit plane normals and a positive finite fit tolerance")
        if sample_size < 1 or not 0 < target_aspect < 1:
            raise ValueError("Expected a positive sample budget and aspect ratio in (0,1)")
        if not all(math.isfinite(w) and w >= 0 for w in (center_weight, normal_weight, thickness_weight)):
            raise ValueError("Expected finite nonnegative regularization weights")
        self.planes = torch.as_tensor(planes / norms[:, None], dtype=torch.float32, device=device)
        self.native_points = None if native_points is None else np.asarray(native_points)
        if self.native_points is not None and self.native_points.shape != (len(self.labels), 3):
            raise ValueError("Native XYZ must use the same row order as the plane labels")
        self.sample_size = sample_size
        self.center_weight = center_weight
        self.normal_weight = normal_weight
        self.thickness_weight = thickness_weight
        self.target_aspect = target_aspect
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.initialized_rows = None

    def metadata(self):
        return dict(sample_size=self.sample_size, center_weight=self.center_weight,
                    normal_weight=self.normal_weight, thickness_weight=self.thickness_weight,
                    target_aspect=self.target_aspect, tolerance=self.tolerance,
                    center_deadband_in_tolerances=0.5, normal_drift_fade_in_tolerances=[2, 6],
                    native_support_fade_in_tolerances=[6, 12] if self.native_points is not None else None,
                    init_confidence_threshold=0.7, init_normal_scale_factor_at_confidence_one=0.6,
                    initialized_rows=self.initialized_rows,
                    num_planes=len(self.planes), assigned_native_rows=int(np.count_nonzero(self.labels >= 0)),
                    loss_normalization="per_sampled_active_row", seed=self.seed)

    def _sample(self, count, rng):
        if count <= self.sample_size:
            return np.arange(count)
        return rng.integers(count, size=self.sample_size)

    def _targets(self, xyz, sampled, ancestors):
        """Use only CPU gathers for ancestry; GPU work scales with sampled rows."""
        # Camera-guided births have no native LiDAR row.
        native = ancestors >= 0
        sampled, ancestors = sampled[native], ancestors[native]
        label = self.labels[ancestors]
        confidence = self.confidence[ancestors]
        valid = (label >= 0) & (confidence > 0)
        rows = torch.as_tensor(sampled[valid], device=xyz.device, dtype=torch.long)
        plane_ids = torch.as_tensor(label[valid], device=xyz.device, dtype=torch.long)
        plane = self.planes.index_select(0, plane_ids).to(dtype=xyz.dtype)
        weight = torch.as_tensor(confidence[valid], dtype=xyz.dtype, device=xyz.device)
        current = xyz.index_select(0, rows)
        normal = plane[:, :3]
        signed_distance = (current * normal).sum(-1) + plane[:, 3]
        # Detach acceptance so optimization cannot escape supervision by lowering
        # its weight. A displaced child eventually reverts to ordinary NHT.
        residual = signed_distance.detach().abs() / self.tolerance
        weight = weight * ((6 - residual) / 4).clamp(0, 1)
        if self.native_points is not None:
            anchor = torch.as_tensor(self.native_points[ancestors[valid]], dtype=xyz.dtype, device=xyz.device)
            drift = torch.linalg.vector_norm(current.detach() - anchor, dim=-1) / self.tolerance
            weight = weight * ((12 - drift) / 6).clamp(0, 1)
        return rows, normal, signed_distance, weight

    @torch.no_grad()
    def initialize_splats(self, splats):
        """Set planar shape on fresh, isotropic, one-splat-per-native-row initialization."""
        xyz = splats["means"]
        if self.initialized_rows is not None or len(xyz) != len(self.labels):
            raise ValueError("Planar shape initialization requires a fresh native-row population")
        count = 0
        for start in range(0, len(xyz), 131072):
            draw = np.arange(start, min(start + 131072, len(xyz)))
            rows, normal, _, weight = self._targets(xyz, draw, draw)
            trusted = weight >= 0.7
            rows, normal, weight = rows[trusted], normal[trusted], weight[trusted]
            if not len(rows):
                continue
            q = F.normalize(splats["quats"].index_select(0, rows), dim=1)
            # Express the target in the current local frame. The sign giving the
            # smallest rotation is sufficient for a two-sided plane normal.
            local = _local_normal(q, normal)
            axis = local.abs().argmax(dim=1, keepdim=True)
            target = local * local.gather(1, axis).sign()
            basis = torch.zeros_like(local).scatter_(1, axis, 1)
            # Right-compose q with the shortest rotation from basis to target;
            # any original twist around the chosen axis is retained.
            delta = F.normalize(torch.cat([1 + target.gather(1, axis),
                                           torch.cross(basis, target, dim=1)], 1), dim=1)
            qw, qv = q[:, :1], q[:, 1:]
            dw, dv = delta[:, :1], delta[:, 1:]
            oriented = torch.cat((qw * dw - (qv * dv).sum(1, keepdim=True),
                                  qw * dv + dw * qv + torch.cross(qv, dv, dim=1)), 1)
            splats["quats"][rows] = F.normalize(oriented, dim=1)
            splats["scales"][rows, axis[:, 0]] += math.log(0.6) * weight
            count += len(rows)
        self.initialized_rows = count
        return count

    def loss(self, splats, active_ids, step, warmup_steps, geometry_stop):
        """Zero-based step; geometry_stop is the first appearance-only step."""
        start = min(1000, warmup_steps // 2)
        if step < start or step >= geometry_stop or not len(self.planes):
            return None
        xyz = splats["means"]
        if len(active_ids) != len(xyz):
            raise ValueError("LiDAR ancestry and active splat count differ")
        draw = self._sample(len(xyz), self.rng)
        rows, normal, distance, weight = self._targets(xyz, draw, active_ids[draw])
        if not len(rows):
            return None
        local = _local_normal(splats["quats"].index_select(0, rows), normal)
        # Isotropic initial splats have no shortest axis. Pick the principal
        # direction already nearest the plane normal and learn that axis' width.
        cos2, axis = local.square().max(dim=-1)
        scale = splats["scales"].index_select(0, rows)
        log_width = scale.gather(1, axis[:, None]).squeeze(1)
        tangent_min = torch.minimum(scale.gather(1, ((axis + 1) % 3)[:, None]).squeeze(1),
                                    scale.gather(1, ((axis + 2) % 3)[:, None]).squeeze(1)).detach()
        excess = (log_width - tangent_min - math.log(self.target_aspect)).clamp_min(0)
        thickness = F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="none")
        per_row = self.normal_weight * (1 - cos2.clamp_max(1)) + self.thickness_weight * thickness
        if step >= warmup_steps:
            residual = (distance.abs() / self.tolerance - 0.5).clamp_min(0)
            center = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none")
            per_row = per_row + self.center_weight * center
        ramp = min(1., (step - start + 1) / max(1, min(2000, warmup_steps // 2)))
        return ramp * (per_row * weight).sum() / len(draw)

    @torch.no_grad()
    def tangent_children(self, child_xyz, parent_xyz, ancestor_ids):
        """Blend away the normal displacement of a split at a trusted parent."""
        if len(child_xyz) != len(ancestor_ids) or child_xyz.shape != parent_xyz.shape:
            raise ValueError("Expected one parent and one LiDAR ancestor per proposed child")
        if not len(child_xyz) or not len(self.planes):
            return child_xyz
        selected = np.arange(len(ancestor_ids))
        rows, normal, _, weight = self._targets(parent_xyz, selected, ancestor_ids)
        delta = child_xyz.index_select(0, rows) - parent_xyz.index_select(0, rows)
        normal_step = (delta * normal).sum(dim=-1) * weight
        result = child_xyz.clone()
        result[rows] -= normal * normal_step[:, None]
        return result

    @torch.no_grad()
    def diagnostics(self, splats, active_ids):
        """Deterministic bounded sample, independent of the optimization sampler."""
        xyz = splats["means"]
        if len(active_ids) != len(xyz):
            raise ValueError("LiDAR ancestry and active splat count differ")
        draw = self._sample(len(xyz), np.random.default_rng(self.seed))
        rows, normal, dist, weight = self._targets(xyz, draw, active_ids[draw])
        stats = dict(sampled_rows=len(draw), labeled_rows=len(rows),
                     trusted_rows=int((weight > 0).sum().item()))
        if len(rows):
            # Include out-of-support labels in the distance percentiles, so
            # apparent improvements cannot be produced by dropping worse rows.
            residual = dist.abs() / self.tolerance
            stats["abs_plane_distance_p50_in_tolerances"] = float(residual.median())
            stats["abs_plane_distance_p90_in_tolerances"] = float(torch.quantile(residual, 0.9))
            scale, axis = splats["scales"].index_select(0, rows).sort(dim=1)
            aspect = (scale[:, 0] - scale[:, 1]).exp()
            stats["thin_to_second_axis_p50"] = float(aspect.median())
            thin = aspect < 0.85
            if thin.any():
                cos = _local_normal(splats["quats"].index_select(0, rows), normal).gather(1, axis[:, :1])
                angle = torch.rad2deg(cos.squeeze(1)[thin].abs().clamp_max(1).acos())
                stats["short_axis_normal_degrees_p50_for_thin_splats"] = float(angle.median())
        return stats
