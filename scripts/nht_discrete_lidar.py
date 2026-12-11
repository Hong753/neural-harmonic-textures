"""Periodic pruning and local cloning of native LiDAR-initialized NHT Gaussians."""

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from nht_population import resize_population


class LidarSplitGrowth:
    """Match the prune/parent rule between discrete and continuous geometry.

    In discrete mode each active row owns exactly one native scan row. Pruned
    rows return to the candidate pool for later events. Continuous mode tracks
    the native ancestor of each Gaussian while allowing its XYZ to move.
    """

    def __init__(self, points, initial_ids=None, *, mode, seed=42, fraction=0.01, min_opacity=0.005):
        self.points = np.asarray(points)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or not len(self.points):
            raise ValueError("Expected a nonempty normalized LiDAR XYZ cloud")
        if mode not in ("discrete", "continuous") or not 0 < fraction <= 1 or not 0 < min_opacity < 1:
            raise ValueError("Invalid LiDAR growth mode, split fraction or opacity threshold")
        dtype = np.int32 if len(self.points) <= np.iinfo(np.int32).max else np.int64
        if initial_ids is None:
            self._ids = np.arange(len(self.points), dtype=dtype)
        else:
            ids = np.asarray(initial_ids)
            if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu":
                raise ValueError("Expected a nonempty vector of integer LiDAR row IDs")
            if ids.min() < 0 or ids.max() >= len(self.points):
                raise ValueError("Seed row is outside the LiDAR cloud")
            self._ids = ids.astype(dtype, copy=True)
        self._vacant = None
        if mode == "discrete":
            self._vacant = np.ones(len(self.points), dtype=bool)
            self._vacant[self._ids] = False
            if len(self.points) - np.count_nonzero(self._vacant) != len(self._ids):
                raise ValueError("Initial discrete LiDAR row IDs must be unique")
        self.mode = mode
        self.initial_count = len(self._ids)
        self.fraction = fraction
        self.min_opacity = min_opacity
        selection_seed, placement_seed = np.random.SeedSequence(seed).spawn(2)
        self.selection_rng = np.random.default_rng(selection_seed)
        self.placement_rng = np.random.default_rng(placement_seed)
        self.events = 0
        self.pruned_total = self.cloned_total = 0
        self._surface_seeds = np.empty((0, 3), dtype=self.points.dtype)

    @property
    def active_ids(self):
        """Native row if nonnegative. Negative -(i+1) indexes a camera-guided seed."""
        return self._ids

    def metadata(self):
        return {
            "mode": self.mode, "source_points": len(self.points), "initial_points": self.initial_count,
            "active_points": len(self._ids), "refine_events": self.events, "pruned_total": self.pruned_total,
            "cloned_total": self.cloned_total, "per_event_fraction": self.fraction,
            "surface_seeds_total": len(self._surface_seeds),
            "min_opacity": self.min_opacity, "first_event": "prune_only",
            "parent_priority": "positive_opacity_adam_exp_avg_sq", "candidate_multiplier": 4,
            "placement": ("prior_vacancy_within_three_parent_sigmas" if self.mode == "discrete"
                          else "half_sigma_along_longest_principal_axis"),
        }

    @torch.no_grad()
    def add_surface_seeds(self, runner, values):
        """Append camera-guided rows with separate ancestry, preserving optimizer bindings."""
        if self.mode != "continuous" or len(runner.splats["means"]) != len(self._ids):
            raise ValueError("Surface seeds require a synchronized continuous LiDAR population")
        xyz = values["means"]
        if not len(xyz):
            return
        end = len(self._surface_seeds) + len(xyz)
        id_dtype = np.int64 if end > np.iinfo(self._ids.dtype).max else self._ids.dtype
        seed_ids = -np.arange(len(self._surface_seeds) + 1, end + 1, dtype=id_dtype)
        ids = np.concatenate((self._ids, seed_ids))
        anchors = np.concatenate((self._surface_seeds, xyz.detach().cpu().numpy()))
        keep = torch.ones(len(self._ids), dtype=torch.bool, device=xyz.device)
        parents = torch.empty(0, dtype=torch.long, device=xyz.device)
        resize_population(runner, keep, parents, birth_values=values)
        self._ids, self._surface_seeds = ids, anchors

    def _parents(self, runner, alpha, survivors):
        count = len(alpha)
        budget = max(1, int(survivors * self.fraction))
        proposed = min(count, 4 * budget)
        if proposed == count:
            ids = self.selection_rng.permutation(count)
        else:
            # Bounded workspace for >2^24 rows. Keep distinct proposals in
            # their draw order; that order breaks score ties reproducibly.
            draws = self.selection_rng.integers(count, size=proposed)
            _, first = np.unique(draws, return_index=True)
            ids = draws[np.sort(first)]
        opacity = runner.splats["opacities"]
        moment = runner.optimizers["opacities"].state.get(opacity, {}).get("exp_avg_sq")
        if moment is None:
            return np.empty(0, dtype=np.int64)
        rows = torch.as_tensor(ids, device=moment.device, dtype=torch.long)
        score = moment.view(-1).index_select(0, rows)
        # Require each branch's redistributed opacity to survive the next prune.
        min_parent_alpha = self.min_opacity * (2 - self.min_opacity)
        eligible = ((alpha[rows] > min_parent_alpha) & (score > 0) & torch.isfinite(score)).cpu().numpy()
        eligible = np.flatnonzero(eligible)
        order = np.argsort(-score.cpu().numpy()[eligible], kind="stable")
        return ids[eligible[order[:budget]]]

    def _vacant_neighbors(self, runner, parents):
        """Assign each child a unique nearby vacant row, preserving parent priority."""
        vacant = np.flatnonzero(self._vacant)
        if not len(vacant) or not len(parents):
            return parents[:0], vacant[:0]
        proposed = min(len(vacant), 4 * len(parents))
        vacancies = self.placement_rng.choice(vacant, size=proposed, replace=False)
        tree = cKDTree(self.points[vacancies])
        k = min(8, proposed)
        dist, neighbor = tree.query(self.points[self._ids[parents]], k=list(range(1, k + 1)), workers=4)
        scales = runner.splats["scales"]
        rows = torch.as_tensor(parents, device=scales.device, dtype=torch.long)
        radius = 3 * scales.index_select(0, rows).amax(dim=1).exp().cpu().numpy()

        assigned = np.full(len(parents), -1, dtype=np.int64)
        available = np.ones(proposed, dtype=bool)
        for rank in range(k):
            slots = neighbor[:, rank]
            want = np.flatnonzero((assigned < 0) & (dist[:, rank] <= radius) & available[slots])
            # For competing requests at this rank the earlier (higher-score)
            # parent wins. Only unresolved parents continue to the next neighbor.
            _, first = np.unique(slots[want], return_index=True)
            winners = want[first]
            assigned[winners] = slots[winners]
            available[slots[winners]] = False
        chosen = assigned >= 0
        return parents[chosen], vacancies[assigned[chosen]]

    def _continuous_xyz(self, splats, rows):
        scales = splats["scales"].index_select(0, rows)
        longest, axis = scales.max(dim=1, keepdim=True)
        unit = torch.zeros_like(scales).scatter_(1, axis, 1.0)
        # World-space Gaussian principal axis, using the trainer's wxyz quaternions.
        q = F.normalize(splats["quats"].index_select(0, rows), dim=-1)
        t = 2 * torch.cross(q[:, 1:], unit, dim=-1)
        direction = unit + q[:, :1] * t + torch.cross(q[:, 1:], t, dim=-1)
        signs = self.placement_rng.choice([-1, 1], size=(len(rows), 1))
        offsets = 0.5 * longest.exp() * direction * torch.as_tensor(signs, device=rows.device)
        return splats["means"].index_select(0, rows) + offsets

    @torch.no_grad()
    def grow(self, runner, step=None):
        """Run after Adam and before evaluation; return the number of children."""
        splats = runner.splats
        count = len(self._ids)
        if len(splats["means"]) != count or (self.mode == "discrete" and splats["means"].requires_grad):
            raise ValueError("Wrong position policy or unsynchronized LiDAR ancestry")
        alpha = splats["opacities"].view(-1).sigmoid()
        if not torch.isfinite(alpha).all():
            raise FloatingPointError("Non-finite opacity in LiDAR refinement")
        keep = alpha > self.min_opacity
        if not keep.any():
            # Keep one ancestor so an otherwise empty scene can still receive gradients.
            keep[alpha.argmax()] = True
        keep_cpu = keep.cpu().numpy()
        survivors = int(keep_cpu.sum())
        pruned = count - survivors
        parents = self._parents(runner, alpha, survivors) if self.events else np.empty(0, dtype=np.int64)
        if self.mode == "discrete":
            parents, child_ids = self._vacant_neighbors(runner, parents)
        else:
            child_ids = self._ids[parents]
        rows = torch.as_tensor(parents, device=alpha.device, dtype=torch.long)
        child_values, parent_values = {}, {}
        if len(rows):
            # Redistribute peak opacity as in an MCMC split. The equality
            # 1 - (1 - a_branch)^2 = a_parent applies to co-located peaks;
            # after placement, the rendered image will in general change.
            logits = splats["opacities"].index_select(0, rows)
            branch_logits = logits - F.softplus(0.5 * F.softplus(logits))
            branch_alpha = branch_logits.sigmoid().view(-1, 1)
            correction = ((2 - branch_alpha) / (2 - branch_alpha / math.sqrt(2))).log()
            branch_scales = splats["scales"].index_select(0, rows) + correction
            parent_values = {"opacities": branch_logits, "scales": branch_scales}
            if self.mode == "discrete":
                xyz = torch.as_tensor(self.points[child_ids], device=rows.device, dtype=splats["means"].dtype)
            else:
                xyz = self._continuous_xyz(splats, rows)
                planar = getattr(runner, "planar_geometry", None)
                if planar is not None:
                    xyz = planar.tangent_children(xyz, splats["means"].index_select(0, rows), child_ids)
            child_values = {**parent_values, "means": xyz}

        if pruned or len(rows):
            new_ids = np.concatenate((self._ids[keep_cpu], child_ids)).astype(self._ids.dtype, copy=False)
            resize_population(runner, keep, rows, child_values=child_values, parent_values=parent_values)
            if self.mode == "discrete":
                self._vacant[self._ids[~keep_cpu]] = True
                self._vacant[child_ids] = False
            self._ids = new_ids
        self.events += 1
        self.pruned_total += pruned
        self.cloned_total += len(rows)
        prefix = f"Update {step}: " if step is not None else ""
        print(f"{prefix}LiDAR refinement {self.events} ({self.mode}): pruned {pruned:,}, "
              f"cloned {len(rows):,}. Population: {len(self._ids):,}.", flush=True)
        return len(rows)

    @torch.no_grad()
    def verify(self, runner):
        """Check all fixed XYZ against native rows in bounded chunks."""
        means = runner.splats["means"]
        if len(means) != len(self._ids):
            raise RuntimeError("Gaussian and LiDAR ancestry counts differ")
        if self.mode == "discrete" and len(self.points) - np.count_nonzero(self._vacant) != len(means):
            raise RuntimeError("Vacant and active LiDAR row counts disagree")
        for start in range(0, len(means), 262144):
            rows = slice(start, min(len(means), start + 262144))
            ids = self._ids[rows]
            native = ids >= 0
            anchors = self.points[ids.clip(min=0)].copy()
            anchors[~native] = self._surface_seeds[-(ids[~native].astype(np.int64) + 1)]
            expected = torch.as_tensor(anchors, device=means.device, dtype=means.dtype)
            if not torch.equal(means[rows], expected):
                raise RuntimeError("Fixed center moved away from its initialization row")
        return len(means)
