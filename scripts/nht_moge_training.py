"""Add calibrated MoGe-3 depth and normal gradients to a continuous NHT update."""

import json
from pathlib import Path

import numpy as np
import torch

from nht_moge_loss import geometry_ramp, moge_geometry_loss
from nht_prior_depth_render import render_prior_depth


def resolve_moge_cache(explicit, provenance):
    """Use the actual model cache from the fitted prior, including shared geometry exports."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    roots = {Path(entry["directory"]).resolve() for entry in provenance if entry.get("backend") == "moge3"}
    if len(roots) != 1:
        raise ValueError("Direct MoGe-3 supervision needs one recorded moge3 cache or an explicit MOGE_CACHE")
    return roots.pop()


class MoGeSupervision:
    def __init__(self, targets, *, directory, near_plane, far_plane, geometry_stop,
                 every=8, depth_weight=.02, normal_weight=.01, start=1000, ramp=2000):
        self.targets = targets
        self.views = np.asarray(sorted(targets.views))
        if not len(self.views) or every < 1:
            raise ValueError("Expected calibrated MoGe-3 views and a positive supervision interval")
        self.rng = np.random.default_rng(142)
        self.directory = Path(directory)
        self.near_plane = near_plane
        self.far_plane = far_plane
        self.stop = geometry_stop
        self.start, self.ramp, self.every = start, ramp, every
        self.depth_weight, self.normal_weight = depth_weight, normal_weight
        self.attempts = self.applied = 0

    def metadata(self):
        return dict(start_step=self.start, ramp_steps=self.ramp, stop_step_exclusive=self.stop,
                    every=self.every, depth_weight=self.depth_weight, normal_weight=self.normal_weight,
                    attempted_views=self.attempts, applied_updates=self.applied,
                    calibration_file="moge_geometry.json", measurements_file="stats/moge_updates.jsonl")

    def loss(self, step, splats):
        weight = geometry_ramp(step, self.start, self.ramp, self.stop)
        if weight == 0 or (step - self.start) % self.every:
            return None
        # Draw without replacement in each cycle. Use a private RNG so the RGB
        # sampler and population policy keep their existing random sequences.
        offset = self.attempts % len(self.views)
        if offset == 0:
            self.rng.shuffle(self.views)
        target = self.targets.views[int(self.views[offset])]
        self.attempts += 1
        device = splats["means"].device
        K = torch.as_tensor(target.K, device=device)
        c2w = torch.as_tensor(target.c2w, device=device)
        h, w = target.depth.shape
        depth, alpha = render_prior_depth(splats, c2w, K, width=w, height=h,
                                          near_plane=self.near_plane, far_plane=self.far_plane)
        value, metrics = moge_geometry_loss(depth, alpha, target.depth, target.normal, target.valid, K,
                                            depth_weight=self.depth_weight, normal_weight=self.normal_weight)
        if value is not None:
            self.applied += 1
            value = weight * value
        record = {key: scalar.item() for key, scalar in metrics.items()}
        record.update(update=step + 1, image=target.name, ramp=weight, applied=value is not None,
                      weighted_loss=value.detach().item() if value is not None else None)
        with (self.directory / "stats" / "moge_updates.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        first_applied = self.applied == 1 and value is not None
        if self.attempts == 1 or first_applied or self.attempts % len(self.views) == 0:
            print(f"MoGe-3 update {step + 1}: {self.applied}/{self.attempts} geometry updates applied; "
                  f"{target.name} | depth pixels {record['depth_pixels']:,} | "
                  f"normal pixels {record['normal_pixels']:,}", flush=True)
        return value
