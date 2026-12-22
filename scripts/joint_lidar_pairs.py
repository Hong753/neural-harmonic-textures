"""Geometry-only LiDAR sites. Keep Gaussian field losses and fusion on their own prefix."""
import math

import torch
from torch import nn


WEIGHTS = dict(lidar_zero=.02, lidar_gradient=.01, lidar_offset=.001)
_STATE = ("lidar_pairs", "lidar_shift", "lidar_latest", "lidar_band")


def group(shift):
    return dict(params=[shift], name="lidar_shift", lr=.003, initial_lr=.003)


def _validate(rows):
    if (rows.ndim != 2 or rows.shape[1] != 8 or not len(rows) or rows.dtype != torch.float32
            or not rows.isfinite().all() or (rows[:, 3:6].norm(dim=1)-1).abs().max() > 1.e-3
            or (rows[:, 6] <= 0).any() or (rows[:, 6] >= rows[:, 7]).any()
            or (rows[:, 7] > .08).any()):
        raise ValueError("Expected finite metric LiDAR hits, oriented unit normals and local support")


def sites(rows):
    """Two fixed sites per return, plus first, in the centered metric scan frame."""
    offset = rows[:, 3:6] * rows[:, 6:7]
    xyz = torch.stack((rows[:, :3]+offset, rows[:, :3]-offset), dim=1)
    return xyz.flatten(0, 1), rows[:, 7].repeat_interleave(2)


def signed(rows, shift, band):
    """One signed-field offset per pair, bounded to half the one-sided spacing."""
    mag = rows[:, 6] / rows[:, 7].clamp(min=band, max=.08)
    offset = .5 * shift.tanh() * mag
    return torch.stack((mag-offset, -mag-offset), dim=1).flatten()


def save_pairs(model, state):
    if model.lidar_pairs is not None:
        state.update(lidar_pairs=model.lidar_pairs.detach(), lidar_shift=model.lidar_shift.detach(),
                     lidar_latest=model.lidar_latest, lidar_band=model.lidar_band)


def restore_pairs(model, state):
    """Both viewer and trainer use the same geometry and scalar convention."""
    if not any(k in state for k in _STATE):
        return
    if not all(k in state for k in _STATE):
        raise ValueError("Incomplete adaptive LiDAR snapshot")
    rows, shift, latest, band = (state[k] for k in _STATE)
    _validate(rows)
    if (shift.shape != (len(rows),) or shift.dtype != rows.dtype or not shift.isfinite().all()
            or not isinstance(latest, int) or not 0 <= latest <= len(rows)
            or not isinstance(band, float) or not .02 <= band <= .05):
        raise ValueError("Invalid LiDAR field or refinement metadata")
    device = model.base_means.device
    model.lidar_pairs = rows.to(device, copy=True)
    model.lidar_shift = nn.Parameter(shift.to(device, copy=True))
    model.lidar_latest, model.lidar_band = latest, band


@torch.no_grad()
def append_pairs(model, optimizer, rows, scene_scale):
    """Preserve saved shifts and moments. Rebuild Delaunay before rendering."""
    if not len(rows):
        model.lidar_latest = 0
        return
    _validate(rows)
    if (rows.device != model.field.device or not len(model.selected)
            or not math.isfinite(scene_scale) or scene_scale <= 0):
        raise ValueError("Invalid LiDAR growth frame")
    band = min(.05, max(.02, .002*float(scene_scale)))
    old, extra = model.lidar_shift, rows.new_zeros(len(rows))
    if old is None:
        param = nn.Parameter(extra)
        optimizer.add_param_group(group(param))
        model.lidar_pairs = rows.contiguous()
    else:
        grp, = [g for g in optimizer.param_groups if g["name"] == "lidar_shift"]
        if old.grad is not None or grp["params"][0] is not old or model.lidar_band != band:
            raise ValueError("LiDAR growth requires the matching optimizer and cleared gradients")
        param = nn.Parameter(torch.cat((old, extra)))
        grp["params"][0] = param
        if old in optimizer.state:
            state = optimizer.state.pop(old)
            for k, v in state.items():
                if torch.is_tensor(v) and v.shape == old.shape:
                    state[k] = torch.cat((v, torch.zeros_like(extra)))
            optimizer.state[param] = state
        model.lidar_pairs = torch.cat((model.lidar_pairs, rows))
    model.lidar_shift, model.lidar_latest, model.lidar_band = param, len(rows), band
    model.topology = model.lidar_links = None
    model.cells = model.cells.new_empty((0, 4))


@torch.no_grad()
def refine_pairs(model, optimizer, data, indices, requested, seed):
    from joint_lidar_votes import propose
    from milo_growth import site_budget

    limit = site_budget(model, 2*requested) // 2
    installed = model.lidar_pairs
    if installed is None:
        installed = model.base_means.new_empty((0, 8))
    if limit and len(indices) >= 2:
        rows, stats = propose(model, data, indices, limit, installed, seed)
        if len(rows) > limit:
            raise ValueError("More LiDAR pairs than requested")
    else:
        stats = dict(views=len(indices), skipped="memory" if not limit else "insufficient cameras")
        rows = installed[:0]
    append_pairs(model, optimizer, rows, data.scene_scale)
    stats.update(limit=limit, added=len(rows), total=len(installed)+len(rows))
    return stats
