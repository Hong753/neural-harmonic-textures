"""Read append-only plane birth history and project the saved metric birth sites."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from nht_disk_support import ALPHA_MIN
from omega_lidar import _project


def _last_count(path, steps, total, start):
    """Validate a log against this snapshot, ignoring future or superseded events."""
    # During retries a pass can appear twice before the checkpoint is replaced.
    # Use the final event for each scheduled pass and verify the cumulative counts.
    events = {}
    try:
        with path.open("rb") as records:
            for line in records:
                if b'"plane_spawn"' not in line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # A writer may still be finishing a line.
                if isinstance(row, dict) and type(row.get("step")) is int and row["step"] in steps:
                    events[row["step"]] = row
    except OSError:
        return None
    cumulative = 0
    for step in steps:
        row = events.get(step, {})
        stats = row.get("plane_spawn")
        if not isinstance(stats, dict):
            return None
        count = row.get("spawned_gaussians", stats.get("born"))
        if type(count) is not int or count < 0 or stats.get("born", count) != count:
            return None
        cumulative += count
        if start is not None:
            n = start + cumulative
            if row.get("gaussians", n) != n or stats.get("population", n) != n:
                return None
    return count if cumulative == total else None


def summary(obj, run_dir):
    """Report the latest check as of the saved step, including zero-birth checks.

    An unmatched log leaves every birth unclassified by age. Saved coordinates
    still allow the complete set to be shown, even if the log has moved.
    """
    anchors = obj["plane_anchors"]
    if not torch.is_tensor(anchors) or anchors.ndim != 2 or anchors.shape[1] != 6:
        raise ValueError("Expected centered metric plane anchors with six columns")
    total = len(anchors)
    config = obj["config"]
    schedule = sorted(set(config.get("spawn_early", [18000, 24000, 30000, 36000, 42000]))
                      | set(config.get("spawn_late", [57000, 69000, 81000, 93000])))
    steps = [step for step in schedule if step <= obj["step"]]
    recent = None
    if steps:
        # A unique pass or an entirely empty suffix is conclusive without a log.
        if len(steps) == 1 or not total:
            recent = total
        else:
            recent = _last_count(Path(run_dir)/"training.jsonl", steps, total, obj.get("plane_start"))
    return dict(total=total, step=steps[-1] if steps else None, recent=recent,
                earliest=schedule[0] if schedule else 18000)


@torch.no_grad()
def markers(anchors, recent, K, c2w, z, alpha, lidar=None, mesh_z=None):
    """Project original centers into the current camera. Labels 1/2 are all other/latest.

    Z inputs use camera depth in metres. A center occluded by a closer surface
    contributes no dot. Clip the expanded marker at silhouettes as well.
    """
    h, w = z.shape
    if min(h, w) < 1 or K.shape != (3, 3) or c2w.shape != (4, 4):
        raise ValueError("Expected nonempty maps, intrinsics and a camera-to-world matrix")
    if anchors.ndim != 2 or anchors.shape[1] != 6:
        raise ValueError("Expected an N by 6 plane anchor array")
    if any(x is not None and x.shape != z.shape for x in (alpha, lidar, mesh_z)):
        raise ValueError("Expected aligned depth and opacity maps")
    if any(x is not None and x.device != z.device for x in (alpha, lidar, mesh_z, anchors, K, c2w)):
        raise ValueError("Expected marker inputs on the render device")
    if recent is not None and (type(recent) is not int or not 0 <= recent <= len(anchors)):
        raise ValueError("Invalid number of newly spawned Gaussians")
    if not len(anchors):
        return z.new_zeros((h, w), dtype=torch.uint8)

    # The scan z-buffer breaks exact depth ties in favor of lower row IDs.
    # Reverse append order so ties on the same pixel favor the newest event.
    xyz = anchors[:, :3].flip(0).float().contiguous()
    d, row = _project(xyz, K.float().contiguous(), c2w.float().contiguous(), h, w)
    latest = row < (recent or 0)

    def visible(depth):
        valid = (depth > .01) & depth.isfinite()
        near = depth - (.03 + .01*depth)
        valid &= ~((alpha >= ALPHA_MIN) & (z > 0) & (z < near))
        if mesh_z is not None:
            valid &= ~((mesh_z > 0) & (mesh_z < near))
        if lidar is not None:
            valid &= ~((lidar > 0) & (lidar < depth - (.025 + .003*depth)))
        return valid

    keep = visible(d)
    # Expand two small depth layers instead of replicating every point over
    # its whole footprint. Cross-shaped at low resolution, rounded at native.
    layers = torch.where(torch.stack((keep & ~latest, keep & latest)), -d, -torch.inf)
    r = min(3, max(1, round(max(h, w)/640)))
    horizontal = F.max_pool2d(layers, (2*r-1, 2*r+1), 1, padding=(r-1, r))
    vertical = F.max_pool2d(layers, (2*r+1, 2*r-1), 1, padding=(r, r-1))
    old, new = horizontal.maximum(vertical).unbind(0)
    return torch.where(visible(-old.maximum(new)), 1 + (new >= old).byte(), 0)
