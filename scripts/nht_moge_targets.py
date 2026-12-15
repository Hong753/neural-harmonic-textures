"""Prepare training-camera MoGe-3 targets in the normalized LiDAR coordinate system."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import threading
import weakref

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter
from tqdm import tqdm

from nht_planar_precompute import _train_indices
from nht_plane_image_evidence import _visible
from prepare_nht_plane_evidence import select_inputs


@dataclass
class MoGeView:
    name: str
    depth: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    K: np.ndarray
    c2w: np.ndarray


class _DiskViews(Mapping):
    """Index calibrated maps by file offset; only the requested camera needs dense RAM."""

    def __init__(self, directory):
        # Local to this training run. The OS releases its storage even after a killed process.
        self._file = tempfile.TemporaryFile(dir=directory)
        weakref.finalize(self, self._file.close)
        self._lock = threading.Lock()
        self._entries = {}

    def __setitem__(self, key, view):
        with self._lock:
            offset = self._file.seek(0, os.SEEK_END)
            for array in (view.depth, view.normal, view.valid):
                np.save(self._file, array, allow_pickle=False)
            self._entries[key] = (offset, view.name, view.K, view.c2w)

    def __getitem__(self, key):
        with self._lock:
            offset, name, K, c2w = self._entries[key]
            self._file.seek(offset)
            depth = np.load(self._file, allow_pickle=False)
            normal = np.load(self._file, allow_pickle=False)
            valid = np.load(self._file, allow_pickle=False)
        return MoGeView(name, depth, normal, valid, K, c2w)

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)


def _read_prediction(file, native_size, export_side, max_side, *, preserve_edges=False):
    """Nearest samples avoid mixing foreground and background across a depth edge."""
    with np.load(file, allow_pickle=False) as data:
        depth, normal, valid = data["depth"], data["normal"], data["valid"]
    width, height = native_size
    ratio = min(1., export_side / max(native_size))
    expected = (max(1, round(height * ratio)), max(1, round(width * ratio)))
    if (depth.shape != expected or normal.shape != (*expected, 3) or valid.shape != expected
            or valid.dtype != np.bool_ or not np.issubdtype(depth.dtype, np.floating)
            or not np.issubdtype(normal.dtype, np.floating)):
        raise ValueError(f"Invalid calibrated MoGe-3 depth/normal/valid maps: {file}")
    h, w = expected
    ratio = min(1., max_side / max(h, w))
    small_h, small_w = max(1, round(h * ratio)), max(1, round(w * ratio))
    iy = ((np.arange(small_h) + .5) * h / small_h).astype(int)
    ix = ((np.arange(small_w) + .5) * w / small_w).astype(int)
    grid = np.ix_(iy, ix)
    depth, normal, valid = depth[grid].astype(np.float32), normal[grid].astype(np.float32), valid[grid]
    length = np.linalg.norm(normal, axis=-1)
    valid &= np.isfinite(depth) & (depth > 0) & np.isfinite(length) & (length > .25)
    depth[~valid], normal[~valid], length[~valid] = 0, 0, 1
    normal /= length[:, :, None]
    # Discard both sides of sharp predicted depth edges and invalid silhouettes on the loss grid.
    if not preserve_edges:
        low = minimum_filter(depth, size=3)
        high = maximum_filter(depth, size=3)
        valid &= (low > 0) & (high <= 1.15 * low)
    return depth, normal, valid


def _calibrate(depth, valid, x, y, z):
    """Fit one multiplicative scale with spatially balanced LiDAR votes, then reject local conflicts."""
    h, w = depth.shape
    use = valid[y, x]
    x, y, z = x[use], y[use], z[use]
    diagnostics = dict(visible_valid_lidar_hits=len(z))
    if len(z) < 64:
        return None, None, dict(diagnostics, reason="too_few_visible_lidar_hits")
    ratios = np.log(z.astype(np.float64)) - np.log(depth[y, x].astype(np.float64))
    tile = 4 * (4 * y // h) + (4 * x // w)
    medians = [np.median(ratios[tile == i]) for i in range(16) if np.sum(tile == i) >= 4]
    if len(medians) < 4:
        return None, None, dict(diagnostics, reason="too_little_spatial_support")
    log_scale = np.median(medians)
    agree = np.abs(ratios - log_scale) <= np.log(1.12)
    diagnostics.update(calibration_tiles=len(medians), agreeing_hits=int(agree.sum()),
                       inlier_fraction=float(agree.mean()), scale_to_training_units=float(np.exp(log_scale)))
    if agree.sum() < 48 or agree.mean() < .6 or np.median(np.abs(medians - log_scale)) > np.log(1.1):
        return None, None, dict(diagnostics, reason="inconsistent_lidar_scale")

    # Supervise short gaps around agreeing returns. A nearby return on the other side of a
    # depth discontinuity cannot lend support. Measured foregrounds contradicting the
    # prediction veto a neighborhood even when a farther wall agrees with the prediction.
    hits = np.zeros_like(valid)
    hits[y[agree], x[agree]] = True
    gap, nearest = distance_transform_edt(~hits, return_indices=True)
    radius = max(2, round(.04 * max(h, w)))
    nearest_depth = depth[tuple(nearest)]
    supported = (valid & (gap <= radius) & (depth >= nearest_depth / 1.12)
                 & (depth <= nearest_depth * 1.12))
    conflict = np.zeros_like(valid)
    conflict[y[~agree], x[~agree]] = True
    veto_radius = max(1, round(.006 * max(h, w)))
    supported &= ~maximum_filter(conflict, size=2 * veto_radius + 1)
    diagnostics.update(valid_pixels=int(supported.sum()), valid_fraction=float(supported.mean()),
                       support_radius_pixels=radius, conflict_radius_pixels=veto_radius)
    if supported.sum() < 32:
        return None, None, dict(diagnostics, reason="too_few_supported_pixels")
    return float(np.exp(log_scale)), supported, diagnostics


class MoGeTargets:
    """LiDAR-calibrated camera targets. Passing a run directory streams them from disk."""

    def __init__(self, parser, training_parser_indices, evidence_dir, *, max_side=384, work_dir=None):
        if max_side < 3:
            raise ValueError("MoGe-3 target max_side must be at least three pixels")
        ids = _train_indices(parser, training_parser_indices)
        root = Path(evidence_dir).expanduser().resolve()
        spec = json.loads((root / "manifest.json").read_text())
        if (spec.get("version") != 1 or spec.get("backend") != "moge3" or not spec.get("model")
                or spec.get("camera_convention") != "opencv" or spec.get("depth_convention") != "camera_z_metres"):
            raise ValueError(f"Expected a calibrated MoGe-3 geometry cache, got {root}")
        if (Path(spec["source_scene"]).resolve() != Path(parser.data_dir).resolve()
                or spec.get("test_every") != parser.test_every or parser.test_every != 8):
            raise ValueError(f"MoGe-3 cache belongs to a different scene or train split: {root}")
        names = spec.get("images", [])
        if not names or len(set(names)) != len(names) or not isinstance(spec.get("max_side"), int) or spec["max_side"] < 1:
            raise ValueError(f"Missing view list or native export resolution in {root}")
        inputs, digest = select_inputs(Path(parser.data_dir), len(names))
        if spec.get("inputs_sha256") != digest or names != [row[0] for row in inputs]:
            raise ValueError(f"MoGe-3 training photos or camera calibration changed since export: {root}")
        source_Ks = {name: K for name, _, K in inputs}
        selected = [int(i) for i in ids if parser.image_names[i] in source_Ks]
        if not selected:
            raise ValueError(f"No MoGe-3 maps for the selected training views in {root}")

        n = len(parser.points)
        if not n:
            raise ValueError("Cannot calibrate MoGe-3 against an empty LiDAR scan")
        count = min(n, 500_000)
        edges = np.arange(count + 1, dtype=np.int64) * n // count
        sample = edges[:-1] + np.random.default_rng(42).integers(np.diff(edges))
        xyz = np.asarray(parser.points[sample], dtype=np.float32)
        self.views = _DiskViews(work_dir) if work_dir is not None else {}
        self._stats = dict(cache=str(root), backend=spec["backend"], model=spec["model"],
                           max_side=max_side, sampled_lidar_rows=count, selected_views=len(selected),
                           target_storage="run_directory_temporary_file" if work_dir is not None else "memory",
                           inputs_sha256=digest, per_view={})
        for i in tqdm(selected, desc="Calibrating MoGe-3 to LiDAR", unit="view"):
            name, cid = parser.image_names[i], parser.camera_ids[i]
            c2w = np.asarray(parser.camtoworlds[i], dtype=np.float32)
            K = np.array(parser.Ks_dict[cid], dtype=np.float32, copy=True)
            size = parser.imsize_dict[cid]
            if len(parser.params_dict[cid]) or not np.allclose(source_Ks[name], K, rtol=1e-5, atol=1e-4):
                raise ValueError(f"MoGe-3 supervision needs the exported full-resolution pinhole calibration: {name}")
            depth, normal, valid = _read_prediction(root / (name + ".npz"), size, spec["max_side"], max_side)
            _, x, y, z = _visible(xyz, c2w, K, size, depth.shape)
            scale, supported, info = _calibrate(depth, valid, x, y, z)
            self._stats["per_view"][name] = info
            if scale is None:
                continue
            depth = (depth.astype(np.float64) * scale).astype(np.float32)
            depth[~supported] = 0
            if not np.isfinite(depth).all():
                raise ValueError(f"Non-finite aligned MoGe-3 depth: {name}")
            normal[~supported] = 0
            K[0] *= depth.shape[1] / size[0]
            K[1] *= depth.shape[0] / size[1]
            self.views[i] = MoGeView(name, depth, normal.astype(np.float16), supported, K, c2w)
        self._stats.update(accepted_views=len(self.views), rejected_views=len(selected) - len(self.views))
        if not self.views:
            reasons = sorted({v["reason"] for v in self._stats["per_view"].values()})
            raise ValueError(f"No MoGe-3 training views passed LiDAR calibration ({', '.join(reasons)}): {root}")

    def metadata(self):
        return self._stats
