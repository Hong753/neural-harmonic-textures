"""Browse atomically completed dense surface targets from the current scene on CPU."""

from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import stat

import numpy as np
from PIL import Image

from build_plane_review import inside
from plane_review_camera3d import backproject, color_segments
from plane_review_cloud import cloud_html
from plane_review_projections import view_id


def _signature(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise FileNotFoundError(path.name)
    return info.st_ino, info.st_size, info.st_mtime_ns


@lru_cache(maxsize=4)
def _index(file, signature):
    metadata = json.loads(file.read_bytes())
    source = Path(metadata["source_scene"])
    if not source.is_absolute() or metadata["version"] != 1:
        raise ValueError("Unrecognized surface target metadata")
    cameras = {}
    accepted = set(metadata["accepted"]) if file.name == "manifest.json" else None
    total = len(metadata["cameras"])
    for camera in metadata["cameras"]:
        name, index = camera["name"], camera["index"]
        if not isinstance(index, int) or index < 0 or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid surface camera")
        if accepted is not None and index not in accepted:
            continue
        key = view_id(name)
        if key in cameras:
            raise ValueError("Duplicate camera in surface target index")
        cameras[key] = camera
    return source, cameras, total


@lru_cache(maxsize=4)
def _arrays(file, signature):
    with np.load(file, allow_pickle=False) as data:
        z, normal, weight, ids, lidar = (data[key] for key in ("depth", "normal", "weight", "plane_id", "lidar_depth"))
    if (z.ndim != 2 or weight.shape != z.shape or ids.shape != z.shape or lidar.shape != z.shape
            or normal.shape != (*z.shape, 3) or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or not np.isfinite(weight).all() or np.any((weight < 0) | (weight > 1))):
        raise ValueError("Invalid dense surface target grid")
    valid = weight > 0
    if np.any(valid & (~np.isfinite(z) | (z <= 0))):
        raise ValueError("Invalid accepted surface depth")
    return z, normal, weight, ids, lidar, valid


def _image_bytes(pixels):
    encoded = BytesIO()
    Image.fromarray(pixels).save(encoded, format="PNG")
    return encoded.getvalue(), "image/png"


def _limits(values):
    if not values.size:
        return None
    return np.percentile(values, [2, 98]).tolist()


def _depth_image(values, valid):
    limits = _limits(values[valid])
    gray = np.zeros(values.shape, np.uint8)
    if limits:
        lo, hi = limits
        gray[valid] = 144 if hi <= lo else np.rint(32 + 223 * np.clip((values[valid] - lo) / (hi - lo), 0, 1))
    return gray


class SurfaceReview:
    def __init__(self, directory):
        self.root = Path(directory)

    def _cameras(self):
        for name in ("manifest.json", ".config.json"):
            path = self.root / name
            try:
                source, cameras, total = _index(path, _signature(path))
            except FileNotFoundError:
                continue
            return source, cameras, total, name == "manifest.json"
        return None, {}, 0, False

    def inventory(self):
        _, cameras, total, complete = self._cameras()
        folder = self.root / "views"
        ready = {}
        if not folder.is_symlink() and folder.is_dir():
            for file in folder.glob("*.npz"):
                try:
                    stamp = _signature(file)
                except FileNotFoundError:
                    continue
                ready[file.name] = ":".join(map(str, stamp))
        items = []
        for key, camera in cameras.items():
            version = ready.get(f"{camera['index']:08d}.npz")
            if version:
                items.append({"id": key, "name": camera["name"], "version": version})
        return {"items": items, "total": total, "complete": complete and len(items) == len(cameras)}

    def asset(self, key, kind):
        source, cameras, _, _ = self._cameras()
        if key not in cameras or (self.root / "views").is_symlink():
            raise FileNotFoundError(key)
        camera = cameras[key]
        file = self.root / "views" / f"{camera['index']:08d}.npz"
        z, normals, weight, ids, lidar, valid = _arrays(file, _signature(file))
        h, w = z.shape
        if (w, h) != tuple(camera["target_size"]):
            raise ValueError("Surface map and camera grid disagree")
        measured = np.isfinite(lidar) & (lidar > 0)
        planar = valid & (ids > 0)
        if kind == "summary":
            return json.dumps({"width": w, "height": h, "valid": int(valid.sum()), "planar": int(planar.sum()),
                               "lidar": int(measured.sum()), "plane_count": len(np.unique(ids[planar])),
                               "depth_range": _limits(z[valid]), "lidar_range": _limits(lidar[measured])}).encode(), "application/json"
        if kind == "depth":
            return _image_bytes(_depth_image(z, valid))
        if kind == "lidar":
            return _image_bytes(_depth_image(lidar, measured))
        if kind == "confidence":
            return _image_bytes(np.where(valid, np.maximum(1, np.rint(weight.astype(np.float32) * 255)), 0).astype(np.uint8))
        if kind == "normals":
            rgb = np.zeros((h, w, 3), np.uint8)
            n = normals.astype(np.float32)
            length = np.linalg.norm(n, axis=2)
            has_normal = valid & np.isfinite(length) & (length > 1e-5)
            rgb[has_normal] = np.rint(127.5 * (1 + np.clip(n[has_normal] / length[has_normal, None], -1, 1)))
            return _image_bytes(rgb)
        if kind not in ("rgb", "planes", "cloud"):
            raise FileNotFoundError(kind)
        with Image.open(inside(source / "images", camera["name"], registered_photo=True)) as photo:
            if photo.size != tuple(camera["native_size"]):
                raise ValueError("Surface camera calibration and photograph dimensions disagree")
            rgb = np.array(photo.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
        if kind == "rgb":
            return _image_bytes(rgb)
        if kind == "cloud":
            xyz, colors, labels = backproject(z, valid, ids, rgb, np.asarray(camera["K"]), (w, h))
            return cloud_html(xyz, colors, labels, camera_local=True, title="Accepted dense camera surface").encode(), "text/html; charset=utf-8"
        return _image_bytes(color_segments(rgb, ids, planar))
