"""Read individual prepared camera priors, including atomically published maps from an active export."""

from io import BytesIO
import json
import os
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from build_plane_review import class_mask, inside, moge_previews, pixel_overlay, prompt_color
from plane_review_projections import ProjectionStore, view_id as _view_id


# The exporter directory and the matching field in published review-data.js.
SOURCES = {
    "sam3": ("sam3", "mask"),
    "pixelwise": ("pixelwise", "pixelwise"),
    "depth": ("moge3", "mogeDepth"),
    "normals": ("moge3", "mogeNormal"),
    "lidar": (None, "projection"),
}


def _published_maps(root):
    """scandir uses directory-entry file types and never descends through symlinks."""
    names = set()
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as files:
            for file in files:
                if file.is_dir(follow_symlinks=False):
                    pending.append(Path(file.path))
                elif file.name.endswith(".npz") and file.is_file(follow_symlinks=False):
                    names.add(Path(file.path).relative_to(root).as_posix()[:-4])
    return names


def _encoded(image, fmt):
    stream = BytesIO()
    image.save(stream, format=fmt, **({"quality": 89} if fmt == "JPEG" else {}))
    return stream.getvalue(), "image/jpeg" if fmt == "JPEG" else "image/png"


def _sam_overlay(photo, classes, colors):
    if classes.ndim != 2 or classes.shape[::-1] != photo.size or classes.max() > len(colors):
        raise ValueError("SAM class map does not match its photograph or prompt palette")
    base = np.array(photo)
    mask = classes > 0
    palette = np.asarray([(0, 0, 0), *colors], dtype=np.uint8)
    base[mask] = .45 * base[mask] + .55 * palette[classes[mask]]
    return Image.fromarray(base)


class LayerStore:
    def __init__(self, cache, review):
        self.cache = Path(cache).resolve()
        self.review = Path(review).resolve()
        self.lock = Lock()
        self.indices = {}
        self.projections = ProjectionStore(self.cache)

    def _index(self, layer):
        """Return metadata and id lookup. Manifests change on atomic publication."""
        if layer not in SOURCES:
            raise FileNotFoundError(layer)
        backend, _ = SOURCES[layer]
        candidates = []
        if backend:
            root = self.cache / backend
            candidates.extend([inside(root, "manifest.json"), inside(root, ".config.json")])
        candidates.append(inside(self.review, "review-data.js"))
        for path in candidates:
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
            with self.lock:
                old = self.indices.get(path)
                if old and old[0] == stamp:
                    return old[1]
                try:
                    payload = path.read_text()
                except FileNotFoundError:
                    continue
                if path.name == "review-data.js":
                    # This file is generated JSON wrapped in one assignment. Never evaluate JS.
                    prefix = "window.PLANE_REVIEW="
                    if not payload.startswith(prefix):
                        raise ValueError("Invalid plane gallery index")
                    spec = json.loads(payload[len(prefix):].strip().removesuffix(";"))
                    frames = spec["frames"]
                else:
                    spec = json.loads(payload)
                    expected = "pixelwise-planarity" if backend == "pixelwise" else backend
                    if spec.get("backend") != expected or spec.get("version") != 1 or spec.get("test_every") != 8:
                        raise ValueError(f"Unexpected {backend} export configuration")
                    if not Path(spec["source_scene"]).is_absolute() or int(spec["max_side"]) <= 0:
                        raise ValueError("Invalid scene or export resolution")
                    frames = ({"name": name} for name in spec["images"])
                lookup = {}
                for frame in frames:
                    name = frame["name"]
                    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
                        raise ValueError("Expected a relative camera filename")
                    key = _view_id(name)
                    if key in lookup:
                        raise ValueError("Duplicate view names in plane prior")
                    lookup[key] = frame
                index = (path, spec, lookup)
                self.indices[path] = stamp, index
                return index
        return None

    def inventory(self, layer):
        if layer == "lidar":
            native = self.projections.inventory()
            if native is not None:
                return native
        index = self._index(layer)
        if layer == "lidar" and (index is None or not any(frame.get("projection") for frame in index[2].values())):
            pairs = self.projections.pairs()
            if pairs:
                items = [{"id": key, "name": name} for key, (name, _) in pairs.items()]
                return {"items": items, "total": None, "complete": False, "stage": "projected"}
        if index is None:
            return {"items": [], "total": None, "complete": False}
        path, spec, frames = index
        items = []
        if path.name == "review-data.js":
            field = SOURCES[layer][1]
            items = [{"id": key, "name": f["name"]} for key, f in frames.items() if f.get(field)]
            complete = bool(items)
        else:
            ready = _published_maps(path.parent)
            items = [{"id": key, "name": f["name"]} for key, f in frames.items() if f["name"] in ready]
            complete = path.name == "manifest.json" and len(items) == len(frames)
        inventory = {"items": items, "total": len(frames), "complete": complete}
        if layer == "lidar" and complete:
            inventory["stage"] = "published"
        if layer == "sam3":
            inventory["prompts"] = [{"name": name, "color": list(prompt_color(name))} for name in spec["prompts"]]
        return inventory

    def asset(self, layer, view_id, kind):
        if kind not in ("rgb", "prior"):
            raise FileNotFoundError(kind)
        if layer == "lidar":
            try:
                return self.projections.asset(view_id, kind)
            except FileNotFoundError:
                pass
        index = self._index(layer)
        if layer == "lidar" and (index is None or not index[2].get(view_id, {}).get("projection")):
            return self.projections.paired_asset(view_id, kind)
        if index is None or view_id not in index[2]:
            raise FileNotFoundError(view_id)
        path, spec, frames = index
        frame = frames[view_id]
        if path.name == "review-data.js":
            field = SOURCES[layer][1]
            if not frame.get(field):
                raise FileNotFoundError(view_id)
            target = inside(self.review, frame["rgb"] if kind == "rgb" else frame[field])
            if target.parent != self.review / "frames" or target.suffix not in (".jpg", ".png"):
                raise ValueError("Expected a published gallery image")
            if kind == "prior" and layer == "sam3":
                with Image.open(target) as mask, Image.open(inside(self.review, frame["rgb"])) as photo:
                    return _encoded(_sam_overlay(photo.convert("RGB"), np.array(mask), spec["colors"]), "JPEG")
            return target.read_bytes(), "image/png" if target.suffix == ".png" else "image/jpeg"

        name = frame["name"]
        root = path.parent
        maps = inside(root, name + ".npz")
        if not maps.is_file():
            raise FileNotFoundError(view_id)
        photo_path = inside(Path(spec["source_scene"]) / "images", name, registered_photo=True)
        with Image.open(photo_path) as photo:
            ratio = min(1., spec["max_side"] / max(photo.size))
            size = tuple(max(1, round(v * ratio)) for v in photo.size)
            if kind == "prior" and layer in ("depth", "normals"):
                depth, normal, _ = moge_previews(maps, size)
                return _encoded(depth if layer == "depth" else normal, "PNG")
            rgb = photo.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        if kind == "rgb":
            return _encoded(rgb, "JPEG")
        if layer == "pixelwise":
            return _encoded(pixel_overlay(root, name, rgb), "JPEG")
        with np.load(maps, allow_pickle=False) as data:
            classes, _ = class_mask(data, len(spec["prompts"]))
        colors = [prompt_color(prompt) for prompt in spec["prompts"]]
        return _encoded(_sam_overlay(rgb, classes, colors), "JPEG")
