"""Project a sampled fitted plane cloud onto registered training cameras on demand."""

from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from build_plane_review import inside
from inspect_nht_planes import _load_preview, project_samples
from nht_trajectory_dataset import _cameras, _registered_images
from plane_review_cloud import latest_preview


def view_id(name):
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def _stamp(path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns


@lru_cache(maxsize=8)
def _recorded_scene(path, stamp):
    spec = json.loads(path.read_bytes())
    if path.name == "prior_manifest.json":
        spec = spec.get("source") or {}
    value = spec.get("source_scene")
    if value:
        if not Path(value).is_absolute():
            raise ValueError(f"Expected an absolute source_scene in {path}")
        return Path(value).resolve()
    return None


def _source(cache, preview):
    if preview.source_scene:
        return Path(preview.source_scene).resolve()
    candidates = [preview.path.parent / "prior_manifest.json"]
    candidates.extend(cache / model / name for model in ("sam3", "pixelwise", "moge3")
                      for name in ("manifest.json", ".config.json"))
    for path in candidates:
        try:
            source = _recorded_scene(path, _stamp(path))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if source:
            return source
    return None


@lru_cache(maxsize=4)
def _calibration(model, signatures):
    # The camera reader seeks past feature tracks. The native points3D table
    # is never opened by the viewer.
    cameras = _cameras(model / "cameras.bin")
    poses = {}
    items = []
    for i, (name, camera_id, w2c) in enumerate(_registered_images(model / "images.bin")):
        if i % 8 == 0:
            continue
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid registered camera filename")
        key = view_id(name)
        if key in poses or camera_id not in cameras:
            raise ValueError("Invalid COLMAP image or camera ID")
        poses[key] = (name, w2c, *cameras[camera_id])
        items.append({"id": key, "name": name})
    return poses, items


def _jpeg(image):
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=89)
    return stream.getvalue(), "image/jpeg"


def training_cameras(source):
    model = source / "sparse/0"
    if not model.is_dir():
        model = source / "sparse"
    return _calibration(model, (_stamp(model / "cameras.bin"), _stamp(model / "images.bin")))


class ProjectionStore:
    def __init__(self, cache):
        self.cache = cache
        self.lock = Lock()
        self.sample_version = None
        self.samples = None

    def calibration(self):
        preview = latest_preview(self.cache)
        if preview is None:
            return None
        source = _source(self.cache, preview)
        if source is None:
            return None
        try:
            poses, items = training_cameras(source)
        except FileNotFoundError:
            return None
        return preview, source, poses, items

    def inventory(self):
        state = self.calibration()
        if state is None:
            return None
        preview, _, _, items = state
        return {"items": items, "total": len(items), "complete": preview.final,
                "stage": preview.stage, "revision": preview.version}

    def asset(self, key, kind):
        state = self.calibration()
        if state is None or key not in state[2]:
            raise FileNotFoundError(key)
        preview, source, poses, _ = state
        name, w2c, intrinsics, size = poses[key]
        path = inside(source / "images", name, registered_photo=True)
        with Image.open(path) as photo:
            if photo.size != size:
                raise ValueError(f"Registered calibration disagrees with the native image {name}")
            small = photo.convert("RGB")
            small.thumbnail((768, 768), Image.Resampling.LANCZOS)
        if kind == "rgb":
            return _jpeg(small)
        # Keep one bounded cloud in memory; serialize projections so concurrent
        # browser tabs do not each allocate sorting buffers for 400,000 samples.
        with self.lock:
            if self.sample_version != preview.version:
                self.samples = _load_preview(preview.path)
                self.sample_version = preview.version
            image = project_samples(np.asarray(small), *self.samples, w2c, intrinsics, size)
        return _jpeg(Image.fromarray(image))

    def pairs(self):
        """A prior inspection may have saved standalone side-by-side JPEGs."""
        folder = self.cache / "projections"
        pairs = {}
        if not folder.is_dir() or folder.is_symlink():
            return pairs
        for path in sorted(folder.rglob("*.plane-overlay.jpg")):
            if path.is_symlink() or not path.resolve().is_relative_to(folder):
                continue
            try:
                with path.open("rb") as stream:
                    stream.seek(-2, 2)
                    if stream.read() != b"\xff\xd9":
                        continue
            except OSError:
                continue
            name = path.relative_to(folder).as_posix().removesuffix(".plane-overlay.jpg")
            pairs[view_id(name)] = name, path
        return pairs

    def paired_asset(self, key, kind):
        pair = self.pairs().get(key)
        if pair is None:
            raise FileNotFoundError(key)
        with Image.open(pair[1]) as full:
            if full.width % 2:
                raise ValueError("Expected an original/projection image pair")
            width = full.width // 2
            left = 0 if kind == "rgb" else width
            return _jpeg(full.convert("RGB").crop((left, 0, left + width, full.height)))
