"""Read live and final LiDAR plane previews and render them as an orbitable cloud."""

import base64
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import stat
from threading import Lock

import numpy as np

from nht_lidar_init import _vertex_header


@dataclass(frozen=True)
class Preview:
    path: Path
    version: str
    stage: str
    final: bool
    source_scene: str | None = None


def _version(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        return None
    return f"{info.st_dev:x}-{info.st_ino:x}-{info.st_mtime_ns:x}-{info.st_size:x}"


@lru_cache(maxsize=16)
def _fit_header(path, version):
    # The producer writes the phase into the same atomically replaced PLY.
    stage, source = "fitting", None
    with path.open("rb") as stream:
        for line in stream.read(32768).split(b"end_header\n", 1)[0].splitlines():
            if line.startswith(b"comment nht_fit_stage "):
                phase = line.removeprefix(b"comment nht_fit_stage ")
                if phase in (b"lidar", b"discovered", b"verified"):
                    stage = phase.decode("ascii")
            if line.startswith(b"comment nht_source_scene_json "):
                value = json.loads(line.removeprefix(b"comment nht_source_scene_json "))
                if isinstance(value, str) and Path(value).is_absolute():
                    source = value
    return stage, source


def latest_preview(cache):
    """Resolve samples in this prior cache. Older fitting jobs stage a final PLY privately."""
    cache = Path(cache)
    for name, stage in (("prior", "final"), ("prior.live", "fitting")):
        directory = cache / name
        path = directory / "plane_preview.ply"
        version = None if directory.is_symlink() else _version(path)
        if version:
            try:
                phase, source = _fit_header(path, version) if stage == "fitting" else (stage, None)
            except FileNotFoundError:
                continue
            return Preview(path, version, phase, stage == "final", source)
    # The prior writer used this private folder even before live preview support.
    # Only consider its atomically installed plane_preview.ply, never a .tmp file.
    staged = []
    for folder in cache.glob(".nht-plane-fit-*"):
        path = folder / "prior/plane_preview.ply"
        if folder.is_symlink() or path.parent.is_symlink():
            continue
        version = _version(path)
        if version:
            try:
                staged.append((path.stat().st_mtime_ns, Preview(path, version, "staged", False)))
            except FileNotFoundError:
                continue
    return max(staged, key=lambda entry: entry[0])[1] if staged else None


def _cloud_html(path):
    """Pack only sampled geometry into a self-contained, offline-capable viewer."""
    with path.open("rb") as stream:
        fmt, count, dtype = _vertex_header(stream, min_vertices=0)
        if fmt != "binary_little_endian" or count > 400_000 or dtype.itemsize > 128:
            raise ValueError(f"Expected an NHT binary preview of at most 400,000 points: {path}")
        fields = {"x", "y", "z", "red", "green", "blue", "plane_id", "confidence"}
        if (not fields.issubset(dtype.names) or dtype["plane_id"] != np.dtype("<i4")
                or any(dtype[name] != np.uint8 for name in ("red", "green", "blue"))):
            raise ValueError(f"Missing or invalid NHT plane preview properties: {path}")
        data = np.fromfile(stream, dtype=dtype, count=count)
        if len(data) != count:
            raise ValueError(f"Truncated plane preview in {path}")

    confidence = data["confidence"]
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError(f"Invalid plane confidence in {path}")
    return cloud_html(np.column_stack([data[name] for name in "xyz"]),
                      np.column_stack([data[name] for name in ("red", "green", "blue")]), data["plane_id"])


def cloud_html(xyz, rgb, labels, *, camera_local=False, title=None):
    """Create an orbitable cloud from sampled XYZ, uint8 RGB, and per-point plane IDs."""
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb, labels = np.asarray(rgb), np.asarray(labels)
    count = len(xyz)
    if (count > 400_000 or xyz.shape != (count, 3) or not np.isfinite(xyz).all()
            or rgb.shape != (count, 3) or rgb.dtype != np.uint8 or labels.shape != (count,)
            or labels.dtype.kind not in "iu" or np.any(labels < -1)):
        raise ValueError("Expected up to 400,000 finite XYZ samples with RGB and integer plane labels")
    # Center before converting to float32 so large world-coordinate offsets
    # do not collapse nearby returns to a single position. Keep all outliers.
    fit_radius = full_radius = 1.0
    center = np.zeros(3)
    if count:
        center = np.median(xyz, axis=0)
        xyz = xyz - center
        distances = np.linalg.norm(xyz, axis=1)
        full_radius = max(float(np.max(distances)), 1e-12)
        fit_radius = float(np.quantile(distances, .995)) if count >= 200 else full_radius
        if fit_radius <= 1e-12:
            fit_radius = full_radius
        xyz /= fit_radius
    if not np.isfinite(xyz).all() or not np.isfinite(full_radius) or np.any(np.abs(xyz) > np.finfo("f4").max):
        raise ValueError("Preview coordinate extent exceeds the viewer range")

    # Sorting allows drawArrays to display any plane or all assigned rows
    # in one call, without uploading another per-point attribute.
    order = np.argsort(labels, kind="stable")
    ids, counts = np.unique(labels, return_counts=True)
    packed = np.zeros(count, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3), ("pad", "u1")])
    packed["xyz"] = xyz[order]
    packed["rgb"] = rgb[order]
    metadata = {"groups": list(zip(ids.tolist(), counts.tolist())), "fullRadius": full_radius / fit_radius,
                "center": center.tolist(), "worldRadius": fit_radius, "cameraLocal": camera_local}
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if title is None:
        title = "Single-camera PixelwisePlanarity planes" if camera_local else "Fitted LiDAR planes"
    page = template.replace("{{CLOUD_TITLE}}", title)
    page = page.replace("{{CLOUD_METADATA}}", json.dumps(metadata, allow_nan=False, separators=(",", ":")))
    page = page.replace("{{CLOUD_POINTS}}", base64.b64encode(packed.tobytes()).decode("ascii"))
    return page


def write_cloud(path, output):
    output = Path(output)
    page = _cloud_html(Path(path))
    output.mkdir(parents=True, exist_ok=True)
    (output / "cloud.html").write_text(page, encoding="utf-8")
    return "cloud.html"


def live_page():
    return Path(__file__).with_name("plane_review_cloud_live.html").read_bytes()


class LiveCloud:
    def __init__(self, cache, review=None):
        self.cache = Path(cache)
        self.review = Path(review) if review is not None else self.cache / "review"
        self.lock = Lock()
        self.cached_version = None
        self.cached_html = None

    def _source(self):
        preview = latest_preview(self.cache)
        if preview:
            return preview
        # Keep prior galleries that were copied without their original PLY browsable.
        legacy = self.review / "cloud.html"
        version = _version(legacy)
        if version:
            return Preview(legacy, version, "gallery", True)
        return None

    def status(self):
        preview = self._source()
        if not preview:
            return {"ready": False, "version": None, "stage": "waiting", "final": False}
        return {"ready": True, "version": preview.version, "stage": preview.stage, "final": preview.final}

    def page(self):
        with self.lock:
            for _ in range(2):
                source = self._source()
                if not source:
                    break
                if self.cached_version == source.version:
                    return self.cached_html
                try:
                    if source.stage == "gallery":
                        page = source.path.read_bytes()
                    else:
                        page = _cloud_html(source.path).encode("utf-8")
                except FileNotFoundError:
                    continue  # Atomically moved from the stage directory into the final prior.
                if _version(source.path) == source.version:
                    self.cached_version, self.cached_html = source.version, page
                    return page
        raise FileNotFoundError("The sampled plane preview is being prepared.")
