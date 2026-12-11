"""Publish a static comparison of SAM 3 proposals, pixel-wise planes, and measured 3D plane labels."""

import argparse
import colorsys
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
from tqdm import tqdm

from inspect_nht_planes import _load_preview, project_samples
from nht_trajectory_dataset import _cameras, _registered_images


# Fixed semantic colors are independent of per-image instance ID and prompt order.
COLORS = {"wall": (88, 147, 255), "floor": (243, 171, 52), "door": (230, 112, 171),
          "screen": (144, 114, 246), "window": (47, 195, 201), "ceiling": (162, 195, 78),
          "table": (240, 106, 69), "blackboard": (60, 172, 124), "sofa": (190, 134, 87)}
MARKER = ".nht-plane-review"


def prompt_color(prompt):
    if prompt in COLORS:
        return COLORS[prompt]
    hue = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:2], "big") / 65536
    return tuple(round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, .72, .94))


def inside(root, name, *, registered_photo=False):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid relative input path: {name!r}")
    file = (root / path).resolve()
    # The native COLMAP scene may reference measured photos through per-image links.
    # Their bytes and intrinsics are checked against the exporter before use.
    if not registered_photo and not file.is_relative_to(root.resolve()):
        raise ValueError(f"Input path escapes {root}: {name!r}")
    return file


def manifest(root, backend):
    value = json.loads(inside(root, "manifest.json").read_text())
    if value.get("version") != 1 or value.get("backend") != backend or value.get("test_every") != 8:
        raise ValueError(f"Expected a completed {backend} training-view cache at {root}")
    names = value["images"]
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError(f"Expected distinct registered view names in {root}")
    return value


def validate_frames(spec, scene, training, cameras):
    # Match the exporter's per-image calibration and RGB digest before mixing sources.
    if Path(spec["source_scene"]).resolve() != scene:
        raise ValueError("Model caches were exported from different scenes")
    digest = hashlib.sha256()
    for name in spec["images"]:
        if name not in training:
            raise ValueError(f"Unregistered or held-out view in evidence cache: {name!r}")
        source = inside(scene / "images", name, registered_photo=True)
        cid, _ = training[name]
        K, size = cameras[cid]
        digest.update(json.dumps([name, cid, size, K.tolist()]).encode())
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    if digest.hexdigest() != spec.get("inputs_sha256"):
        raise ValueError("Input photographs or intrinsics differ from the evidence cache")


def class_mask(frame, n_prompts):
    segments, lookup = frame["segments"], frame["segment_prompt_ids"]
    if (segments.ndim != 2 or not segments.size or segments.dtype.kind not in "iu"
            or lookup.ndim != 1 or not lookup.size or lookup.dtype.kind not in "iu"
            or lookup[0] != 0 or segments.min() < 0 or segments.max() >= len(lookup)
            or np.any(lookup[1:] < 1) or np.any(lookup[1:] > n_prompts)):
        raise ValueError("Invalid SAM instance labels or instance-to-prompt lookup")
    surviving = np.unique(segments)
    hits = np.bincount(lookup[surviving[surviving > 0]].astype(np.int64), minlength=n_prompts + 1)
    return lookup.astype(np.uint8)[segments], hits[1:].tolist()


def pixel_overlay(root, name, base):
    source = inside(root, name + ".npz")
    preview = inside(root, "previews/" + name + ".jpg")
    if preview.is_file() and preview.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        with Image.open(preview) as im:
            # Exported previews can have a different maximum side from SAM maps.
            if abs(im.width / im.height - base.width / base.height) * im.height <= 2:
                return im.convert("RGB").resize(base.size, Image.Resampling.LANCZOS)
    with np.load(source, allow_pickle=False) as maps:
        segments = maps["segments"]
    if segments.ndim != 2 or not segments.size or segments.dtype.kind not in "iu" or segments.min() < 0:
        raise ValueError(f"Invalid pixel-wise segmentation for {name}")
    h, w = segments.shape
    if abs(w - base.width * h / base.height) > 2:
        raise ValueError(f"Pixel-wise plane map has the wrong aspect ratio for {name}")
    labels = np.asarray(Image.fromarray(segments.astype(np.int32)).resize(base.size, Image.Resampling.NEAREST))
    ids, inverse = np.unique(labels, return_inverse=True)
    colors = np.array([colorsys.hsv_to_rgb((int(i) * .618034) % 1, .8, 1) for i in ids]) * 255
    pixels = np.array(base)
    occupied = labels > 0
    pixels[occupied] = .55 * pixels[occupied] + .45 * colors[inverse.reshape(labels.shape)[occupied]]
    return Image.fromarray(pixels)


def moge_previews(source, expected_size):
    """Color the original monocular predictions, before training-frame calibration."""
    with np.load(source, allow_pickle=False) as maps:
        depth = maps["depth"]
        normal = maps["normal"].astype(np.float32)
        valid = maps["valid"]
    if (depth.ndim != 2 or depth.shape[::-1] != expected_size or
            normal.shape != (*depth.shape, 3) or valid.shape != depth.shape or valid.dtype != np.bool_):
        raise ValueError(f"MoGe-3 map shape or validity disagrees with the export in {source}")
    depth_valid = valid & np.isfinite(depth) & (depth > 0)
    gray = np.zeros(depth.shape, np.uint8)
    span = None
    if depth_valid.any():
        values = depth[depth_valid].astype(np.float64)
        lo, hi = np.percentile(values, [2, 98])
        span = [float(lo), float(hi)]
        if hi > lo:
            gray[depth_valid] = np.rint(32 + 223 * np.clip((values - lo) / (hi - lo), 0, 1)).astype(np.uint8)
        else:
            gray[depth_valid] = 144
    magnitude = np.linalg.norm(normal, axis=-1)
    normal_valid = valid & np.isfinite(magnitude) & (magnitude > 1e-5)
    rgb = np.zeros(normal.shape, np.uint8)
    unit = normal[normal_valid] / magnitude[normal_valid, None]
    rgb[normal_valid] = np.rint(127.5 * (np.clip(unit, -1, 1) + 1)).astype(np.uint8)
    return Image.fromarray(gray), Image.fromarray(rgb), span


def cached_moge(cache, prior, explicit):
    if explicit:
        return Path(explicit).resolve()
    local = cache / "moge3"
    summary = inside(prior, "planar_summary.json")
    if not (local / "manifest.json").is_file() and summary.is_file():
        paths = {Path(row["directory"]).resolve() for row in
                 json.loads(summary.read_text()).get("evidence_provenance", [])
                 if row.get("backend") == "moge3" and row.get("directory")}
        if len(paths) == 1 and (next(iter(paths)) / "manifest.json").is_file():
            return paths.pop()
    return local


def validate_prior(prior, sam, model):
    summary = json.loads(inside(prior, "planar_summary.json").read_text())
    points_path = Path(summary["source_points"])
    if points_path.resolve() != (model / points_path.name).resolve():
        raise ValueError("3D prior belongs to a different COLMAP model")
    entries = [item for item in summary.get("evidence_provenance", []) if item.get("backend") == "sam3"]
    digest = hashlib.sha256(inside(sam, "manifest.json").read_bytes()).hexdigest()
    matches = any(item.get("manifest_sha256") == digest for item in entries)
    # A path alone cannot establish which prompts were used if a cache has been replaced.
    if entries and not matches:
        same_path = any(item.get("directory") and Path(item["directory"]).resolve() == sam.resolve()
                        for item in entries)
        if any(item.get("manifest_sha256") for item in entries) or not same_path:
            raise ValueError("3D prior used a different SAM prompt cache")
    provenance = inside(prior, "prior_manifest.json")
    if provenance.is_file():
        model_hashes = json.loads(provenance.read_text())["source"]["model_files_sha256"]
        for name in ("cameras.bin", "images.bin"):
            with (model / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != model_hashes[name]:
                    raise ValueError(f"The COLMAP {name} has changed since the 3D plane fit")
    if matches:
        return "Fitted LiDAR planes"
    if entries or summary.get("image_discovery"):
        return "Fitted LiDAR planes (prompt cache unverified)"
    return "Independent LiDAR plane fit"


def build_review(cache, output=None, pixelwise=None, moge=None):
    """Generate a relocatable directory; a failed rebuild preserves the previous gallery."""
    cache = Path(cache).resolve()
    destination = Path(output) if output else cache / "review"
    if destination.is_symlink():
        raise ValueError("Choose a dedicated gallery directory, rather than a symlink")
    destination = destination.resolve()
    sam, prior = cache / "sam3", cache / "prior"
    sam_spec = manifest(sam, "sam3")
    prompts = sam_spec["prompts"]
    if (not isinstance(prompts, list) or not 1 <= len(prompts) <= 255
            or any(not isinstance(p, str) or not p.strip() for p in prompts) or len(set(prompts)) != len(prompts)):
        raise ValueError("Expected 1 to 255 distinct SAM prompt names")
    scene = Path(sam_spec["source_scene"]).resolve()
    px = Path(pixelwise).resolve() if pixelwise else cache / "pixelwise"
    mg = cached_moge(cache, prior, moge)
    protected = [scene, sam.resolve(), prior.resolve(), px.resolve(), mg.resolve(), (cache / "moge3").resolve()]
    if (destination == cache or destination in cache.parents or
            any(destination.is_relative_to(p) or p.is_relative_to(destination) for p in protected)):
        raise ValueError("Choose a gallery output separate from input scenes and evidence caches")

    model = scene / "sparse" / "0"
    if not model.is_dir():
        model = scene / "sparse"
    cameras = _cameras(model / "cameras.bin")
    training = {name: (cid, w2c) for idx, (name, cid, w2c) in enumerate(_registered_images(model / "images.bin"))
                if idx % 8}
    validate_frames(sam_spec, scene, training, cameras)
    common_fields = ("source_scene", "images", "inputs_sha256")
    pixel_names = set()
    if pixelwise or (px / "manifest.json").exists():
        px_spec = manifest(px, "pixelwise-planarity")
        if any(px_spec[k] != sam_spec[k] for k in common_fields):
            validate_frames(px_spec, scene, training, cameras)
        pixel_names = set(px_spec["images"])
    moge_names = set()
    if moge or (mg / "manifest.json").is_file():
        moge_spec = manifest(mg, "moge3")
        if (moge_spec.get("camera_convention") != "opencv" or
                moge_spec.get("depth_convention", "camera_z_metres") != "camera_z_metres"):
            raise ValueError(f"Expected MoGe-3 OpenCV camera-z metric predictions in {mg}")
        if any(moge_spec[k] != sam_spec[k] for k in common_fields):
            validate_frames(moge_spec, scene, training, cameras)
        moge_names = set(moge_spec["images"])
    preview = inside(prior, "plane_preview.ply")
    xyz_rgb = None
    projection_label = None
    if preview.is_file():
        projection_label = validate_prior(prior, sam, model)
        xyz_rgb = _load_preview(preview)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".nht-review-") as tmp:
        stage = Path(tmp) / "gallery"
        (stage / "frames").mkdir(parents=True)
        frames = []
        for i, name in enumerate(tqdm(sam_spec["images"], desc="Building plane gallery", unit="view")):
            cid, w2c = training[name]
            K, native_size = cameras[cid]
            with np.load(inside(sam, name + ".npz"), allow_pickle=False) as data:
                classes, hits = class_mask(data, len(prompts))
            max_side = int(sam_spec["max_side"])
            scale = min(1, max_side / max(native_size))
            size = tuple(max(1, round(length * scale)) for length in native_size)
            if classes.shape != (size[1], size[0]):
                raise ValueError(f"SAM segmentation grid disagrees with native calibration for {name}")
            with Image.open(inside(scene / "images", name, registered_photo=True)) as photo:
                if photo.size != native_size:
                    raise ValueError(f"Native image size disagrees with calibration for {name}")
                base = photo.convert("RGB").resize(size, Image.Resampling.LANCZOS)
            prefix = f"frames/{i:05d}"
            frame = dict(name=name, rgb=prefix + "-rgb.jpg", mask=prefix + "-mask.png",
                         hits=hits, pixelwise=None, projection=None)
            base.save(stage / frame["rgb"], quality=89)
            Image.fromarray(classes).save(stage / frame["mask"])
            if name in pixel_names:
                frame["pixelwise"] = prefix + "-pixelwise.jpg"
                pixel_overlay(px, name, base).save(stage / frame["pixelwise"], quality=89)
            if name in moge_names:
                factor = min(1, moge_spec["max_side"] / max(native_size))
                moge_size = tuple(max(1, round(d * factor)) for d in native_size)
                depth, normal, span = moge_previews(inside(mg, name + ".npz"), moge_size)
                frame.update(mogeDepth=prefix + "-depth.png", mogeNormal=prefix + "-normal.png",
                             mogeDepthRange=span)
                depth.save(stage / frame["mogeDepth"])
                normal.save(stage / frame["mogeNormal"])
            if xyz_rgb is not None:
                frame["projection"] = prefix + "-projection.jpg"
                colored = project_samples(np.asarray(base), *xyz_rgb, w2c, K, native_size)
                Image.fromarray(colored).save(stage / frame["projection"], quality=89)
            frames.append(frame)
        cloud = None
        if xyz_rgb is not None:
            from plane_review_cloud import write_cloud
            cloud = write_cloud(preview, stage)
        data = {"prompts": prompts, "colors": [prompt_color(p) for p in prompts], "frames": frames,
                "projectionLabel": projection_label, "cloud": cloud}
        (stage / "review-data.js").write_text("window.PLANE_REVIEW=" + json.dumps(data) + ";\n")
        shutil.copyfile(Path(__file__).with_name("plane_review.html"), stage / "index.html")
        (stage / MARKER).write_text("1\n")
        # Serialize publication only. If replacement fails, restore the older complete gallery.
        lock = destination.parent / f".{destination.name}.publish.lock"
        with lock.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            backup = Path(tmp) / "previous"
            if destination.exists():
                if not destination.is_dir() or not (destination / MARKER).is_file():
                    raise FileExistsError(f"Refusing to replace a non-gallery output: {destination}")
                destination.rename(backup)
            try:
                stage.rename(destination)
            except OSError:
                if backup.exists():
                    backup.rename(destination)
                raise
    print(f"Plane review: {destination / 'index.html'} ({len(frames)} training views)", flush=True)
    return destination


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True, help="Folder with the SAM 3 cache and optional fitted prior")
    ap.add_argument("--pixelwise", type=Path, help="Optional external PixelwisePlanarity cache")
    ap.add_argument("--moge", type=Path, help="Optional external MoGe-3 cache (default: local or recorded cache)")
    ap.add_argument("--output", type=Path, help="Dedicated publication directory (default: CACHE/review)")
    args = ap.parse_args()
    build_review(args.cache, args.output, args.pixelwise, args.moge)


if __name__ == "__main__":
    main()
