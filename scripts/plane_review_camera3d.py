"""Back-project a single completed PixelwisePlanarity depth and segment map for live review."""

import colorsys
import math
from pathlib import Path

import numpy as np
from PIL import Image

from build_plane_review import inside
from plane_review_cloud import cloud_html
from plane_review_projections import training_cameras


def camera_inventory(layers):
    index = layers._index("pixelwise")
    if index and index[0].name == "review-data.js":
        return {"items": [], "total": None, "complete": True, "archive_only": True}
    return layers.inventory("pixelwise")


def color_segments(rgb, labels, planar):
    colors = rgb.copy()
    if np.any(planar):
        ids, inverse = np.unique(labels[planar], return_inverse=True)
        palette = np.array([colorsys.hsv_to_rgb((int(i) * .618034) % 1, .8, 1) for i in ids]) * 255
        colors[planar] = .55 * colors[planar] + .45 * palette[inverse]
    return colors


def backproject(depth, valid, segments, rgb, K, native_size, limit=65_536):
    """Sample valid camera-z pixels into an orbitable right/forward/up frame."""
    if (depth.ndim != 2 or not depth.size or valid.shape != depth.shape or segments.shape != depth.shape
            or segments.dtype.kind not in "iu" or valid.dtype != np.bool_ or depth.dtype.kind != "f"
            or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8):
        raise ValueError("Depth, validity, segments and photograph must share the PixelwisePlanarity grid.")
    h, w = depth.shape
    native_w, native_h = native_size
    if (not np.isfinite(K).all() or min(K[0, 0], K[1, 1], native_w, native_h) <= 0
            or abs(w * native_h - h * native_w) > max(native_w, native_h)):
        raise ValueError("PixelwisePlanarity image grid does not match its registered camera.")
    step = max(1, math.ceil(math.sqrt(h * w / limit)))
    while math.ceil(h / step) * math.ceil(w / step) > limit:
        step += 1
    v, u = np.meshgrid(np.arange(min(step // 2, h - 1), h, step),
                       np.arange(min(step // 2, w - 1), w, step), indexing="ij")
    z = depth[v, u]
    keep = valid[v, u] & np.isfinite(z) & (z > 0)
    v, u, z = v[keep], u[keep], z[keep]
    # COLMAP pixel centers are half-integer in native boundary coordinates.
    x = ((u + .5) * native_w / w - K[0, 2]) * z / K[0, 0]
    y = ((v + .5) * native_h / h - K[1, 2]) * z / K[1, 1]
    xyz = np.column_stack((x, z, -y))
    labels = segments[v, u].astype(np.int64)
    if np.any(labels < 0):
        raise ValueError("PixelwisePlanarity segment IDs must be nonnegative.")
    labels[labels == 0] = -1
    colors = color_segments(rgb[v, u], labels, labels >= 0)
    return xyz, colors, labels


def camera_cloud(layers, view_id):
    index = layers._index("pixelwise")
    if not index or index[0].name == "review-data.js" or view_id not in index[2]:
        raise FileNotFoundError("No native PixelwisePlanarity map for this view.")
    manifest, spec, frames = index
    name = frames[view_id]["name"]
    maps = inside(manifest.parent, name + ".npz")
    if not maps.is_file():
        raise FileNotFoundError("This camera map has not been written yet.")
    if spec.get("camera_convention") != "opencv" or spec.get("depth_convention") != "camera_z_metres":
        raise ValueError("Expected PixelwisePlanarity camera-z depth in an OpenCV camera.")
    scene = Path(spec["source_scene"])
    cameras, _ = training_cameras(scene)
    if view_id not in cameras:
        raise ValueError("This camera is missing from the registered training split.")
    _, _, K, native_size = cameras[view_id]
    ratio = min(1., int(spec["max_side"]) / max(native_size))
    map_size = tuple(max(1, round(dim * ratio)) for dim in native_size)
    with np.load(maps, allow_pickle=False) as arrays:
        depth, valid, segments = (arrays[key] for key in ("depth", "valid", "segments"))
    if depth.shape != map_size[::-1]:
        raise ValueError("Depth grid does not match this camera's export resolution.")
    with Image.open(inside(scene / "images", name, registered_photo=True)) as image:
        if image.size != native_size:
            raise ValueError("RGB dimensions differ from the registered camera.")
        rgb = np.asarray(image.convert("RGB").resize(map_size, Image.Resampling.LANCZOS))
    xyz, colors, labels = backproject(depth, valid, segments, rgb, K, native_size)
    return cloud_html(xyz, colors, labels, camera_local=True).encode("utf-8")
