"""Write a sampled LiDAR plane segmentation in the original COLMAP world frame."""

import colorsys
import json
from pathlib import Path
import tempfile

import numpy as np


def save_plane_preview(path, points, prior, transform, *, fit_stage=None, source_scene=None):
    """Export at most 400k native rows. Gray means unknown or zero confidence."""
    points = np.asarray(points)
    labels, confidence = np.asarray(prior["labels"]), np.asarray(prior["confidence"])
    if points.ndim != 2 or points.shape[1] != 3 or labels.shape != (len(points),) or confidence.shape != labels.shape:
        raise ValueError("Plane preview expects XYZ, plane ID and confidence aligned to native LiDAR rows")
    transform = np.asarray(transform, dtype=np.float64)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])):
        raise ValueError("Expected an affine COLMAP-to-training transform")
    inverse = np.linalg.inv(transform)
    if fit_stage not in (None, "lidar", "discovered", "verified"):
        raise ValueError(f"Unknown plane preview stage: {fit_stage}")
    count = min(len(points), 100_000 if fit_stage else 400_000)
    rows = np.linspace(0, len(points) - 1, count, dtype=np.int64)
    xyz = points[rows] @ inverse[:3, :3].T + inverse[:3, 3]
    ids, weights = labels[rows], confidence[rows].astype(np.float32)
    if (not np.isfinite(xyz).all() or not np.isfinite(weights).all() or
            (weights < 0).any() or (weights > 1).any() or ids.dtype.kind not in "iu" or
            (ids < -1).any() or (ids > np.iinfo(np.int32).max).any()):
        raise ValueError("Invalid coordinates, confidence or integer plane IDs in sampled rows")

    neutral = 132
    unique, lookup = np.unique(ids, return_inverse=True)
    palette = np.full((len(unique), 3), neutral, dtype=np.float32)
    for i, plane_id in enumerate(unique):
        if plane_id >= 0:
            hue = (int(plane_id) * 0.61803398875) % 1
            palette[i] = np.asarray(colorsys.hsv_to_rgb(hue, 0.82, 0.97)) * 255
    rgb = np.rint(neutral + weights[:, None] * (palette[lookup] - neutral)).astype(np.uint8)
    data = np.empty(count, dtype=[("xyz", "<f8", 3), ("rgb", "u1", 3),
                                  ("plane_id", "<i4"), ("confidence", "<f4")])
    data["xyz"], data["rgb"], data["plane_id"], data["confidence"] = xyz, rgb, ids, weights
    stage_comment = f"comment nht_fit_stage {fit_stage}\n" if fit_stage else ""
    if source_scene is not None:
        stage_comment += "comment nht_source_scene_json " + json.dumps(str(Path(source_scene).resolve())) + "\n"
    header = (f"ply\nformat binary_little_endian 1.0\ncomment coordinate_frame original_colmap_world\n{stage_comment}"
              f"element vertex {count}\nproperty double x\nproperty double y\nproperty double z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "property int plane_id\nproperty float confidence\nend_header\n")
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".plane-preview-") as folder:
        temp = Path(folder) / path.name
        with temp.open("wb") as stream:
            stream.write(header.encode("ascii"))
            data.tofile(stream)
        temp.replace(path)
    return count
