"""Align an existing Graphdeco model to an NHT preview through shared cameras."""

import json
from pathlib import Path, PurePosixPath

import numpy as np


def _name(value):
    # Graphdeco often drops the image suffix. Keep dots in frame identifiers.
    p = PurePosixPath(str(value).replace("\\", "/"))
    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"):
        p = p.with_suffix("")
    return str(p)


def _unique(names):
    result = {}
    for i, key in enumerate(names):
        result[key] = None if key in result else i
    return result


def _pairs(source, target):
    src, dst = [_name(n) for n in source], [_name(n) for n in target]
    # A bare filename is safe only when it identifies one camera on both sides.
    exact, files = _unique(src), _unique(n.split("/")[-1] for n in src)
    unique, leaves = _unique(dst), _unique(n.split("/")[-1] for n in dst)
    for name, j in unique.items():
        if j is None:
            continue
        i, leaf = exact.get(name), name.split("/")[-1]
        if i is None and leaves[leaf] is not None:
            i = files.get(leaf)
        if i is not None:
            yield i, j


def _rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return u @ vt


def _scale(x, y, radius):
    # Median slope per anchor, then median across anchors. Bad filename matches
    # cannot dominate this estimate simply by being far from the capture.
    slopes = []
    for i in np.linspace(0, len(x) - 1, min(len(x), 41), dtype=int):
        distance = np.linalg.norm(x - x[i], axis=1)
        far = distance > .05 * radius
        if far.any():
            slopes.append(np.median(np.linalg.norm(y[far] - y[i], axis=1) / distance[far]))
    scale = np.median(slopes) if slopes else 0.
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot recover a positive scale from the saved camera centers.")
    return scale


def align_cameras(cameras, json_path):
    """Return the similarity from NHT training space into the PLY model's world.

    Both sets use OpenCV camera-to-world rotations. Orientation correspondences
    constrain all three axes even for cameras on a straight corridor trajectory.
    The caller must divide transformed camera axes by the recovered scale.
    """
    try:
        rows = json.loads(Path(json_path).read_text())
        if not isinstance(rows, list):
            raise ValueError
        names = [row["img_name"] for row in rows]
        pairs = sorted(_pairs(cameras.names, names))
        poses = np.asarray(cameras.camtoworlds, dtype=np.float64)[[i for i, _ in pairs]]
        rotations = np.asarray([rows[j]["rotation"] for _, j in pairs], dtype=np.float64)
        y = np.asarray([rows[j]["position"] for _, j in pairs], dtype=np.float64)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise ValueError("Cannot read Graphdeco camera names and poses from cameras.json.") from exc
    n = len(pairs)
    if n < 3:
        raise ValueError("Need at least three unambiguous image matches in cameras.json.")
    if (poses.shape != (n, 4, 4) or rotations.shape != (n, 3, 3) or y.shape != (n, 3)
            or not all(np.isfinite(a).all() for a in (poses, rotations, y))):
        raise ValueError("Invalid or nonfinite camera pose in alignment data.")

    x = poses[:, :3, 3]
    radius = np.median(np.linalg.norm(x - np.median(x, axis=0), axis=1))
    if radius < 1e-10:
        raise ValueError("Matched camera centers lack enough motion to resolve scale.")
    relative = rotations @ poses[:, :3, :3].transpose(0, 2, 1)
    r = _rotation(np.median(relative, axis=0))
    s = _scale(x, y, radius)
    t = np.median(y - s * (x @ r.T), axis=0)

    def inliers():
        # Reject coincident names from unrelated captures. Limit orientation
        # error to 0.5 degrees and position error to 0.5% of the capture radius.
        angle_ok = np.linalg.norm(relative - r, axis=(1, 2)) <= 2*np.sqrt(2)*np.sin(np.deg2rad(.25))
        position_ok = np.linalg.norm(y - (s * (x @ r.T) + t), axis=1) <= .005 * s * radius
        valid = angle_ok & position_ok
        if valid.sum() < max(3, .7 * n):
            raise ValueError(f"Camera frames disagree ({valid.sum()}/{n} consistent poses). Check the capture.")
        return valid

    valid = inliers()
    r = _rotation(relative[valid].mean(axis=0))
    a, b = x[valid], y[valid]
    dx = (a - a.mean(axis=0)) @ r.T
    baseline = np.sum(dx ** 2)
    if baseline < 1e-8 * radius ** 2:
        raise ValueError("Inlier cameras lack a usable spatial baseline.")
    s = np.sum(dx * (b - b.mean(axis=0))) / baseline
    t = b.mean(axis=0) - s * (r @ a.mean(axis=0))
    if not np.isfinite(s) or s <= 0:
        raise ValueError("Camera positions do not define a positive scale.")
    inliers()
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = s * r, t
    return transform
