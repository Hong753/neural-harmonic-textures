"""Bounded point samples from saved prior maps in the selected camera frame."""

import base64

import numpy as np
from PIL import Image


MAX_POINTS = 500_000
MAX_CONTEXT = 96
POINT = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3), ("view", "u1"),
                  ("normal", "u1", 3), ("confidence", "u1")])


def confidence_u8(confidence, valid, sample=None):
    """Within-image confidence percentile. Equal values share the upper rank."""
    if sample is None:
        sample = (...,)
    if confidence is None:
        return valid[sample].astype(np.uint8) * 255
    if confidence.shape != valid.shape or confidence.dtype.kind not in "fiu":
        raise ValueError("Expected one depth confidence score per pixel")
    measured = valid & np.isfinite(confidence) & (confidence > 0)
    scores = np.sort(confidence[measured])
    mask = measured[sample]
    out = np.zeros(mask.shape, dtype=np.uint8)
    if len(scores):
        rank = np.searchsorted(scores, confidence[sample][mask], side="right")
        out[mask] = np.rint(rank * (255. / len(scores))).astype(np.uint8)
    return out


def _cameras(preview, index, scope):
    available = preview.status.get("available", ())
    if type(index) is not int or index not in available:
        raise ValueError("Select an available training camera")
    key = preview.ids[index]
    cam = preview.cams[key]
    ready = {preview.ids[i] for i in available}
    if scope == "scene":
        rest = [preview.ids[i] for i in available if i != index]
        sample = np.linspace(0, len(rest)-1, min(MAX_CONTEXT, len(rest)), dtype=int)
        others = [rest[i] for i in sample]
    elif scope == "group":
        with np.load(cam["path"], allow_pickle=False) as frame:
            if "joint_camera_indices" not in frame:
                raise ValueError("No saved training group for this camera")
            ids = frame["joint_camera_indices"]
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) > MAX_CONTEXT + 1
                or key not in ids or len(set(ids)) != len(ids)
                or any(i not in preview.train_index for i in ids)):
            raise ValueError("Invalid joint training camera indices")
        others = [i for i in ids.tolist() if i != key]
    elif scope == "neighbors":
        with np.load(cam["path"], allow_pickle=False) as frame:
            z, good = frame["depth"], frame["valid"]
        depth = z[good & (z > 0) & np.isfinite(z)]
        others = (preview.neighbors.choose(cam, float(np.median(depth)), 5)
                  if len(depth) and preview.neighbors is not None else [])
    else:
        raise ValueError("Select group, neighbors or scene")
    selected = [key] + [i for i in others if i in ready]
    return selected, len(others) + 1 - len(selected)


def _sample(cam, ref, side, budget, ordinal):
    width, height = cam["size"]
    ratio = min(1., side / max(width, height))
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    K = np.diag([w / width, h / height, 1.]) @ cam["K"]
    with np.load(cam["path"], allow_pickle=False) as frame:
        z, n, good = frame["depth"], frame["normal"], frame["valid"]
        confidence = frame.get("depth_confidence")
    if (z.shape != (h, w) or n.shape != (h, w, 3) or good.shape != z.shape
            or good.dtype != np.bool_ or z.dtype.kind != "f" or n.dtype.kind != "f"):
        raise ValueError(f"Invalid prediction for {cam['name']}")
    z, n = z.astype(np.float32, copy=False), n.astype(np.float32, copy=False)
    length = np.linalg.norm(n, axis=-1)
    good &= np.isfinite(z) & (z > 0) & np.isfinite(length) & (length > 1.e-5)
    # Take a regular grid before validity checks, so holes remain visible.
    sw = min(w, budget, max(1, int(np.sqrt(budget * w / h))))
    sh = min(h, budget // sw)
    y = ((np.arange(sh) + .5) * h / sh).astype(int)
    x = ((np.arange(sw) + .5) * w / sw).astype(int)
    row, col = np.nonzero(good[np.ix_(y, x)])
    y, x = y[row], x[col]
    cloud = np.empty(len(x), dtype=POINT)
    # Subtract translations before lowering precision. All maps already use
    # group-calibrated metric camera Z, with no per-image realignment here.
    pose = np.eye(4)
    other = np.asarray(cam["c2w"], dtype=np.float64)
    pose[:3, :3] = ref[:3, :3].T @ other[:3, :3]
    pose[:3, 3] = ref[:3, :3].T @ (other[:3, 3] - ref[:3, 3])
    depth = z[y, x]
    xyz = np.column_stack(((x + .5 - K[0, 2]) * depth / K[0, 0],
                           (y + .5 - K[1, 2]) * depth / K[1, 1], depth))
    cloud["xyz"] = xyz @ pose[:3, :3].T + pose[:3, 3]
    normals = (n[y, x] / length[y, x, None]) @ pose[:3, :3].T
    cloud["normal"] = np.rint((normals + 1.) * 127.5).clip(0, 255)
    cloud["confidence"] = confidence_u8(confidence, good, (y, x))
    with Image.open(cam["photo"]) as image:
        if image.size != (width, height):
            raise ValueError(f"Photo and camera dimensions differ for {cam['name']}")
        # JPEG decoding can subsample large captures before the final resize.
        image.draft("RGB", (w, h))
        cloud["rgb"] = np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))[y, x]
    cloud["view"] = ordinal
    return cloud, dict(name=cam["name"], pose=pose.tolist(), K=K.tolist(), w=w, h=h, count=len(x))


def cloud(preview, index, scope):
    """Return camera metadata and packed 20-byte little-endian point records."""
    cameras, pending = _cameras(preview, index, scope)
    ref = np.asarray(preview.cams[cameras[0]]["c2w"], dtype=np.float64)
    views, records = [], bytearray()
    for ordinal, key in enumerate(cameras):
        points, meta = _sample(preview.cams[key], ref, preview.side, MAX_POINTS // len(cameras), ordinal)
        views.append(dict(**meta, index=preview.train_index[key], start=len(records) // POINT.itemsize))
        records.extend(points.tobytes())
    return dict(points=base64.b64encode(records).decode("ascii"), views=views, pending=pending)
