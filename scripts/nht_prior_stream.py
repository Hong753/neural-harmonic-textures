"""Progressive, unfused WorldMirror samples across the entire training split."""

import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from nht_prior_cloud import POINT, confidence_u8


MAX_POINTS = 3_200_000
MAX_BATCH = 32
# Keep one compact camera-local sample per map, independent of the chosen
# display frame. 3.2M points take 70.4 MB plus per-view metadata.
LOCAL = np.dtype([("xyz", "<f4", 3), ("normal", "<f2", 3), ("rgb", "u1", 3), ("rank", "u1")])


def _read_local(cam, side, budget):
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
    norm2 = np.einsum("ijk,ijk->ij", n, n, dtype=np.float32, casting="unsafe")
    good &= np.isfinite(z) & (z > 0) & np.isfinite(norm2) & (norm2 > 1.e-10)

    # Stratify over the image so unobserved regions remain unfilled. For a
    # very sparse map, a regular grid can miss every valid pixel.
    sw = min(w, budget, max(1, int(np.sqrt(budget * w / h))))
    sh = min(h, budget // sw)
    ys = ((np.arange(sh) + .5) * h / sh).astype(int)
    xs = ((np.arange(sw) + .5) * w / sw).astype(int)
    row, col = np.nonzero(good[np.ix_(ys, xs)])
    y, x = ys[row], xs[col]
    if not len(x) and good.any():
        valid = np.flatnonzero(good)
        pick = np.linspace(0, len(valid)-1, min(len(valid), budget), dtype=int)
        y, x = np.divmod(valid[pick], w)

    data = np.empty(len(x), dtype=LOCAL)
    depth = z[y, x]
    data["xyz"][:, 0] = (x + .5 - K[0, 2]) * depth / K[0, 0]
    data["xyz"][:, 1] = (y + .5 - K[1, 2]) * depth / K[1, 1]
    data["xyz"][:, 2] = depth
    data["normal"] = n[y, x] / np.sqrt(norm2[y, x, None])
    data["rank"] = confidence_u8(confidence, good, (y, x))
    with Image.open(cam["photo"]) as image:
        if image.size != (width, height):
            raise ValueError(f"Photo and camera dimensions differ for {cam['name']}")
        # Request a reduced JPEG decode. Only access the sampled pixels.
        image.draft("RGB", (sw, sh))
        u = ((x + .5) * image.width / w).astype(int)
        v = ((y + .5) * image.height / h).astype(int)
        data["rgb"] = np.asarray(image.convert("RGB"))[v, u]
    return data, K, w, h


def _stamp(path):
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _batch(preview, indices, budget):
    # The inspector serializes requests. Only its request worker mutates the
    # cache, while up to four readers decompress independent files in parallel.
    if not hasattr(preview, "_overview"):
        preview._overview = OrderedDict()
    cache = preview._overview
    jobs = []
    result = {}
    for i in indices:
        cam = preview.cams[preview.ids[i]]
        stamp = (preview.side, budget, _stamp(cam["path"]), _stamp(cam["photo"]))
        if i in cache and cache[i][0] == stamp:
            result[i] = cache[i][1]
            cache.move_to_end(i)
        else:
            jobs.append((i, stamp, cam))
    if jobs:
        with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
            pending = [(i, stamp, pool.submit(_read_local, cam, preview.side, budget))
                       for i, stamp, cam in jobs]
            for i, stamp, task in pending:
                result[i] = task.result()
                cache[i] = stamp, result[i]
                cache.move_to_end(i)
                # Also bound metadata for very large or mostly empty captures.
                if len(cache) > 16_384:
                    cache.popitem(last=False)
    return result


def overview(preview, index, indices):
    """Stream a batch of ready training cameras, preserving request order."""
    ready = set(preview.status.get("available", ()))
    def valid(i):
        return type(i) is int and 0 <= i < len(preview.ids) and i in ready

    if (not valid(index) or not isinstance(indices, list) or not 1 <= len(indices) <= MAX_BATCH
            or not all(valid(i) for i in indices) or len(set(indices)) != len(indices)):
        raise ValueError("Select 1 to 32 distinct available training cameras and a valid reference")
    budget = min(4096, max(1, MAX_POINTS // len(preview.ids)))
    ref = np.asarray(preview.cams[preview.ids[index]]["c2w"], dtype=np.float64)
    samples = _batch(preview, indices, budget)
    views, records = [], bytearray()
    for i in indices:
        cam = preview.cams[preview.ids[i]]
        data, K, w, h = samples[i]
        pose = np.eye(4)
        other = np.asarray(cam["c2w"], dtype=np.float64)
        pose[:3, :3] = ref[:3, :3].T @ other[:3, :3]
        pose[:3, 3] = ref[:3, :3].T @ (other[:3, 3] - ref[:3, 3])
        points = np.empty(len(data), dtype=POINT)
        points["xyz"] = data["xyz"] @ pose[:3, :3].T + pose[:3, 3]
        n = data["normal"].astype(np.float32) @ pose[:3, :3].T
        points["normal"] = np.rint((n + 1.) * 127.5).clip(0, 255)
        points["rgb"], points["confidence"] = data["rgb"], data["rank"]
        # One byte carries a display color only. The views table retains
        # the true, unbounded training index and point range for picking.
        points["view"] = 0 if i == index else 1 + (167 * i) % 255
        views.append(dict(name=cam["name"], index=i, pose=pose.tolist(), K=K.tolist(),
                          w=w, h=h, start=len(records) // POINT.itemsize, count=len(data)))
        records.extend(points.tobytes())
    return dict(points=base64.b64encode(records).decode("ascii"), views=views,
                pending=0, budget=budget)
