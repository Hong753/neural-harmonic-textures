"""Build camera-wide multiview geometry targets for indoor NHT reconstruction."""

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from tqdm import tqdm

from nht_moge_targets import _calibrate, _read_prediction
from nht_planar_precompute import _source_identity, _train_indices
from nht_plane_image_evidence import _visible
from prepare_nht_plane_evidence import select_inputs


FORMAT = 1
BACKENDS = {"sam3": "sam3", "pixelwise": "pixelwise-planarity", "moge3": "moge3"}


@dataclass
class SurfaceView:
    name: str
    K: np.ndarray
    c2w: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    weight: np.ndarray
    plane_id: np.ndarray
    lidar_depth: np.ndarray

    @property
    def valid(self):
        return self.weight > 0


def _size(size, max_side):
    ratio = min(1., max_side / max(size))
    return [max(1, round(k * ratio)) for k in size]


def _geometry_signature(parser, ids):
    h = hashlib.sha256()
    for i in ids:
        cid = parser.camera_ids[i]
        h.update(json.dumps([int(i), parser.image_names[i], int(cid), list(map(int, parser.imsize_dict[cid]))]).encode())
        for mat in (parser.Ks_dict[cid], parser.params_dict[cid], parser.camtoworlds[i]):
            h.update(np.asarray(mat, dtype="<f8").tobytes())
    h.update(np.asarray(parser.transform, dtype="<f8").tobytes())
    h.update(np.asarray([len(parser.points)], dtype="<i8").tobytes())
    rows = np.linspace(0, len(parser.points) - 1, min(4096, len(parser.points)), dtype=np.int64)
    h.update(np.asarray(parser.points[rows], dtype="<f8").tobytes())
    return h.hexdigest()


class _Views(Mapping):
    def __init__(self, root, cameras, accepted):
        self.root = root
        self.cameras = {row["index"]: row for row in cameras if row["index"] in accepted}

    def __iter__(self):
        return iter(self.cameras)

    def __len__(self):
        return len(self.cameras)

    def __contains__(self, key):
        return key in self.cameras

    def __getitem__(self, i):
        cam = self.cameras[i]
        with np.load(self.root / "views" / f"{i:08d}.npz", allow_pickle=False) as f:
            return SurfaceView(cam["name"], np.asarray(cam["K"], np.float32), np.asarray(cam["c2w"], np.float32),
                               f["depth"], f["normal"].astype(np.float32), f["weight"].astype(np.float32),
                               f["plane_id"], f["lidar_depth"])


class SurfaceTargets:
    def __init__(self, directory, parser=None, train_indices=None):
        directory = Path(directory).expanduser().resolve()
        self.metadata = json.loads((directory / "manifest.json").read_bytes())
        if self.metadata.get("version") != FORMAT:
            raise ValueError(f"Unsupported surface target cache: {directory}")
        if parser is not None:
            ids = _train_indices(parser, train_indices)
            if (Path(parser.data_dir).resolve() != Path(self.metadata["source_scene"]).resolve()
                    or self.metadata["geometry_signature"] != _geometry_signature(parser, sorted(ids))):
                raise ValueError("Surface targets do not match this normalized training model, calibration and split")
        accepted = set(self.metadata["accepted"])
        self.views = _Views(directory, self.metadata["cameras"], accepted)
        if not self.views or len(self.views) != len(accepted):
            raise ValueError("Surface cache contains no usable registered training views")


def _save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            if path.suffix == ".json":
                stream.write(json.dumps(arrays, allow_nan=False, ensure_ascii=True).encode("ascii"))
            else:
                np.savez_compressed(stream, **arrays)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _config(source, cache, parser, ids, max_side):
    source = Path(source).resolve()
    inputs, rgb_signature = select_inputs(source, 0)
    if [row[0] for row in inputs] != [parser.image_names[i] for i in ids]:
        raise ValueError("Surface targets require the full filename-sorted training split")
    specs, manifests, files = {}, {}, hashlib.sha256()
    for folder, backend in BACKENDS.items():
        root = cache / folder
        manifest = (root / "manifest.json").read_bytes()
        spec = json.loads(manifest)
        if (spec.get("version") != 1 or spec.get("backend") != backend or not spec.get("model")
                or Path(spec["source_scene"]).resolve() != source or spec.get("test_every") != 8
                or spec.get("camera_convention") != "opencv" or spec.get("inputs_sha256") != rgb_signature
                or spec.get("images") != [item[0] for item in inputs]
                or (backend != "sam3" and spec.get("depth_convention") != "camera_z_metres")):
            raise ValueError(f"Expected a completed all-training-view {backend} export for {source}: {root}")
        for name, _, _ in inputs:
            info = (root / (name + ".npz")).stat()
            files.update(json.dumps([folder, name, info.st_size, info.st_mtime_ns]).encode())
        specs[folder], manifests[folder] = spec, hashlib.sha256(manifest).hexdigest()
    cameras = []
    for i, (name, _, native_K) in zip(ids, inputs):
        cid = parser.camera_ids[i]
        dims = list(map(int, parser.imsize_dict[cid]))
        K = np.array(parser.Ks_dict[cid], dtype=np.float64)
        if len(parser.params_dict[cid]) or not np.allclose(native_K, K, rtol=1e-5, atol=1e-4):
            raise ValueError(f"Native pinhole calibration required: {name}")
        grid = _size(_size(dims, specs["moge3"]["max_side"]), max_side)
        K[:2] *= (np.array(grid) / dims)[:, None]
        cameras.append(dict(index=int(i), name=name, K=K.tolist(), c2w=np.asarray(parser.camtoworlds[i]).tolist(),
                            native_size=dims, target_size=grid))
    meta = dict(version=FORMAT, source_scene=str(source), cache=str(cache), max_side=max_side,
                source_identity=_source_identity(parser, ids), geometry_signature=_geometry_signature(parser, ids),
                colmap_to_training=np.asarray(parser.transform).tolist(), train_indices=list(map(int, ids)),
                cameras=cameras, evidence_manifest_sha256=manifests, evidence_map_stats_sha256=files.hexdigest())
    return specs, meta


def _rays(K, shape):
    y, x = np.indices(shape, dtype=np.float32)
    yn = (y + .5 - K[1, 2]) / K[1, 1]
    return np.stack(((x + .5 - K[0, 2] - K[0, 1] * yn) / K[0, 0], yn, np.ones_like(x)), axis=-1)


def _segments(path, native_size, export_side, shape):
    with np.load(path, allow_pickle=False) as data:
        seg = data["segments"]
    if seg.shape != tuple(_size(native_size, export_side)[::-1]) or seg.dtype.kind not in "iu" or np.any(seg < 0):
        raise ValueError(f"Invalid plane segmentation: {path}")
    h, w = shape
    iy = ((np.arange(h) + .5) * seg.shape[0] / h).astype(int)
    ix = ((np.arange(w) + .5) * seg.shape[1] / w).astype(int)
    return seg[np.ix_(iy, ix)]


def _fit_patch(xyz, normals, rng):
    # Test local tangent hypotheses to separate adjacent faces even when one SAM
    # label crosses a corner. Use a bounded point sample for every candidate.
    if len(xyz) < 24:
        return None
    sample = rng.choice(len(xyz), min(640, len(xyz)), replace=False)
    p, n = xyz[sample], normals[sample]
    anchors = rng.choice(len(p), min(32, len(p)), replace=False)
    axes = n[anchors]
    offset = np.einsum("ij,ij->i", axes, p[anchors])
    agreement = np.abs(p @ axes.T - offset) <= .018 * p[:, 2:3]
    agreement &= np.abs(n @ axes.T) >= .91
    best = agreement[:, agreement.sum(0).argmax()]
    if best.sum() < max(16, .12 * len(sample)):
        return None
    pts = p[best].astype(np.float64)
    center = pts.mean(axis=0)
    eig, vectors = np.linalg.eigh((pts - center).T @ (pts - center) / len(pts))
    if eig[1] < (np.median(pts[:, 2]) * .001)**2 or eig[0] > .08 * eig[1]:
        return None
    axis = vectors[:, 0].astype(np.float32)
    if axis @ center > 0:
        axis *= -1
    distance = float(np.median(pts @ axis))
    return axis, distance


def fit_camera_planes(depth, normal, valid, pixelwise, sam, K):
    """Return camera-local plane ID, analytic z and normal over geometric mask interiors."""
    rays = _rays(K, depth.shape).reshape(-1, 3)
    z, n, good = depth.ravel(), normal.reshape(-1, 3), valid.ravel()
    out_z, out_n = z.copy(), n.copy()
    labels = np.zeros(depth.size, np.int32)
    sequence = 0
    rng = np.random.default_rng(1729)
    for segments in (pixelwise, sam):
        # Avoid repeated whole-image scans when many small objects appear.
        interior = ((segments > 0) & (maximum_filter(segments, 3) == minimum_filter(segments, 3)))
        rows = np.flatnonzero(interior.ravel() & (labels == 0))
        if not len(rows):
            continue
        values = segments.ravel()[rows]
        order = np.argsort(values, kind="stable")
        groups = np.split(rows[order], np.flatnonzero(np.diff(values[order])) + 1)
        for group in groups:
            rest = group[good[group]]
            initial = len(rest)
            while len(rest) >= max(24, .12 * initial):
                model = _fit_patch(rays[rest] * z[rest, None], n[rest], rng)
                if model is None:
                    break
                axis, distance = model
                cosine = np.einsum("ij,j->i", rays[rest], axis)
                pred = np.divide(distance, cosine, out=np.zeros_like(cosine), where=np.abs(cosine) > .12)
                agree = (np.abs(pred - z[rest]) <= .045 * z[rest]) & (np.abs(n[rest] @ axis) >= .9)
                if agree.sum() < max(24, .12 * initial):
                    break
                sequence += 1
                keep = rest[agree]
                labels[keep], out_z[keep], out_n[keep] = sequence, pred[agree], axis
                # An overwhelmingly single-face region can bridge missing local depth.
                # These inferred pixels still require an independent view's measured prediction.
                if len(rest) == initial and agree.sum() >= .9 * initial and initial >= .5 * len(group):
                    gap = group[(~good[group]) & (z[group] <= 0)]
                    denom = np.einsum("ij,j->i", rays[gap], axis)
                    gap = gap[denom < -.12]
                    if len(gap):
                        labels[gap], out_z[gap], out_n[gap] = sequence, distance / (rays[gap] @ axis), axis
                rest = rest[~agree]
    return labels.reshape(depth.shape), out_z.reshape(depth.shape), out_n.reshape(normal.shape)


def _reproject(center_cam, xyz, normals, peer_cam, raw):
    K = np.asarray(peer_cam["K"], np.float32)
    a, b = (np.asarray(cam["c2w"], dtype=np.float32) for cam in (center_cam, peer_cam))
    rotation = b[:3, :3].T @ a[:3, :3]
    trans = b[:3, :3].T @ (a[:3, 3] - b[:3, 3])
    points = np.einsum("ij,nj->ni", rotation, xyz) + trans
    z = points[:, 2]
    inv_z = np.divide(1, z, out=np.zeros_like(z), where=z > 1e-6)
    uv = points[:, :2] * inv_z[:, None]
    u = (K[0, 0] * uv[:, 0] + K[0, 1] * uv[:, 1] + K[0, 2])
    v = K[1, 1] * uv[:, 1] + K[1, 2]
    height, width = raw["valid"].shape
    inside = (z > 1e-6) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
    ids = np.flatnonzero(inside)
    x, y = u[ids].astype(np.int64), v[ids].astype(np.int64)
    known = raw["valid"][y, x]
    ids, x, y = ids[known], x[known], y[known]
    pred = raw["raw_depth"][y, x]
    peer_n = raw["raw_normal"][y, x]
    rotated = np.einsum("ij,nj->ni", rotation, normals[ids])
    same_z = np.abs(pred - z[ids]) <= .045 * np.minimum(pred, z[ids])
    same_n = np.abs(np.einsum("ij,ij->i", rotated, peer_n)) >= .88
    agree = same_z & same_n
    # A closer return in the neighbor may be an occluder. A farther measured
    # surface implies free space in front and counts against this proposal.
    contrary = (pred > 1.08 * z[ids]) | (same_z & ~same_n)
    return ids[agree], ids[agree & (raw["plane_id"][y, x] > 0)], ids[contrary]


def verify_view(cam, candidate, peers):
    ids = np.flatnonzero((candidate["valid"] | (candidate["plane_id"] > 0)) & (candidate["depth"] > 0))
    z = candidate["depth"].ravel()[ids]
    points = _rays(np.asarray(cam["K"], np.float32), candidate["depth"].shape).reshape(-1, 3)[ids] * z[:, None]
    normals = candidate["normal"].reshape(-1, 3)[ids]
    agrees = np.zeros(len(ids), np.int16)
    planes = np.zeros_like(agrees)
    contradicts = np.zeros_like(agrees)
    peers = list(peers)
    for peer_cam, raw in peers:
        yes, mask, no = _reproject(cam, points, normals, peer_cam, raw)
        agrees[yes] += 1
        planes[mask] += 1
        contradicts[no] += 1
    output = np.zeros(candidate["depth"].size, dtype=np.float32)
    labels = candidate["plane_id"].copy().ravel()
    geometric = (agrees > 0) & (agrees > contradicts)
    # Two stations must corroborate planar extent. A single-view slope with
    # consistent depth can still supervise the nonplanar surface.
    planar = geometric & (labels[ids] > 0) & (planes > 0)
    off = geometric & (labels[ids] == 0)
    # Where neighbors see the surface but do not corroborate its mask, test the
    # raw (unflattened) z and normal before allowing a nonplanar target there.
    fallback = np.flatnonzero(geometric & (labels[ids] > 0) & ~planar & candidate["valid"].ravel()[ids])
    if len(fallback):
        rows = ids[fallback]
        raw_z = candidate["raw_depth"].ravel()[rows]
        raw_xyz = points[fallback] * (raw_z / z[fallback])[:, None]
        raw_n = candidate["raw_normal"].reshape(-1, 3)[rows]
        yes_raw = np.zeros(len(rows), np.int16)
        no_raw = np.zeros_like(yes_raw)
        for peer_cam, raw in peers:
            yes, _, no = _reproject(cam, raw_xyz, raw_n, peer_cam, raw)
            yes_raw[yes] += 1
            no_raw[no] += 1
        agrees[fallback], contradicts[fallback] = yes_raw, no_raw
        off[fallback] = yes_raw > no_raw
    output[ids[planar]] = np.minimum(1., .65 + .12 * agrees[planar]) / (1 + contradicts[planar])
    output[ids[off]] = np.minimum(.75, .40 + .12 * agrees[off]) / (1 + contradicts[off])
    final_plane = np.zeros_like(labels)
    final_plane[ids[planar]] = labels[ids[planar]]
    shape = candidate["depth"].shape
    depth, normal = candidate["depth"].copy(), candidate["normal"].astype(np.float32)
    # Use the independent monocular estimate outside two-view plane regions.
    depth.ravel()[ids[off]] = candidate["raw_depth"].ravel()[ids[off]]
    normal.reshape(-1, 3)[ids[off]] = candidate["raw_normal"].reshape(-1, 3)[ids[off]]
    weight = output.reshape(shape)
    depth[weight == 0], normal[weight == 0] = 0, 0
    return dict(depth=depth, normal=normal.astype(np.float16), weight=weight.astype(np.float16),
                plane_id=final_plane.reshape(shape), lidar_depth=candidate["lidar_depth"])


def _camera_maps(cam, specs, cache, max_side, xyz):
    name = cam["name"]
    depth, normal, valid = _read_prediction(cache / "moge3" / (name + ".npz"), cam["native_size"],
                                             specs["moge3"]["max_side"], max_side)
    shape = depth.shape
    if list(shape[::-1]) != cam["target_size"]:
        raise ValueError(f"Unexpected target grid for {name}")
    K = np.asarray(cam["K"], np.float32)
    _, x, y, z = _visible(xyz, np.asarray(cam["c2w"]), K, cam["target_size"], shape)
    scan = np.zeros(shape, np.float32)
    scan[y, x] = z
    return depth, normal, valid, scan


def _candidate(cam, specs, cache, maps, scale):
    raw, raw_n, ok, scan = maps
    raw = (raw * scale).astype(np.float32)
    ok = ok.copy()
    h, w = raw.shape
    radius = max(1, round(.006 * max(h, w)))
    discrepancy = ((scan > 0) & (raw > 0) & (np.abs(raw - scan) > .12 * np.minimum(raw, scan)))
    blocked = maximum_filter(discrepancy, 2 * radius + 1)
    ok &= ~blocked
    masks = [_segments(cache / key / (cam["name"] + ".npz"), cam["native_size"], specs[key]["max_side"], raw.shape)
             for key in ("pixelwise", "sam3")]
    ray = _rays(np.asarray(cam["K"], np.float32), raw.shape)
    raw_n = np.where((ray * raw_n).sum(-1, keepdims=True) > 0, -raw_n, raw_n)
    plane, depth, normal = fit_camera_planes(raw, raw_n, ok, *masks, np.asarray(cam["K"], np.float32))
    plane_conflict = (scan > 0) & (depth > 0) & (np.abs(depth - scan) > .12 * np.minimum(depth, scan))
    blocked |= maximum_filter(plane_conflict, 2 * radius + 1)
    ok &= ~blocked
    plane[blocked] = 0
    depth[blocked] = 0
    return dict(depth=depth, normal=normal.astype(np.float16), valid=ok, plane_id=plane,
                raw_depth=raw, raw_normal=raw_n.astype(np.float16), lidar_depth=scan)


def _candidate_path(work, i):
    return work / f"{i:08d}.npz"


def _prep_one(cam, work, source, specs, max_side, xyz, fallback=None):
    i = cam["index"]
    file = _candidate_path(work, i)
    report = file.with_suffix(".json")
    if report.exists():
        old = json.loads(report.read_bytes())
        if (file.exists() and old["usable"]) or (fallback is None and not old["usable"]):
            return old
    maps = _camera_maps(cam, specs, source, max_side, xyz)
    depth, _, valid, scan = maps
    y, x = np.nonzero(scan)
    scale, _, stats = _calibrate(depth, valid, x, y, scan[y, x])
    stats = {**stats, "index": i, "usable": scale is not None, "calibration": "direct"}
    if scale is None and fallback is not None:
        scale, neighbors = fallback
        supported = (scan > 0) & valid
        if supported.sum() >= 4 and np.median(np.abs(np.log(depth[supported] * scale / scan[supported]))) > np.log(1.10):
            return stats
        stats.update(usable=True, calibration="neighbor_scale", scale_to_training_units=scale,
                     calibration_neighbors=neighbors)
    if scale is not None:
        proposal = _candidate(cam, specs, source, maps, scale)
        if proposal["valid"].sum() >= 32:
            stats["typical_depth"] = float(np.median(proposal["raw_depth"][proposal["valid"]]))
            _save(file, **proposal)
        else:
            stats.update(usable=False, reason="insufficient_valid_pixels")
    _save(report, **stats)
    return stats


class _CameraNeighbors:
    def __init__(self, cameras):
        self.ids = np.array(list(cameras), dtype=np.int64)
        poses = np.asarray([cam["c2w"] for cam in cameras.values()])
        self.centers, self.forward = poses[:, :3, 3], poses[:, :3, 2]

    def choose(self, cam, typical_z, count=6):
        c2w = np.asarray(cam["c2w"])
        delta = self.centers - c2w[:3, 3]
        dist = np.linalg.norm(delta, axis=1)
        facing = np.einsum("ij,j->i", self.forward, c2w[:3, 2])
        eligible = np.flatnonzero((dist >= .012 * typical_z) & (dist <= .9 * typical_z) & (facing > .55))
        scores = dist[eligible] / typical_z + .55 * (1 - facing[eligible])
        chosen = []
        for pos in eligible[np.argsort(scores, kind="stable")]:
            if all(np.linalg.norm(delta[pos] - delta[j]) >= .008 * typical_z for j in chosen):
                chosen.append(pos)
            if len(chosen) == count:
                break
        return self.ids[chosen].tolist()


def _build(output, parser, specs, meta):
    work, cache = output / ".work", Path(meta["cache"])
    work.mkdir(exist_ok=True)
    count = min(len(parser.points), 500_000)
    if count < 64:
        raise ValueError("Insufficient registered LiDAR returns for metric scale calibration")
    edges = np.arange(count + 1, dtype=np.int64) * len(parser.points) // count
    rows = edges[:-1] + np.random.default_rng(42).integers(np.diff(edges))
    xyz = np.asarray(parser.points[rows], np.float32)
    cameras = {cam["index"]: cam for cam in meta["cameras"]}
    stats = {}
    for i, cam in tqdm(cameras.items(), desc="Calibrating depth and fitting full plane masks", unit="view"):
        stats[i] = _prep_one(cam, work, cache, specs, meta["max_side"], xyz)
    direct = {i: cam for i, cam in cameras.items() if stats[i]["usable"] and stats[i]["calibration"] == "direct"}
    if not direct:
        raise ValueError("No training camera has a scale supported by the native LiDAR")
    direct_neighbors = _CameraNeighbors(direct)
    typical = float(np.median([stats[i]["typical_depth"] for i in direct]))
    # A camera with few returns can borrow scale when multiple neighboring
    # calibrated estimates agree. Never propagate an inconsistent direct fit.
    for i, st in list(stats.items()):
        if st["usable"] or st.get("reason") not in ("too_few_visible_lidar_hits", "too_little_spatial_support"):
            continue
        neighbors = direct_neighbors.choose(cameras[i], typical)
        if len(neighbors) < 3:
            continue
        scales = np.array([stats[j]["scale_to_training_units"] for j in neighbors])
        center = float(np.median(scales))
        if np.max(np.abs(np.log(scales / center))) <= np.log(1.08):
            stats[i] = _prep_one(cameras[i], work, cache, specs, meta["max_side"], xyz, (center, neighbors))

    @lru_cache(maxsize=8)
    def load(i):
        with np.load(_candidate_path(work, i), allow_pickle=False) as f:
            return {name: f[name] for name in f.files}

    accepted, counts = [], {}
    for i, cam in tqdm(cameras.items(), desc="Verifying surface pixels across training cameras", unit="view"):
        if not stats[i]["usable"]:
            continue
        final_file = output / "views" / f"{i:08d}.npz"
        receipt = work / f"verified-{i:08d}.json"
        if receipt.exists():
            saved = json.loads(receipt.read_bytes())
            if saved["valid"] == 0 or final_file.is_file():
                if saved["valid"] > 0:
                    accepted.append(i)
                counts[i] = saved
                continue
        neighbors = direct_neighbors.choose(cam, stats[i]["typical_depth"])
        # A neighbor always contributes its calibrated raw prediction; do not
        # validate a fitted plane against another plane extrapolated into a hole.
        out = verify_view(cam, load(i), ((cameras[j], load(j)) for j in neighbors))
        depths = out["depth"][out["weight"] > 0]
        n = len(depths)
        dat = dict(valid=n, plane=int((out["plane_id"] > 0).sum()), pixels=out["weight"].size, neighbors=neighbors,
                   confirmed_p995_depth_training=float(np.quantile(depths, .995)) if n else 0.)
        if n:
            _save(final_file, **out)
            accepted.append(i)
        _save(receipt, **dat)
        counts[i] = dat
    if not accepted:
        raise ValueError("No multiview-confirmed surface pixels. Check calibration, poses, and overlapping train cameras.")
    result = dict(meta, accepted=accepted, calibration=stats, coverage=counts)
    _save(output / "manifest.json", **result)
    load.cache_clear()
    shutil.rmtree(work)
    return SurfaceTargets(output)


@contextmanager
def _build_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".surface.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def prepare(output, parser, train_indices, cache, max_side=512):
    if max_side < 16:
        raise ValueError("The longest surface target side must be at least 16 pixels")
    output = Path(output).expanduser().resolve()
    source = Path(parser.data_dir).resolve()
    cache = Path(cache).expanduser().resolve()
    if output.is_relative_to(source) or output == cache or cache.is_relative_to(output):
        raise ValueError("Choose a dedicated output directory outside the raw scene or model-cache root")
    ids = np.sort(_train_indices(parser, train_indices))
    specs, meta = _config(source, cache, parser, ids, max_side)
    with _build_lock(output):
        config = output / ".config.json"
        if config.exists():
            if json.loads(config.read_bytes()) != meta:
                raise ValueError(f"Surface target inputs or settings changed. Choose a fresh output directory: {output}")
        else:
            if any(p.name != ".surface.lock" for p in output.iterdir()):
                raise ValueError(f"Choose an empty surface target directory: {output}")
            _save(config, **meta)
        if (output / "manifest.json").is_file():
            targets = SurfaceTargets(output, parser, ids)
            if all((output / "views" / f"{i:08d}.npz").is_file() for i in targets.views):
                print(f"Reusing {len(targets.views):,} verified training camera targets in {output}", flush=True)
                return targets
            raise ValueError(f"A target file listed by the manifest is missing: {output}")
        return _build(output, parser, specs, meta)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--cache", required=True, type=Path, help="Completed sam3, pixelwise and moge3 export root")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--max-side", default=512, type=int)
    args = cli.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gsplat" / "examples"))
    from datasets.colmap import Dataset, Parser
    parser = Parser(str(args.source.expanduser().resolve()), factor=1, normalize=True, test_every=8,
                    load_exposure=False, native_images_factor=True)
    targets = prepare(args.output, parser, Dataset(parser, split="train").indices, args.cache, args.max_side)
    print(f"Surface targets: {len(targets.views):,} calibrated, multiview-verified views in {args.output}", flush=True)


if __name__ == "__main__":
    main()
