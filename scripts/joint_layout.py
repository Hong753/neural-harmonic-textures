"""Training-only structural planes in the centered, metric MILo camera frame.

SAM 3 supplies class and instance identity. PixelwisePlanarity supplies local
boundaries and confidence. Every plane equation comes from connected measured LiDAR
patches. Two training poses must see the same surface with the same class.
Optional WorldMirror normals can corroborate bounded gaps in a single patch.
They never set the distance to that patch.
"""
import fcntl
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from tqdm import tqdm

from nht_lidar_planes import fit_lidar_planes
from omega_lidar import _project
from prepare_nht_plane_evidence import LAYOUT_PROMPTS, select_inputs, write_atomic


_BACKENDS = {"sam3": "sam3", "pixelwise": "pixelwise-planarity"}
_GRID = 512
_MIN_ALIGNMENT = .95      # within ~18 degrees of the camera-facing scan plane
_PAIR_ALIGNMENT = .966    # within ~15 degrees across cameras
_MIN_CONFIDENCE = .2
_BRACKET_METRES = 1.5


def resolve_root(scene_dir, override=None):
    """Find a complete pair of prior exports in the current or original A100 tree."""
    scene_dir = Path(scene_dir)
    options = [Path(override).expanduser()] if override else [
        scene_dir/"nht", scene_dir/"nht/a100_nht_native120k",
        scene_dir/"3dgs_finetuning/a100_nht_native120k", scene_dir/"3dgs_finetuning", scene_dir]
    for base in options:
        for root in (base, base/"planargs_all", base/"priors/planargs_all"):
            if all((root/k/"manifest.json").is_file() for k in _BACKENDS):
                return root.resolve()
    raise FileNotFoundError(f"Need completed all-view SAM 3 and PixelwisePlanarity masks under {options}")


def _size(native, side):
    ratio = min(1., side / max(native))
    return tuple(max(1, round(d*ratio)) for d in native)


def _validated(data, root):
    names = [data.names[i] for i in data.train]
    if len(names) < 2 or list(data.train) != [i for i in range(len(data.names)) if i % 8]:
        raise ValueError("Layout requires the full training split, holding out every eighth image")
    specs = {}
    digest = hashlib.sha256()
    for folder, backend in _BACKENDS.items():
        raw = (root/folder/"manifest.json").read_bytes()
        spec = json.loads(raw)
        if (spec.get("backend") != backend or spec.get("version") != 1 or
                not spec.get("source_scene") or
                spec.get("camera_convention") != "opencv" or spec.get("test_every") != 8
                or spec.get("images") != names or not spec.get("inputs_sha256")
                or not isinstance(spec.get("max_side"), int) or spec["max_side"] <= 0):
            raise ValueError(f"Incompatible {backend} manifest. Re-export masks on the entire training split")
        digest.update(raw)
        specs[folder] = spec
        for name in names:
            stat = (root/folder/(name+".npz")).stat()
            digest.update(f"{name}\0{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    prompts = specs["sam3"].get("prompts")
    if (not isinstance(prompts, list) or not all(isinstance(s, str) for s in prompts)
            or not set(LAYOUT_PROMPTS).issubset(prompts) or len(prompts) != len(set(prompts))):
        raise ValueError("SAM 3 manifest needs unambiguous wall, floor, ceiling prompts. Re-export masks")
    if specs["sam3"]["inputs_sha256"] != specs["pixelwise"]["inputs_sha256"]:
        raise ValueError("SAM 3 and PixelwisePlanarity exports used different input photos or cameras")
    return specs, dict(version=2, inputs=data.identity, evidence_sha256=digest.hexdigest(),
                       classes=list(LAYOUT_PROMPTS), grid=_GRID)


def _pixelwise_boundary(seg):
    # Zero is unknown. Suppress real segment seams but keep holes within
    # a single segment so a measured layout plane can span weak texture.
    lo = ndimage.minimum_filter(np.where(seg > 0, seg, np.iinfo(seg.dtype).max), 3)
    return ndimage.maximum_filter(seg, 3) > lo


def _masks(root, specs, name, native):
    shape = _size(native, min(_GRID, *(s["max_side"] for s in specs.values())))
    keys = LAYOUT_PROMPTS
    for folder in _BACKENDS:
        spec = specs[folder]
        path = root/folder/(name+".npz")
        with np.load(path, allow_pickle=False) as f:
            seg = f["segments"]
            if (seg.shape != _size(native, spec["max_side"]) or seg.dtype.kind not in "ui"
                    or seg.min() < 0):
                raise ValueError(f"Invalid segmentation grid in {path}")
            if folder == "sam3":
                if "segment_prompt_ids" not in f:
                    raise ValueError(f"{path} lacks segment_prompt_ids. Regenerate SAM 3 masks with prompt labels")
                ids = f["segment_prompt_ids"]
                if (ids.ndim != 1 or ids.dtype.kind not in "ui" or len(ids) <= seg.max() or ids[0] != 0
                        or np.any(ids[1:] < 1) or ids.max() > len(spec["prompts"])):
                    raise ValueError(f"Invalid SAM 3 prompt IDs in {path}")
                classes = np.array([0]+[keys.index(p)+1 if p in keys else 0
                                        for p in spec["prompts"]], np.uint8)[ids]
        # Erode the source grid before nearest-neighbor reduction to preserve
        # thin exclusions, then the joint grid to reject boundary mixtures.
        iy, ix = [((np.arange(d)+.5)*s/d).astype(int) for d, s in zip(shape, seg.shape)]
        sample = np.ix_(iy, ix)
        if folder == "sam3":
            if seg.shape != shape:
                interior = ndimage.minimum_filter(seg, 3) == ndimage.maximum_filter(seg, 3)
                seg = np.where(interior, seg, 0)[sample]
            inside = ndimage.minimum_filter(seg, 3) == ndimage.maximum_filter(seg, 3)
            semantic = np.where(inside, classes[seg], 0).astype(np.uint8)
        else:
            seam = _pixelwise_boundary(seg)[sample]
            seg = seg[sample]
            semantic[seam | _pixelwise_boundary(seg)] = 0
            planar = seg > 0
    return semantic, planar


def _grid(K, pose, native, shape):
    K = K.copy()
    K[:2] *= (np.array(shape[::-1])/native[::-1])[:, None]
    y, x = np.indices(shape, dtype=np.float32)
    v = (y+.5-K[1, 2])/K[1, 1]
    u = (x+.5-K[0, 2]-v*K[0, 1])/K[0, 0]
    rays = np.stack((u, v, np.ones_like(u)), axis=-1)
    return K, pose, rays


def _planes_camera(planes, pose):
    normal = planes[:, :3] @ pose[:3, :3]
    offset = planes[:, :3] @ pose[:3, 3] + planes[:, 3]
    return normal, offset


def _candidate(semantic, seed, depth, camera, planes):
    """Grow plane IDs within a mask. Distant fills need direct support in another camera."""
    _, pose, rays = camera
    # Plane row 0 is reserved for the background in all maps.
    seed = np.where((semantic > 0) & (depth > 0), seed, 0)
    if not seed.any():
        return seed, np.zeros_like(semantic, dtype=bool)
    regions = ndimage.label(semantic > 0)[0]
    dist, (y, x) = ndimage.distance_transform_edt(seed == 0, return_indices=True)
    labels = seed[y, x]
    keep = (semantic > 0) & (regions == regions[y, x]) & (semantic == semantic[y, x])
    normal, offset = _planes_camera(planes, pose)
    cos = np.einsum("ijk,ijk->ij", rays, normal[labels])
    z = np.divide(-offset[labels], cos, out=np.zeros_like(cos), where=np.abs(cos) >= .12)
    # Reject foreground occluders and any measured, contradictory free space.
    keep &= (z > 0) & ((depth <= 0) | (np.abs(z-depth) <= .025+.003*z))
    packed = np.where(keep, (labels << 2) | semantic, 0).astype(np.int32)
    interior = ndimage.minimum_filter(packed, 3) == ndimage.maximum_filter(packed, 3)
    return np.where(interior, packed, 0), dist <= 12


def _bracketed(code, anchor, xyz):
    """Require opposing LiDAR hits on one contiguous scanline of the same plane.

    Stop at exclusions, seams and changes of patch even where two parallel
    planes have identical normals. Bound *both* arms in metres, not pixels.
    """
    inside = np.zeros_like(code, dtype=bool)
    for axis in (0, 1):
        along = code.swapaxes(0, axis)
        points = xyz.swapaxes(0, axis)
        seeds = anchor.swapaxes(0, axis)
        col = np.arange(along.shape[1], dtype=np.int32)
        row = np.arange(along.shape[0])[:, None]
        both = along > 0
        for direction in (1, -1):
            # The last measured pixel, or the start of this run if no hit.
            view = along[:, ::direction]
            stop = seeds[:, ::direction].copy()
            stop[:, 0] = True
            stop[:, 1:] |= view[:, 1:] != view[:, :-1]
            index = np.maximum.accumulate(np.where(stop, col, 0), axis=1)
            hit = col[::direction][index[:, ::direction]]
            delta = points - points[row, hit]
            both &= seeds[row, hit] & (np.einsum("ijk,ijk->ij", delta, delta) <= _BRACKET_METRES**2)
        inside |= both.swapaxes(0, axis)
    return inside


def _normal_support(camera, planes, code, near, planar, seed, depth, prediction):
    """World-space signed normals and confidence, restricted to scan-supported layout."""
    _, pose, rays = camera
    raw, confidence = (t.detach().float().cpu().numpy() for t in prediction)
    if raw.shape != rays.shape or confidence.shape != code.shape:
        raise ValueError("Expected WorldMirror normals and confidence on the layout grid")
    ids = code >> 2
    normal, offset = _planes_camera(planes, pose)
    oriented = np.where((offset < 0)[:, None], -normal, normal)[ids]
    alignment = np.einsum("ijk,ijk->ij", raw, oriented)
    valid = ((ids > 0) & planar & np.isfinite(alignment) & (alignment >= _MIN_ALIGNMENT)
             & np.isfinite(confidence) & (confidence >= _MIN_CONFIDENCE))
    if np.any(valid & ~near):
        # A fitted plane can extend through a textureless gap only inside
        # its measured extent. No support is borrowed across PP abstentions.
        incidence = -np.einsum("ijk,ijk->ij", rays, oriented)
        z = np.abs(offset[ids]) / np.maximum(incidence, .12)
        anchor = (seed == ids) & (ids > 0) & (depth > 0) & planar
        valid &= near | _bracketed(np.where(planar, code, 0), anchor, rays*z[..., None])
    wm = np.zeros((*code.shape, 4), np.float32)
    wm[valid, :3] = raw[valid] @ pose[:3, :3].T
    wm[valid, 3] = np.minimum(1., confidence[valid])
    return wm


def _verify(src, labels, near, peers, planes, wm=None):
    """Reproject the analytic surface into independent, nearby training poses."""
    _, pose, rays = src
    rows = np.flatnonzero(labels)
    output = np.zeros_like(labels)
    if wm is not None:
        confidence = np.zeros(labels.shape, np.uint8)
        holes = np.zeros(labels.shape, bool)
    if not len(rows):
        return output if wm is None else (output, confidence, holes)
    code = labels.ravel()[rows]
    ids = code >> 2
    normal, offset = _planes_camera(planes, pose)
    ray = rays.reshape(-1, 3)[rows]
    z = -offset[ids]/np.einsum("ij,ij->i", ray, normal[ids])
    xyz = (ray*z[:, None]) @ pose[:3, :3].T + pose[:3, 3]
    votes = np.zeros(len(rows), np.uint8)
    observed = near.ravel()[rows]
    if wm is not None:
        source = wm.reshape(-1, 4)[rows]
        best = np.zeros(len(rows), np.float32)
    for K, other, peer, peer_near, *extra in peers:
        if np.linalg.norm(other[:3, 3] - pose[:3, 3]) < .05:
            continue
        x, y, d = ((xyz - other[:3, 3]) @ other[:3, :3]).T
        inverse = np.divide(1., d, out=np.zeros_like(d), where=d > .01)
        u = (x*K[0, 0]+y*K[0, 1])*inverse + K[0, 2]
        v = y*K[1, 1]*inverse + K[1, 2]
        hit = (d > .01) & (u >= 0) & (u < peer.shape[1]) & (v >= 0) & (v < peer.shape[0])
        which = np.flatnonzero(hit)
        pixels = v[which].astype(int), u[which].astype(int)
        # Avoid bootstrapping the same unsupported extrapolation in both poses.
        matched = peer[pixels] == code[which]
        votes[which] += matched & (observed[which] | peer_near[pixels])
        if wm is not None:
            # Reproject to the very same LiDAR patch. Camera rotations and
            # opposite-facing sides must not be mistaken for normal agreement.
            target = extra[0][pixels]
            cosine = np.einsum("ij,ij->i", source[which, :3], target[:, :3])
            agree = matched & (cosine >= _PAIR_ALIGNMENT)
            score = np.minimum(source[which, 3], target[:, 3])
            best[which] = np.maximum(best[which], np.where(agree, score, 0.))
    if wm is not None:
        confidence.ravel()[rows] = np.rint(255*best).astype(np.uint8)
        extended = (votes == 0) & (best > 0)
        holes.ravel()[rows] = extended
        votes[extended] = 1
    # The two low bits retain the class, the next two count corroborating views.
    valid = votes > 0
    output.ravel()[rows[valid]] = ((ids[valid] << 4) | (votes[valid].clip(max=3).astype(np.int32) << 2)
                                    | (code[valid] & 3))
    return output if wm is None else (output, confidence, holes)


def _neighbor_ids(cameras):
    ids = list(cameras)
    centers = np.stack([cameras[i][1][:3, 3] for i in ids])
    forward = np.stack([cameras[i][1][:3, 2] for i in ids])
    features = np.column_stack((centers, forward*.8))
    _, neighbors = cKDTree(features).query(features, k=min(len(ids), 96))
    for a, i in enumerate(ids):
        peers = []
        for b in neighbors[a]:
            if (not .05 <= np.linalg.norm(centers[a]-centers[b]) <= 4.
                    or forward[a] @ forward[b] < .4
                    or any(np.linalg.norm(centers[b]-centers[j]) < .05 for j in peers)):
                continue
            peers.append(b)
            if len(peers) == 5:
                break
        yield i, [ids[b] for b in peers]


def _save(path, **arrays):
    write_atomic(path, lambda f: np.savez_compressed(f, **arrays))


def _build(data, root, output, specs, identity, normals=None):
    # Exports may have moved along with the scene. Authenticate their contents
    # against the actual native calibration, photo names and RGB bytes.
    _, digest = select_inputs(data.source, 0)
    if digest != specs["sam3"]["inputs_sha256"]:
        raise ValueError("Mask caches were generated for different RGB images or intrinsics")
    sizes = {i: tuple(data._cams[i][1][::-1]) for i in data.train}
    first = data.train[0]
    _masks(root, specs, data.names[first], sizes[first])
    print("Fitting connected LiDAR planes in metres", flush=True)
    xyz = data.scan()[0]
    fit = fit_lidar_planes(xyz.cpu().numpy(), scene_scale=1., voxel_fraction=.06,
                           tolerance_fraction=.015, max_fit_points=1_500_000, min_cells=20)
    if not len(fit["planes"]):
        raise ValueError("No connected metric LiDAR plane could be fitted. Check scan units and calibration")
    planes = np.vstack((np.zeros((1, 4), np.float32), fit["planes"]))
    labels = torch.as_tensor(fit["labels"]+1, device=data.device)
    del fit
    cameras = {}
    # Reuse ray grids for all cameras sharing native calibration.
    grids = {}
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        for i in tqdm(data.train, desc="Projecting LiDAR into wall, floor and ceiling masks", unit="view"):
            semantic, planar = _masks(root, specs, data.names[i], sizes[i])
            K, pose, h, w = data.camera(i)
            key = (K.cpu().numpy().tobytes(), h, w, semantic.shape)
            if key not in grids:
                k, _, rays = _grid(K.cpu().numpy(), None, (h, w), semantic.shape)
                grids[key] = k, rays
            k, rays = grids[key]
            cameras[i] = camera = k, pose.cpu().numpy(), rays
            z, rows = _project(xyz, torch.as_tensor(k, device=data.device), pose, *semantic.shape)
            seed, depth = labels[rows].cpu().numpy(), z.cpu().numpy()
            packed, near = _candidate(semantic, seed, depth, camera, planes)
            extra = {}
            if normals is not None:
                wm = _normal_support(camera, planes, packed, near, planar, seed, depth,
                                     normals.get(i, *semantic.shape))
                extra["wm"] = wm.astype(np.float16)
            _save(work/f"{i}.npz", ids=packed, near=near, planar=planar, **extra)

        @lru_cache(maxsize=32)
        def load(i):
            with np.load(work/f"{i}.npz", allow_pickle=False) as f:
                wm = (f["wm"].astype(np.float32),) if normals is not None else ()
                return f["planar"], f["ids"], f["near"], *wm

        totals = np.zeros(4, np.int64)
        wm_totals, wm_holes = np.zeros_like(totals), np.zeros_like(totals)
        weight_sum = 0
        accepted = 0
        for i, peers in tqdm(_neighbor_ids(cameras), total=len(cameras),
                             desc="Verifying structural planes across cameras", unit="view"):
            neighbors = ((*cameras[j][:2], *load(j)[1:]) for j in peers)
            planar, ids, near, *wm = load(i)
            verified = _verify(cameras[i], ids, near, neighbors, planes, *wm)
            extra = {}
            if normals is not None:
                verified, confidence, holes = verified
                mask = confidence > 0
                wm_totals += np.bincount(verified[mask] & 3, minlength=4)
                wm_holes += np.bincount(verified[holes] & 3, minlength=4)
                weight_sum += int(confidence.sum())
                # Save the very samples that passed verification. Avoid decoding
                # a complete WorldMirror export on every training step.
                normal = np.zeros((*ids.shape, 3), np.int8)
                camera_normal = wm[0][mask, :3] @ cameras[i][1][:3, :3]
                normal[mask] = np.rint(127 * camera_normal.clip(-1., 1.)).astype(np.int8)
                extra.update(wm_weight=confidence, wm_normal=normal)
            # Retain the class and patch in low-confidence interiors while
            # clearing the extra vote bonus wherever PixelwisePlanarity abstains.
            verified[~planar] &= ~12
            counts = np.bincount((verified & 3).ravel(), minlength=4)
            totals += counts
            accepted += int(counts[1:].sum() > 0)
            _save(output/"views"/f"{i}.npz", ids=verified, **extra)
    if not accepted:
        raise ValueError("No wall, floor or ceiling was confirmed by two training cameras. Check masks and LiDAR")
    _save(output/"planes.npz", planes=planes)
    summary = dict(identity=identity, accepted=accepted, views=len(cameras), planes=len(planes)-1,
                   pixels={k:int(v) for k,v in zip(LAYOUT_PROMPTS, totals[1:])})
    if normals is not None:
        if not wm_totals.sum():
            raise ValueError("No WorldMirror normals agree across training views and LiDAR planes. "
                             "Check the normal convention and structural masks")
        summary.update(wm_pixels={k:int(v) for k,v in zip(LAYOUT_PROMPTS, wm_totals[1:])},
                       wm_hole_pixels={k:int(v) for k,v in zip(LAYOUT_PROMPTS, wm_holes[1:])},
                       wm_mean_weight=weight_sum / (255 * int(wm_totals.sum())))
    write_atomic(output/"manifest.json", lambda f: f.write((json.dumps(summary, indent=2)+"\n").encode()))
    return summary


class Layout:
    """Cache view labels and evaluate exact ray/plane intersections at image resolution."""
    def __init__(self, data, root, output, normals=None):
        self.data = data
        root = resolve_root(data.source, root)
        self.output = output = Path(output).expanduser().resolve()
        if output.is_relative_to(Path(data.source).resolve()) or output.is_relative_to(root):
            raise ValueError("Keep structural targets separate from the capture and source masks")
        specs, self.identity = _validated(data, root)
        self.use_normals = normals is not None
        if self.use_normals:
            self.identity.update(version=3, worldmirror=normals.identity,
                                 bracket_metres=_BRACKET_METRES, min_alignment=_MIN_ALIGNMENT,
                                 pair_alignment=_PAIR_ALIGNMENT, min_confidence=_MIN_CONFIDENCE)
        self._indices = set(data.train)
        output.mkdir(parents=True, exist_ok=True)
        with (output/".build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = output/"manifest.json"
            if path.is_file():
                summary = json.loads(path.read_bytes())
                if summary["identity"] != self.identity:
                    raise ValueError(f"Training scene or masks changed. Choose a new directory instead of {output}")
                if not (output/"planes.npz").is_file() or any(
                        not (output/"views"/f"{i}.npz").is_file() for i in data.train):
                    raise ValueError(f"Incomplete published structural targets in {output}")
            else:
                summary = _build(data, root, output, specs, self.identity, normals)
        self.summary = summary
        print(f"Structural targets · {summary['accepted']:,}/{summary['views']:,} views · "
              f"verified pixels {summary['pixels']} · {output}", flush=True)
        if self.use_normals:
            print(f"WorldMirror normal consensus · {summary['wm_pixels']} · "
                  f"additional gap pixels {summary['wm_hole_pixels']} · "
                  f"mean confidence {summary['wm_mean_weight']:.3f}", flush=True)
        with np.load(output/"planes.npz", allow_pickle=False) as f:
            self.planes = torch.as_tensor(f["planes"], device=data.device)

    @torch.no_grad()
    def targets(self, index, frame):
        if index not in self._indices:
            raise ValueError("Layout targets are training-only")
        with np.load(self.output/"views"/f"{index}.npz", allow_pickle=False) as f:
            packed = torch.as_tensor(f["ids"], device=self.planes.device)
            if self.use_normals:
                wm_weight = torch.as_tensor(f["wm_weight"], device=self.planes.device)
                wm_normal = torch.as_tensor(f["wm_normal"], device=self.planes.device)
        K, pose, scan = frame["K"], frame["c2w"], frame["lidar"]
        h, w = scan.shape
        yy = torch.arange(h, device=K.device) + .5
        xx = torch.arange(w, device=K.device) + .5
        iy = (yy*packed.shape[0]/h).long()
        ix = (xx*packed.shape[1]/w).long()
        code = packed[iy[:, None], ix[None]]
        ids = code >> 4
        n = self.planes[:, :3] @ pose[:3, :3]
        offset = self.planes[:, :3] @ pose[:3, 3] + self.planes[:, 3]
        # The camera center is the origin. Orient the plane toward that point.
        n = torch.where((offset < 0)[:, None], -n, n)[ids]
        y = (yy[:, None]-K[1, 2])/K[1, 1]
        x = (xx[None]-K[0, 2]-y*K[0, 1])/K[0, 0]
        cos = n[..., 0]*x + n[..., 1]*y + n[..., 2]
        depth = offset.abs()[ids]/(-cos).clamp_min(.12)
        valid = (ids > 0) & (cos < -.12) & (depth > 0)
        conflict = (scan > 0) & ((depth-scan).abs() > .025+.003*depth)
        valid &= F.max_pool2d(conflict.float()[None], 3, 1, 1)[0] == 0
        weight = (.55 + .15*((code >> 2) & 3).float()) * valid
        result = dict(depth=torch.where(valid, depth, 0.), normal=torch.where(valid[..., None], n, 0.),
                      weight=weight)
        if self.use_normals:
            score = wm_weight[iy[:, None], ix[None]].float() / 255.
            unit = F.normalize(wm_normal.float(), dim=-1)[iy[:, None], ix[None]]
            # Check facing again on native rays at grazing angles.
            facing = unit[..., 0]*x + unit[..., 1]*y + unit[..., 2] < 0
            support = valid & facing & (score > 0)
            result.update(plane_id=torch.where(valid, ids, 0), class_id=torch.where(valid, code & 3, 0),
                          wm_normal=torch.where(support[..., None], unit, 0.),
                          wm_weight=torch.where(support, score, 0.))
        return result
