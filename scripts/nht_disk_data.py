"""Metric OpenCV views for disk training. Build supervision only on first use."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter
import torch
import torch.nn.functional as F

from nht_mesh_lidar import _read_xyz
from nht_moge_fusion import project_scan
from nht_planar_precompute import _file_hash
from nht_surface_targets import _rays, _segments, _size, fit_camera_planes
from nht_trajectory_dataset import _cameras, _registered_images
from prepare_nht_plane_evidence import select_inputs, write_atomic


def _intrinsics(K, native, size):
    return np.diag([size[0] / native[0], size[1] / native[1], 1.]) @ K


def _evidence(folder, backend, names, digest):
    path = folder / "manifest.json"
    spec = json.loads(path.read_bytes())
    if (spec.get("version") != 1 or spec.get("backend") != backend
            or spec.get("camera_convention") != "opencv" or spec.get("test_every") != 8
            or spec.get("images") != names or spec.get("inputs_sha256") != digest
            or not isinstance(spec.get("max_side"), int) or spec["max_side"] < 1):
        raise ValueError(f"Expected {backend} for these training photos and calibration in {path}")
    # Include map revisions in the cache key, even when the manifest was reused.
    fingerprint = hashlib.sha256(path.read_bytes())
    for name in names:
        info = (folder / (name + ".npz")).stat()
        fingerprint.update(f"{info.st_size}:{info.st_mtime_ns}\n".encode())
    return spec, dict(path=str(folder), fingerprint=fingerprint.hexdigest())


def _joint_maps(path, index, train, shape, K, scan, masks):
    with np.load(path, allow_pickle=False) as data:
        ids = data["joint_camera_indices"]
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or index not in ids
                or len(set(ids)) < 2 or not set(ids).issubset(train)):
            raise ValueError(f"Expected joint context from training cameras only in {path}")
        z, n = data["depth"].astype(np.float32), data["normal"].astype(np.float32)
        valid, conf = data["valid"], data["depth_confidence"]
    if (z.shape != shape or n.shape != (*shape, 3) or valid.shape != shape
            or valid.dtype != np.bool_ or conf.shape != shape):
        raise ValueError(f"Invalid WorldMirror map dimensions or mask in {path}")
    # WorldMirror depths already include the group LiDAR scale. Scores are
    # relative, so drop the low-confidence tail within each camera.
    length = np.linalg.norm(n, axis=-1)
    valid &= (np.isfinite(conf) & (conf > 0) & np.isfinite(length) & (length > 1.e-5)
              & (z > .05) & (z < 20.))
    if valid.any():
        valid &= conf >= np.quantile(conf[valid], .15)
    n[~valid] = 0
    np.divide(n, length[..., None], out=n, where=valid[..., None])
    n[np.einsum("ijk,ijk->ij", n, _rays(K, shape)) > 0] *= -1
    z[~valid] = 0
    # Reject foreground/background conflicts on the prediction grid. Leave
    # direct scanner supervision at full training resolution, including edges.
    y, x = np.nonzero(scan)
    anchors = np.full(shape, np.inf, dtype=np.float32)
    iy = ((y + .5) * shape[0] / scan.shape[0]).astype(int)
    ix = ((x + .5) * shape[1] / scan.shape[1]).astype(int)
    np.minimum.at(anchors, (iy, ix), scan[y, x])

    def conflict(depth):
        return np.isfinite(anchors) & (np.abs(anchors - depth) > .03 + .08 * np.minimum(depth, anchors))

    valid &= ~maximum_filter(valid & conflict(z), 3)
    if masks:
        blank = np.zeros(shape, dtype=np.int32)
        plane, z, n = fit_camera_planes(z, n, valid, masks.get("pixelwise", blank),
                                        masks.get("sam3", blank), K)
        # Do not extrapolate through low confidence gaps or measured surfaces.
        valid &= ~conflict(z)
        plane[~valid] = 0
    else:
        plane = np.zeros(shape, dtype=np.int32)
    z[~valid], n[~valid] = 0, 0
    if plane.max() > 65535:
        raise ValueError(f"Too many plane labels in {path}")
    return dict(depth=np.rint(z * 1000).astype(np.uint16), normal=n.astype(np.float16),
                plane=plane.astype(np.uint16))


class DiskData:
    """Sorted COLMAP views, with the training-camera median as metric origin."""

    def __init__(self, source: Path, scene_dir: Path, cache: Path, device, max_side: int,
                 *, joint=None, plane_dir=None, reuse_inputs=None):
        self.source = Path(source).expanduser().resolve()
        scene_dir = Path(scene_dir).expanduser().resolve()
        cache = Path(cache).expanduser().resolve()
        if cache.is_relative_to(self.source) or max_side < 0:
            raise ValueError("Use a separate run cache outside the capture and max_side >= 0")
        self.device = torch.device(device)
        sparse = self.source / "sparse"
        if (sparse / "0").is_dir():
            sparse /= "0"
        self.scan_path = sparse / "points3D.bin"
        cams = _cameras(sparse / "cameras.bin")
        rows = _registered_images(sparse / "images.bin")
        self.names = [name for name, _, _ in rows]
        if (len(set(self.names)) != len(rows) or any(
                not name or Path(name).is_absolute() or ".." in Path(name).parts for name in self.names)):
            raise ValueError("Expected unique relative registered filenames")
        self.train = [i for i in range(len(rows)) if i % 8]
        self.val = list(range(0, len(rows), 8))
        self._train = set(self.train)
        if len(self.train) < 2:
            raise ValueError("Expected at least two training images")
        self._cams = [cams[cid] for _, cid, _ in rows]
        self._sizes = [_size(size, max_side or max(size)) for _, size in self._cams]
        self._poses = np.linalg.inv(np.stack([w2c for _, _, w2c in rows]))
        self.center = np.median(self._poses[self.train, :3, 3], axis=0)
        self._poses[:, :3, 3] -= self.center
        self._points = None

        self.joint = (Path(joint).expanduser().resolve() if joint else
                      scene_dir / "nht/priors/worldmirror_covis32")
        print(f"Checking {len(self.train)} training photos and joint priors in {self.joint}", flush=True)
        inputs, digest = select_inputs(self.source, 0)
        names = [row[0] for row in inputs]
        spec, maps = _evidence(self.joint, "worldmirror", names, digest)
        poses, scan = _file_hash(sparse / "images.bin"), _file_hash(self.scan_path)
        if (spec.get("depth_convention") != "camera_z_metres" or spec.get("poses_sha256") != poses
                or spec.get("scan_sha256") != scan):
            raise ValueError(f"Expected WorldMirror camera Z matching poses and LiDAR in {self.joint}")
        self._side = spec["max_side"]
        self.identity = dict(version=1, source=str(self.source), inputs_sha256=digest,
                             poses_sha256=poses, scan_sha256=scan, max_side=max_side,
                             joint=maps, planes={}, center=self.center.tolist())
        roots = ("nht", "nht/a100_nht_native120k", "3dgs_finetuning/a100_nht_native120k")
        folders = ([Path(plane_dir).expanduser().resolve()] if plane_dir else
                   [scene_dir / root / "priors" / group
                    for group in ("planargs_all", "layout_all") for root in roots])
        self._planes = {}
        for key, backend in (("pixelwise", "pixelwise-planarity"), ("sam3", "sam3")):
            for parent in folders:
                folder = parent / key
                if not (folder / "manifest.json").exists():
                    continue
                meta, signature = _evidence(folder, backend, names, digest)
                self._planes[key] = (folder, meta["max_side"])
                self.identity["planes"][key] = signature
                print(f"{backend} masks from {folder}", flush=True)
                break
        if not self._planes:
            if plane_dir:
                raise FileNotFoundError(f"Expected pixelwise or sam3 exports under {plane_dir}")
            print("No plane masks found. Using LiDAR and joint depth and normals only.", flush=True)

        key = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        self.cache = cache / key[:20]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.reuse = None
        if reuse_inputs is not None:
            old = Path(reuse_inputs).expanduser().resolve() / key[:20]
            if old.is_dir():
                print(f"Reusing matching training maps read-only from {old}", flush=True)
                self.reuse = old

    def camera(self, index):
        """K, camera-to-world, height, width. No image or map decoding."""
        K, size = self._cams[index]
        w, h = self._sizes[index]
        matrix = _intrinsics(K, size, (w, h))
        return (torch.tensor(matrix, device=self.device, dtype=torch.float32),
                torch.tensor(self._poses[index], device=self.device, dtype=torch.float32), h, w)

    def project_lidar(self, index):
        """Z-buffer the scan. Held-out poses are used only for evaluation."""
        if self._points is None:
            xyz = _read_xyz(self.scan_path, self.cache)
            # Center in double precision before transferring scanner coordinates.
            self._points = torch.empty(xyz.shape, device=self.device, dtype=torch.float32)
            for start in range(0, len(xyz), 500_000):
                chunk = slice(start, start + 500_000)
                self._points[chunk].copy_(torch.from_numpy((xyz[chunk] - self.center).astype(np.float32)))
            del xyz
        K, size = self._cams[index]
        w, h = self._sizes[index]
        with torch.autocast(self.device.type, enabled=False):
            scan = project_scan(self._points, self._poses[index], _intrinsics(K, size, (w, h)), (h, w), 20.)
        scan[~np.isfinite(scan)] = 0
        return scan

    def _prepare(self, index, target):
        scan = self.project_lidar(index)
        K, size = self._cams[index]
        filename = self.names[index] + ".npz"
        grid = _size(size, self._side)
        shape = tuple(grid[::-1])
        masks = {key: _segments(folder / filename, size, side, shape)
                 for key, (folder, side) in self._planes.items()}
        maps = _joint_maps(self.joint / filename, index, self._train, shape,
                           _intrinsics(K, size, grid).astype(np.float32), scan, masks)
        # Keep the joint maps at export resolution. Millimetre Z and packed
        # normals avoid storing native-resolution float maps for every view.
        # A scanner return occupies far fewer than 1/3 of RGB pixels in
        # many rooms. Store flat (uint32 pixel, uint16 Z) only when smaller.
        if scan.size <= 2**32 and 3 * np.count_nonzero(scan) < scan.size:
            maps["pixels"] = np.flatnonzero(scan).astype(np.uint32)
            scan = scan.ravel()[maps["pixels"]]
        maps["lidar"] = np.rint(scan * 1000).astype(np.uint16)
        write_atomic(target, lambda f: np.savez(f, **maps))
        return maps

    def frame(self, index, supervision=True):
        if index < 0 or index >= len(self.names):
            raise IndexError(index)
        if supervision and index not in self._train:
            raise ValueError("Held-out cameras require supervision=False")
        K, pose, h, w = self.camera(index)
        with Image.open(self.source / "images" / self.names[index]) as image:
            if image.size != self._cams[index][1]:
                raise ValueError(f"Image and camera dimensions differ for {self.names[index]}")
            image = image.convert("RGB")
            if image.size != (w, h):
                image = image.resize((w, h), Image.Resampling.LANCZOS)
            rgb = torch.from_numpy(np.array(image)).to(self.device).float().div_(255.)
        frame = dict(rgb=rgb, K=K, c2w=pose)
        if not supervision:
            return frame
        target = self.cache / f"{index:06d}.npz"
        source = target
        if self.reuse is not None and not target.is_file():
            source = self.reuse / target.name
        if source.is_file():
            with np.load(source, allow_pickle=False) as saved:
                maps = dict(saved)
        else:
            maps = self._prepare(index, target)
        scan = maps["lidar"]
        if "pixels" in maps:
            scan = np.zeros((h, w), dtype=np.uint16)
            scan.ravel()[maps["pixels"]] = maps["lidar"]
        lidar = torch.from_numpy(scan).to(self.device).float().mul_(.001)
        z, n, planes = (torch.from_numpy(maps[key]).to(self.device).float()
                        for key in ("depth", "normal", "plane"))
        # Record the actual source grid, including on cache hits. Gap repair
        # needs the ray on which each nearest-neighbor Z was measured.
        frame["prior_hw"] = tuple(z.shape)
        if z.shape != (h, w):
            packed = torch.cat([z[..., None], n, planes[..., None]], dim=-1)
            up = F.interpolate(packed.permute(2, 0, 1)[None], (h, w), mode="nearest-exact")
            z, n, planes = up[0, 0], up[0, 1:4].permute(1, 2, 0), up[0, 4]
        frame.update(lidar=lidar, depth=z * .001, normal=F.normalize(n, dim=-1), plane=planes.long())
        return frame
