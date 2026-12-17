"""Native COLMAP cameras, nearest scan hits and local LiDAR surface normals.

The only geometry input is the metric points3D.bin in the image pose frame.
A compact per-return normal cache is shared by all views. No depth completion.
"""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from tqdm import tqdm

from nht_mesh_lidar import _read_xyz
from nht_trajectory_dataset import _cameras, _registered_images

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            sha.update(part)
    return sha.hexdigest()


def _normals(xyz):
    """Fit planes in native 3D, before any pixel rounding or voxel reduction."""
    result = np.zeros(xyz.shape, np.float16)
    if len(xyz) < 6:
        return result
    # Subtract large survey origins in float64. The tree and temporary
    # neighborhoods are CPU-only, with at most 24 neighbors per query.
    tree = cKDTree(xyz)
    batch = 65_536
    for start in tqdm(range(0, len(xyz), batch), desc="LiDAR normals", unit="batch"):
        points = xyz[start:start+batch]
        dist, idx = tree.query(points, k=min(len(xyz), 24), workers=min(8, os.cpu_count() or 1))
        for k in (24, 9):
            # Try smaller neighborhoods at edges where a larger fit mixed surfaces.
            rows = np.flatnonzero((result[start:start+len(points)] == 0).all(axis=1))
            if not len(rows):
                break
            support = dist[rows, :k] <= .10
            count = support.sum(axis=1)
            delta = xyz[idx[rows, :k]] - points[rows, None]
            delta[~support] = 0.
            center = delta.sum(axis=1) / count[:, None]
            cov = delta.transpose(0, 2, 1) @ delta / count[:, None, None]
            cov -= center[:, :, None] * center[:, None, :]
            eig, vec = np.linalg.eigh(cov)
            normal = vec[:, :, 0]
            # Require a two-dimensional neighborhood, limited thickness and a
            # central return on the fitted sheet. Leave unsupported normals zero.
            good = ((count >= 6) & (eig[:, 1] > np.maximum(1e-10, .04*eig[:, 2]))
                    & (eig[:, 0] < np.minimum(.005**2, .12*eig[:, 1]))
                    & (np.abs((center * normal).sum(1)) < .006))
            result[start + rows[good]] = normal[good]
    return result


_EMPTY = torch.iinfo(torch.int64).max


if triton is not None:
    @triton.jit
    def _zbuffer(xyz, pose, K, hits, n, h, w, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(xyz + 3*i, mask=i < n, other=0.) - tl.load(pose + 3)
        y = tl.load(xyz + 3*i+1, mask=i < n, other=0.) - tl.load(pose + 7)
        z = tl.load(xyz + 3*i+2, mask=i < n, other=0.) - tl.load(pose + 11)
        u = x * tl.load(pose) + y * tl.load(pose + 4) + z * tl.load(pose + 8)
        v = x * tl.load(pose + 1) + y * tl.load(pose + 5) + z * tl.load(pose + 9)
        d = x * tl.load(pose + 2) + y * tl.load(pose + 6) + z * tl.load(pose + 10)
        denom = tl.where(d > 0., d, 1.)
        a = (tl.load(K) * u + tl.load(K + 1) * v) / denom + tl.load(K + 2)
        b = tl.load(K + 4) * v / denom + tl.load(K + 5)
        valid = (i < n) & (d > 0.) & (a >= 0.) & (a < w) & (b >= 0.) & (b < h)
        # One atomic operation chooses the nearest Z and its exact source row.
        key = (d.to(tl.int32, bitcast=True).to(tl.int64) << 32) | i.to(tl.int64)
        pixel = b.to(tl.int32) * w + a.to(tl.int32)
        tl.atomic_min(hits + pixel, key, mask=valid, sem="relaxed")


def _project(xyz, K, pose, h, w):
    hits = torch.full((h*w,), _EMPTY, dtype=torch.int64, device=xyz.device)
    if xyz.is_cuda and triton is not None:
        with torch.cuda.device(xyz.device):
            _zbuffer[(triton.cdiv(len(xyz), 256),)](xyz, pose, K, hits, len(xyz), h, w, 256)
    else:
        for start in range(0, len(xyz), 1_000_000):
            points = xyz[start:start+1_000_000] - pose[:3, 3]
            x, y, z = (points @ pose[:3, :3]).unbind(1)
            a = (K[0, 0] * x + K[0, 1] * y) / z + K[0, 2]
            b = K[1, 1] * y / z + K[1, 2]
            keep = ((z > 0) & (a >= 0) & (a < w) & (b >= 0) & (b < h)).nonzero().flatten()
            key = (z[keep].view(torch.int32).long() << 32) | (keep + start)
            hits.scatter_reduce_(0, b[keep].long()*w + a[keep].long(), key, "amin")
    hits = torch.where(hits == _EMPTY, 0, hits).view(h, w)
    return (hits >> 32).int().view(torch.float32), hits & 0xffffffff


class LidarData:
    """Sorted cameras, every eighth held out, centered in metric COLMAP axes."""

    def __init__(self, source, cache, device, max_side=0):
        self.source = Path(source).expanduser().resolve()
        self.cache = Path(cache).expanduser().resolve()
        if self.cache.is_relative_to(self.source) or max_side < 0:
            raise ValueError("Use a cache outside the source and max_side >= 0")
        self.device = torch.device(device)
        sparse = self.source / "sparse"
        if (sparse / "0").is_dir():
            sparse /= "0"
        self.scan_path = sparse / "points3D.bin"
        cameras = _cameras(sparse / "cameras.bin")
        rows = _registered_images(sparse / "images.bin")
        self.names = [r[0] for r in rows]
        if len(set(self.names)) != len(rows) or any(
                not name or Path(name).is_absolute() or ".." in Path(name).parts for name in self.names):
            raise ValueError("Expected unique relative COLMAP filenames")
        self.train = [i for i in range(len(rows)) if i % 8]
        self.val = list(range(0, len(rows), 8))
        if len(self.train) < 2:
            raise ValueError("Need at least two training cameras")
        self._poses = np.linalg.inv(np.stack([r[2] for r in rows]))
        positions = self._poses[self.train, :3, 3]
        self.center = np.median(positions, axis=0)
        radius = np.linalg.norm(positions - positions.mean(0), axis=1).max()
        self.scene_scale = max(1e-6, float(1.1 * radius))
        self._poses[:, :3, 3] -= self.center
        self._cams = [cameras[r[1]] for r in rows]
        photo_hash = hashlib.sha256()
        for i in self.train:
            info = (self.source / "images" / self.names[i]).stat()
            photo_hash.update(f"{self.names[i]}\0{info.st_size}:{info.st_mtime_ns}\n".encode())
        self.max_side = int(max_side)
        self.identity = dict(version=1, source=str(self.source), max_side=self.max_side,
                             center=self.center.tolist(), scan_sha256=_digest(self.scan_path),
                             cameras_sha256=_digest(sparse / "cameras.bin"),
                             poses_sha256=_digest(sparse / "images.bin"),
                             train_files_sha256=photo_hash.hexdigest())
        self.cache.mkdir(exist_ok=True, parents=True)
        self._scan = None

    def camera(self, index):
        if not 0 <= index < len(self.names):
            raise IndexError(index)
        K, (width, height) = self._cams[index]
        size = max(width, height)
        if self.max_side and size > self.max_side:
            w, h = (max(1, round(x*self.max_side/size)) for x in (width, height))
            K = np.diag([w / width, h / height, 1.]) @ K
            width, height = w, h
        return (torch.tensor(K, dtype=torch.float32, device=self.device),
                torch.tensor(self._poses[index], dtype=torch.float32, device=self.device),
                height, width)

    @torch.no_grad()
    def scan(self):
        """All centered LiDAR points and unoriented world normals in file order."""
        if self._scan is None:
            xyz = _read_xyz(self.scan_path, self.cache)
            if len(xyz) >= 2**31 // 3:
                raise ValueError("Scan exceeds the index range of the single-GPU projector")
            xyz -= self.center
            path = self.cache / f"lidar_normals_v1_{self.identity['scan_sha256']}.npy"
            if path.is_file():
                normals = np.load(path, allow_pickle=False)
                if normals.shape != xyz.shape or normals.dtype != np.float16:
                    raise ValueError(f"Invalid LiDAR normal cache: {path}")
            else:
                print(f"Fitting local planes to {len(xyz):,} raw LiDAR points", flush=True)
                normals = _normals(xyz)
                with tempfile.TemporaryDirectory(dir=self.cache) as tmp:
                    out = Path(tmp) / "normals.npy"
                    np.save(out, normals, allow_pickle=False)
                    os.replace(out, path)
            self._scan = (torch.from_numpy(xyz).to(device=self.device, dtype=torch.float32),
                          torch.from_numpy(normals).to(device=self.device))
        return self._scan

    @torch.no_grad()
    def project_lidar(self, index):
        """Reference for evaluation, including held-out poses. Z=0 means no hit."""
        K, pose, h, w = self.camera(index)
        with torch.autocast(self.device.type, enabled=False):
            depth, _ = _project(self.scan()[0], K, pose, h, w)
        return depth.cpu().numpy()

    @torch.no_grad()
    def frame(self, index, supervision=True):
        K, pose, h, w = self.camera(index)
        if supervision and index % 8 == 0:
            raise ValueError("Held-out views require supervision=False")
        with Image.open(self.source / "images" / self.names[index]) as image:
            if image.size != self._cams[index][1]:
                raise ValueError(f"Image size does not match camera for {self.names[index]}")
            image = image.convert("RGB")
            if image.size != (w, h):
                image = image.resize((w, h), Image.Resampling.LANCZOS)
            rgb = torch.from_numpy(np.array(image)).to(self.device).float().div_(255.)
        frame = dict(K=K, c2w=pose, rgb=rgb)
        if not supervision:
            return frame
        xyz, normals = self.scan()
        with torch.autocast(self.device.type, enabled=False):
            z, ids = _project(xyz, K, pose, h, w)
            n = F.normalize(normals[ids].float() @ pose[:3, :3], dim=-1)
            # Orient the selected 3D normal toward this camera. Depth edges,
            # grazing incidence and unsupported neighborhoods have no normal loss.
            y = (torch.arange(h, device=self.device)[:, None] + .5 - K[1, 2]) / K[1, 1]
            x = (torch.arange(w, device=self.device)[None, :] + .5 - K[0, 2] - y*K[0, 1]) / K[0, 0]
            dot = n[..., 0] * x + n[..., 1] * y + n[..., 2]
            high = F.max_pool2d(z[None], 5, 1, 2)[0]
            low = -F.max_pool2d(torch.where(z > 0, -z, -torch.inf)[None], 5, 1, 2)[0]
            valid = (z > 0) & (high-low < .04 + .03*z) & (dot.abs() > .03)
            n = torch.where(valid[..., None], n * -dot.sign()[..., None], 0.)
        frame.update(lidar=z, normal=n)
        return frame
