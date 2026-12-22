"""Training-only WorldMirror camera normals for the joint LiDAR/NHT trainer."""

import os
from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

from nht_disk_data import _evidence
from nht_surface_targets import _size
from prepare_nht_plane_evidence import select_inputs


def resolve_cache(scene_dir: Path, scene: str, source: Path, override=None) -> Path:
    """Reuse published priors. Only the default covis32 export may be created here."""
    scene_dir = Path(scene_dir).expanduser().resolve()
    root = (Path(override).expanduser().resolve() if override is not None else
            scene_dir / "nht/priors/worldmirror_covis32")
    manifest = root / "manifest.json"
    if manifest.is_file():
        return root
    if override is not None:
        raise FileNotFoundError(f"Expected a completed WorldMirror export at {manifest}")
    # The trainer uses cuda:0 within the launcher's mask. The exporter takes
    # an absolute GPU index and installs its own CUDA_VISIBLE_DEVICES.
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if not gpu.isdecimal():
        raise ValueError("Auto-preparing WorldMirror requires a numeric GPU ID or a completed export")
    print(f"Preparing WorldMirror training views in {root} on GPU {gpu}", flush=True)
    script = Path(__file__).resolve().with_name("prepare_worldmirror.py")
    subprocess.run([os.environ.get("CONDA_EXE", "conda"), "run", "--no-capture-output",
                    "-n", "nht-worldmirror", "python", "-u", str(script), scene,
                    "--root", str(scene_dir.parent), "--source", str(source),
                    "--output", str(root), "--grouping", "covis", "--group-size", "32",
                    "--gpu", gpu], check=True)
    if not manifest.is_file():
        raise FileNotFoundError(f"WorldMirror finished without publishing {manifest}")
    return root


def _oriented(n, K, native):
    """Orient normals using actual pixel-center rays, including off-axis planes."""
    h, w = n.shape[:2]
    y = ((torch.arange(h, device=n.device)[:, None]+.5)*(native[1]/h) - K[1, 2]) / K[1, 1]
    x = ((torch.arange(w, device=n.device)[None, :]+.5)*(native[0]/w) - K[0, 2] - K[0, 1]*y) / K[0, 0]
    dot = x*n[..., 0] + y*n[..., 1] + n[..., 2]
    return torch.where((dot.abs() > .03)[..., None], n * -dot.sign()[..., None], 0.)


class Normals:
    """Read only the supervision fields of one compressed training map at a time."""

    def __init__(self, data, root):
        self.data = data
        self.root = Path(root).expanduser().resolve()
        if (list(data.train) != [i for i in range(len(data.names)) if i % 8]
                or list(data.val) != list(range(0, len(data.names), 8))):
            raise ValueError("WorldMirror requires the full training split with every eighth camera held out")
        self.train = set(data.train)
        print(f"Checking {len(self.train):,} WorldMirror training maps in {self.root}", flush=True)
        inputs, digest = select_inputs(data.source, 0)
        names = [data.names[i] for i in data.train]
        if names != [row[0] for row in inputs]:
            raise ValueError("WorldMirror camera order does not match the capture")
        spec, signature = _evidence(self.root, "worldmirror", names, digest)
        if (spec.get("poses_sha256") != data.identity["poses_sha256"]
                or spec.get("scan_sha256") != data.identity["scan_sha256"]):
            raise ValueError(f"WorldMirror poses or LiDAR scan do not match the capture in {self.root}")
        self.side = spec["max_side"]
        # Inspect only the small context arrays before committing to a long run.
        scored = 0
        for index, name in zip(data.train, names):
            path = self.root / (name + ".npz")
            with np.load(path, allow_pickle=False) as arrays:
                if not {"normal", "valid", "joint_camera_indices"} <= set(arrays.files):
                    raise ValueError(f"Missing WorldMirror normal, validity or camera context in {path}")
                ids = arrays["joint_camera_indices"]
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 2 <= len(ids) <= spec.get("group_size", 64)
                        or index not in ids or len(set(ids)) != len(ids) or not set(ids).issubset(self.train)):
                    raise ValueError(f"Expected distinct training cameras only, including the target, in {path}")
                scored += "normal_confidence" in arrays.files
        self.identity = dict(version=1, maps=signature, inputs_sha256=digest, scored_views=scored)
        print(f"WorldMirror normals with local angular agreement on all views and native normal "
              f"confidence on {scored:,}/{len(self.train):,} views", flush=True)

    @torch.no_grad()
    def get(self, index, height, width):
        """Return camera-facing H×W×3 unit normals and H×W weights on the training device."""
        if index not in self.train:
            raise ValueError("Held-out or unknown cameras cannot supply WorldMirror supervision")
        if min(height, width) < 1:
            raise ValueError("Expected positive image dimensions")
        K, native = self.data._cams[index]
        shape = tuple(reversed(_size(native, self.side)))
        path = self.root / (self.data.names[index] + ".npz")
        with np.load(path, allow_pickle=False) as arrays:
            normal, valid = arrays["normal"], arrays["valid"]
            score = arrays.get("normal_confidence")
        if (normal.shape != (*shape, 3) or normal.dtype.kind != "f"
                or valid.shape != shape or valid.dtype != np.bool_
                or score is not None and (score.shape != shape or score.dtype.kind != "f")):
            raise ValueError(f"Invalid WorldMirror normal map or weights in {path}")
        device = self.data.device
        n = torch.from_numpy(normal).to(device=device, dtype=torch.float32)
        length = torch.linalg.vector_norm(n, dim=-1)
        mask = torch.from_numpy(valid).to(device) & torch.isfinite(length) & (length > 1e-5)
        n = torch.where(mask[..., None], n / length[..., None].clamp_min(1e-5), 0.)
        n = _oriented(n, K, native)
        # A legacy export stores only depth confidence. Estimate support from
        # neighboring unit normals, suppressing discontinuities and isolated pixels.
        mean = F.avg_pool2d(n.permute(2, 0, 1), 3, 1, 1, count_include_pad=False)
        weight = (n * mean.permute(1, 2, 0)).sum(-1).clamp_(0., 1.).square_()
        if score is not None:
            # Native scores are uncalibrated. Downweight below-average evidence
            # without increasing any weight beyond the local agreement term.
            raw = torch.from_numpy(score).to(device=device, dtype=torch.float32)
            good = mask & torch.isfinite(raw) & (raw > 0)
            raw = torch.where(good, raw, 0.)
            scale = raw.sum() / good.sum().clamp_min(1)
            weight *= (raw / scale.clamp_min(1.)).clamp_max_(1.)
        if shape != (height, width):
            # Match camera_grid and preserve invalid regions across silhouettes.
            packed = torch.cat((n, weight[..., None]), -1)
            resized = F.interpolate(packed.permute(2, 0, 1)[None], (height, width), mode="nearest-exact")
            n, weight = resized[0, :3].permute(1, 2, 0), resized[0, 3]
            n = _oriented(n, K, native)
            weight = weight * n.ne(0).any(-1)
        return torch.where((weight > 0)[..., None], n, 0.).contiguous(), weight.contiguous()
