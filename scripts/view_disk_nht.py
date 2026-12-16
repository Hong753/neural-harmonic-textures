#!/usr/bin/env python3
"""Compare a mesh NHT checkpoint, its triangle geometry, and recorded photos."""

import argparse
from functools import lru_cache
from pathlib import Path
import pickle
import secrets

import numpy as np
import torch

from live_preview import Preview, public_host, serve
from nht_live_models import Model, signature
from nht_trajectory_dataset import RecordedCameras, _cameras, _registered_images
from plane_review_checkpoints import _complete_archive


MODES = (
    ("texture", "NHT RGB"),
    ("clay", "Shaded mesh"),
    ("normals", "Mesh normals"),
    ("coverage", "Disk opacity"),
)


def _load(path, stamp):
    obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if signature(path) != stamp:
        raise ValueError("Checkpoint replaced during load. Refresh the model list.")
    return obj


@lru_cache(maxsize=8)
def _metadata(path, stamp):
    # Map tensor storages without reading the optimizer or touching GPU memory.
    obj = _load(path, stamp)
    center = np.asarray(obj["center"], dtype=np.float64)
    step = int(obj["step"])
    if center.shape != (3,) or not np.isfinite(center).all() or step < 0 or "model" not in obj:
        raise ValueError("Expected a mesh NHT checkpoint with a finite world origin")
    transform = np.eye(4)
    transform[:3, 3] = -center
    return Path(obj["source"]).expanduser().resolve(), step, transform


class DiskScene:
    def __init__(self, scene, output, source=None):
        self.scene, self.output = scene, Path(output)
        self.override = Path(source).expanduser().resolve() if source else None
        self.raw = None
        self.count, self.stride = 1, .01  # Waiting for the first checkpoint.

    def _cameras(self, raw):
        sparse = raw / "sparse"
        if (sparse / "0").is_dir():
            sparse /= "0"
        cams = _cameras(sparse / "cameras.bin")
        names, ids, w2cs = zip(*_registered_images(sparse / "images.bin"))
        intrinsics, sizes = zip(*(cams[i] for i in ids))
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in names):
            raise ValueError("Expected relative COLMAP image names")
        # Leave poses in double precision until draw() applies the selected
        # checkpoint's world-to-centered translation. Large sites need this.
        poses = np.linalg.inv(np.stack(w2cs))
        delta = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        if (delta > 1e-7).any():
            self.stride = float(np.clip(np.median(delta[delta > 1e-7]), .002, .15))
        self.cameras = RecordedCameras(list(names), poses, np.stack(intrinsics),
                                       np.asarray(sizes), [raw / "images" / n for n in names],
                                       np.asarray(ids))
        self.raw, self.count = raw, len(names)

    def scan(self):
        models, notices, steps = {}, [], set()
        for filename in ("final.pt", "checkpoint.pt"):
            path = self.output / filename
            if not path.is_file() or path.is_symlink():
                continue
            try:
                stamp = signature(path)
                if not _complete_archive(path, stamp):
                    notices.append(f"Waiting for {filename} to finish writing")
                    continue
                source, step, transform = _metadata(path, stamp)
                raw = self.override or source
                if self.raw is None:
                    self._cameras(raw)
                if raw != self.raw:
                    raise ValueError("Snapshots reference different captures")
                if step in steps:
                    continue
                steps.add(step)
                for priority, (kind, label) in enumerate(MODES):
                    item = Model(path, self.output, kind, label, step, transform, stamp, priority, {})
                    models[item.key] = item
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, pickle.UnpicklingError) as exc:
                notices.append(f"{filename} · {exc}")
        ordered = sorted(models.values(), key=lambda m: (-m.update, m.priority))
        return {m.key: m for m in ordered}, notices


class DiskFrame:
    def __init__(self, model, kind):
        self.model, self.kind = model, kind

    @torch.inference_mode()
    def render(self, pose, K, width, height):
        from nht_disk_surface import render_surface
        model = self.model
        c2w, K = (torch.as_tensor(a, device=model.vertices.device, dtype=torch.float32)
                  for a in (pose, K))
        if self.kind in ("texture", "coverage"):
            rgb, alpha, _, _ = model(K, c2w, width, height)
            if self.kind == "coverage":
                rgb = alpha[..., None].expand(-1, -1, 3)
        else:
            _, normals, ids = render_surface(model.vertices, model.faces, K, c2w, width, height)
            if self.kind == "normals":
                rgb = normals * .5 + .5
            else:
                # A camera-relative upper-left light reveals ridges and holes.
                light = normals.new_tensor([-.45, -.55, -.70])
                diffuse = (normals * light).sum(-1, keepdim=True).clamp(0., 1.)
                rgb = (.2 + .8 * diffuse) * normals.new_tensor([.96, .92, .86])
            rgb = torch.where((ids >= 0)[..., None], rgb, 0.)
        return (rgb.clamp(0., 1.) * 255).round().byte().cpu().numpy()


class DiskPreview(Preview):
    def _restore(self, item):
        from nht_disk_model import DiskModel
        device = torch.device("cuda", self.gpu)
        # serve() runs all renders on one worker thread with its own current GPU.
        torch.cuda.set_device(device)
        obj = _load(item.path, item.stamp)
        print(f"GPU {self.gpu} · {item.path.name} · step {item.update:,}", flush=True)
        return DiskModel.restore(obj["model"], device).eval()

    def renderer(self, model):
        # All display modes share a single model. Evict replaced versions before
        # uploading a new one, even while the training process is running.
        key = (model.path, model.stamp)
        if key not in self.cache:
            for older in list(self.cache):
                if older[0] == model.path or len(self.cache) >= self.capacity:
                    del self.cache[older]
            self.collect()
            self.cache[key] = self._restore(model)
        self.cache.move_to_end(key)
        return DiskFrame(self.cache[key], model.kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=("orange4f", "orange_office"))
    ap.add_argument("--output", type=Path, help="Run directory containing checkpoint.pt or final.pt")
    ap.add_argument("--source", type=Path, help="Override the capture directory if it moved")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA ordinal among visible devices")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--public-host", help="Override the SSH or local IP in the access link")
    ap.add_argument("--list", action="store_true", help="List complete snapshots without CUDA and exit")
    args = ap.parse_args()
    if args.gpu < 0 or not 1 <= args.port <= 65535:
        ap.error("Choose a nonnegative GPU ID and port 1–65535")
    output = args.output or Path("/data/3dgs_outputs") / args.scene / "nht/mesh_nht120k"
    scene = DiskScene(args.scene, output.expanduser().resolve(), args.source)
    preview = DiskPreview(scene, args.gpu)
    data = preview.catalog()
    print(f"{scene.scene} · {scene.output}", flush=True)
    for item in preview.models.values():
        if item.kind == "texture":
            print(f"{item.path.name} · step {item.update:,} · {scene.count:,} cameras")
    for notice in data["notices"]:
        print(notice)
    if not data["models"]:
        print("No complete snapshot yet. The viewer refreshes automatically.", flush=True)
    if args.list:
        return
    if args.gpu >= torch.cuda.device_count():
        ap.error(f"GPU {args.gpu} unavailable. Check the visible CUDA devices.")
    host = args.public_host or (public_host() if args.bind == "0.0.0.0" else args.bind)
    serve(preview, args.bind, args.port, host, secrets.token_urlsafe(18))


if __name__ == "__main__":
    main()
