#!/usr/bin/env python3
"""Explore saved MILo meshes and Continuous NHT renders from the same camera."""

import argparse
from functools import cached_property, lru_cache
from pathlib import Path
import pickle
import secrets
from types import SimpleNamespace

import numpy as np
import torch

from live_preview import Preview, public_host, serve
from nht_disk_support import ALPHA_MIN
from nht_disk_surface import render_surface
from nht_live_models import Model, signature
from plane_review_checkpoints import _complete_archive
from view_disk_nht import DiskFrame, DiskScene, _depth_rgb, _load, _support_rgb


PORTS = {"orange4f": 8100, "orange_office": 8101}
MODES = (
    ("texture", "NHT RGB"),
    ("clay", "Shaded mesh"),
    ("normals", "Mesh normals"),
    ("coverage", "Gaussian opacity"),
    ("support", "Surface support"),
    ("mesh_depth", "Mesh depth"),
    ("gaussian_depth", "Gaussian depth"),
)
LEGENDS = (
    "Latest follows the newest complete snapshot. Initial keeps the starting geometry for comparison.",
    f"Surface support marks Gaussian opacity ≥{ALPHA_MIN:g} without a triangle in magenta. "
    "Amber and cyan mark Gaussian depth in front of or behind the first mesh hit. "
    "Gray marks other triangle hits and black marks other misses.",
    "Both depth modes show camera Z. White ≤0.5 m · yellow 1 m · green 2 m · cyan 4 m · "
    f"blue 8 m · navy ≥16 m. Black marks misses or Gaussian opacity below {ALPHA_MIN:g}. "
    "Gaussian depth can average several layers.",
)


@lru_cache(maxsize=8)
def _metadata(path, stamp):
    # mmap only the header here. Selection and rendering happen on the GPU worker.
    obj = _load(path, stamp)
    if not isinstance(obj, dict) or obj.get("kind") != "milo_lidar" or "model" not in obj:
        raise ValueError("Expected a MILo + LiDAR snapshot")
    center = np.asarray(obj["center"], dtype=np.float64)
    step = int(obj["step"])
    if center.shape != (3,) or not np.isfinite(center).all() or step < 0:
        raise ValueError("Invalid snapshot origin or update")
    transform = np.eye(4)
    transform[:3, 3] = -center
    return Path(obj["source"]).expanduser().resolve(), step, transform


class MiloScene(DiskScene):
    def __init__(self, scene, output, source=None, baseline=None):
        super().__init__(scene, output, source)
        self.baseline = baseline

    def scan(self):
        snapshots, notices = {}, []
        paths = [self.output / name for name in ("final.pt", "checkpoint.pt", "initial.pt")]
        if self.baseline and self.baseline not in paths:
            paths.append(self.baseline)
        for path in paths:
            baseline = path == self.baseline and path.parent != self.output
            if baseline and not snapshots:
                continue  # Keep waiting for the dense job to publish its own first view.
            name = "baseline" if baseline else path.name
            if path.is_symlink() or not path.is_file():
                continue
            try:
                stamp = signature(path)
                if not _complete_archive(path, stamp):
                    notices.append(f"Waiting for {name} to finish writing")
                    continue
                source, step, transform = _metadata(path, stamp)
                raw = self.override or source
                if self.raw is None:
                    self._cameras(raw)
                if raw != self.raw:
                    raise ValueError("Snapshots reference different captures")
                snapshots.setdefault((not baseline, step), (path, stamp, transform))
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as exc:
                notices.append(f"{name} · {exc}")
        models = {}
        for i, (current, step) in enumerate(sorted(snapshots, reverse=True)):
            path, stamp, transform = snapshots[current, step]
            # A stable name and changing ID let the shared browser follow the
            # latest step even when starting from initial.pt before training.
            prefix = "Latest" if i == 0 else "Initial" if path.name == "initial.pt" else "Previous"
            if not current:
                prefix = "Baseline"
            for priority, (kind, label) in enumerate(MODES):
                item = Model(path, path.parent, prefix.lower() + "/" + kind,
                             f"{prefix} · {label}", step, transform, stamp, priority, {})
                models[item.key] = item
        return models, notices


class Snapshot:
    def __init__(self, model, device):
        self.model, self.device = model, device

    @cached_property
    @torch.no_grad()
    def mesh(self):
        # The extracted surface is invariant under camera navigation.
        v, f = self.model.mesh()
        # Release the much larger training-time tetrahedral edge cache.
        self.model.topology = None
        return SimpleNamespace(vertices=v, faces=f)


class MiloFrame:
    def __init__(self, snapshot, kind):
        self.snapshot, self.kind = snapshot, kind

    @torch.no_grad()
    def render(self, pose, K, width, height):
        s = self.snapshot
        if self.kind in ("mesh_depth", "clay", "normals"):
            return DiskFrame(s.mesh, self.kind).render(pose, K, width, height)
        c2w, K = (torch.as_tensor(a, device=s.device, dtype=torch.float32).contiguous()
                  for a in (pose, K))
        if self.kind in ("texture", "coverage", "support"):
            rgb, alpha = s.model.rgb(K, c2w, width, height)
            if self.kind == "coverage":
                rgb = alpha[..., None].expand(-1, -1, 3)
        if self.kind in ("gaussian_depth", "support"):
            z, alpha = s.model.depth(K, c2w, width, height)
            if self.kind == "gaussian_depth":
                rgb = _depth_rgb(z, alpha >= ALPHA_MIN)
            else:
                mesh_z, _, ids = render_surface(s.mesh.vertices, s.mesh.faces, K, c2w, width, height)
                rgb = _support_rgb(rgb, mesh_z, ids, alpha, z)
        return (rgb.clamp(0., 1.) * 255).round().byte().cpu().numpy()


class MiloPreview(Preview):
    def catalog(self):
        data = super().catalog()
        data["notices"] = [*data["notices"], *LEGENDS]
        return data

    @torch.no_grad()
    def _restore(self, item):
        from milo_model import MiloModel

        device = torch.device("cuda", self.gpu)
        torch.cuda.set_device(device)
        obj = _load(item.path, item.stamp)
        print(f"GPU {self.gpu} · {item.path.name} · step {item.update:,}", flush=True)
        return Snapshot(MiloModel.from_snapshot(obj, device).eval(), device)

    def renderer(self, model):
        key = (model.path, model.stamp)
        if key not in self.cache:
            # All modes share one GPU copy. Drop superseded weights before loading.
            live = {(m.path, m.stamp) for m in self.models.values()}
            for older in list(self.cache):
                if older not in live or older[0] == model.path:
                    del self.cache[older]
            while len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
            self.collect()
            self.cache[key] = self._restore(model)
        self.cache.move_to_end(key)
        return MiloFrame(self.cache[key], model.kind.split("/", 1)[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=PORTS)
    ap.add_argument("--output", type=Path, help="MILo run directory")
    ap.add_argument("--baseline", type=Path, help="Reference MILo snapshot from the same capture")
    ap.add_argument("--source", type=Path, help="Override the capture directory if it moved")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA ordinal among visible devices")
    ap.add_argument("--port", type=int)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--public-host", help="Override the SSH or local IP in the access link")
    ap.add_argument("--list", action="store_true", help="List complete snapshots without CUDA and exit")
    args = ap.parse_args()
    port = PORTS[args.scene] if args.port is None else args.port
    if args.gpu < 0 or not 1 <= port <= 65535:
        ap.error("Choose a nonnegative GPU ID and port 1–65535")
    output = args.output or Path("/data/3dgs_outputs") / args.scene / "nht/milo_lidar_12k"
    scene = MiloScene(args.scene, output.expanduser().resolve(), args.source, args.baseline)
    preview = MiloPreview(scene, args.gpu)
    data = preview.catalog()
    print(f"{scene.scene} · {scene.output}", flush=True)
    for item in preview.models.values():
        if item.priority == 0:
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
    serve(preview, args.bind, port, host, secrets.token_urlsafe(18))


if __name__ == "__main__":
    main()
