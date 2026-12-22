#!/usr/bin/env python3
"""Explore NHT and MILo during joint training or checkpoint refinement."""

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
GAUSSIAN_MODES = {"texture", "coverage", "gaussian_depth"}
PLANE_MODES = (
    ("plane_activity", "Plane activity"),
    ("plane_gaps", "Undercovered planes"),
    ("plane_births", "Spawn locations"),
)
PLANE_LEGEND = (
    "Plane activity overlays current deficits and saved Gaussian birth positions. "
    "Red-orange marks eligible wall, floor and ceiling pixels before sampling. "
    "Yellow marks the latest spawn check and cyan marks earlier births. "
    "Free and held-out views estimate gaps from nearby verified training masks. "
    "Areas outside their coverage have no gap overlay."
)
LIDAR_LEGEND = (
    "LiDAR refinement marks the measured midpoint of each added pair of mesh sites. "
    "Green marks the latest refinement pass and violet marks earlier pairs. "
    "Counts cover the whole scene. A marker shows where geometry was added, "
    "even if the mesh still has a hole."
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


def _mesh_ready(obj):
    # Original refinement runs have geometry from their initial checkpoint.
    if not obj.get("joint"):
        return True
    if not isinstance(obj.get("mesh_ready"), bool):
        raise ValueError("Joint snapshot is missing its mesh stage")
    return obj["mesh_ready"]


@torch.no_grad()
def _restore_model(obj, device):
    from milo_model import MiloModel, create_shader

    if _mesh_ready(obj):
        return MiloModel.from_snapshot(obj, device).eval()
    if obj.get("kind") != "milo_lidar" or obj.get("version") != 1:
        raise ValueError("Expected a joint MILo + NHT snapshot")
    # Prior to the first Delaunay build the scene has no pivot owners. Load
    # only the current native splats and decoder, leaving optimizer pages cold.
    state, cfg = obj["model"], obj["shader"]
    shader = create_shader(cfg, device)
    shader.load_state_dict({k[7:]: v for k, v in state.items() if k.startswith("shader.")})
    base = {k: state["base_" + k].to(device, copy=True)
            for k in ("means", "scales", "quats", "opacities", "features")}
    return MiloModel(base, shader, cfg, obj["frame"]).eval()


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
    spawn = None
    if obj.get("joint") and obj.get("config", {}).get("wm_spawn") and "plane_anchors" in obj:
        from joint_spawn_markers import summary
        spawn = summary(obj, path.parent)
    ready = _mesh_ready(obj)
    refinement = None
    if ready and "lidar_pairs" in obj["model"]:
        pairs = obj["model"]["lidar_pairs"]
        recent = obj["model"].get("lidar_latest")
        if not torch.is_tensor(pairs) or pairs.ndim != 2 or pairs.shape[1] != 8:
            raise ValueError("Invalid LiDAR pair locations")
        if recent is not None and (type(recent) is not int or not 0 <= recent <= len(pairs)):
            raise ValueError("Invalid LiDAR refinement count")
        if len(pairs):
            refinement = dict(total=len(pairs), recent=recent)
    return Path(obj["source"]).expanduser().resolve(), step, transform, ready, spawn, refinement


class PlaneModel(Model):
    def public(self):
        return dict(super().public(), spawn=self.config["spawn"])


class RefinementModel(Model):
    def public(self):
        return dict(super().public(), refinement=self.config["refinement"])


class MiloScene(DiskScene):
    def __init__(self, scene, output, source=None, baseline=None):
        super().__init__(scene, output, source)
        refs = baseline if isinstance(baseline, (list, tuple)) else [baseline]
        self.baselines = list(dict.fromkeys(Path(p).expanduser().absolute() for p in refs if p))

    def scan(self):
        snapshots, notices = {}, []
        paths = [(0, self.output / name) for name in ("final.pt", "checkpoint.pt", "initial.pt")]
        paths.extend((i, p) for i, p in enumerate(self.baselines, 1) if p.parent != self.output.absolute())
        for reference, path in paths:
            if reference and not snapshots:
                break  # Wait for this run's first checkpoint before showing comparisons.
            name = f"baseline {reference}" if reference else path.name
            if path.is_symlink() or not path.is_file():
                continue
            try:
                stamp = signature(path)
                if not _complete_archive(path, stamp):
                    notices.append(f"Waiting for {name} to finish writing")
                    continue
                source, step, transform, ready, spawn, refinement = _metadata(path, stamp)
                raw = self.override or source
                if self.raw is None:
                    self._cameras(raw)
                if raw != self.raw:
                    raise ValueError("Snapshots reference different captures")
                snapshots.setdefault((reference, step), (path, stamp, transform, ready, spawn, refinement))
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as exc:
                notices.append(f"{name} · {exc}")
        models = {}
        for i, (reference, step) in enumerate(sorted(snapshots, key=lambda k: (k[0], -k[1]))):
            path, stamp, transform, ready, spawn, refinement = snapshots[reference, step]
            # A stable name and changing ID let the shared browser follow the
            # latest step even when starting from initial.pt before training.
            prefix = "Latest" if i == 0 else "Initial" if path.name == "initial.pt" else "Previous"
            if reference:
                prefix = "Baseline" if len(self.baselines) == 1 else f"Baseline {reference}"
            if i == 0 and not ready:
                notices.append("Joint NHT is training. Mesh views appear at the first mesh checkpoint.")
            config = {}
            if spawn is not None:
                layout = path.parent / "layout"
                complete = ((layout/"manifest.json").is_file() and (layout/"planes.npz").is_file()
                            and (layout/"views").is_dir())
                config.update(spawn=spawn, layout_available=complete)
                if not complete:
                    notices.append(f"{prefix} · Layout cache missing. Only saved birth locations are available.")
            for priority, (kind, label) in enumerate(MODES):
                if not ready and kind not in GAUSSIAN_MODES:
                    continue
                item = Model(path, path.parent, prefix.lower() + "/" + kind,
                             f"{prefix} · {label}", step, transform, stamp, priority, config)
                models[item.key] = item
            if spawn is not None:
                for priority, (kind, label) in enumerate(PLANE_MODES, len(MODES)):
                    if not config["layout_available"] and kind != "plane_births":
                        continue
                    item = PlaneModel(path, path.parent, prefix.lower() + "/" + kind,
                                      f"{prefix} · {label}", step, transform, stamp, priority, config)
                    models[item.key] = item
            if refinement is not None:
                item = RefinementModel(path, path.parent, prefix.lower() + "/lidar_refinement",
                                       f"{prefix} · LiDAR refinement", step, transform, stamp,
                                       len(MODES) + len(PLANE_MODES), dict(config, refinement=refinement))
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
        if self.kind.startswith("plane_"):
            rgb = s.diagnostics.render(s, self.kind, pose, K, width, height)
            return (rgb.clamp(0., 1.) * 255).round().byte().cpu().numpy()
        if self.kind in ("mesh_depth", "clay", "normals"):
            return DiskFrame(s.mesh, self.kind).render(pose, K, width, height)
        c2w, K = (torch.as_tensor(a, device=s.device, dtype=torch.float32).contiguous()
                  for a in (pose, K))
        if self.kind in ("texture", "coverage", "support"):
            rgb, alpha = s.model.rgb(K, c2w, width, height)
            if self.kind == "coverage":
                rgb = alpha[..., None].expand(-1, -1, 3)
        if self.kind in ("gaussian_depth", "support", "lidar_refinement"):
            z, alpha = s.model.depth(K, c2w, width, height)
            if self.kind == "gaussian_depth":
                rgb = _depth_rgb(z, alpha >= ALPHA_MIN)
            elif self.kind == "lidar_refinement":
                from joint_spawn_markers import markers
                mesh_z, normals, ids = render_surface(s.mesh.vertices, s.mesh.faces, K, c2w, width, height)
                # A pair contributes one mark at its observed return, independently
                # of how optimization has moved the nearby zero crossing.
                dots = markers(s.model.lidar_pairs[:, :6], getattr(s.model, "lidar_latest", None),
                               K, c2w, z, alpha, mesh_z=mesh_z)
                light = normals.new_tensor([-.45, -.55, -.70])
                gray = .12 + .50 * (normals * light).sum(-1).clamp(0., 1.)
                rgb = torch.where(ids >= 0, gray, 0.)[..., None]
                for layer, color in ((1, [193, 144, 255]), (2, [113, 255, 131])):
                    rgb = torch.where((dots == layer)[..., None], rgb.new_tensor(color)/255, rgb)
            else:
                mesh_z, _, ids = render_surface(s.mesh.vertices, s.mesh.faces, K, c2w, width, height)
                rgb = _support_rgb(rgb, mesh_z, ids, alpha, z)
        return (rgb.clamp(0., 1.) * 255).round().byte().cpu().numpy()


class MiloPreview(Preview):
    def catalog(self):
        data = super().catalog()
        data["notices"] = [*data["notices"], *LEGENDS]
        if any("spawn" in m for m in data["models"]):
            data["notices"].append(PLANE_LEGEND)
        if any("refinement" in m for m in data["models"]):
            data["notices"].append(LIDAR_LEGEND)
        return data

    @torch.no_grad()
    def _restore(self, item):
        device = torch.device("cuda", self.gpu)
        torch.cuda.set_device(device)
        obj = _load(item.path, item.stamp)
        print(f"GPU {self.gpu} · {item.path.name} · step {item.update:,}", flush=True)
        return self._snapshot(item, obj, device)

    def _snapshot(self, item, obj, device):
        snapshot = Snapshot(_restore_model(obj, device), device)
        # RGB is often loaded first. Keep only the anchors and the small
        # manifest so switching modes never reloads the model or its Adam state.
        if "spawn" in item.config:
            from joint_plane_view import PlaneActivity
            snapshot.diagnostics = PlaneActivity(self.scene, item, obj, device)
        return snapshot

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
    ap.add_argument("--baseline", type=Path, action="append",
                    help="Reference MILo snapshot from the same capture, repeat for multiple runs")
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
