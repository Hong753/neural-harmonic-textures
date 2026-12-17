"""Read-only model discovery and camera conversion for Orange GPU previews."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from nht_compare import SCENES, run_dir
from nht_live_alignment import align_cameras
from nht_live_ply import is_gaussian_ply, load_ply
from nht_trajectory_dataset import load_recorded_cameras, transform_cameras
from plane_review_checkpoints import CHECKPOINT_NAME, _complete_archive


def signature(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns)


def matrix(meta):
    m = np.asarray(meta["lidar"]["colmap_to_training"], dtype=float)
    if (m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1])
            or np.linalg.det(m[:3, :3]) <= 0):
        raise ValueError("Invalid camera normalization")
    return m


def settings(run):
    # Read top-level scalars only. Saved strategy objects never need deserialization.
    path = run / "cfg.yml"
    if not path.is_file():
        return {}
    import yaml
    try:
        node = yaml.compose(path.read_text(), Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Unreadable or incomplete cfg.yml") from exc
    if not isinstance(node, yaml.MappingNode):
        raise ValueError("Invalid cfg.yml")
    return {key.value: val.value for key, val in node.value if isinstance(val, yaml.ScalarNode)}


def model_dirs(parent):
    """Bound discovery to model directories, skipping data, previews and tensor payloads."""
    skip = {"images", "sparse", "priors", "checkpoints", "stats", "renders", "eval", "evaluation",
            "debug_previews", "test", "train", "tb", "trajectory_videos", "comparisons", "logs",
            "meshes", "videos", "depths", "masks", "ply", "plys", "ckpts", "point_cloud"}
    for root, dirs, _ in os.walk(parent, followlinks=False):
        run = Path(root)
        if "point_cloud" in dirs or "ckpts" in dirs:
            yield run
        if len(run.relative_to(parent).parts) >= 5:
            dirs.clear()
        else:
            dirs[:] = [d for d in dirs if d not in skip and not d.startswith(".")]


@dataclass
class Model:
    path: Path
    run: Path
    kind: str
    label: str
    update: int
    transform: np.ndarray
    stamp: tuple
    priority: int
    config: dict

    @property
    def key(self):
        return hashlib.sha256(repr((self.path, self.stamp, self.kind)).encode()).hexdigest()[:24]

    def public(self):
        return dict(id=self.key, name=self.label, step=self.update, kind=self.kind)


class LiveScene:
    def __init__(self, scene, root, source=None, extra=(), *, appearance=False, transfer_run=None):
        self.scene, self.parent, self.extra = scene, Path(root) / scene, extra
        self.appearance = appearance or transfer_run is not None
        self.base = SCENES[scene][0]
        # Use one run's camera manifest, PLY, renderer settings and snapshots together.
        transfer = Path(transfer_run).expanduser() if transfer_run is not None else "appearance_3dgs"
        runs = (transfer,) if self.appearance else (self.base, "planar-moge_all", "continuous", "surface_all")
        for name in runs:
            try:
                self.reference = run_dir(self.parent, name)
                self.probe = json.loads((self.reference / "probe.json").read_text())
                self.transform = matrix(self.probe)
                break
            except (FileNotFoundError, KeyError, ValueError, TypeError):
                continue
        else:
            if self.appearance:
                raise ValueError(f"No usable appearance probe.json for {transfer} in scene {self.scene}.")
            raise ValueError(f"No Continuous or Planar camera manifest under {self.parent}")
        if self.appearance and self.probe.get("variant") != "appearance_3dgs_v1":
            raise ValueError("Expected the fixed 3DGS appearance run")
        raw = Path(source or self.probe["source_scene"]).expanduser()
        if source is None and not raw.is_dir():
            raw = Path("/data/colmap_scenes") / scene
        self.raw = raw.resolve()
        self.cameras = load_recorded_cameras(self.reference, source=self.raw)
        self.count = len(self.cameras.names)
        valid = self.probe.get("validation_all_images")
        if valid and self.cameras.names[::8] != valid:
            raise ValueError("The camera filenames do not match the reference split. Check --source.")
        delta = np.linalg.norm(np.diff(self.cameras.camtoworlds[:, :3, 3], axis=0), axis=1)
        self.stride = float(np.clip(np.median(delta[delta > 1e-7]), .0005, .08)) if (delta > 1e-7).any() else .01
        self._alignments = {}

    def relative(self, run):
        return str(run.relative_to(self.parent)) if run.is_relative_to(self.parent) else run.name

    def frame_transform(self, run, frame, meta, cfg):
        if frame == "colmap":
            return np.linalg.inv(self.transform)
        if frame == "nht":
            return np.eye(4)
        if (meta.get("lidar") or {}).get("colmap_to_training") is not None:
            if (meta.get("validation_all_images") and meta["validation_all_images"] != self.cameras.names[::8]):
                raise ValueError("Saved validation views belong to another capture")
            source = Path(meta["source_scene"]).resolve()
            if source not in (self.raw, Path(self.probe["source_scene"]).resolve()):
                raise ValueError("Different source scene")
            return matrix(meta) @ np.linalg.inv(self.transform)
        json_path = run / "cameras.json"
        if json_path.is_file():
            stamp = signature(json_path)
            if self._alignments.get(json_path, (None,))[0] != stamp:
                try:
                    value = align_cameras(self.cameras, json_path)
                except ValueError as exc:
                    value = str(exc)
                self._alignments[json_path] = (stamp, value)
            result = self._alignments[json_path][1]
            if isinstance(result, str):
                raise ValueError(result)
            return result
        if cfg.get("data_dir") and Path(cfg["data_dir"]).resolve() == self.raw:
            if cfg.get("normalize_world_space") in ("true", "false"):
                return np.eye(4) if cfg["normalize_world_space"] == "true" else np.linalg.inv(self.transform)
        raise ValueError("Unknown frame. Supply a model path and its verified --gs-frame or --gut-frame.")

    def models(self, run, method=None, frame="auto", single=None):
        cfg = settings(run)
        probe = run / "probe.json"
        meta = json.loads(probe.read_text()) if probe.is_file() else {}
        if not isinstance(meta, dict) or not isinstance(meta.get("lidar") or {}, dict):
            raise ValueError("Invalid probe.json")
        sh = meta.get("sh_control") or {}
        if not isinstance(sh, dict):
            raise ValueError("Invalid renderer metadata")
        name = self.relative(run)
        priority = 0 if run.name == self.base else 1 if run.name == "planar-moge_all" else 6
        alias = {0: "NHT", 1: "NHT + Planes"}.get(priority, "NHT · " + name)
        if single is None or single.suffix == ".pt":
            candidates = [single] if single else (run / "ckpts").glob("ckpt_*_rank0.pt")
            for path in candidates:
                match = CHECKPOINT_NAME.fullmatch(path.name)
                if path.is_symlink() or not path.is_file() or (not match and single is None):
                    continue
                stamp = signature(path)
                if not _complete_archive(path, stamp):
                    continue
                step = int(match[1]) + 1 if match else 0
                kind = sh.get("method") or cfg.get("sh_control")
                if not kind and meta.get("lidar") and "deferred_opt_feature_dim" in cfg:
                    kind = "nht"
                if not kind and "deferred_opt_feature_dim" not in cfg:
                    flags = (cfg.get("with_ut"), cfg.get("with_eval3d"))
                    kind = {("true", "true"): "3dgut", ("false", "false"): "3dgs"}.get(flags)
                kind = kind or method
                if kind not in ("nht", "3dgs", "3dgut"):
                    continue
                if method and method != kind:
                    raise ValueError("Renderer disagrees with saved model")
                T = self.frame_transform(run, frame, meta, cfg)
                if kind == "nht":
                    yield Model(path, run, kind, alias, step, T, stamp, priority, cfg)
                else:
                    yield Model(path, run, kind, kind.upper() + " · " + name,
                                step, T, stamp, 2 if kind == "3dgs" else 3, cfg)
        if single is None or single.suffix == ".ply":
            cloud = run / "point_cloud"
            files = [single] if single else [cloud / "point_cloud.ply", *cloud.glob("iteration_*/point_cloud.ply")]
            for path in files:
                if not is_gaussian_ply(path):
                    continue
                match = re.fullmatch(r"iteration_([0-9]+)", path.parent.name)
                step = int(match[1]) if match else 0
                kind = method or sh.get("method")
                if not kind:
                    if "3dgut" in name.lower() or "3dgrut" in name.lower():
                        raise ValueError("Confirm the PLY renderer with --gut PATH")
                    kind = "3dgs"
                T = self.frame_transform(run, frame, meta, cfg)
                yield Model(path, run, kind, kind.upper() + " · " + name, step, T,
                            signature(path), 2 if kind == "3dgs" else 3, cfg)

        if single is None and method is None and meta.get("lidar") and not sh:
            for directory in (run / "meshes/rendered_depth/update_120000", run / "meshes/update_120000"):
                mesh = directory / "mesh.ply"
                report = directory / "report.json"
                if not mesh.is_file() or not report.is_file():
                    continue
                from nht_mesh_compare import report_for
                report_for(run, directory)
                self.frame_transform(run, frame, meta, cfg)
                yield Model(mesh, run, "mesh", alias + " · Mesh", 120000, self.transform,
                            signature(mesh), 4 + priority, {})
                break

    def moge_meshes(self, notices):
        """Find scene-level geometry exports independently of saved Gaussian checkpoints."""
        seen = set()
        sources = (self.raw, Path(self.probe["source_scene"]).resolve())
        for directory in sorted((self.parent / "nht/meshes").glob("*_direct*")):
            match = re.fullmatch(r"(moge3|worldmirror)_direct(?:_(.+))?", directory.name)
            if not match or directory.is_symlink():
                continue
            mesh, report = directory / "mesh.ply", directory / "report.json"
            try:
                if not mesh.is_file() or not report.is_file() or mesh.is_symlink() or report.is_symlink():
                    continue
                stamp = signature(mesh)
                device, inode, size, _ = stamp
                if not size or (device, inode) in seen:
                    continue
                info = json.loads(report.read_text())
                if (not isinstance(info, dict) or info.get("method") != match[1] + "_direct"
                        or info.get("scene") != self.scene
                        or info.get("coordinate_frame") != "original COLMAP world"
                        or info.get("scale_mode") not in ("metric", "lidar", "manual")):
                    raise ValueError("Invalid mesh report for this scene or coordinate frame")
                # Legacy reports predate the fusion field. Scale calibration alone
                # does not make LiDAR a source of geometry.
                fusion = info.get("fusion", "moge")
                if fusion not in ("moge", "hybrid", "adaptive") or (fusion != "moge" and info["scale_mode"] != "lidar"):
                    raise ValueError("Invalid mesh fusion or scale mode")
                source = Path(info["source_scene"])
                if not source.is_absolute() or source.resolve() not in sources:
                    raise ValueError("Mesh belongs to a different capture")
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                notices.append(f"{self.relative(directory)} · {exc}")
                continue
            seen.add((device, inode))
            label = "MoGe-3" if match[1] == "moge3" else "WorldMirror 2.0"
            if fusion != "moge":
                label += " + LiDAR"
            label += " · Adaptive mesh" if fusion == "adaptive" else " · Mesh"
            suffix = match[2] or ""
            if fusion != "moge":
                suffix = re.sub("^" + fusion + "(?:_|$)", "", suffix)
            if suffix:
                label += " · " + suffix.replace("_", " ")
            # MeshRenderer transforms world vertices once. draw() keeps the normalized camera.
            yield Model(mesh, directory, "mesh", label, 0, self.transform, stamp, 6, {})

    def _appearance_models(self):
        """Both models already use the PLY frame applied by load_recorded_cameras."""
        run = self.reference
        cfg = settings(run)
        label = "NHT · " + cfg.get("appearance_renderer", "native")
        checkpoints = run / "ckpts"
        items = []
        for path in [checkpoints / "initial.pt", *checkpoints.glob("ckpt_*_rank0.pt")]:
            match = CHECKPOINT_NAME.fullmatch(path.name)
            if not match and path.name != "initial.pt":
                continue
            if path.is_symlink() or not path.is_file():
                continue
            stamp = signature(path)
            if _complete_archive(path, stamp):
                step = int(match[1]) + 1 if match else 0
                items.append(Model(path, run, "nht", label, step, np.eye(4), stamp, 0, cfg))
        items.sort(key=lambda m: -m.update)
        ply = Path(self.probe["input_ply"])
        if not is_gaussian_ply(ply):
            raise ValueError(f"Missing or incomplete appearance input PLY at {ply}")
        match = re.fullmatch(r"iteration_(\d+)", ply.parent.name)
        step = int(match[1]) if match else 0
        baseline = {"baseline_antialiasing": self.probe["baseline_antialiasing"]}
        items.append(Model(ply, run, "3dgs", "3DGS", step, np.eye(4), signature(ply), 1, baseline))
        return {m.key: m for m in items}, []

    def scan(self):
        if self.appearance:
            return self._appearance_models()
        found, notices = {}, []
        overrides = []
        for method, path, frame in self.extra:
            path = path.expanduser().resolve()
            if not path.exists():
                raise ValueError(f"Missing {method} path: {path}")
            run = path if path.is_dir() else path.parent
            if run.name.startswith("iteration_") and run.parent.name == "point_cloud":
                run = run.parent
            if run.name in ("point_cloud", "ckpts"):
                run = run.parent
            overrides.append((run, method, frame, path if path.is_file() else None))
        explicit = {entry[0] for entry in overrides}
        entries = overrides + [(r, None, "auto", None) for r in sorted(model_dirs(self.parent)) if r not in explicit]
        for run, method, frame, single in entries:
            try:
                loaded = False
                for model in self.models(run, method, frame, single):
                    found.setdefault(model.key, model)
                    loaded = True
                if method and not loaded:
                    notices.append(f"{self.relative(run)} · No complete {method} PLY or SH checkpoint found")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                notices.append(f"{self.relative(run)} · {exc}")
        for model in self.moge_meshes(notices):
            found.setdefault(model.key, model)
        items = sorted(found.values(), key=lambda m: (m.priority, m.label, -m.update))
        return {m.key: m for m in items}, notices


def load_sh(model, device="cuda"):
    """Keep the trained SH basis in model space. Move cameras into that frame."""
    import torch
    from nht_sh_control import SHCheckpointRenderer, SHRenderer
    gut = model.kind == "3dgut"
    cfg = model.config
    if cfg.get("sh_control") in ("3dgs", "3dgut") and model.update and model.path.suffix == ".pt":
        return SHCheckpointRenderer(model.path, model.kind, model.update, device)
    if model.path.suffix == ".ply":
        splats, coeffs, degree = load_ply(model.path, device=device)
        args = model.run / "cfg_args"
        if isinstance(cfg.get("baseline_antialiasing"), bool):
            aa = cfg["baseline_antialiasing"]
            splats["quats"] = torch.nn.functional.normalize(splats["quats"], dim=-1)
        else:
            aa = args.is_file() and "antialiasing=True" in args.read_text()
    else:
        state = torch.load(model.path, map_location="cpu", mmap=True, weights_only=True)
        if "sh_control" in state:
            return SHCheckpointRenderer(model.path, model.kind, model.update or int(state["step"]) + 1, device)
        if model.update and int(state["step"]) + 1 != model.update:
            raise ValueError("Checkpoint update disagrees with its filename")
        if cfg.get("post_processing", "null") != "null" or cfg.get("camera_model", "pinhole") != "pinhole":
            raise ValueError("Expected a pinhole SH model without post-processing")
        raw = state["splats"]
        splats = {k: raw[k].to(device, dtype=torch.float32)
                  for k in ("means", "quats", "scales", "opacities")}
        coeffs = torch.cat([raw[k].to(device, dtype=torch.float32)
                            for k in ("sh0", "shN")], dim=1)
        degree = math.isqrt(coeffs.shape[1]) - 1
        if coeffs.shape != (len(splats["means"]), (degree + 1)**2, 3) or degree > 4:
            raise ValueError("Invalid SH layout")
        interval = int(cfg.get("sh_degree_interval", 1000))
        degree = min(degree, int(state["step"]) // max(1, interval))
        aa = cfg.get("antialiased") == "true"
    options = dict(active_degree=degree, near_plane=float(cfg.get("near_plane", .01)),
                   far_plane=float(cfg.get("far_plane", 1e10)), tile_size=16,
                   rasterize_mode="antialiased" if aa and not gut else "classic",
                   with_ut=gut, with_eval3d=gut)
    return SHRenderer(splats, coeffs, options, device)


def load_model(model):
    if signature(model.path) != model.stamp:
        raise ValueError("Checkpoint changed. Refresh the list and retry.")
    print(f"Loading {model.label} · {model.path}", flush=True)
    if model.kind == "nht":
        from diagnose_local_run import load_config
        from nht_checkpoint_renderer import CheckpointRenderer
        return CheckpointRenderer(model.path, load_config(model.run / "cfg.yml"))
    if model.kind == "mesh":
        try:
            from nht_mesh_render import MeshRenderer, wp
            import open3d
        except ImportError as exc:
            raise ValueError("The mesh viewer needs warp-lang and open3d-cpu in nht-a100.") from exc
        wp.init()
        scale = np.linalg.norm(model.transform[0, :3])
        return MeshRenderer(model.path, model.transform, scale, "clay", "cuda:0")
    return load_sh(model)


def draw(model, renderer, pose, K, width, height):
    if model.kind != "mesh":
        pose = transform_cameras(model.transform, pose[None])[0]
    result = renderer.render(pose, K, width, height)
    return result[0] if model.kind == "nht" else result
