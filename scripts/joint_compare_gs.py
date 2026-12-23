"""Find an original 3DGS model and map raw COLMAP poses into its SH frame."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np

from nht_compare import run_dir
from nht_live_alignment import align_cameras
from nht_live_models import Model, matrix, model_dirs, settings, signature
from nht_live_ply import is_gaussian_ply
from plane_review_checkpoints import CHECKPOINT_NAME, _complete_archive


def _run(path):
    folder = path.parent if path.is_file() else path
    if folder.parent.name == "point_cloud" and folder.name.startswith("iteration_"):
        folder = folder.parent
    return folder.parent if folder.name in ("point_cloud", "ckpts") else folder


def _step(path):
    match = CHECKPOINT_NAME.fullmatch(path.name)
    if match:
        return int(match[1]) + 1
    match = re.fullmatch(r"iteration_(\d+)", path.parent.name)
    return int(match[1]) if match else 0


def _latest(folder, *, ply_only=False):
    cloud = folder / "point_cloud"
    paths = [cloud / "point_cloud.ply", *cloud.glob("iteration_*/point_cloud.ply")]
    for path in sorted(paths, key=_step, reverse=True):
        if is_gaussian_ply(path):
            return path
    if not ply_only:
        for path in sorted((folder / "ckpts").glob("ckpt_*_rank0.pt"), key=_step, reverse=True):
            if CHECKPOINT_NAME.fullmatch(path.name) and _complete_archive(path, signature(path)):
                return path
    return None


def _probe(folder, name=None):
    try:
        if name:
            folder = run_dir(folder, name)
        return json.loads((folder / "probe.json").read_text())
    except FileNotFoundError:
        return {}


def _gut_name(path, parent):
    name = path.relative_to(parent) if path.is_relative_to(parent) else path.name
    return re.search("3dgr?ut", str(name), re.I)


def _same_capture(a, b):
    """The 4F capture also exists under its legacy gh_workspace directory."""
    if a.resolve() == b.resolve():
        return True

    def identity(root):
        folder = root / "sparse"
        if (folder/"0").is_dir():
            folder /= "0"
        for name in ("cameras.bin", "images.bin"):
            with (folder/name).open("rb") as stream:
                yield hashlib.file_digest(stream, "sha256").digest()

    try:
        return list(identity(a)) == list(identity(b))
    except FileNotFoundError:
        return False


def _discover(parent, raw, appearance):
    for folder in (raw, Path("/data/colmap_scenes") / parent.name):
        original = _latest(folder, ply_only=True)
        if original and _same_capture(folder, raw):
            return original
    if appearance and is_gaussian_ply(appearance):
        return appearance
    # Only infer a legacy run outside the capture if cameras.json can establish
    # its coordinate system. Never rank independent runs by iteration count.
    found = {}
    for run in model_dirs(parent):
        if (run / "cameras.json").is_file() and not _gut_name(run, parent):
            path = _latest(run, ply_only=True)
            if path:
                found[path.resolve()] = path
    if len(found) > 1:
        raise ValueError("Multiple 3DGS runs. Choose --gs PATH from " + ", ".join(map(str, found)))
    if found:
        return next(iter(found.values()))
    try:
        path = run_dir(parent, "3dgs_continuous") / "ckpts/ckpt_119999_rank0.pt"
        if path.is_file():
            return path
    except FileNotFoundError:
        pass
    raise FileNotFoundError(f"No original 3DGS found in {raw} or {parent}. Supply --gs PATH "
                            "to a trained point_cloud.ply, SH .pt or run directory.")


def resolve_3dgs(scene, parent, raw, cameras, gs=None, frame="auto"):
    """Return a load_sh-compatible Model. Its transform acts on uncentered poses."""
    if frame not in ("auto", "colmap") or (frame == "colmap" and gs is None):
        raise ValueError("Use --gs-frame colmap only with --gs PATH in verified COLMAP coordinates.")
    parent, raw = Path(parent), Path(raw).resolve()
    app = _probe(parent, "appearance_3dgs")
    appearance = (Path(app["input_ply"]).expanduser()
                  if app.get("variant") == "appearance_3dgs_v1" and app.get("input_ply") else None)
    path = Path(gs).expanduser() if gs else _discover(parent, raw, appearance)
    if path.is_dir() and path.parent.name == "point_cloud" and path.name.startswith("iteration_"):
        path = path / "point_cloud.ply"
    if not path.exists():
        raise FileNotFoundError(f"Missing --gs path {path}")
    run = _run(path)
    if path.is_dir():
        path = _latest(run)
        if not path:
            raise FileNotFoundError(f"No complete Gaussian PLY or SH checkpoint under {run}")
    cfg = settings(run)
    meta = _probe(run)
    controls = [meta.get("sh_control") or {}, cfg]
    if appearance and appearance.resolve() == path.resolve():
        meta = app
        if isinstance(app.get("baseline_antialiasing"), bool):
            cfg["baseline_antialiasing"] = app["baseline_antialiasing"]
    step = _step(path)
    stamp = signature(path)
    if path.suffix == ".pt":
        import torch

        obj = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if not {"sh0", "shN"}.issubset(obj.get("splats", {})):
            raise ValueError(f"Expected 3DGS spherical harmonic coefficients at {path}")
        controls.append(obj.get("sh_control") or {})
        if step and step != int(obj["step"]) + 1:
            raise ValueError(f"Checkpoint step disagrees with {path}")
        step = int(obj["step"]) + 1
    elif path.suffix != ".ply" or not is_gaussian_ply(path):
        raise ValueError(f"Expected a complete trained Gaussian PLY or SH .pt at {path}")
    if (_gut_name(run, parent) or _gut_name(path, parent)
            or cfg.get("sh_control") in ("3dgut", "nht")
            or any(c.get("method", "3dgs") != "3dgs" or
                   any(str(c.get(k)).lower() == "true" for k in ("with_ut", "with_eval3d"))
                   for c in controls)):
        raise ValueError(f"Expected conventional 3DGS. Check renderer flags for {path}")

    transform = np.eye(4)
    if frame == "auto":
        if (meta.get("lidar") or {}).get("colmap_to_training") is not None:
            if ((meta.get("source_scene") and not _same_capture(Path(meta["source_scene"]), raw))
                    or (meta.get("validation_all_images") and meta["validation_all_images"] != cameras.names[::8])):
                raise ValueError(f"3DGS manifest uses a different capture from {scene}")
            transform = matrix(meta)
            A = transform[:3, :3]
            if not np.allclose(A.T @ A / np.sum(A*A) * 3, np.eye(3), atol=1e-5):
                raise ValueError("Expected a similarity for the 3DGS camera transform")
        elif (run / "cameras.json").is_file():
            transform = align_cameras(cameras, run / "cameras.json")
        elif not ((path.suffix == ".ply" and _same_capture(run, raw)) or
                  (cfg.get("normalize_world_space") == "false" and Path(cfg.get("data_dir", "")).resolve() == raw)):
            raise ValueError(f"Unknown coordinate frame for {path}. Supply --gs PATH --gs-frame colmap "
                             "only if the model is in the raw COLMAP frame.")
    return Model(path, run, "3dgs", "3DGS", step, transform, stamp, 2, cfg)
