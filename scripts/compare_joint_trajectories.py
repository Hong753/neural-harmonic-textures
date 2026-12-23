#!/usr/bin/env python3
"""Compare original 3DGS, joint NHT and MILo across both Orange captures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
from tqdm import tqdm

import render_joint_trajectories as tour
from joint_compare_grid import Grid, SCENE_NAMES
from joint_compare_gs import resolve_3dgs
from nht_compare import FPS, SCENES, inspect_video
from nht_live_models import load_sh, signature
from nht_trajectory_dataset import transform_cameras

RUNS = (("joint_milo_layout_128k", False, False),
        ("joint_milo_wm_spawn_128k", True, False),
        ("joint_milo_lidar_pairs_128k", True, True))
KINDS = ("recorded", "novel")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=[*SCENES, "both"])
    p.add_argument("--gpus", "--gpu", type=int, nargs="+",
                   help="One GPU for sequential rendering, or one per scene in parallel")
    p.add_argument("--gs", type=Path, nargs="+", help="3DGS .ply, .pt or run per scene (4F first)")
    p.add_argument("--gs-frame", choices=("auto", "colmap"), default="auto")
    p.add_argument("--source", type=Path, help="Moved input capture, for one scene")
    p.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    p.add_argument("--out", type=Path)
    p.add_argument("--include-wm-spawn", action="store_true",
                   help="Also require the intermediate WM + spawning run at 128k")
    p.add_argument("--panel-width", type=int, help="Default 1280, or 960 with --include-wm-spawn")
    p.add_argument("--crf", type=int, default=20)
    p.add_argument("--check", action="store_true", help="Check inputs and print paths without rendering")
    a = p.parse_args(argv)
    a.scenes = list(SCENES) if a.scene == "both" else [a.scene]
    if a.gpus and (len(a.gpus) > len(a.scenes) or min(a.gpus) < 0 or len(set(a.gpus)) != len(a.gpus)):
        p.error("Supply one GPU or two different GPU IDs for both scenes")
    if a.gs and len(a.gs) != len(a.scenes):
        p.error("Pass one --gs path per scene, Orange 4F first for both")
    if a.source and len(a.scenes) != 1:
        p.error("--source is for one scene")
    if a.panel_width is None:
        a.panel_width = 960 if a.include_wm_spawn else 1280
    if not 0 <= a.crf <= 51 or a.panel_width < 128 or a.panel_width % 8:
        p.error("Use CRF in [0, 51] and a panel width of at least 128 divisible by 8")
    a.root = a.root.expanduser().resolve()
    folder = "joint_128k_with_wm_spawn" if a.include_wm_spawn else "joint_128k"
    a.out = (a.out or a.root / "nht_comparisons" / folder).expanduser().resolve()
    return a


def inputs(a):
    """Check all snapshot camera hashes against a single raw capture."""
    parent = a.root / a.scene
    source = a.source
    variants = {}
    # Use the same comparison in both scenes, even if just one intermediate
    # run has finished. Never substitute a partial checkpoint for a final one.
    runs = RUNS if a.include_wm_spawn else (RUNS[0], RUNS[-1])
    for name, wm, pairs in reversed(runs):
        run = parent / "nht" / name
        obj, cameras, center, stamp = tour.load_scene(
            SimpleNamespace(run=run, scene=a.scene, source=source))
        source = (source or Path(obj["source"])).expanduser().resolve()
        cfg = obj["config"]
        if (cfg.get("wm_spawn", False), cfg.get("adaptive_lidar", False)) != (wm, pairs):
            raise ValueError(f"Wrong WorldMirror or adaptive LiDAR configuration in {run}")
        variants[name] = (obj, center, stamp)
    gs = resolve_3dgs(a.scene, parent, source, cameras, a.gs[0] if a.gs else None, a.gs_frame)
    print(f"{a.scene} | 3DGS | {gs.path} | step {gs.update:,}", flush=True)
    for path in cameras.paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing recorded photograph {path}")
    return cameras, {name: variants[name] for name, _, _ in runs}, gs


def build_renderers(variants, gs, device):
    # Extract the largest surface first. No tetrahedral grid stays resident.
    methods = {}
    for name in reversed(variants):
        print(f"Preparing {name}", flush=True)
        methods[name] = tour.make_renderer(variants[name][0], device)
    if signature(gs.path) != gs.stamp:
        raise ValueError("The selected 3DGS model changed during loading")
    return load_sh(gs, device), [methods[name] for name in variants]


def cameras_for_path(a, cameras, variants, gs, kind):
    # Generate one path in the latest run's frame. Recenter before casting to float32.
    origin = variants[RUNS[-1][0]][1]
    poses, refs = tour.trajectory(SimpleNamespace(parent=a.root/a.scene, scene=a.scene),
                                  cameras, origin, kind)
    raw = poses.copy()
    raw[:, :3, 3] += origin
    sh = transform_cameras(gs.transform, raw)
    joint = []
    for name in variants:
        p = poses.copy()
        p[:, :3, 3] += origin - variants[name][1]
        joint.append(p)
    return raw, refs, sh, joint


def export(a, cameras, variants, gs, kind, get_renderers):
    from train_disk_nht import write_json
    poses, refs, sh_poses, joint = cameras_for_path(a, cameras, variants, gs, kind)
    grid = Grid(a.scene, kind, poses, a.panel_width, gs.update, variants)
    target = a.out / f"{a.scene}_{kind}.mp4"
    manifest = target.with_suffix(".json")
    preview = target.with_suffix(".png")
    settings = dict(version=1, scene=a.scene, trajectory=kind, fps=FPS, frames=len(poses),
                    size=list(grid.size), crf=a.crf, panels=grid.labels, step=tour.STEP,
                    trajectory_sha256=hashlib.sha256(poses.tobytes()+refs.tobytes()).hexdigest(),
                    runs={name: list(variants[name][2]) for name in variants},
                    gs=dict(path=str(gs.path), step=gs.update, stamp=list(gs.stamp),
                            transform=gs.transform.tolist(), config=gs.config))
    if target.exists():
        if (not manifest.is_file() or json.loads(manifest.read_text()) != settings or
                inspect_video(target, len(poses)) != grid.size):
            raise ValueError(f"Existing video differs, choose a different --out to preserve {target}")
        print(f"Already complete | {target}")
        return target

    baseline, renders = get_renderers()
    width, height = map(int, cameras.sizes[0])
    with tempfile.TemporaryDirectory(dir=a.out, prefix=".compare-") as tmp:
        stage = Path(tmp)/target.name
        with ThreadPoolExecutor(max_workers=4) as pool, tour.video_writer(
                stage, grid.size, FPS, preset="medium", crf=a.crf) as write:
            for i, j in enumerate(tqdm(refs, desc=f"{a.scene} {kind}", unit="view")):
                K = cameras.Ks[j]
                rgb = [pool.submit(grid.tile, baseline.render(sh_poses[i], K, width, height))]
                mesh = []
                for render, positions in zip(renders, joint, strict=True):
                    color, clay = render(positions[i], K, width, height)
                    rgb.append(pool.submit(grid.tile, color))
                    mesh.append(pool.submit(grid.tile, clay))
                if grid.map is not None:
                    reference = grid.map.frame(i)
                else:
                    with Image.open(cameras.paths[j]) as image:
                        if image.size != (width, height):
                            raise ValueError(f"Photo dimensions disagree for {cameras.names[j]}")
                        reference = grid.tile(np.asarray(image.convert("RGB")))
                frame = grid.assemble(([f.result() for f in rgb],
                                       [reference] + [f.result() for f in mesh]))
                if i == 0:
                    png = stage.with_suffix(".png")
                    grid.frame.save(png)
                    png.replace(preview)
                    print(f"First frame | {preview}", flush=True)
                write(frame)
        if inspect_video(stage, len(poses)) != grid.size:
            raise ValueError("Unexpected comparison dimensions")
        write_json(manifest, settings)
        os.link(stage, target)
    print(f"Saved {target}", flush=True)
    return target


def render_scene(a):
    import torch
    cameras, variants, gs = inputs(a)
    if a.check:
        return
    renderers = None

    def get_renderers():
        nonlocal renderers
        if renderers is None:
            if not torch.cuda.is_available():
                raise RuntimeError("A CUDA GPU is required for the comparison")
            torch.cuda.set_device(0)
            renderers = build_renderers(variants, gs, "cuda:0")
        return renderers

    with (a.out/f".{a.scene}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for kind in KINDS:
            export(a, cameras, variants, gs, kind, get_renderers)


def combine(out):
    """Add seekable MP4 chapters while copying the encoded frames unchanged."""
    from train_disk_nht import write_json
    target = out/"orange_comparison.mp4"
    manifest = target.with_suffix(".json")
    chapters, files, sources = [";FFMETADATA1"], [], {}
    total, size = 0, None
    for scene, (_, count) in SCENES.items():
        for kind in KINDS:
            path = out/f"{scene}_{kind}.mp4"
            dims = inspect_video(path, count)
            if size and dims != size:
                raise ValueError("Use the same panel width for all four sections")
            size = dims
            chapters += ["[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={total}", f"END={total+count}",
                         f"title={SCENE_NAMES[scene]} - {kind.capitalize()}"]
            files.append(f"file '../{path.name}'")
            sources[path.name] = list(signature(path))
            total += count
    if target.exists():
        if (manifest.is_file() and json.loads(manifest.read_text()) == sources and
                inspect_video(target, total) == size):
            print(f"Already complete | {target}")
            return target
        raise FileExistsError(f"Preserving {target}. Use another --out.")
    with tempfile.TemporaryDirectory(dir=out, prefix=".join-") as tmp:
        tmp = Path(tmp)
        (tmp/"list.txt").write_text("\n".join(files)+"\n")
        (tmp/"chapters.txt").write_text("\n".join(chapters)+"\n")
        movie = tmp/target.name
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(tmp/"list.txt"), "-f", "ffmetadata", "-i", str(tmp/"chapters.txt"),
                        "-map", "0:v:0", "-map_chapters", "1", "-c:v", "copy",
                        "-movflags", "+faststart", str(movie)], check=True)
        if inspect_video(movie, total) != size:
            raise ValueError("Unexpected combined video dimensions")
        write_json(manifest, sources)
        os.link(movie, target)
    print(f"Saved {target} | {total:,} frames at {FPS} fps", flush=True)
    return target


def main():
    a = arguments()
    if not a.check and not all(shutil.which(t) for t in ("ffmpeg", "ffprobe")):
        raise RuntimeError("Install ffmpeg with libx264 and ffprobe first")
    if not a.check:
        a.out.mkdir(parents=True, exist_ok=True)
    if len(a.scenes) == 1:
        if a.gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpus[0])
        render_scene(a)
        return

    def child(index):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), a.scenes[index],
               "--root", str(a.root), "--out", str(a.out), "--gs-frame", a.gs_frame,
               "--panel-width", str(a.panel_width), "--crf", str(a.crf)]
        if a.gpus:
            cmd += ["--gpu", str(a.gpus[index % len(a.gpus)])]
        if a.gs:
            cmd += ["--gs", str(a.gs[index])]
        if a.include_wm_spawn:
            cmd += ["--include-wm-spawn"]
        if a.check:
            cmd += ["--check"]
        subprocess.run(cmd, check=True)

    with ThreadPoolExecutor(max_workers=len(a.gpus or [0])) as pool:
        list(pool.map(child, range(len(a.scenes))))
    if not a.check:
        combine(a.out)


if __name__ == "__main__":
    main()
