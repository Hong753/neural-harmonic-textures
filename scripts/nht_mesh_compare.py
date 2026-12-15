#!/usr/bin/env python3
"""Render 120k Orange mesh comparisons on exactly the RGB comparison trajectories."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from tqdm import tqdm

from extract_nht_surface_mesh import similarity
from nht_checkpoints import select_checkpoint
from nht_compare import FPS, SCENES, UPDATE, inspect_video, run_dir, verify_runs, write_header
from nht_explore_path import explore_camera_path

HERE = Path(__file__).resolve().parent
VERSION = f"update_{UPDATE}"


def report_for(run, directory):
    """Validate the original COLMAP coordinate frame, even after moving a run."""
    ply = directory / "mesh.ply"
    if not ply.is_file() or not ply.stat().st_size:
        raise ValueError(f"Missing mesh: {ply}")
    info = json.loads((directory / "report.json").read_text())
    if info["update"] != UPDATE or info["coordinate_frame"] != "original COLMAP world":
        raise ValueError(f"Wrong mesh update or coordinate frame: {directory}")
    ckpt = Path(info["checkpoint"])
    if ckpt.name != f"ckpt_{UPDATE - 1}_rank0.pt" or ckpt.parent.parent.name != run.name:
        raise ValueError(f"Unexpected checkpoint for {run.name}: {ckpt}")
    scene = Path(json.loads((run / "probe.json").read_text())["source_scene"])
    if Path(info["source_scene"]).resolve() != scene.resolve():
        raise ValueError(f"Mesh comes from another scene: {directory}")
    return info


def check_pair(runs, directories):
    info = [report_for(run, d) for run, d in zip(runs, directories)]
    for key in ("voxel_size_source_units", "max_depth_source_units", "max_side", "training_cameras",
                "lidar_source", "min_component_area", "targets", "filters"):
        if info[0].get(key) != info[1].get(key):
            raise ValueError(f"Different mesh extraction settings for {key}")
    return info


def prepare_meshes(runs, source, device):
    original = [run / "meshes" / VERSION for run in runs]
    depths = [run / "meshes" / "rendered_depth" / VERSION for run in runs]
    if source != "rendered" and not all(d.is_dir() for d in depths):
        try:
            check_pair(runs, original)
        except (ValueError, KeyError, OSError) as exc:
            print(f"No matched default mesh pair ({exc}).")
        else:
            print("Reusing the existing paired mesh exports. Extraction settings are in report.json.")
            return original
    missing = [(run, d) for run, d in zip(runs, depths) if not d.exists()]
    if missing and (source == "existing" or device == "cpu"):
        raise ValueError("No compatible 120k pair. Run with --gpu ID to extract rendered depths.")
    # Validate both checkpoints before starting either long extraction.
    for run, _ in missing:
        select_checkpoint(run, UPDATE)
    for run, d in zip(runs, depths):
        if d.exists():
            if report_for(run, d).get("lidar_source") != "none":
                raise ValueError(f"Expected a rendered-depth mesh in {d}")
            continue
        print(f"Extracting {run.name} from training-view depths into {d}", flush=True)
        subprocess.run([sys.executable, "-u", str(HERE / "extract_nht_surface_mesh.py"),
                        "--run", str(run), "--update", str(UPDATE), "--render-only"],
                       env=dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"), check=True)
    check_pair(runs, depths)
    return depths


def camera_path(cameras, kind):
    n = len(cameras.names)
    if kind == "recorded":
        return cameras.camtoworlds, np.arange(n)
    return explore_camera_path(cameras.camtoworlds, cameras.camera_ids, seed=42, num_frames=n,
                               offset_scale=1.25, angle_deg=35.0)


def render_path(out, scene, runs, cameras, kind, renderers, preview_only):
    from render_a100_trajectories import video_writer

    recorded = kind == "recorded"
    native_w, native_h = map(int, cameras.sizes[0])
    w = min(native_w, 1280 if recorded else 1440)
    w -= w % 2
    h = 2 * round(native_h * w / native_w / 2)
    hh = min(56, max(28, 2 * round(w / 48)))
    labels = (["GT"] if recorded else []) + ["NHT mesh", "NHT + Planes mesh"]
    dims = (w * len(labels), hh + h)
    path = out / f"{scene}_mesh_{kind}.mp4"
    n = len(cameras.names)
    if path.exists() and not preview_only:
        if inspect_video(path, n) != dims:
            raise ValueError(f"Unexpected dimensions for {path}. Use --out to export separately.")
        print(f"Already complete: {path}")
        return
    poses, indices = camera_path(cameras, kind)
    intrinsics = cameras.Ks.copy()
    intrinsics[:, 0] *= w / native_w
    intrinsics[:, 1] *= h / native_h
    frame = np.empty((h + hh, dims[0], 3), dtype=np.uint8)
    previews = out / "previews"
    previews.mkdir(exist_ok=True)

    def draw(i):
        j = indices[i]
        if recorded:
            with Image.open(cameras.paths[j]) as photo:
                if photo.size != (native_w, native_h):
                    raise ValueError(f"Camera size mismatch: {cameras.names[j]}")
                frame[hh:, :w] = photo.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        for k, (run, renderer) in enumerate(zip(runs, renderers)):
            panel = renderer.render(poses[i], intrinsics[j], w, h)
            x = (k + int(recorded)) * w
            frame[hh:, x:x+w] = panel
            if i == 0:
                Image.fromarray(panel).save(previews / f"{run.name}_{kind}.png")
        return frame

    with tempfile.TemporaryDirectory(dir=out, prefix=".mesh-video-") as tmp:
        header = Path(tmp) / "header.png"
        write_header(header, w, labels, hh)
        with Image.open(header) as image:
            frame[:hh] = image
        preview = previews / f"{path.stem}.png"
        Image.fromarray(draw(0)).save(preview)
        print(f"Preview: {preview}", flush=True)
        if preview_only:
            return
        stage = Path(tmp) / path.name
        with video_writer(stage, dims, FPS, preset="medium", crf=22) as write:
            write(frame)
            for i in tqdm(range(1, n), initial=1, total=n, desc=f"{scene} {kind}", unit="frame"):
                write(draw(i))
        if inspect_video(stage, n) != dims:
            raise ValueError(f"Incorrect encoded frame dimensions for {path.name}")
        os.link(stage, path)
    print(f"Saved: {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=SCENES)
    ap.add_argument("--gpu", help="Physical CUDA device, e.g. 0. Omit to use the first visible device.")
    ap.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    ap.add_argument("--out", type=Path, help="Alternative comparison directory")
    ap.add_argument("--source", choices=["auto", "rendered", "existing"], default="auto",
                    help="Reuse matching meshes, require pure rendered depth, or disable extraction.")
    ap.add_argument("--style", choices=["clay", "color", "normals"], default="clay")
    ap.add_argument("--path", choices=["recorded", "novel", "both"], default="both")
    ap.add_argument("--preview-only", action="store_true", help="Write first-frame PNGs instead of movies")
    args = ap.parse_args()
    if args.gpu is not None:
        if not args.gpu.isdecimal():
            ap.error("--gpu takes one nonnegative device ID")
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if not args.preview_only and not all(shutil.which(t) for t in ("ffmpeg", "ffprobe")):
        ap.error("ffmpeg and ffprobe are required for video export.")
    from nht_trajectory_dataset import load_recorded_cameras

    base, n = SCENES[args.scene]
    parent = args.root.expanduser().resolve() / args.scene
    runs = [run_dir(parent, arm) for arm in (base, "planar-moge_all")]
    verify_runs(runs)
    cameras = load_recorded_cameras(runs[0])
    if len(cameras.names) != n or not np.all(cameras.sizes == cameras.sizes[0]):
        raise ValueError(f"Expected {n} registered views at uniform resolution.")
    probe = json.loads((runs[0] / "probe.json").read_text())
    transform = np.asarray(probe["lidar"]["colmap_to_training"], dtype=np.float64)
    scale, _ = similarity(transform)

    try:
        import open3d as o3d
        from nht_mesh_render import MeshRenderer, wp
    except ImportError as exc:
        ap.error(f"{exc}. Mesh export needs open3d-cpu==0.19.0 and warp-lang==1.9.1.")
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    if device == "cpu" and args.gpu is not None:
        raise RuntimeError(f"Warp cannot see GPU {args.gpu}. Check CUDA visibility and the driver.")
    label = f"GPU {args.gpu}" if args.gpu is not None else device
    print(f"{args.scene} | {runs[0].name} vs {runs[1].name} | Open3D {o3d.__version__} | {label}")
    directories = prepare_meshes(runs, args.source, device)
    meshes = [d / "mesh.ply" for d in directories]
    out = args.out or parent / "nht" / "comparisons" / "120k_10fps" / "meshes"
    if not args.out and args.style != "clay":
        out /= args.style
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(scene=args.scene, update=UPDATE, style=args.style, fps=FPS, frames=n,
                    explore=dict(seed=42, offset_scale=1.25, angle_deg=35.0),
                    meshes=[dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                            for p in meshes])
    manifest = out / "mesh_comparison.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError(f"Existing comparison uses different inputs. Export separately with --out: {out}")
    manifest.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Mesh comparison: {out}", flush=True)
    kinds = ["recorded", "novel"] if args.path == "both" else [args.path]
    renderers = []
    for kind in kinds:
        if not renderers and (args.preview_only or not (out / f"{args.scene}_mesh_{kind}.mp4").exists()):
            renderers = [MeshRenderer(p, transform, scale, args.style, device) for p in meshes]
        render_path(out, args.scene, runs, cameras, kind, renderers, args.preview_only)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Mesh comparison stopped: {exc}")
