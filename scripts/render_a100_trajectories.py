"""Render recorded and seeded novel camera trajectories from a saved NHT checkpoint."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from zipfile import is_zipfile

import numpy as np
from PIL import Image
from tqdm import tqdm

from diagnose_local_run import load_config
from nht_camera_path import random_camera_path
from nht_coverage_path import coverage_camera_path
from nht_trajectory_dataset import load_recorded_cameras


def video_names(mode):
    if mode == "coverage":
        return ("coverage_rgb.mp4", "coverage_alpha.mp4")
    names = []
    if mode in ("random", "both"):
        names.extend(("random_rgb.mp4", "random_alpha.mp4"))
    if mode in ("recorded", "both"):
        names.append("recorded_gt_nht.mp4")
    return tuple(names)


def select_checkpoint(run, update):
    if update is not None:
        path = run / "ckpts" / f"ckpt_{update - 1}_rank0.pt"
        if not path.is_file() or not is_zipfile(path):
            raise ValueError(f"No complete checkpoint for update {update}: {path}")
        return update, path
    choices = []
    for path in (run / "ckpts").glob("ckpt_*_rank0.pt"):
        match = re.fullmatch(r"ckpt_([0-9]+)_rank0\.pt", path.name)
        if match:
            choices.append((int(match[1]) + 1, path))
    for step, path in sorted(choices, reverse=True):
        if is_zipfile(path):
            return step, path
        print(f"Skipping incomplete checkpoint: {path}", flush=True)
    raise ValueError(f"No complete rank-0 NHT checkpoint in {run / 'ckpts'}")


def latest_continuous_checkpoint(root, update):
    choices = []
    for run in root.glob("continuous*"):
        metadata = run / "probe.json"
        if not metadata.is_file():
            continue
        probe = json.loads(metadata.read_text())
        if probe.get("position_policy") != "warmup-split":
            continue
        try:
            step, path = select_checkpoint(run, update)
        except ValueError:
            continue
        if step > probe["position_schedule"]["freeze_updates"]:
            choices.append((step, path.stat().st_mtime_ns, path))
    if not choices:
        raise ValueError(f"No saved post-warmup continuous checkpoint matching this request under {root}. "
                         "Use --run to render a particular run, including a warmup checkpoint.")
    step, _, path = max(choices)
    return step, path


@contextmanager
def video_writer(path, size, fps, *, grayscale=False):
    """Stream full-resolution frames. Publish the MP4 only after ffmpeg finalizes it."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".encoding-") as temp:
        encoded = Path(temp) / path.name
        w, h = size
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
               "-f", "rawvideo", "-pix_fmt", "gray" if grayscale else "rgb24",
               "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0", "-an",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            def write(frame):
                shape = (h, w) if grayscale else (h, w, 3)
                if frame.dtype != np.uint8 or frame.shape != shape:
                    raise ValueError(f"Expected uint8 {shape} video frame, got {frame.dtype} {frame.shape}")
                proc.stdin.write(memoryview(np.ascontiguousarray(frame)))
            try:
                yield write
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError(f"ffmpeg failed while writing {path.name}")
            except BaseException:
                proc.kill()
                raise
        encoded.replace(path)


def export_videos(renderer, cameras, out, mode, seed, frames, fps, coverage_passes=1):
    width, height = map(int, cameras.sizes[0])
    if not np.all(cameras.sizes == (width, height)):
        raise ValueError("This full-resolution video export requires equal image sizes across cameras")

    def render(pose, index):
        return renderer.render(pose, cameras.Ks[index], width, height)

    outputs = [out / name for name in video_names(mode)]
    if mode != "recorded" and not all(path.is_file() for path in outputs[:2]):
        rgb_path, alpha_path = outputs[:2]
        if mode == "coverage":
            poses, indices = coverage_camera_path(cameras.camtoworlds, cameras.camera_ids,
                                                  seed=seed, num_frames=frames, passes=coverage_passes)
        else:
            poses, indices = random_camera_path(cameras.camtoworlds, cameras.camera_ids,
                                                seed=seed, num_frames=frames)
        with video_writer(rgb_path, (width, height), fps) as rgb_video, \
             video_writer(alpha_path, (width, height), fps, grayscale=True) as alpha_video:
            for pose, index in tqdm(zip(poses, indices), total=len(poses), desc="Novel views"):
                rgb, alpha = render(pose, index)
                rgb_video(rgb)
                alpha_video(np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8))

    recorded_path = out / "recorded_gt_nht.mp4"
    if mode in ("both", "recorded") and not recorded_path.is_file():
        with video_writer(recorded_path, (2 * width, height), fps) as video:
            for index, path in enumerate(tqdm(cameras.paths, desc="Recorded views")):
                with Image.open(path) as photo:
                    if photo.size != (width, height):
                        raise ValueError(f"Camera resolution disagrees with {path}: {photo.size}")
                    gt = np.asarray(photo.convert("RGB"))
                rgb, _ = render(cameras.camtoworlds[index], index)
                video(np.concatenate((gt, rgb), axis=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="A100 NHT training output directory")
    source.add_argument("--continuous-root", type=Path,
                        help="Choose the furthest post-warmup checkpoint across continuous runs under this directory")
    ap.add_argument("--update", type=int, help="One-based saved update (default: latest complete)")
    ap.add_argument("--path", choices=["both", "recorded", "random", "coverage"], default="both",
                    help="both = recorded and short random paths; coverage = novel views across the capture")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--random-frames", type=int, help="Total novel frames across all passes "
                    "(default: 1800 per coverage pass, 240 for the short path)")
    ap.add_argument("--coverage-passes", type=int, default=1,
                    help="Number of traversals on the coverage path. Each pass uses a fresh seed.")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--serve-port", type=int, help="After export, serve the videos on 0.0.0.0")
    ap.add_argument("--public-host", help="Server address to print for the video links")
    args = ap.parse_args()
    if args.random_frames is None:
        args.random_frames = 1800 * args.coverage_passes if args.path == "coverage" else 240
    if args.coverage_passes < 1 or (args.path != "coverage" and args.coverage_passes != 1):
        ap.error("--coverage-passes must be positive and applies only to --path coverage")
    if args.coverage_passes > 1 and args.random_frames < 2 * args.coverage_passes:
        ap.error("A multi-pass coverage path requires at least two frames per pass")
    if args.random_frames < 1 or args.fps < 1 or args.seed < 0:
        ap.error("Frame count and fps must be positive and seed must be nonnegative")
    if args.serve_port is not None and not 1 <= args.serve_port <= 65535:
        ap.error("--serve-port must be between 1 and 65535")
    try:
        if args.continuous_root is not None:
            update, ckpt = latest_continuous_checkpoint(args.continuous_root.expanduser().resolve(), args.update)
        else:
            update, ckpt = select_checkpoint(args.run.expanduser().resolve(), args.update)
    except ValueError as exc:
        ap.error(str(exc))
    run = ckpt.parent.parent
    name = f"update{update}_seed{args.seed}_frames{args.random_frames}_fps{args.fps}"
    if args.coverage_passes > 1:
        name += f"_passes{args.coverage_passes}"
    out = run / "trajectory_videos" / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint: {ckpt}\nVideos: {out}", flush=True)
    required = video_names(args.path)
    if not all((out / name).is_file() for name in required):
        from nht_checkpoint_renderer import CheckpointRenderer
        cameras = load_recorded_cameras(run)
        renderer = CheckpointRenderer(ckpt, load_config(run / "cfg.yml"))
        print(f"{len(cameras.paths):,} registered cameras, {renderer.num_gaussians:,} Gaussians", flush=True)
        export_videos(renderer, cameras, out, args.path, args.seed, args.random_frames, args.fps,
                      args.coverage_passes)
    for name in required:
        print(out / name, flush=True)
    if args.serve_port is not None:
        connection = os.environ.get("SSH_CONNECTION", "").split()
        host = args.public_host or (connection[2] if len(connection) == 4 else socket.getfqdn())
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        for name in required:
            print(f"http://{host}:{args.serve_port}/{name}", flush=True)
        # Replace the renderer process so the GPU allocations are released before serving.
        os.execv(sys.executable, [sys.executable, "-m", "http.server", str(args.serve_port),
                                  "--bind", "0.0.0.0", "--directory", str(out)])


if __name__ == "__main__":
    main()
