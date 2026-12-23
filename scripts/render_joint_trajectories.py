#!/usr/bin/env python3
"""Export registered and novel camera tours of a finished joint NHT / MILo scene."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
from tqdm import tqdm

from nht_compare import FPS, SCENES, inspect_video, run_dir, write_header
from nht_explore_path import explore_camera_path
from nht_trajectory_dataset import transform_cameras
from render_a100_trajectories import video_writer


STEP = 128_000
EXPLORE = dict(seed=42, offset_scale=1.25, angle_deg=35.)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=SCENES)
    p.add_argument("--gpu", type=int, help="Physical CUDA ordinal. Defaults to the first visible device.")
    p.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    p.add_argument("--run", type=Path, help="Joint run directory with final.pt")
    p.add_argument("--source", type=Path, help="New path of the same raw capture if it moved")
    p.add_argument("--out", type=Path)
    p.add_argument("--path", choices=("both", "recorded", "novel"), default="both")
    p.add_argument("--no-gt", action="store_true", help="Use two panels for recorded cameras too")
    p.add_argument("--panel-width", type=int, default=1280, help="Maximum output width per panel")
    p.add_argument("--crf", type=int, default=20)
    a = p.parse_args(argv)
    if a.gpu is not None and a.gpu < 0:
        p.error("GPU ID must be nonnegative")
    if a.panel_width < 128 or not 0 <= a.crf <= 51:
        p.error("Use a panel width >= 128 and a CRF in [0, 51]")
    a.parent = a.root.expanduser().resolve() / a.scene
    a.run = (a.run or a.parent/"nht/joint_milo_layout_128k").expanduser().resolve()
    a.out = (a.out or a.run/"trajectory_videos").expanduser().resolve()
    return a


def load_scene(a):
    """Read the final checkpoint and verify the two camera files used in training."""
    from nht_live_models import signature
    from view_disk_nht import DiskScene, _load
    path = a.run/"final.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Finish the 128k run before exporting.")
    stamp = signature(path)
    obj = _load(path, stamp)
    cfg = obj.get("config", {})
    if (obj.get("kind") != "milo_lidar" or obj.get("version") != 1 or not obj.get("joint")
            or obj.get("step") != STEP or cfg.get("steps") != STEP or not obj.get("mesh_ready")
            or cfg.get("scene") != a.scene):
        raise ValueError(f"Expected the final 128k joint checkpoint for {a.scene} at {path}")
    center = np.asarray(obj["center"], dtype=np.float64)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Invalid checkpoint center")
    raw = (a.source or Path(obj["source"])).expanduser().resolve()
    sparse = raw/"sparse"
    if (sparse/"0").is_dir():
        sparse /= "0"
    for name, key in (("cameras.bin", "cameras_sha256"), ("images.bin", "poses_sha256")):
        with (sparse/name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != cfg["inputs"][key]:
                raise ValueError(f"{sparse/name} differs from training. Check --source and --run.")
    scene = DiskScene(a.scene, a.run)
    scene._cameras(raw)
    cameras = scene.cameras
    if (len(cameras.names) != SCENES[a.scene][1] or len(set(cameras.names)) != len(cameras.names)
            or not (cameras.sizes == cameras.sizes[0]).all()):
        raise ValueError(f"Expected all {SCENES[a.scene][1]} registered cameras at a uniform resolution")
    print(f"{path} · {STEP:,} updates · {len(cameras.names):,} registered cameras · {FPS} fps")
    return obj, cameras, center, stamp


def trajectory(a, cameras, center, kind):
    poses = cameras.camtoworlds.copy()
    refs = np.arange(len(poses))
    if kind == "novel":
        # Explore uses an axis-aligned percentile extent. Reproduce the original
        # comparison in its own frame when the old camera transform is available.
        try:
            probe = run_dir(a.parent, SCENES[a.scene][0])/"probe.json"
        except FileNotFoundError:
            probe = None
        transform = None
        if probe and probe.is_file():
            from nht_live_models import matrix
            transform = matrix(json.loads(probe.read_text()))
            A = transform[:3, :3]
            if not np.allclose((A.T @ A)/(np.sum(A*A)/3), np.eye(3), atol=1e-5):
                raise ValueError(f"Invalid similarity in {probe}")
            print(f"Replaying the Continuous explore tour using {probe}", flush=True)
            poses = transform_cameras(transform, poses)
        else:
            print("No Continuous manifest. Generating the seeded tour in the joint scene frame.", flush=True)
            poses[:, :3, 3] -= center
        poses, refs = explore_camera_path(poses, cameras.camera_ids, num_frames=len(poses), **EXPLORE)
        if transform is None:
            return poses, refs
        poses = transform_cameras(np.linalg.inv(transform), poses)
    # Preserve survey precision until the common metric origin is removed.
    # Only the NHT renderer subsequently applies its own internal normalization.
    poses[:, :3, 3] -= center
    return poses, refs


def make_renderer(obj, device):
    """Materialize the final surface and splats once for both tours."""
    import torch
    from milo_model import MiloModel
    from view_disk_nht import DiskFrame
    from view_milo_nht import Snapshot, _restore_model

    with torch.no_grad():
        model = _restore_model(obj, device)
        print("Extracting the final MILo mesh once for all frames…", flush=True)
        mesh = Snapshot(model, device).mesh
        print(f"{model.count:,} Gaussians · {len(mesh.vertices):,} vertices · {len(mesh.faces):,} triangles")
        raw = model.splats()
        # The mesh has been extracted and the learned offsets are now baked
        # into raw. Do not pin the tetrahedra, field, or duplicate base rows
        # for the whole movie when several variants share one GPU.
        model = MiloModel(raw, model.shader, model.shader_config, model.frame).eval()
        clay = DiskFrame(mesh, "clay")

    @torch.no_grad()
    def render(pose, intrinsics, width, height):
        cam, K = (torch.as_tensor(x, dtype=torch.float32, device=device).contiguous()
                  for x in (pose, intrinsics))
        rgb, _ = model.rgb(K, cam, width, height, raw)
        shaded = clay.render(cam, K, width, height)
        return (rgb.clamp(0., 1.)*255).round().byte().cpu().numpy(), shaded

    return render


def export(a, cameras, center, stamp, kind, get_renderer):
    from train_disk_nht import write_json
    recorded = kind == "recorded" and not a.no_gt
    labels = (["GT"] if recorded else []) + ["NHT", "MILo mesh"]
    width, height = map(int, cameras.sizes[0])
    w = min(a.panel_width, width) // 2 * 2
    h = 2 * round(height*w/width/2)
    hh = min(56, max(28, 2 * round(w/48)))
    dims = (w * len(labels), h + hh)
    poses, refs = trajectory(a, cameras, center, kind)
    n = len(poses)
    target = a.out/f"{a.scene}_{kind}.mp4"
    manifest = target.with_suffix(".json")
    settings = dict(scene=a.scene, step=STEP, path=kind, panels=labels, frames=n, fps=FPS,
                    size=list(dims), crf=a.crf, checkpoint=str(a.run/"final.pt"), stamp=list(stamp),
                    explore=EXPLORE if kind == "novel" else None,
                    trajectory_sha256=hashlib.sha256(poses.tobytes()+refs.tobytes()).hexdigest())
    if target.exists():
        if (not manifest.is_file() or json.loads(manifest.read_text()) != settings
                or inspect_video(target, n) != dims):
            raise ValueError(f"Existing movie differs. Choose a separate --out to preserve {target}")
        print(f"Already complete · {target}")
        return

    render = get_renderer()
    frame = np.empty((h+hh, dims[0], 3), np.uint8)

    def panel(x, image):
        frame[hh:, x:x+w] = image.resize((w, h), Image.Resampling.LANCZOS)

    with tempfile.TemporaryDirectory(dir=a.out, prefix=".trajectory-") as temp:
        stage = Path(temp)/target.name
        header = Path(temp)/"header.png"
        write_header(header, w, labels, hh)
        with Image.open(header) as image:
            frame[:hh] = image
        with video_writer(stage, dims, FPS, preset="medium", crf=a.crf) as write:
            for i in tqdm(range(n), desc=f"{a.scene} {kind}", unit="frame"):
                j = refs[i]
                if recorded:
                    with Image.open(cameras.paths[j]) as photo:
                        if photo.size != (width, height):
                            raise ValueError(f"Camera and photo size differ for {cameras.names[j]}")
                        panel(0, photo.convert("RGB"))
                # Render at the native sensor resolution before downsampling both panels.
                rgb, mesh = render(poses[i], cameras.Ks[j], width, height)
                panel(dims[0]-2*w, Image.fromarray(rgb))
                panel(dims[0]-w, Image.fromarray(mesh))
                if i == 0:
                    preview = target.with_suffix(".png")
                    Image.fromarray(frame).save(stage.with_suffix(".png"))
                    stage.with_suffix(".png").replace(preview)
                    print(f"First frame · {preview}", flush=True)
                write(frame)
        if inspect_video(stage, n) != dims:
            raise ValueError(f"Failed video size verification for {target.name}")
        write_json(manifest, settings)
        os.link(stage, target)
    print(f"Saved {target} · {n:,} frames at {FPS} fps", flush=True)


def run(a):
    import fcntl
    import torch
    if not all(shutil.which(t) for t in ("ffmpeg", "ffprobe")):
        raise RuntimeError("Video export requires ffmpeg with libx264 and ffprobe")
    obj, cameras, center, stamp = load_scene(a)
    render = None

    def get_renderer():
        nonlocal obj, render
        if render is None:
            if not torch.cuda.is_available():
                raise RuntimeError("A visible CUDA device is required for NHT rendering")
            torch.cuda.set_device(0)
            render = make_renderer(obj, torch.device("cuda", 0))
            obj = None
        return render

    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out/f".{a.scene}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"An export for {a.scene} is already running in {a.out}") from None
        for kind in (("recorded", "novel") if a.path == "both" else (a.path,)):
            export(a, cameras, center, stamp, kind, get_renderer)


if __name__ == "__main__":
    args = arguments()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run(args)
