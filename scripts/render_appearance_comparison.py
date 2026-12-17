"""Render synchronized 3DGS, transferred NHT and independently trained NHT movies."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from nht_compare import FPS, SCENES, inspect_video, write_header
from nht_explore_path import explore_camera_path
from nht_live_models import LiveScene, draw, load_model
from render_a100_trajectories import video_writer

OFFSET, ANGLE = 1.25, 35.


def select_models(scene, scratch_run=None, transfer_update=None):
    """Pin all three checkpoints once, even if the trainers save during export."""
    inventory, _ = scene.scan()
    source = next(m for m in inventory.values() if m.kind == "3dgs")
    transfers = [m for m in inventory.values() if m.kind == "nht"
                 and (m.update > 0 if transfer_update is None else m.update == transfer_update)]
    if not transfers:
        if transfer_update is not None:
            raise ValueError(f"No complete appearance checkpoint at update {transfer_update} in {scene.reference}.")
        raise ValueError("No fitted NHT snapshot yet. The default first save is at update 250. "
                         "If training stopped at update 0, resume with train_nht_appearance.py "
                         f"{scene.scene} --resume --skip-3dgut --renderer auto")
    transfer = max(transfers, key=lambda m: m.update)
    if scratch_run:
        runs = [Path(scratch_run).expanduser().resolve()]
    else:
        runs = [p for folder in ("nht", "nht/a100_nht_native120k", "3dgs_finetuning/a100_nht_native120k")
                for p in sorted((scene.parent / folder).glob("continuous*"))
                if re.fullmatch(r"continuous(_retry\d+)?", p.name) and p.is_dir()]
    choices, errors = [], []
    for run in runs:
        try:
            meta = json.loads((run / "probe.json").read_text())
            if (not isinstance(meta, dict) or not isinstance(meta.get("lidar"), dict)
                    or run.resolve() == transfer.run or meta.get("input_ply") or meta.get("sh_control")
                    or meta.get("initialization") == "sh_dc" or not (meta.get("lidar") or {}).get("colmap_to_training")):
                raise ValueError("Expected independent NHT with a COLMAP transform")
            # LiveScene checks the source and split, and converts from the PLY
            # frame into the scratch run's own normalized coordinate system.
            candidates = [m for m in scene.models(run, method="nht")
                          if m.path.suffix == ".pt" and "deferred_opt_feature_dim" in m.config
                          and not m.config.get("appearance_renderer")]
            if not candidates:
                raise ValueError("No complete native NHT checkpoints")
            choices.extend(candidates)
        except (KeyError, ValueError, OSError, TypeError) as error:
            errors.append(f"{run} ({error})")
    if not choices:
        raise ValueError("Cannot find an independent Continuous run. Use --scratch-run RUN_DIR. " + " / ".join(errors))
    scratch = max(choices, key=lambda m: (m.update, m.run.name == scene.base, m.stamp[-1]))
    return source, transfer, scratch


def load_renderers(models):
    """Load and cross-check the exact same three models for videos and metrics."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Rendering the three checkpoints requires a CUDA GPU.")
    renderers = [load_model(m) for m in models]
    for m, renderer in zip(models[1:], renderers[1:], strict=True):
        if renderer.step + 1 != m.update or renderer.appearance_renderer != m.config.get("appearance_renderer", "native"):
            raise ValueError(f"Checkpoint step or renderer disagrees with the saved run at {m.path}")
    # A PLY can be replaced at the same iteration path after training. Verify
    # the frozen tensors before comparing it to the transferred appearance.
    for key in ("means", "scales", "opacities", "quats"):
        original = renderers[0].splats[key]
        frozen = renderers[1].splats[key]
        if key == "quats":  # The SH loader has already normalized its quaternions.
            frozen = torch.nn.functional.normalize(frozen, dim=-1)
        if not torch.equal(original, frozen):
            raise ValueError(f"The source PLY and transferred NHT disagree on {key}. Check {models[0].path}")
    return renderers


def map_axes(recorded):
    """Fit a horizontal map to the track and keep its longest axis horizontal."""
    xyz = recorded[:, :3, 3]
    center = np.median(xyz, axis=0)
    values, axes = np.linalg.eigh((xyz-center).T @ (xyz-center))
    up = -np.median(recorded[:, :3, 1], axis=0)
    if np.linalg.norm(up) < 1.e-5:
        up = np.array([0., 0., 1.])
    up /= np.linalg.norm(up)
    if values[1] > 1.e-10 and values[0] < .12 * values[1]:
        up = axes[:, 0] * (1 if axes[:, 0] @ up >= 0 else -1)
    right = axes[:, 2] - up * (up @ axes[:, 2])
    if np.linalg.norm(right) < 1.e-5:
        right = np.cross(up, np.eye(3)[np.argmin(abs(up))])
    right /= np.linalg.norm(right)
    if right[np.argmax(abs(right))] < 0:
        right = -right
    return center, np.stack((right, np.cross(right, up), up), axis=1)


class Overhead:
    """Opacity-weighted plan view of original Gaussian centers below camera height."""

    def __init__(self, original, recorded, poses, w, h):
        from nht_sh_control import C0
        center, axes = map_axes(recorded)
        self.w, self.h = w, h
        track = (recorded[:, :3, 3] - center) @ axes
        motion = (poses[:, :3, 3] - center) @ axes
        # Do the large projection once. Suppress ceiling points and clip isolated
        # floaters for framing, always retaining every recorded and novel pose.
        means = original.splats["means"].detach().cpu().numpy()
        cloud = (means - center.astype(np.float32)) @ axes.astype(np.float32)
        opacity = original.splats["opacities"].detach().sigmoid().cpu().numpy().reshape(-1)
        keep = (cloud[:, 2] <= np.percentile(track[:, 2], 75)) & (opacity > .01)
        xy = cloud[keep, :2]
        bounds = np.vstack((track[:, :2], motion[:, :2]))
        if len(xy):
            bounds = np.vstack((bounds, np.percentile(xy, [1., 99.], axis=0)))
        scale = .87 / max(np.ptp(bounds[:, 0])/w, np.ptp(bounds[:, 1])/h, 1.e-10)
        mid = (bounds.min(axis=0) + bounds.max(axis=0)) * .5

        def pixels(p):
            return (p[:, :2] - mid) * scale + [w/2, h/2]

        self.pos = pixels(motion)
        self.direction = poses[:, :3, 2] @ axes[:, :2]
        uv = pixels(xy)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        u, v = uv[inside].astype(np.int32).T
        bins = v*w + u
        alpha = opacity[keep][inside]
        colors = original.coeffs[:, 0].detach().cpu().numpy()[keep][inside]
        colors = np.clip(.5 + C0*colors, 0, 1)

        def accumulate(weight):
            field = np.bincount(bins, weights=weight, minlength=w*h).reshape(h, w)
            return gaussian_filter(field, max(.65, w/1500.))

        mass = accumulate(alpha)
        strength = 1 - np.exp(-2.5*mass)
        image = np.empty((h, w, 3), np.uint8)
        for i, bg in enumerate((15, 21, 30)):
            channel = accumulate(alpha * colors[:, i]) / np.maximum(mass, 1.e-8)
            image[..., i] = np.clip(bg + strength * (36 + 170*channel - bg), 0, 255)
        self.background = Image.fromarray(image)
        ink = ImageDraw.Draw(self.background, "RGBA")
        ink.point([tuple(p) for p in pixels(track)], fill=(187, 221, 255, 115))

    def frame(self, i):
        image = self.background.copy()
        ink = ImageDraw.Draw(image, "RGBA")
        x, y = self.pos[i]
        r = max(3, round(self.w / 140))
        # A short local trail avoids drawing links across cuts between rooms.
        for k in range(max(1, i - 3*FPS), i+1):
            if np.linalg.norm(self.pos[k] - self.pos[k-1]) < self.w*.06:
                ink.line([tuple(self.pos[k-1]), tuple(self.pos[k])], fill=(106, 239, 212, 210),
                         width=max(1, r//2))
        dx, dy = self.direction[i]
        if np.hypot(dx, dy) > .03:
            angle = np.arctan2(dy, dx)
            arc = np.linspace(angle-.5, angle+.5, 24)
            edge = self.pos[i] + 8*r*np.column_stack((np.cos(arc), np.sin(arc)))
            ink.polygon([(x, y), *map(tuple, edge)], fill=(255, 195, 73, 90))
            ink.line([(x, y), tuple(edge[12])], fill="#ffc347", width=max(2, r//3))
        ink.ellipse((x-r, y-r, x+r, y+r), fill="#ffb534", outline="white", width=max(1, r//3))
        return np.asarray(image)


def plan(cameras, kind, seed):
    n = len(cameras.paths)
    if kind == "recorded":
        return cameras.camtoworlds, np.arange(n)
    return explore_camera_path(cameras.camtoworlds, cameras.camera_ids, seed=seed, num_frames=n,
                               offset_scale=OFFSET, angle_deg=ANGLE)


def labels(models):
    source, transfer, scratch = models
    gs = "Original 3DGS" + (f"  /  {source.update:,}" if source.update else "")
    step = f"{transfer.update:,}" if transfer.update else "initial"
    method = transfer.config.get("appearance_renderer", "native")
    return [gs, f"NHT from 3DGS  /  {method}  /  {step}", f"NHT from scratch  /  {scratch.update:,}"]


def export(out, kind, models, renderers, cameras, w, h, seed, layout, preview_only=False):
    """Each pose and intrinsic matrix is shared by the three model renders."""
    recorded = kind == "recorded"
    grid = recorded or layout == "map"
    titles = labels(models)
    if grid:
        titles.insert(0, "GT photo" if recorded else "Top view  /  Camera path")
    cols, rows = (2, 2) if grid else (3, 1)
    hh = max(26, 2 * round(w/48))
    dims = w*cols, (h+hh)*rows
    n = len(cameras.paths)
    path = out / f"{kind}.mp4"
    if path.is_file() and not preview_only:
        if inspect_video(path, n) != dims:
            raise ValueError(f"Wrong video dimensions at {path}")
        print(f"Already complete: {path}")
        return
    poses, ids = plan(cameras, kind, seed)
    overhead = Overhead(renderers[0], cameras.camtoworlds, poses, w, h) if not recorded and grid else None
    canvas = np.empty((dims[1], dims[0], 3), dtype=np.uint8)
    panels = []
    with tempfile.TemporaryDirectory(dir=out, prefix=".video-") as tmp:
        header = Path(tmp) / "labels.png"
        for row in range(rows):
            y = row * (h + hh)
            write_header(header, w, titles[row*cols:(row+1)*cols], hh)
            with Image.open(header) as image:
                canvas[y:y+hh] = image
            panels.extend(canvas[y+hh:y+hh+h, x:x+w] for x in range(0, w*cols, w))

        def compose(i):
            j = ids[i]
            width, height = map(int, cameras.sizes[j])
            if recorded:
                with Image.open(cameras.paths[j]) as image:
                    if image.size != (width, height):
                        raise ValueError(f"Resolution mismatch for {cameras.names[j]}")
                    panels[0][:] = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            elif overhead is not None:
                panels[0][:] = overhead.frame(i)
            for model, renderer, target in zip(models, renderers, panels[-3:], strict=True):
                # Render at sensor resolution before downsampling. This preserves
                # the pixel footprint used when fitting the transferred shader.
                rgb = draw(model, renderer, poses[i], cameras.Ks[j], width, height)
                if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
                    raise ValueError(f"Bad RGB shape or dtype for {model.path} at frame {i}")
                target[:] = rgb if (width, height) == (w, h) else Image.fromarray(rgb).resize(
                    (w, h), Image.Resampling.LANCZOS)
            return canvas

        preview = path.with_suffix(".png")
        Image.fromarray(compose(0)).save(preview)
        print(f"Preview: {preview}", flush=True)
        if preview_only:
            return
        stage = Path(tmp) / path.name
        with video_writer(stage, dims, FPS, preset="veryfast", crf=17) as write:
            write(canvas)
            for i in tqdm(range(1, n), initial=1, total=n, desc=kind, unit="frame"):
                write(compose(i))
        if inspect_video(stage, n) != dims:
            raise ValueError(f"Incorrect frame dimensions for {path.name}")
        os.link(stage, path)
    print(f"Saved: {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", default="orange_office", choices=SCENES)
    parser.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    parser.add_argument("--source", type=Path, help="Override the COLMAP scene directory")
    parser.add_argument("--scratch-run", type=Path, help="Independent native NHT training directory")
    parser.add_argument("--transfer-run", type=Path,
                        help="Transfer run name under the scene's nht folder or absolute run directory (default: appearance_3dgs)")
    parser.add_argument("--transfer-update", type=int, help="Default is the latest fit. 0 selects initialization.")
    parser.add_argument("--gpu", type=int, help="Physical CUDA device. Defaults to the current CUDA environment.")
    parser.add_argument("--path", choices=("both", "recorded", "random"), default="both")
    parser.add_argument("--random-layout", choices=("map", "row"), default="map",
                        help="2 by 2 with overhead map, or three renders side by side")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--panel-width", type=int, default=1280, help="Maximum width per panel in pixels")
    parser.add_argument("--out", type=Path, help="Exact output directory, otherwise versioned by inputs")
    parser.add_argument("--preview-only", action="store_true", help="Render only the first PNG for each path")
    parser.add_argument("--check", action="store_true", help="Inspect inputs without loading weights or writing files")
    a = parser.parse_args(argv)
    if a.panel_width < 2 or min(a.seed, a.gpu or 0, a.transfer_update or 0) < 0:
        parser.error("Use a positive panel width of at least 2 and nonnegative seed, GPU and update.")
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    scene = LiveScene(a.scene, a.root.expanduser().resolve(), a.source, appearance=True, transfer_run=a.transfer_run)
    models = select_models(scene, a.scratch_run, a.transfer_update)
    cameras = scene.cameras
    width, height = map(int, cameras.sizes[0])
    if not np.allclose(cameras.sizes[:, 1] / cameras.sizes[:, 0], height/width):
        raise ValueError("All recorded cameras must have the same aspect ratio.")
    w = min(a.panel_width, width) // 2 * 2
    h = 2 * round(w*height/width/2)
    if not w or not h:
        raise ValueError("Panel dimensions are too small.")
    kinds = ("recorded", "random") if a.path == "both" else (a.path,)
    info = dict(version=1, scene=scene.scene, source=str(scene.raw), frames=scene.count,
                fps=FPS, seed=a.seed, offset_scale=OFFSET, angle_deg=ANGLE, panel_size=[w, h],
                random_layout=a.random_layout, input_signature=scene.probe.get("input_signature"),
                models=[dict(name=name, path=str(m.path), update=m.update, size=m.stamp[2],
                             ctime_ns=m.stamp[3], transform=m.transform.tolist(), config=m.config)
                        for name, m in zip(labels(models), models, strict=True)])
    text = json.dumps(info, indent=2, sort_keys=True) + "\n"
    tag = hashlib.sha256(text.encode()).hexdigest()[:10]
    folder = f"gs{models[0].update}_transfer{models[1].update}_scratch{models[2].update}_{tag}"
    out = a.out.expanduser().resolve() if a.out else scene.parent / "nht/comparisons/appearance_3dgs" / folder
    print(f"{scene.count:,} frames per path at {FPS} fps, {w} x {h} per panel")
    for model in info["models"]:
        print(f"{model['name']}  ->  {model['path']}")
    print(f"Output: {out}", flush=True)
    manifest = out / "comparison.json"
    if manifest.exists():
        if manifest.read_text() != text:
            raise ValueError(f"Different checkpoints or settings in {out}. Choose a new --out directory.")
    elif out.exists() and any(out.iterdir()):
        raise ValueError(f"Missing comparison.json in nonempty directory {out}. Choose another --out.")
    if a.check:
        return
    if not a.preview_only and not shutil.which("ffprobe"):
        raise RuntimeError("Install ffmpeg with ffprobe to verify the exported MP4s.")
    renderers = load_renderers(models)
    out.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        with manifest.open("x") as stream:
            stream.write(text)
    for kind in kinds:
        export(out, kind, models, renderers, cameras, w, h, a.seed, a.random_layout, a.preview_only)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
