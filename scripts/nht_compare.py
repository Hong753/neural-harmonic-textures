#!/usr/bin/env python3
"""Create labeled recorded and novel comparisons from the Orange NHT 120k runs.

Example from the server checkout: python scripts/nht_compare.py orange4f --gpu 0
Needs Python 3.10+, Pillow, FFmpeg with libx264, and ffprobe. The NHT CUDA
environment is used only if the requested source videos need rendering.
"""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

SCENES = {"orange4f": ("continuous_retry1", 3539), "orange_office": ("continuous", 3180)}
REC, NOVEL = "recorded_gt_nht.mp4", "explore_rgb.mp4"
UPDATE, FPS = 120000, 10


def run_dir(scene_dir, name):
    for parent in ("nht", "nht/a100_nht_native120k", "3dgs_finetuning/a100_nht_native120k"):
        run = scene_dir / parent / name
        if run.is_dir():
            return run.resolve()
    raise FileNotFoundError(f"Cannot find {name} under {scene_dir}/nht or the original training folder")


def video_dir(run, frames):
    return run / "trajectory_videos" / f"update{UPDATE}_seed42_frames{frames}_fps10_explore_offset1.25_angle35.0"


def inspect_video(path, frames):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,avg_frame_rate,nb_frames,duration", "-of", "json", str(path)]
    stream = json.loads(subprocess.check_output(cmd))["streams"][0]
    n = stream.get("nb_frames")
    if n in (None, "N/A"):
        n = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)]).strip()
    dur = float(stream.get("duration", frames / FPS))
    if int(n) != frames or abs(float(Fraction(stream["avg_frame_rate"])) - FPS) > .002 or abs(dur-frames/FPS) > .055:
        raise ValueError(f"Expected {frames} frames at {FPS} fps. Check {path} ({n} frames, {dur:.3f} s).")
    return stream["width"], stream["height"]


def verify_runs(runs):
    files = [r / "probe.json" for r in runs]
    if not all(p.is_file() for p in files):
        print("Camera manifests unavailable. Checking export settings, frame counts and timing only.")
        return
    a, b = [json.loads(p.read_text()) for p in files]
    for key in ("validation_all_images", "train_views", "final_validation_views"):
        if key in a and key in b and a[key] != b[key]:
            raise ValueError(f"Runs disagree on {key}. Check camera pairing.")
    transforms = [(m.get("lidar") or {}).get("colmap_to_training") for m in (a,b)]
    if all(t is not None for t in transforms):
        import numpy as np
        if not np.allclose(*transforms, rtol=1e-6, atol=1e-7):
            raise ValueError("Camera normalization differs between the two runs.")
    if a.get("source_scene") and b.get("source_scene"):
        roots = [Path(m["source_scene"]) for m in (a,b)]
        if all(p.exists() for p in roots) and not roots[0].samefile(roots[1]):
            raise ValueError(f"Source scenes differ: {roots}")


def prepare(run, n, opts):
    folder = video_dir(run, n)
    rec, novel = folder / REC, folder / NOVEL
    standalone = folder.parent / f"update{UPDATE}_seed42_frames{n}_fps10" / REC
    if not rec.is_file() and standalone.is_file():
        rec = standalone
    if rec.is_file() and novel.is_file():
        print("Using existing exports:", folder)
        return rec, novel
    if opts.existing_only:
        raise FileNotFoundError(f"Missing original video in {folder}")
    script = opts.repo / "scripts/render_a100_trajectories.py"
    if not script.is_file():
        raise FileNotFoundError(f"Exporter missing: {script}. Specify --repo PATH.")
    ckpt = run / "ckpts/ckpt_119999_rank0.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing final checkpoint: {ckpt}")
    cmd = [sys.executable, "-u", str(script), "--run", str(run), "--update", str(UPDATE),
           "--fps", str(FPS), "--seed", "42", "--random-frames", str(n)]
    if not novel.is_file():
        cmd += ["--path", "explore", "--explore-offset-scale", "1.25", "--explore-angle-deg", "35"]
        if not rec.is_file():
            cmd += ["--include-recorded"]
    else:
        # A recorded-only export is written in the directory without the explore suffix.
        cmd += ["--path", "recorded"]
        rec = standalone
    env = dict(os.environ)
    if opts.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = opts.gpu
    print("Rendering missing source footage:", run)
    subprocess.run(cmd, env=env, cwd=opts.repo, check=True)
    return rec, novel


def write_header(path, pw, names, hh):
    image = Image.new("RGB", (pw * len(names), hh), "#141b25")
    draw = ImageDraw.Draw(image)
    size = min(round(hh*.53), int(pw*.084))
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "FreeSansBold.ttf"):
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            pass
    else:
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = ImageFont.load_default()
    for i, label in enumerate(names):
        start = i*pw
        if i:
            draw.line((start, 8, start, hh-9), fill="#526173", width=2)
        l, t, r, b = draw.textbbox((0,0), label, font=font)
        draw.text((start+(pw-r-l)//2, (hh-b-t)//2), label, font=font, fill="white")
    image.save(path)


def compose(source, output, n, recorded, threads):
    names = ["GT", "NHT", "NHT + Planes"] if recorded else ["NHT", "NHT + Planes"]
    a, b = [inspect_video(p, n) for p in source]
    if a != b or a[0] % (4 if recorded else 2) or a[1] % 2:
        raise ValueError(f"Incompatible input dimensions: {a}, {b}")
    iw, ih = a[0] // (2 if recorded else 1), a[1]
    pw = min(iw, 1280 if recorded else 1440)
    ph = 2 * round(ih * pw / iw / 2)
    hh = min(56, max(28, 2 * round(pw/48)))
    ow, oh = pw*len(names), ph+hh
    if output.exists():
        if inspect_video(output, n) != (ow, oh):
            raise ValueError(f"Different existing output, left untouched: {output}")
        print("Already complete:", output)
        return
    print(f"Encoding {output.name} | {' / '.join(names)} | {ow}x{oh} | {n} frames at 10 fps")
    # Each original recorded video is [GT, model]. Keep the left half once.
    norm = "settb=1/10,setpts=N,setsar=1"
    scale = f"scale={pw}:{ph}:flags=lanczos,{norm}"
    if recorded:
        filters = (f"[0:v]split=2[x][y];[x]crop=iw/2:ih:0:0,{scale}[gt];"
                   f"[y]crop=iw/2:ih:iw/2:0,{scale}[a];"
                   f"[1:v]crop=iw/2:ih:iw/2:0,{scale}[b];"
                   "[gt][a][b]hstack=inputs=3:shortest=1")
    else:
        filters = f"[0:v]{scale}[a];[1:v]{scale}[b];[a][b]hstack=inputs=2:shortest=1"
    filters += f",pad=iw:ih+{hh}:0:{hh}:black[body];[body][2:v]overlay=0:0:repeatlast=1,format=yuv420p[out]"
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".compose-") as tmp:
        header, encoded = Path(tmp)/"labels.png", Path(tmp)/"result.mp4"
        write_header(header, pw, names, hh)
        cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-stats", "-xerror",
               "-filter_complex_threads", "4", "-threads", "4", "-i", str(source[0]),
               "-threads", "4", "-i", str(source[1]), "-framerate", "10", "-i", str(header),
               "-filter_complex", filters, "-map", "[out]", "-an", "-frames:v", str(n),
               "-r", "10", "-c:v", "libx264", "-preset", "medium", "-threads", str(threads),
               "-crf", "18", "-maxrate", "10M" if recorded else "7M",
               "-bufsize", "20M" if recorded else "14M", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(encoded)]
        subprocess.run(cmd, check=True)
        if inspect_video(encoded, n) != (ow, oh):
            raise ValueError("Unexpected output dimensions.")
        os.link(encoded, output)
    print("Saved:", output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=[*SCENES, "both"], default="both", nargs="?")
    ap.add_argument("--gpu", help="GPU ID for missing renders. Existing videos only require the CPU.")
    ap.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    ap.add_argument("--repo", type=Path, default=Path.home() / "neural-harmonic-textures")
    ap.add_argument("--threads", type=int, default=8, help="Encoding threads")
    ap.add_argument("--existing-only", action="store_true", help="Require both exports and never render.")
    opts = ap.parse_args()
    opts.repo = opts.repo.expanduser().resolve()
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            ap.error(f"Install {tool} or put it on PATH.")
    for scene in (SCENES if opts.scene=="both" else [opts.scene]):
        base, n = SCENES[scene]
        parent = opts.root.expanduser().resolve()/scene
        runs = [run_dir(parent, name) for name in (base,"planar-moge_all")]
        verify_runs(runs)
        sources = [prepare(run, n, opts) for run in runs]
        dest = parent / "nht/comparisons/120k_10fps"
        for index, kind in enumerate(("recorded", "novel")):
            compose([pair[index] for pair in sources], dest / f"{scene}_{kind}.mp4", n,
                    recorded=index==0, threads=opts.threads)


if __name__=="__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, IndexError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Comparison stopped: {exc}")
