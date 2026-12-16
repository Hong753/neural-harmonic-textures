"""Compare the original and local-plane repair proposals on one recorded view.

No weights, topology, training maps or priors are modified. The diagnostic uses
a fixed proposal budget for both versions even if training is currently full.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from nht_disk_data import DiskData
from nht_disk_gaps import propose_gaps, repair_depth
from nht_disk_surface import render_surface
from nht_disk_support import observed_gaps
from view_disk_nht import _depth_rgb


class Trial:
    """Use the same camera and map loader for both sets of proposals."""
    def __init__(self, data, corrected, cameras):
        self.train, self.camera = data.train, data.camera
        self.data, self.corrected = data, corrected
        if cameras is not None:
            self._gap_cameras = cameras

    def frame(self, i):
        frame = dict(self.data.frame(i))
        if not self.corrected:
            frame.pop("prior_hw", None)
        return frame


def capacity(run, config, step):
    before, rounds = {}, {}
    if (run / "training.jsonl").is_file():
        for line in (run / "training.jsonl").read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # writer is still appending
            s = row.get("step", step + 1)
            if s > step:
                continue
            if "loss" in row:
                before[s] = row
            if "gap_faces" in row and "repair_views" in row:
                if "repair_slots" in row:
                    rounds[s] = int(row["repair_slots"])
                elif s - 50 in before:  # no topology edit between these two records
                    prev = before[s-50]
                    rounds[s] = min(config["max_faces"] - prev["faces"],
                                    config["max_disks"] - prev["disks"])
    print(f"Repair rounds through snapshot with <2 available slots: "
          f"{sum(v < 2 for v in rounds.values())}/{len(rounds)} checked")
    if rounds:
        print(f"Latest checked round {max(rounds):,} had {rounds[max(rounds)]:,} slots before proposals.")


def panel(images, name, rgb):
    im = Image.fromarray((rgb.clamp(0, 1) * 255).byte().cpu().numpy())
    im.thumbnail((780, 600), Image.Resampling.LANCZOS)
    images.append((name, im))


def save_sheet(images, dest):
    w, h = images[0][1].size
    w, h = max(w, 470), h + 38
    out = Image.new("RGB", (w * 3, h * 3), "#15191f")
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for j, (name, image) in enumerate(images):
        x, y = (j % 3) * w, (j // 3) * h
        draw.text((x + 10, y + 8), name, font=font, fill="#f3f6fa")
        out.paste(image, (x + (w - image.width)//2, y + 38))
    out.save(dest, quality=95, subsampling=0)


@torch.no_grad()
def inspect_view(data, model, step, run, view, dest, limit, roi):
    i = view - 1  # live viewer uses one-based numbering
    if not 0 <= i < len(data.names):
        raise ValueError(f"Choose a viewer camera from 1 to {len(data.names)}")
    if i not in data.train:
        raise ValueError(f"Viewer #{view} is held out and has no training prior. "
                         f"Choose a nearby Train view such as #{min(data.train, key=lambda x: abs(x-i))+1}.")
    frame = data.frame(i)
    K, pose = frame["K"], frame["c2w"]
    h, w = frame["depth"].shape
    print(f"Train view #{view} ({data.names[i]}), prior {frame['prior_hw']} -> image {(h,w)} (H,W)")
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("ROI is left top right bottom in the range 0 to 1")
    ys = slice(int(y0*h), max(int(y0*h)+1, int(y1*h)))
    xs = slice(int(x0*w), max(int(x0*w)+1, int(x1*w)))
    crop = (ys, xs)
    def project(v, f):
        return render_surface(v.to(data.device), f.to(data.device), K, pose, w, h)[::2]

    images = []
    rgb = frame["rgb"]
    gray = (.1 + .55 * rgb.mean(-1))[..., None].expand_as(rgb)
    def overlay(mask, color):
        return torch.where(mask[..., None], .28*rgb + .72*rgb.new_tensor(color), gray)
    def depth(name, z):
        panel(images, name, _depth_rgb(z, z > 0))
    panel(images, f"Photo #{view}   |   update {step:,}", rgb)
    depth("Projected LiDAR", frame["lidar"])
    depth("WorldMirror after training filters", frame["depth"])
    if (run / "initial_mesh.ply").exists():
        from nht_disk_init import _read
        obj = _read(run / "initial_mesh.ply", data.center)
        initial, _ = project(torch.as_tensor(np.asarray(obj.vertices), dtype=torch.float32),
                             torch.as_tensor(np.asarray(obj.triangles), dtype=torch.long))
        depth("Initial mesh", initial)
        del obj
    else:
        panel(images, "Initial mesh unavailable", rgb*0.)
        initial = None
    z, ids = project(model["vertices"], model["faces"])
    depth("Checkpoint mesh", z)
    ref = repair_depth(frame)
    gap, target = observed_gaps(z, ids, frame["lidar"], ref)
    panel(images, "Missing or too far behind the reference", overlay(gap, (1., .19, .1)))
    valid = (target > .05) & (target < 20.)
    def count(mask):
        return int(mask[crop].sum())
    def info(name, zbuf):
        missing = valid & ((zbuf <= 0) | (zbuf > target + .05 + .03 * target))
        print(f"{name}: {count(missing):,} missing or too far / {count(valid):,} reference pixels in ROI")
    if initial is not None:
        info("Initial", initial)
    info("Current", z)
    print(f"Using up to {limit:,} proposed triangles per variant before seam checks. "
          "Both trials ignore remaining training capacity.")
    # Use identical registered poses. The candidate sets can legitimately
    # select different neighbors because the projections change.
    cameras = None
    results = []
    for corrected in (False, True):
        trial = Trial(data, corrected, cameras)
        v, f, _ = propose_gaps(trial, i, trial.frame(i), z, ids, max_faces=limit, repair=True)
        cameras = getattr(trial, "_gap_cameras", None)
        new, patch_ids = project(v, f)
        closer = (patch_ids >= 0) & ((ids < 0) | (new < z))
        covered = closer & gap & ((new - target).abs() < .05 + .03 * target)
        label = "Ray-corrected" if corrected else "Original"
        print(f"{label}: {len(f):,} proposed faces in frame, "
              f"{count(covered):,}/{count(gap):,} missing ROI pixels covered near reference depth")
        panel(images, f"{label} proposals  |  {len(f):,} faces",
              overlay(covered, (.05, .95, .57)))
        results.append(covered)
    panel(images, "New coverage only", overlay(results[1] & ~results[0], (.05, .88, 1.)))
    save_sheet(images, dest)
    print(f"Same-view depth check, not independent accuracy. Saved {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", choices=["orange4f", "orange_office"])
    ap.add_argument("view", type=int, help="One-based Train view number in the live viewer")
    ap.add_argument("--run", type=Path)
    ap.add_argument("--faces", type=int, default=4096, help="Equal test budget per method")
    ap.add_argument("--roi", type=float, nargs=4, default=(0.,0.,1.,1.),
                    help="Limit counts to normalized left top right bottom in the unflipped photo")
    args = ap.parse_args()
    if not 2 <= args.faces <= 65536:
        ap.error("--faces must be between 2 and 65536")
    run = (args.run or Path("/data/3dgs_outputs") / args.scene / "nht/mesh_nht_wm20_repair120k").resolve()
    snap = run / "final.pt"
    if not snap.exists():
        snap = run / "checkpoint.pt"
    if not snap.exists():
        ap.error(f"No complete checkpoint in {run}")
    if not torch.cuda.is_available():
        ap.error("Select a free CUDA GPU with CUDA_VISIBLE_DEVICES")
    # Atomic snapshot replacement leaves our mapped file handle intact.
    ck = torch.load(snap, map_location="cpu", weights_only=True, mmap=True)
    model, config, step = ck["model"], ck["config"], int(ck["step"])
    if config["scene"] != args.scene:
        ap.error("Checkpoint belongs to another scene")
    inputs = config["inputs"]
    free_f, free_d = config["max_faces"]-len(model["faces"]), config["max_disks"]-len(model["owner"])
    print(f"{run.name} at step {step:,} | unused faces {free_f:,} | unused disks {free_d:,}")
    if config.get("repair_surfaces"):
        capacity(run, config, step)
        last = config["warmup"] + ((config["stop_refine"]-config["warmup"])//config["refine_every"])*config["refine_every"]
        if step >= last:
            print("Repair window already closed. Resuming this schedule cannot add faces.")
    else:
        print("This is a baseline run. Both trials simulate the repair mode.")
    dest = run / "diagnostics"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        data = DiskData(Path(ck["source"]), run.parent.parent, Path(tmp), "cuda:0",
                        inputs["max_side"], joint=Path(inputs["joint"]["path"]),
                        reuse_inputs=run/"inputs")
        if data.identity != inputs or not np.allclose(ck["center"], data.center, atol=1e-6, rtol=0):
            ap.error("Training camera, scan, plane or prior metadata changed since this snapshot.")
        inspect_view(data, model, step, run, args.view,
                     dest / f"table_view{args.view}_step{step}.jpg", args.faces, args.roi)


if __name__ == "__main__":
    main()
