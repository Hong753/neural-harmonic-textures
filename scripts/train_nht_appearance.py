"""Train only NHT features and decoder on photos, keeping every source Gaussian fixed."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from nht_appearance import Appearance, FROZEN, SHADER, check_fused, create_shader, dc_features, psnr
from nht_disk_losses import ssim
from nht_live_alignment import align_cameras
from nht_live_ply import is_gaussian_ply, load_ply
from nht_sh_control import render_sh
from nht_trajectory_dataset import RecordedCameras, _cameras, _registered_images, transform_cameras
from prepare_nht_plane_evidence import write_atomic


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", nargs="?", default="orange_office", choices=("orange_office", "orange4f"))
    p.add_argument("--source", type=Path, help="COLMAP scene containing images/ and sparse/")
    p.add_argument("--output", type=Path, help="Separate run directory outside the capture")
    model = p.add_mutually_exclusive_group()
    model.add_argument("--iteration", type=int, help="Require this iteration instead of the latest complete PLY")
    model.add_argument("--ply", type=Path, help="Exact binary Graphdeco point_cloud.ply")
    p.add_argument("--colmap-frame", action="store_true", help="Use raw COLMAP poses even if cameras.json exists")
    p.add_argument("--steps", type=int, default=5000, help="Use 0 to export and score only the DC initialization")
    p.add_argument("--eval-views", type=int, default=16, help="Use 0 for every eighth registered photo")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Continue the same run from the last Adam snapshot")
    p.add_argument("--check", action="store_true", help="Inspect PLY header, alignment and split without CUDA or writes")
    a = p.parse_args(argv)
    a.source = (a.source or Path("/data/colmap_scenes") / a.scene).expanduser().resolve()
    a.output = (a.output or Path("/data/3dgs_outputs") / a.scene / "nht/appearance_3dgs").expanduser().resolve()
    if min(a.steps, a.eval_views, a.workers, a.seed) < 0 or (a.iteration is not None and a.iteration < 0):
        p.error("Expected nonnegative steps, iteration, views, workers and seed")
    if a.output.is_relative_to(a.source) or a.source.is_relative_to(a.output):
        p.error("Keep the output separate from the COLMAP capture")
    return a


def choose_ply(a):
    base = a.source / "point_cloud"
    if a.ply is not None:
        path = a.ply.expanduser().absolute()
    elif a.iteration is not None:
        path = base / f"iteration_{a.iteration}/point_cloud.ply"
    elif a.resume:
        path = Path(json.loads((a.output / "probe.json").read_text())["input_ply"])
    else:
        numbered = [(int(m[1]), d) for d in base.glob("iteration_*")
                    if (m := re.fullmatch(r"iteration_(\d+)", d.name))]
        for _, folder in sorted(numbered, reverse=True):
            path = folder / "point_cloud.ply"
            if is_gaussian_ply(path):
                return path
            print(f"Skipping incomplete or incompatible Gaussian PLY at {path}")
        path = base / "point_cloud.ply"
        if not path.exists():
            raise FileNotFoundError(f"No complete binary Graphdeco PLY under {base}/iteration_*/point_cloud.ply")
    if not is_gaussian_ply(path):
        raise ValueError(f"Missing, truncated or incompatible binary Graphdeco PLY: {path}")
    return path


class Photos:
    """Use native registered pinhole images. No scan, point tracks or prior maps needed."""

    def __init__(self, a, ply):
        sparse = a.source / "sparse"
        if (sparse / "0").is_dir():
            sparse /= "0"
        cameras = _cameras(sparse / "cameras.bin")
        rows = _registered_images(sparse / "images.bin")
        names, ids, w2cs = zip(*rows)
        if len(set(names)) != len(names) or any(not n or Path(n).is_absolute() or ".." in Path(n).parts for n in names):
            raise ValueError("Expected unique relative COLMAP image names")
        ks, sizes = zip(*(cameras[cid] for cid in ids))
        paths = [a.source / "images" / name for name in names]
        self.cams = RecordedCameras(list(names), np.linalg.inv(np.stack(w2cs)), np.stack(ks),
                                    np.asarray(sizes), paths, np.asarray(ids))
        self.train = [i for i in range(len(names)) if i % 8]
        if not self.train:
            raise ValueError("No training photos after the one-in-eight validation split")
        self.val = list(range(0, len(names), 8))
        count = min(a.eval_views or len(self.val), len(self.val))
        self.eval = [self.val[i] for i in np.linspace(0, len(self.val)-1, count, dtype=int)]
        root = ply.parent
        if root.name.startswith("iteration_"):
            root = root.parent
        if root.name == "point_cloud":
            root = root.parent
        meta = root / "cameras.json"
        self.transform = np.eye(4)
        if meta.is_file() and not a.colmap_frame:
            self.transform = align_cameras(self.cams, meta)
            self.cams.camtoworlds = transform_cameras(self.transform, self.cams.camtoworlds)
            print(f"Aligned COLMAP poses to {meta}")
        else:
            print("Using the original COLMAP frame for the PLY (no camera alignment applied)")
        cfg = root / "cfg_args"
        self.aa = cfg.is_file() and "antialiasing=True" in cfg.read_text()
        self.ply_stat = ply.stat()
        fingerprint = hashlib.sha256()
        for path in (sparse / "cameras.bin", sparse / "images.bin", ply, *paths):
            stat = path.stat()
            fingerprint.update(f"{path}\0{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        self.signature = fingerprint.hexdigest()
        self[0]  # Check native size and RGB decoding before allocating any GPU buffers.

    def __getitem__(self, i):
        with Image.open(self.cams.paths[i]) as img:
            if img.size != tuple(self.cams.sizes[i]):
                raise ValueError(f"COLMAP dimensions disagree with {self.cams.paths[i]}")
            rgb = torch.from_numpy(np.array(img.convert("RGB"), copy=True))
        return (torch.from_numpy(self.cams.camtoworlds[i]).float(),
                torch.from_numpy(self.cams.Ks[i]).float(), rgb)

    def manifest(self, a, ply):
        return dict(variant="appearance_3dgs_v1", input_ply=str(ply), source_scene=str(a.source),
                    dataset_view=str(a.source), input_signature=self.signature, shader=SHADER,
                    # Standard viewer field for the camera transform. No LiDAR is loaded.
                    lidar=dict(colmap_to_training=self.transform.tolist()),
                    train_views=len(self.train), steps=a.steps, seed=a.seed, frozen=list(FROZEN),
                    baseline_antialiasing=self.aa, initialization="sh_dc",
                    validation_all_images=[self.cams.names[i] for i in self.val],
                    validation_images=[self.cams.names[i] for i in self.eval])


def order(train, seed, start, steps):
    """Shuffled passes without replacement. Resume at the same view within a pass."""
    n = len(train)
    result = []
    for epoch in range(start // n, (steps + n - 1) // n):
        indices = np.random.default_rng(seed + epoch).permutation(train)
        result.extend(indices[max(start - epoch*n, 0):steps - epoch*n].tolist())
    return result


def frame(batch, device):
    pose, K, rgb = (t.to(device, non_blocking=True) for t in batch)
    return pose, K, rgb.float().div_(255.)


def write_json(path, value):
    write_atomic(path, lambda f: f.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode()))


@torch.no_grad()
def evaluate(run, photos, model, updates, source=None):
    """Use identical photos, rays and RGB metrics for the SH controls and NHT."""
    device = model.features.device
    label = f"nht_{updates:05d}"
    report = {}
    for pos, i in enumerate(tqdm(photos.eval, desc=f"Validation {updates:,}", leave=False)):
        pose, K, target = frame(photos[i], device)
        h, w = target.shape[:2]
        outputs = {}
        if source is not None:
            coeffs, degree = source
            for name, gut in (("3dgs_sh", False), ("3dgut_sh", True)):
                settings = dict(active_degree=degree, near_plane=.01, far_plane=1.e10, tile_size=16,
                                rasterize_mode="antialiased" if photos.aa and not gut else "classic",
                                with_ut=gut, with_eval3d=gut)
                # Use identical normalized orientations on both rasterization paths.
                splats = {**model.raw, "quats": model.geometry["quats"]}
                image, alpha, _ = render_sh(splats, coeffs, pose[None], K[None], w, h, settings)
                outputs[name] = image[0], alpha[0]
        outputs[label] = model.render(pose, K, w, h, evaluation=True)
        save = pos in (0, len(photos.eval)//2, len(photos.eval)-1)
        if save:
            folder = run / "renders" / f"view_{i:05d}"
            folder.mkdir(parents=True, exist_ok=True)
            if source is not None:
                Image.fromarray((target*255).round().byte().cpu().numpy()).save(folder / "photo.png")
        for name, (rgb, alpha) in outputs.items():
            rgb = rgb.float().clamp(0, 1)
            row = dict(image=photos.cams.names[i], psnr=float(psnr(rgb, target)),
                       ssim=float(ssim(rgb, target)), alpha=float(alpha.float().mean()))
            report.setdefault(name, []).append(row)
            if save:
                Image.fromarray((rgb*255).round().byte().cpu().numpy()).save(folder / f"{name}.png")
    path = run / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    for name, rows in report.items():
        avg = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "alpha")}
        if not np.isfinite(list(avg.values())).all() or avg["alpha"] <= 0:
            raise ValueError(f"{name} rendered invalid or empty views. Check the PLY coordinate frame.")
        metrics[name] = {**avg, "views": rows}
        delta = avg["psnr"] - metrics["3dgs_sh"]["psnr"]
        tqdm.write(f"{name} | {len(rows)} validation views | PSNR {avg['psnr']:.3f} dB "
                   f"({delta:+.3f} vs 3DGS) | SSIM {avg['ssim']:.4f} | mean alpha {avg['alpha']:.3f}")
    write_json(path, metrics)


def save(run, model, updates, steps, signature):
    filename = f"ckpt_{updates-1}_rank0.pt" if updates else "initial.pt"
    target = run / "ckpts" / filename
    snapshot = model.checkpoint(updates)
    write_atomic(target, lambda f: torch.save(snapshot, f))
    del snapshot
    # Keep only one additional copy of full-precision trainable weights and
    # Adam moments. Native inference checkpoints stay small and viewer-compatible.
    if 0 < updates < steps:
        state = dict(updates=updates, signature=signature, features=model.features.detach(),
                     decoder=model.shader.state_dict(), ema=model.ema, optimizer=model.optimizer.state_dict())
        write_atomic(run / "resume.pt", lambda f: torch.save(state, f))
    tqdm.write(f"Saved {updates:,} updates to {target}")


def restore(path, signature, raw, shader):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if state["signature"] != signature:
        raise ValueError("The resume file was built from a different PLY or photo set")
    shader.load_state_dict(state["decoder"])
    model = Appearance(raw, state["features"].to(raw["means"].device, copy=True), shader)
    model.ema.copy_(state["ema"])
    model.optimizer.load_state_dict(state["optimizer"])
    return model, int(state["updates"])


def train(a, photos, ply, device):
    run = a.output
    manifest = photos.manifest(a, ply)
    probe = run / "probe.json"
    if a.resume:
        if json.loads(probe.read_text()) != manifest:
            raise ValueError("Resume needs the same input PLY, cameras, photos and training settings")
        if (run / "complete.json").is_file():
            print(f"Already completed. See {run / 'metrics.json'}")
            return
    elif any(run.iterdir()):
        raise FileExistsError(f"Preserving {run}. Use --resume or a new --output.")
    torch.manual_seed(a.seed)
    shader = create_shader(device)
    check_fused(shader, device)
    raw, coeffs, degree = load_ply(ply, device)
    stat = ply.stat()
    if (not os.path.samestat(photos.ply_stat, stat) or stat.st_mtime_ns != photos.ply_stat.st_mtime_ns
            or stat.st_size != photos.ply_stat.st_size):
        raise RuntimeError("Input model changed during setup")
    count = len(raw["means"])
    print(f"Loaded {count:,} fixed Gaussians at SH degree {degree}. Only the phases and MLP will update.")
    if not a.resume:
        write_json(probe, manifest)
    # JSON is a subset of YAML. These fields are read by the existing live preview.
    write_json(run / "cfg.yml", dict(data_dir=str(a.source), camera_model="pinhole", test_every=8,
               deferred_opt_feature_dim=48, deferred_opt_center_ray_encoding=False, nht_fused=True,
               with_ut=True, with_eval3d=True, tile_size=16, near_plane=.01, far_plane=1.e10,
               max_steps=a.steps, position_policy="fixed", data_factor=1))
    resume = run / "resume.pt"
    if a.resume and resume.is_file():
        model, start = restore(resume, photos.signature, raw, shader)
        print(f"Resuming after {start:,} updates")
    else:
        model = Appearance(raw, dc_features(coeffs[:, 0]), shader)
        start = 0
        evaluate(run, photos, model, 0, (coeffs, degree))
        save(run, model, 0, a.steps, photos.signature)
    del coeffs
    loader = torch.utils.data.DataLoader(
        photos, batch_size=None, sampler=order(photos.train, a.seed, start, a.steps),
        pin_memory=device.type == "cuda", num_workers=a.workers)
    milestones = {250, 1000, 3000, 5000, a.steps}
    with tqdm(total=a.steps, initial=start, desc="NHT appearance", unit="view") as bar:
        for step, batch in enumerate(loader, start):
            loss, score = model.update(*frame(batch, device), step, a.steps)
            updates = step + 1
            if updates % 10 == 0 or updates == 1:
                bar.set_postfix(loss=f"{loss:.4f}", train_psnr=f"{score:.2f}", refresh=False)
            bar.update()
            if updates in milestones:
                evaluate(run, photos, model, updates)
                save(run, model, updates, a.steps, photos.signature)
    write_json(run / "complete.json", dict(gaussians=count, updates=a.steps, input_ply=str(ply)))
    resume.unlink(missing_ok=True)
    print(f"Finished. Validation scores in {run / 'metrics.json'}")


def main(argv=None):
    a = arguments(argv)
    ply = choose_ply(a)
    print(f"3DGS input: {ply}\nOutput: {a.output}")
    photos = Photos(a, ply)
    print(f"{len(photos.train):,} train, {len(photos.eval):,}/{len(photos.val):,} validation photos. "
          "The original 3DGS training split is unknown.")
    if a.check:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Use nht-a100 with a visible CUDA GPU")
    a.output.mkdir(parents=True, exist_ok=True)
    fd = os.open(a.output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a, photos, ply, torch.device("cuda:0"))
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
