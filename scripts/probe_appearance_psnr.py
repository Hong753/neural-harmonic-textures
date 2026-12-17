"""Compare 3DGS, the finished appearance transfer and Continuous NHT on every training photo."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from tqdm import tqdm

from nht_compare import SCENES
from nht_live_models import LiveScene
from nht_trajectory_dataset import transform_cameras
from prepare_nht_plane_evidence import write_atomic
from render_appearance_comparison import labels, load_renderers, select_models


METHODS = ("3dgs", "nht_transfer", "nht_scratch")


def inputs(scene, scratch_run=None):
    """Use the final update in appearance_3dgs only. Never follow an active fine-tune."""
    marker = scene.reference / "complete.json"
    if not marker.is_file():
        raise ValueError(f"Expected a finished appearance run with {marker}")
    done = json.loads(marker.read_text())
    update = done["updates"]
    if (update <= 0 or update != scene.probe["steps"] or done["input_ply"] != scene.probe["input_ply"]):
        raise ValueError("The completion record does not match the fitted appearance run")
    models = select_models(scene, scratch_run, transfer_update=update)
    _, transfer, scratch = models
    if done["renderer"] != transfer.config.get("appearance_renderer", "native"):
        raise ValueError("Saved appearance renderer disagrees with the completion record")

    names = scene.cameras.names
    train = [i for i in range(len(names)) if i % 8]
    val = list(range(0, len(names), 8))
    if (not train or len(set(names)) != len(names) or len(train) != scene.probe["train_views"]
            or names[::8] != scene.probe["validation_all_images"]):
        raise ValueError("Capture differs from the saved appearance training split")
    meta = json.loads((scratch.run / "probe.json").read_text())
    if meta.get("stop_step", scratch.update) != scratch.update:
        raise ValueError(f"Continuous run has no final checkpoint at {scratch.run}. Use --scratch-run.")
    if meta.get("training_selection_file") or meta.get("original_train_views", len(train)) != len(train):
        raise ValueError("Expected a Continuous run on the full training split")
    # Early Continuous runs only saved samples from the two splits. Reuse the
    # same filename and sample-index checks as the Continuous weights importer.
    from omega_transfer import _check_split
    _check_split(meta, SimpleNamespace(names=names, train=train, val=val))
    return models, train


def score(cameras, train, models, renderers):
    """Measure all three predictions against one decode of each native RGB photo."""
    import torch
    from nht_appearance import psnr

    poses = [transform_cameras(m.transform, cameras.camtoworlds) for m in models]
    scores = np.empty((len(train), len(METHODS)), dtype=np.float64)
    with torch.no_grad(), tqdm(train, desc="Train PSNR", unit="photo") as bar:
        for row, i in enumerate(bar):
            name = cameras.names[i]
            w, h = map(int, cameras.sizes[i])
            with Image.open(cameras.paths[i]) as photo:
                if photo.size != (w, h):
                    raise ValueError(f"{name} disagrees with the native camera size {w} x {h}")
                pixels = np.array(photo.convert("RGB"), copy=True)
            target = torch.from_numpy(pixels).to(renderers[0].device, dtype=torch.float32).div_(255.)
            values = []
            for method, renderer, track in zip(METHODS, renderers, poses, strict=True):
                rgb, alpha = renderer.render_float(track[i], cameras.Ks[i], w, h)
                if rgb.shape != target.shape or alpha.shape != (h, w):
                    raise ValueError(f"{method} | {name} | unexpected RGB or alpha dimensions")
                # Check before clamping to avoid turning invalid pixels into a plausible score.
                valid = torch.isfinite(rgb).all() & torch.isfinite(alpha).all() & (alpha.mean() > 0)
                db = psnr(rgb.float().clamp(0, 1), target)
                values.append(torch.where(valid, db, torch.nan))
            scores[row] = torch.stack(values).cpu().numpy()
            for method, value in zip(METHODS, scores[row], strict=True):
                if not np.isfinite(value):
                    raise FloatingPointError(f"{method} | {name} | empty or nonfinite render")
            if row == 0 or (row + 1) % 25 == 0:
                bar.set_postfix({k: f"{v:.3f}" for k, v in zip(METHODS, scores[:row+1].mean(0))}, refresh=False)
    return scores


def report(out, cameras, train, models, scores):
    """Average dB across images, using exactly the same denominator for each model."""
    if scores.shape != (len(train), len(METHODS)) or not len(train) or not np.isfinite(scores).all():
        raise ValueError("Cannot report incomplete training scores")
    info = dict(split="NHT train", views=len(train), excluded_validation=len(cameras.names)-len(train),
                original_3dgs_training_split="unknown", metric="mean per-image RGB PSNR in dB at native resolution",
                models={})
    for j, (key, label, model) in enumerate(zip(METHODS, labels(models), models, strict=True)):
        delta = scores[:, j] - scores[:, 0]
        info["models"][key] = dict(label=label, path=str(model.path), update=model.update,
                                   psnr_db=float(scores[:, j].mean()), delta_vs_3dgs_db=float(delta.mean()),
                                   views_above_3dgs=int((delta > 0).sum()))
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow(["image", *(f"{key}_psnr_db" for key in METHODS),
                     "transfer_minus_3dgs_db", "scratch_minus_3dgs_db"])
    for i, row in zip(train, scores, strict=True):
        writer.writerow([cameras.names[i], *row, *(row[1:] - row[0])])
    write_atomic(out / "per_view.csv", lambda f: f.write(data.getvalue().encode()))
    write_atomic(out / "summary.json", lambda f: f.write((json.dumps(info, indent=2, allow_nan=False) + "\n").encode()))
    print(f"Mean PSNR over {len(train):,} NHT training photos")
    for row in info["models"].values():
        print(f"{row['label']:<40} {row['psnr_db']:.3f} dB  ({row['delta_vs_3dgs_db']:+.3f} vs 3DGS)")
    print(f"Saved summary.json and per_view.csv in {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES, nargs="?", default="orange_office")
    parser.add_argument("--gpu", type=int, help="Physical GPU index. Otherwise honor CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    parser.add_argument("--source", type=Path, help="Override the COLMAP source directory")
    parser.add_argument("--scratch-run", type=Path, help="Independent Continuous run directory")
    parser.add_argument("--check", action="store_true", help="Verify selection without GPU rendering or writes")
    a = parser.parse_args(argv)
    if a.gpu is not None:
        if a.gpu < 0:
            parser.error("Expected a nonnegative GPU index")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    scene = LiveScene(a.scene, a.root.expanduser().resolve(), a.source, appearance=True)
    models, train = inputs(scene, a.scratch_run)
    tag = hashlib.sha256("".join(m.key for m in models).encode()).hexdigest()[:10]
    out = scene.parent / "nht/comparisons/train_psnr" / (
        f"gs{models[0].update}_transfer{models[1].update}_scratch{models[2].update}_{tag}")
    for label, model in zip(labels(models), models, strict=True):
        print(f"{label}  ->  {model.path}")
    print(f"All {len(train):,} NHT training photos. Excluding {scene.count-len(train):,} validation photos.")
    print("The original 3DGS training split is unknown.")
    print(f"Output: {out}", flush=True)
    if not a.check:
        scores = score(scene.cameras, train, models, load_renderers(models))
        report(out, scene.cameras, train, models, scores)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, FloatingPointError, KeyError) as exc:
        raise SystemExit(f"PSNR probe stopped: {exc}") from exc
