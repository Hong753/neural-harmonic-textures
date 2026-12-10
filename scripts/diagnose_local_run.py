#!/usr/bin/env python3
"""Inspect a completed NHT run without training or altering its checkpoints.

Default: CPU checkpoint/log report. --render also compares the saved model's
fused and unfused CUDA paths on a few train/validation views. The latter loads
the original COLMAP parser to reproduce exactly the training normalization,
but does not initialize a new Gaussian cloud or allocate optimizer states.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = Path("/data/3dgs_outputs/orange4f/3dgs_finetuning/"
                   "nht_fused48_4000000_factor2_train")


def load_config(path):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    # yaml.dump(vars(Config)) emits this one Python-object tag. Decode only
    # its mapping; never instantiate a Python object from the saved YAML.
    Loader.add_constructor(
        "tag:yaml.org,2002:python/object:gsplat.strategy.mcmc.MCMCStrategy",
        lambda loader, node: loader.construct_mapping(node, deep=True),
    )
    Loader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda loader, node: tuple(loader.construct_sequence(node, deep=True)),
    )
    return yaml.load(path.read_text(), Loader=Loader)


def read_history(run):
    text = (run / "training.log").read_text(errors="replace")
    events = [(int(step), int(count)) for step, count in
              re.findall(r"Step (\d+): Relocated (\d+) GSs\.", text)]
    history = {
        "first_relocations": events[:10],
        "last_relocations": events[-5:],
        "scene_scale": re.findall(r"Scene scale:\s*([^\r\n]+)", text),
        "validation": [],
    }
    for path in sorted((run / "stats").glob("val_step*.json")):
        if "per_image" not in path.name:
            history["validation"].append({"file": path.name,
                                           "metrics": json.loads(path.read_text())})
    return history


def quantiles(tensor):
    import torch

    # Bounded deterministic sample avoids sorting all 192M feature scalars.
    flat = tensor.detach().reshape(-1)
    flat = flat[::max(1, math.ceil(flat.numel() / 100_000))].float()
    finite = flat[torch.isfinite(flat)]
    if not finite.numel():
        return {"sample_finite": 0, "sample_total": flat.numel()}
    return {
        "sample_finite": finite.numel(), "sample_total": flat.numel(),
        "p0_p1_p50_p99_p100": torch.quantile(
            finite, torch.tensor([0., .01, .5, .99, 1.])).tolist(),
    }


def checkpoint_report(path, threshold):
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    splats = ckpt["splats"]
    opacity = splats["opacities"].float().sigmoid().reshape(-1)
    count = opacity.numel()
    finite = torch.isfinite(opacity)
    dead = int((opacity <= threshold).sum())
    report = {
        "file": path.name, "step": ckpt["step"], "num_GS": count,
        "opacity_threshold": threshold, "opacity_at_or_below_threshold": dead,
        "dead_fraction": dead / count, "opacity_nonfinite": int((~finite).sum()),
        "opacity_gt_0.05": int((opacity > .05).sum()),
        "opacity_gt_0.5": int((opacity > .5).sum()),
        "opacity": quantiles(opacity),
        "scale_exp": quantiles(splats["scales"].float().exp()),
        "feature_values": quantiles(splats["features"]),
        "mean_xyz": {axis: quantiles(splats["means"][:, i])
                     for i, axis in enumerate("xyz")},
        "shader_config": ckpt.get("deferred_module_config"),
        "has_ema": "deferred_ema" in ckpt,
    }
    print(f"{path.name}: {count:,} GS; opacity <= {threshold}: "
          f"{dead:,} ({dead/count:.2%}); opacity > .05: "
          f"{report['opacity_gt_0.05']:,}", flush=True)
    del ckpt, splats, opacity
    gc.collect()
    return report


def render_probe(path, cfg, output, views):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from gsplat.nht import (NHTParams, NHTInferenceConfig,
                            NHTInferenceRenderer, nht_fused_render)
    from gsplat.nht.deferred_shader import DeferredShaderModule
    from gsplat.rendering import rasterization

    sys.path.insert(0, str(ROOT / "gsplat" / "examples"))
    from datasets.colmap import Dataset, Parser

    if cfg.get("pose_opt") or cfg.get("post_processing") is not None:
        raise ValueError("Probe currently requires fixed poses and no post-processing.")
    if cfg.get("camera_model", "pinhole") != "pinhole":
        raise ValueError("Probe requires pinhole cameras.")
    if not torch.cuda.is_available():
        raise RuntimeError("--render requires CUDA in the nht environment.")
    print("Loading the original COLMAP normalization (CPU; no KNN/init)...", flush=True)
    parser = Parser(data_dir=cfg["data_dir"], factor=cfg["data_factor"],
                    normalize=cfg["normalize_world_space"],
                    test_every=cfg["test_every"], load_exposure=False,
                    native_images_factor=cfg.get("native_images_factor", True))
    # Dataset needs cameras/images, but this probe does not need SfM points.
    parser.points = parser.points_rgb = parser.points_err = None
    parser.point_indices = {}
    gc.collect()
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    splats = {k: v.to("cuda") for k, v in ckpt["splats"].items()}
    shader = DeferredShaderModule(**ckpt["deferred_module_config"]).cuda().eval()
    raw = ckpt["deferred_module"]
    shader.load_state_dict(raw)
    # Exactly the saved EMA application used by the trainer/viewer.
    ema = ckpt.get("deferred_ema", {})
    with torch.no_grad():
        for name, param in shader.named_parameters():
            if name in ema:
                param.copy_(ema[name])
    tile = cfg.get("tile_size", 16)
    near, far = cfg.get("near_plane", .01), cfg.get("far_plane", 1e10)
    center = shader.center_ray_encoding
    renderer = NHTInferenceRenderer(shader, NHTInferenceConfig(
        tile_size=tile, near_plane=near, far_plane=far, center_ray_mode=center))
    records = []

    def psnr(pred, target):
        mse = (pred.clamp(0, 1) - target).square().mean().item()
        return -10 * math.log10(max(mse, 1e-20))

    with torch.no_grad():
        for split in ("train", "val"):
            dataset = Dataset(parser, split=split)
            indices = np.linspace(0, len(dataset) - 1, min(views, len(dataset)), dtype=int)
            for idx in indices:
                data = dataset[int(idx)]
                target = data["image"].cuda().float() / 255
                height, width = target.shape[:2]
                view = torch.linalg.inv(data["camtoworld"].cuda())
                K = data["K"].cuda()
                common = dict(means=splats["means"],
                              quats=F.normalize(splats["quats"], dim=-1),
                              scales=splats["scales"].exp(),
                              opacities=splats["opacities"].sigmoid())
                print(f"Rendering {split} index {idx}, {width}x{height}...", flush=True)
                fused, alpha, _ = renderer.render(splats, view, K, width, height)
                fused, alpha = fused[0], alpha[0, ..., 0]
                # The same forward entry used during training (no backward here).
                train_rgb, _ = nht_fused_render(
                    **common, features=splats["features"], mlp_params=shader.backbone.params,
                    viewmat=view, K=K, width=width, height=height, tile_size=tile,
                    ray_dir_scale=shader.ray_dir_scale, center_ray_mode=center,
                    mlp_hidden_dim=shader.mlp_hidden_dim,
                    mlp_num_layers=shader.mlp_num_layers, near_plane=near, far_plane=far)
                features, alpha_unfused, _ = rasterization(
                    **common, colors=splats["features"], viewmats=view[None], Ks=K[None],
                    width=width, height=height, tile_size=tile, near_plane=near,
                    far_plane=far, packed=False, with_ut=True, with_eval3d=True,
                    sh_degree=None, nht_params=NHTParams(
                        center_ray_mode=center, ray_dir_scale=shader.ray_dir_scale))
                unfused, _ = shader(features)
                unfused = unfused[0]
                del features
                name = parser.image_names[int(dataset.indices[int(idx)])]
                record = {
                    "split": split, "index": int(idx), "image": name,
                    "psnr_fused_ema": psnr(fused, target),
                    "psnr_unfused_ema": psnr(unfused, target),
                    "fused_unfused_rgb_mae": (fused-unfused).abs().mean().item(),
                    "fused_unfused_rgb_max": (fused-unfused).abs().max().item(),
                    "train_infer_rgb_max": (fused-train_rgb).abs().max().item(),
                    "alpha_mean": alpha.mean().item(),
                    "alpha_fraction_gt_0.5": (alpha > .5).float().mean().item(),
                    "alpha_max_path_difference": (alpha-alpha_unfused[0, ..., 0]).abs().max().item(),
                }
                # Also test raw decoder weights, retaining identical scene parameters.
                saved = {n: p.detach().clone() for n, p in shader.named_parameters()}
                shader.load_state_dict(raw)
                raw_rgb, _, _ = renderer.render(splats, view, K, width, height)
                record["psnr_fused_raw"] = psnr(raw_rgb[0], target)
                for n, p in shader.named_parameters():
                    p.copy_(saved[n])
                # Left to right: GT, fused EMA, unfused EMA, alpha (gray).
                panels = [target, fused, unfused, alpha[..., None].expand(-1, -1, 3)]
                canvas = torch.cat(panels, dim=1).clamp(0, 1).cpu().numpy()
                image_path = output / f"{split}_{int(idx):04d}.png"
                Image.fromarray((canvas * 255).round().astype(np.uint8)).save(image_path)
                record["comparison_image"] = str(image_path)
                print(json.dumps(record), flush=True)
                records.append(record)
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--views", type=int, default=2, help="Views per split for --render")
    args = ap.parse_args()
    if args.views < 1:
        ap.error("--views must be positive")
    run = args.run.resolve()
    cfg = load_config(run / "cfg.yml")
    history = read_history(run)
    selected = {k: cfg.get(k) for k in (
        "data_dir", "data_factor", "native_images_factor", "test_every", "max_steps",
        "init_opa", "init_scale", "opacity_reg", "scale_reg", "opacities_lr",
        "means_lr", "nht_fused", "deferred_opt_feature_dim", "normalize_world_space",
        "ssim_lambda", "strategy")}
    print("Configuration:", json.dumps(selected, indent=2), flush=True)
    print("Training history:", json.dumps(history, indent=2), flush=True)
    paths = sorted((run / "ckpts").glob("ckpt_*_rank0.pt"),
                   key=lambda p: int(p.name.split("_")[1]))
    if not paths:
        raise FileNotFoundError(f"No rank0 checkpoints under {run / 'ckpts'}")
    threshold = cfg.get("strategy", {}).get("min_opacity", .005)
    reports = [checkpoint_report(path, threshold) for path in paths]
    output = run / ("diagnostics_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    output.mkdir()
    report = {"run": str(run), "configuration": selected, "history": history,
              "checkpoints": reports}
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"CPU report saved: {report_path}", flush=True)
    if args.render:
        report["render_probe"] = render_probe(paths[-1], cfg, output, args.views)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report and comparison images: {output}", flush=True)


if __name__ == "__main__":
    main()
