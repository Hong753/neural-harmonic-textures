#!/usr/bin/env python3
"""Run a fresh NHT experiment from COLMAP for up to 30,000 updates."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("/data/colmap_scenes/orange4f")
DEFAULT_OUTPUT_ROOT = Path("/data/3dgs_outputs/orange4f/3dgs_finetuning")


def make_probe_config(defaults, variant, result, stop_step):
    """Pure configuration transformation, shared by execution and CPU checks."""
    cfg = dict(defaults)
    cfg["strategy"] = dict(defaults["strategy"])
    if not 0 < stop_step <= cfg["max_steps"]:
        raise ValueError("stop-step must be between 1 and max_steps inclusive")
    if cfg.get("ckpt") is not None or cfg.get("post_processing") is not None:
        raise ValueError("This probe requires fresh training without post-processing")
    if cfg.get("compression") is not None:
        raise ValueError("Compression is not supported in this probe")
    if variant == "no-opacity-reg":
        cfg["opacity_reg"] = 0.0
    elif variant != "baseline":
        raise ValueError(f"Unknown probe variant: {variant}")
    cfg.update(result_dir=str(result), disable_viewer=True, disable_video=True,
               save_ply=False, save_steps=sorted({min(600, stop_step),
                                                min(1500, stop_step), stop_step}),
               eval_steps=[stop_step])
    if stop_step == cfg["max_steps"]:
        cfg["eval_steps"] = [3000, 7000, 15000, stop_step]
        cfg["save_steps"] = list(cfg["eval_steps"])
    return cfg


def validate_scene_paths(scene):
    """Cheap structural check; the upstream parser validates the reconstruction."""
    if not (scene / "images").is_dir():
        raise FileNotFoundError(f"Scene images directory is missing: {scene / 'images'}")
    model = scene / "sparse" / "0"
    if not model.exists():
        model = scene / "sparse"
    for suffix in ("bin", "txt"):
        if all((model / f"{name}.{suffix}").is_file()
               for name in ("cameras", "images", "points3D")):
            return model
    raise FileNotFoundError(
        f"COLMAP model missing under {scene / 'sparse'}: expected cameras, images, "
        "and points3D files (.bin or .txt) in sparse/0 or sparse/. "
        "Check the raw scene path and data mount."
    )


def prepare_dataset(source, cache, factor):
    validate_scene_paths(source)
    if factor == 1:
        return source
    if factor < 1:
        raise ValueError("data-factor must be positive")
    print(f"Raw input: {source}\nPreparing/validating factor-{factor} image cache: {cache}",
          flush=True)
    # Separate process: avoid mixing Pillow's threaded JPEG processing with
    # loaded native training/COLMAP modules in the parent process.
    subprocess.run([
        sys.executable, str(ROOT / "scripts" / "prepare_local_images.py"),
        "--source", str(source), "--output", str(cache), "--factor", str(factor),
    ], check=True)
    validate_scene_paths(cache)
    return cache


def health_report(splats, threshold):
    import torch

    with torch.no_grad():
        opacity = splats["opacities"].sigmoid()
        active = opacity > threshold
        return {
            "num_GS": opacity.numel(),
            "opacity_nonfinite": int((~torch.isfinite(opacity)).sum()),
            "opacity_gt_mcmc_threshold": int(active.sum()),
            "opacity_gt_0.05": int((opacity > .05).sum()),
            "opacity_below_raster_cutoff": int((opacity < 1 / 255).sum()),
        }


def select_training_indices(total, requested):
    """Select across the original filename-ordered train split, without RNG."""
    import numpy as np

    if total < 1 or requested < 0:
        raise ValueError("Training set must be nonempty and requested count nonnegative")
    if requested == 0 or requested >= total:
        return list(range(total))
    return np.linspace(0, total - 1, requested, dtype=int).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant", choices=("baseline", "no-opacity-reg"))
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--data-cache", type=Path)
    ap.add_argument("--data-factor", type=int, default=2)
    ap.add_argument("--cap-max", type=int, default=4_000_000)
    ap.add_argument("--result-dir", type=Path)
    ap.add_argument("--stop-step", type=int, default=3000)
    ap.add_argument("--eval-views", type=int, default=16)
    ap.add_argument("--train-views", type=int, default=0,
                    help="Evenly spaced original train views; 0 keeps all views")
    args = ap.parse_args()
    if args.eval_views < 1:
        ap.error("eval-views must be positive")
    if args.train_views < 0:
        ap.error("train-views must be nonnegative")
    if args.data_factor < 1 or args.cap_max < 4:
        ap.error("data-factor must be positive and cap-max at least 4")
    if not 0 < args.stop_step <= 30_000:
        ap.error("stop-step must be between 1 and 30000 inclusive")
    source = args.source.expanduser().resolve()
    cache = (args.data_cache or Path("/data/nht_cache") / source.name /
             f"factor{args.data_factor}").expanduser().resolve()
    subset_suffix = f"_views{args.train_views}" if args.train_views else ""
    result = (args.result_dir or DEFAULT_OUTPUT_ROOT /
              f"nht_fused48_{args.cap_max}_factor{args.data_factor}_probe_"
              f"{args.variant}_{args.stop_step}{subset_suffix}").expanduser().resolve()
    if result.exists():
        raise FileExistsError(f"Output exists; choose a fresh --result-dir: {result}")
    # Recover/create derived inputs from the explicit raw scene before any
    # GPU setup or creation of the run output directory.
    dataset = prepare_dataset(source, cache, args.data_factor)

    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "gsplat" / "examples"))
    from simple_trainer_nht import Config, Runner
    from gsplat.strategy import MCMCStrategy

    defaults = Config(
        data_dir=str(dataset), data_factor=args.data_factor,
        native_images_factor=True, test_every=8, max_steps=30_000,
        strategy=MCMCStrategy(cap_max=args.cap_max, verbose=True),
        deferred_opt_feature_dim=48, color_refine_steps=3000,
        num_workers=2, load_exposure=False, disable_video=True,
    )
    values = make_probe_config(asdict(defaults), args.variant, result, args.stop_step)
    values["strategy"] = MCMCStrategy(**values["strategy"])
    cfg = Config(**values)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; activate the nht environment")
    full_schedule = args.stop_step == cfg.max_steps

    class ProbeComplete(Exception):
        pass

    class ProbeRunner(Runner):
        def eval(self, step, stage="val"):
            if not full_schedule:
                super().eval(step, stage)
                if step + 1 == args.stop_step:
                    raise ProbeComplete()
                return

            # Evaluator DataLoader iterator seeds otherwise advance the CPU
            # RNG used to shuffle the training views for the next epoch.
            with torch.random.fork_rng(devices=[]):
                try:
                    self.valset = seen_train_views
                    super().eval(step, stage="train_sample")
                    if step + 1 < cfg.max_steps:
                        self.valset = fixed_valset
                        super().eval(step, stage="val_subset")
                    else:
                        self.valset = original_valset
                        super().eval(step, stage="val")
                        # Upstream writes metrics in validation order. Report
                        # the matched subset directly from the full render.
                        path = Path(self.stats_dir) / f"val_step{step:04d}_per_image.json"
                        per_image = json.loads(path.read_text())
                        subset = {key: sum(items[i] for i in indices) / len(indices)
                                  for key, items in per_image.items()}
                        subset["num_views"] = len(indices)
                        path.with_name(f"val_subset_step{step:04d}.json").write_text(
                            json.dumps(subset, indent=2) + "\n")
                        print(f"Held-out subset ({len(indices)} views), "
                              f"PSNR {subset['psnr']:.3f} dB", flush=True)
                finally:
                    self.valset = fixed_valset

    print(f"Probe {args.variant}: {args.stop_step} updates of the original "
          f"{cfg.max_steps}-step schedule; opacity_reg={cfg.opacity_reg}", flush=True)
    print(f"Fresh initialization; outputs: {result}", flush=True)
    # Exclusive directory creation prevents an accidental rerun overwriting data.
    result.mkdir(parents=True, exist_ok=False)
    for filename, command in (
        ("source_commit.txt", ["git", "rev-parse", "HEAD"]),
        ("submodule_commits.txt", ["git", "submodule", "status", "--recursive"]),
        ("packages.txt", [sys.executable, "-m", "pip", "freeze"]),
    ):
        (result / filename).write_text(subprocess.check_output(command, cwd=ROOT, text=True))
    # The upstream Runner resets all RNGs to seed 42 before initializing.
    runner = ProbeRunner(0, 0, 1, cfg)
    # Select only after initialization: the initial 4M cloud, normalization,
    # shader, poses and held-out split are identical to the full-view run.
    original_trainset = runner.trainset
    train_indices = select_training_indices(len(original_trainset), args.train_views)
    selection_path = None
    if args.train_views:
        runner.trainset = torch.utils.data.Subset(original_trainset, train_indices)
        selection_path = result / "training_subset.json"
        selection_path.write_text(json.dumps({
            "method": "evenly_spaced_original_train_indices",
            "original_train_views": len(original_trainset),
            "requested_train_views": args.train_views,
            "selected_train_views": len(train_indices),
            "train_dataset_indices": train_indices,
            "parser_indices": [int(original_trainset.indices[i]) for i in train_indices],
            "image_names": [runner.parser.image_names[int(original_trainset.indices[i])]
                            for i in train_indices],
        }, indent=2) + "\n")
    print(f"Training views: {len(runner.trainset)}/{len(original_trainset)}; "
          f"{args.stop_step / len(runner.trainset):.2f} passes in this probe", flush=True)
    original_valset = runner.valset
    indices = np.linspace(0, len(original_valset) - 1,
                          min(args.eval_views, len(original_valset)), dtype=int).tolist()
    fixed_valset = torch.utils.data.Subset(original_valset, indices)
    runner.valset = fixed_valset
    metadata = {
        "source_scene": str(source), "dataset_view": str(dataset),
        "initialization": "fresh_sfm", "variant": args.variant,
        "stop_step": args.stop_step, "schedule_max_steps": cfg.max_steps,
        "opacity_reg": cfg.opacity_reg, "seed": 42,
        "train_views": len(runner.trainset), "evaluation_is_subset": not full_schedule,
        "original_train_views": len(original_trainset),
        "training_selection_file": str(selection_path) if selection_path else None,
        "passes_over_training_views": args.stop_step / len(runner.trainset),
        "validation_indices": indices,
        "validation_images": [runner.parser.image_names[int(original_valset.indices[i])]
                              for i in indices],
        "initial_health": health_report(runner.splats, cfg.strategy.min_opacity),
    }
    if full_schedule:
        seen_indices = select_training_indices(len(runner.trainset), args.eval_views)
        seen_train_views = torch.utils.data.Subset(runner.trainset, seen_indices)
        metadata.update(
            evaluation_steps=cfg.eval_steps,
            final_validation_views=len(original_valset),
            train_sample_images=[
                runner.parser.image_names[int(original_trainset.indices[train_indices[i]])]
                for i in seen_indices
            ],
        )
    meta_path = result / "probe.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Initial health:", json.dumps(metadata["initial_health"]), flush=True)
    try:
        runner.train()
    except ProbeComplete:
        pass
    else:
        if not full_schedule:
            raise RuntimeError("Probe stop was not reached; inspect evaluation settings")
    finally:
        runner.writer.close()
    metadata["final_health"] = health_report(runner.splats, cfg.strategy.min_opacity)
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Final health:", json.dumps(metadata["final_health"]), flush=True)
    print(f"Finished {args.stop_step} updates. Results: {result}", flush=True)


if __name__ == "__main__":
    main()
