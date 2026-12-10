#!/usr/bin/env python3
"""Run a bounded opacity ablation using the saved run's original schedule.

The upstream training loop and MCMC implementation are unchanged. A subclass
stops after its scheduled evaluation at --stop-step, leaving max_steps (and
all learning-rate/refinement schedules) at the saved value, usually 30000.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from diagnose_local_run import DEFAULT_RUN, ROOT, load_config


def make_probe_config(saved, variant, result, stop_step):
    """Pure configuration transformation, shared by execution and CPU checks."""
    cfg = dict(saved)
    cfg["strategy"] = dict(saved["strategy"])
    if not 0 < stop_step < cfg["max_steps"]:
        raise ValueError("stop-step must be positive and below the original max_steps")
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
    return cfg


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
    ap.add_argument("--reference-run", type=Path, default=DEFAULT_RUN)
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
    reference = args.reference_run.resolve()
    subset_suffix = f"_views{args.train_views}" if args.train_views else ""
    result = args.result_dir or reference.with_name(
        reference.name + f"_probe_{args.variant}_{args.stop_step}" + subset_suffix)
    result = result.resolve()
    if result.exists():
        raise FileExistsError(f"Output exists; choose a fresh --result-dir: {result}")
    saved = load_config(reference / "cfg.yml")
    values = make_probe_config(saved, args.variant, result, args.stop_step)

    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "gsplat" / "examples"))
    from simple_trainer_nht import Config, Runner
    from gsplat.strategy import MCMCStrategy

    values["strategy"] = MCMCStrategy(**values["strategy"])
    cfg = Config(**values)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; activate the nht environment")

    class ProbeComplete(Exception):
        pass

    class ProbeRunner(Runner):
        def eval(self, step, stage="val"):
            super().eval(step, stage)
            if step + 1 == args.stop_step:
                raise ProbeComplete()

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
    runner.valset = torch.utils.data.Subset(original_valset, indices)
    metadata = {
        "reference_run": str(reference), "variant": args.variant,
        "stop_step": args.stop_step, "schedule_max_steps": cfg.max_steps,
        "opacity_reg": cfg.opacity_reg, "seed": 42,
        "train_views": len(runner.trainset), "evaluation_is_subset": True,
        "original_train_views": len(original_trainset),
        "training_selection_file": str(selection_path) if selection_path else None,
        "passes_over_training_views": args.stop_step / len(runner.trainset),
        "validation_indices": indices,
        "validation_images": [runner.parser.image_names[int(original_valset.indices[i])]
                              for i in indices],
        "initial_health": health_report(runner.splats, cfg.strategy.min_opacity),
    }
    meta_path = result / "probe.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Initial health:", json.dumps(metadata["initial_health"]), flush=True)
    try:
        runner.train()
    except ProbeComplete:
        metadata["final_health"] = health_report(runner.splats, cfg.strategy.min_opacity)
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
        print("Final health:", json.dumps(metadata["final_health"]), flush=True)
        print(f"Probe stopped as planned at {args.stop_step} updates. "
              f"Metrics use the same {len(indices)} validation views in both variants.", flush=True)
    else:
        raise RuntimeError("Probe stop was not reached; inspect evaluation settings")
    finally:
        runner.writer.close()


if __name__ == "__main__":
    main()
