#!/usr/bin/env python3
"""Run a fresh NHT probe or full training schedule from COLMAP."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("/data/colmap_scenes/orange4f")
DEFAULT_OUTPUT_ROOT = Path("/data/3dgs_outputs/orange4f/3dgs_finetuning")


def profile_rates(cfg, profile):
    if profile == "large50":
        cfg.means_lr /= 50
    elif profile == "large100":
        cfg.means_lr /= 100
        cfg.scales_lr = 0.001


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
        eval_steps = [3000, 7000, 15000]
        save_steps = eval_steps
        if stop_step > 30_000:
            eval_steps = [1000, 3000, 7000, 15000, 30000, 60000, 90000]
            save_steps = [7000, 30000, 60000]
        cfg["eval_steps"] = [n for n in eval_steps if n < stop_step] + [stop_step]
        cfg["save_steps"] = [n for n in save_steps if n < stop_step] + [stop_step]
    return cfg


def validate_scene_paths(scene):
    """Return the native points file in a complete COLMAP model."""
    if not (scene / "images").is_dir():
        raise FileNotFoundError(f"Scene images directory is missing: {scene / 'images'}")
    model = scene / "sparse" / "0"
    if not model.exists():
        model = scene / "sparse"
    for suffix in ("bin", "txt"):
        if all((model / f"{name}.{suffix}").is_file()
               for name in ("cameras", "images", "points3D")):
            return model / f"points3D.{suffix}"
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
    ap.add_argument("--sh-control", choices=("3dgs", "3dgut"),
                    help="Use spherical-harmonic color with the native Continuous LiDAR schedule")
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--data-cache", type=Path)
    ap.add_argument("--data-factor", type=int, default=2)
    capacity = ap.add_mutually_exclusive_group()
    capacity.add_argument("--cap-max", type=int, default=4_000_000)
    capacity.add_argument("--uncapped", action="store_true",
                          help="Initialize all native LiDAR points and impose no population ceiling")
    ap.add_argument("--init-cap", type=int, help="Maximum initial points; default is cap-max")
    cloud_source = ap.add_mutually_exclusive_group()
    cloud_source.add_argument("--lidar-ply", type=Path,
                              help="Raw point PLY aligned to the original COLMAP world frame")
    cloud_source.add_argument("--colmap-lidar", action="store_true",
                              help="Use the native COLMAP points3D table as the LiDAR cloud")
    ap.add_argument("--position-policy", default="free",
                    choices=("free", "fixed", "warmup", "fixed-split", "warmup-split"))
    ap.add_argument("--max-steps", type=int, default=30_000,
                    help="Training budget used by the LR schedulers")
    ap.add_argument("--warmup-steps", type=int, default=7000)
    ap.add_argument("--ramp-steps", type=int, default=2000)
    ap.add_argument("--color-refine-steps", type=int, default=3000)
    ap.add_argument("--refine-every", type=int, default=100)
    ap.add_argument("--refine-stop", type=int,
                    help="Exclusive global stop for densification and MCMC noise")
    ap.add_argument("--feature-adam", choices=("gpu", "host"), default="gpu",
                    help="Device for Adam updates to the 48 per-point NHT features")
    ap.add_argument("--lidar-planes", action="store_true",
                    help="Fit planar LiDAR patches and use them in the continuous geometry policy")
    ap.add_argument("--plane-voxel-fraction", type=float, default=.006,
                    help="Plane-fit voxel width divided by the camera scene scale")
    ap.add_argument("--plane-tolerance-fraction", type=float, default=.0012,
                    help="Plane-fit distance tolerance divided by the camera scene scale")
    ap.add_argument("--plane-evidence", type=Path, action="append", default=[],
                    help="Optional train-view MoGe or plane-mask evidence directory (repeatable)")
    ap.add_argument("--discover-planes", action="store_true",
                    help="Discover new LiDAR planes using masks from multiple training cameras")
    ap.add_argument("--plane-prior-dir", type=Path,
                    help="Reuse a prior exported by nht_planar_precompute.py")
    ap.add_argument("--moge-supervision", action="store_true",
                    help="Apply direct LiDAR-calibrated MoGe-3 depth and surface-normal losses")
    ap.add_argument("--moge-cache", type=Path, help="Override the moge3 cache recorded in the fitted prior")
    ap.add_argument("--moge-every", type=int, default=8)
    ap.add_argument("--moge-max-side", type=int, default=384)
    ap.add_argument("--moge-depth-weight", type=float, default=.02)
    ap.add_argument("--moge-normal-weight", type=float, default=.01)
    ap.add_argument("--surface-targets", type=Path,
                    help="Dense multiview surface targets for plane supervision and coverage-driven births")
    ap.add_argument("--scene-profile", choices=("nht", "large50", "large100"),
                    help="Position/scale learning rates; default large50 for warmup, nht otherwise")
    ap.add_argument("--result-dir", type=Path)
    ap.add_argument("--stop-step", type=int, default=3000)
    ap.add_argument("--eval-views", type=int, default=16)
    ap.add_argument("--train-views", type=int, default=0,
                    help="Evenly spaced original train views; 0 keeps all views")
    args = ap.parse_args()
    split_growth = args.position_policy in ("fixed-split", "warmup-split")
    warmup = args.position_policy in ("warmup", "warmup-split")
    if args.sh_control:
        if not (args.position_policy == "warmup-split" and args.colmap_lidar and args.uncapped
                and args.data_factor == 1 and args.train_views == 0 and args.feature_adam == "gpu"
                and args.variant == "no-opacity-reg" and args.scene_profile in (None, "large50")
                and args.result_dir is not None):
            ap.error("--sh-control requires the full native Continuous recipe and a dedicated --result-dir")
        if args.lidar_planes or args.moge_supervision or args.surface_targets:
            ap.error("SH controls exclude all additional planar and geometric supervision")
    if args.surface_targets:
        if not (args.position_policy == "warmup-split" and args.uncapped and args.colmap_lidar
                and args.data_factor == 1 and args.train_views == 0 and args.feature_adam == "gpu"):
            ap.error("--surface-targets requires the native full-view continuous LiDAR recipe with GPU Adam")
        if args.lidar_planes or args.moge_supervision:
            ap.error("The surface arm uses its own dense geometry targets and loss")
        args.surface_targets = args.surface_targets.expanduser().resolve()
        if not (args.surface_targets / "manifest.json").is_file():
            ap.error(f"Prepare the complete surface targets first: {args.surface_targets}")
    if args.lidar_planes and not (args.position_policy == "warmup-split" and args.colmap_lidar
                                  and args.uncapped and args.data_factor == 1):
        ap.error("--lidar-planes needs the native, uncapped, full-resolution continuous LiDAR run")
    if (args.plane_evidence or args.plane_prior_dir or args.discover_planes) and not args.lidar_planes:
        ap.error("Image evidence, discovery and precomputed priors require --lidar-planes")
    if args.moge_supervision and not args.lidar_planes:
        ap.error("--moge-supervision requires the continuous planar LiDAR recipe")
    if args.moge_cache and not args.moge_supervision:
        ap.error("--moge-cache is for direct training with --moge-supervision")
    if args.moge_supervision:
        weights = [args.moge_depth_weight, args.moge_normal_weight]
        if (args.moge_every < 1 or args.moge_max_side < 3 or not any(weights)
                or not all(math.isfinite(w) and w >= 0 for w in weights)):
            ap.error("Invalid MoGe-3 weights, supervision interval or target size")
    if args.plane_prior_dir and (args.plane_evidence or args.discover_planes):
        ap.error("Choose a precomputed prior or build one from evidence in this run")
    if args.discover_planes and not args.plane_evidence:
        ap.error("--discover-planes requires an image mask cache passed with --plane-evidence")
    if args.plane_prior_dir and not args.plane_prior_dir.is_dir():
        ap.error(f"Precomputed plane prior directory does not exist: {args.plane_prior_dir}")
    if not 0 < args.plane_tolerance_fraction < args.plane_voxel_fraction < float("inf"):
        ap.error("Plane distance fractions must satisfy 0 < tolerance < voxel width")
    for directory in args.plane_evidence:
        if not (directory / "manifest.json").is_file():
            ap.error(f"Missing plane evidence manifest: {directory / 'manifest.json'}")
    if args.feature_adam == "host" and args.position_policy != "fixed":
        ap.error("Host feature Adam requires fixed centers and a constant population")
    if split_growth and not args.uncapped:
        ap.error("the matched LiDAR split policies require --uncapped")
    if args.uncapped and (not args.colmap_lidar or args.init_cap is not None
                          or args.position_policy not in ("fixed", "fixed-split", "warmup-split")):
        ap.error("uncapped requires --colmap-lidar with fixed or a matched split policy and no init-cap")
    if not 0 < args.stop_step <= args.max_steps:
        ap.error("stop-step must be between 1 and max-steps inclusive")
    if not 0 <= args.color_refine_steps < args.max_steps:
        ap.error("color-refine-steps must be in [0, max-steps)")
    if args.warmup_steps < 0 or args.ramp_steps < 1 or args.refine_every < 1:
        ap.error("warmup-steps must be nonnegative; ramp-steps and refine-every must be positive")
    if warmup and args.warmup_steps + args.ramp_steps >= args.max_steps:
        ap.error("the center LR ramp must finish before max-steps")
    strategy_origin = args.warmup_steps if warmup or split_growth else 0
    if args.refine_stop is not None and not strategy_origin < args.refine_stop <= args.max_steps:
        ap.error("refine-stop must follow the refinement clock origin and be at most max-steps")
    if args.eval_views < 1:
        ap.error("eval-views must be positive")
    if args.train_views < 0:
        ap.error("train-views must be nonnegative")
    cap_max = None if args.uncapped else args.cap_max
    if args.data_factor < 1 or (cap_max is not None and cap_max < 4):
        ap.error("data-factor must be positive and cap-max at least 4")
    init_cap = cap_max if args.init_cap is None else args.init_cap
    if cap_max is not None and not 4 <= init_cap <= cap_max:
        ap.error("init-cap must be between 4 and cap-max")
    profile = args.scene_profile or ("large50" if warmup else "nht")
    lidar = args.lidar_ply.expanduser().resolve() if args.lidar_ply is not None else None
    if lidar is not None and not lidar.is_file():
        ap.error(f"Aligned LiDAR PLY does not exist: {lidar}")
    source = args.source.expanduser().resolve()
    cache = (args.data_cache or Path("/data/3dgs_outputs") / args.source.name / "3dgs_finetuning" /
             f"nht_data_factor{args.data_factor}").expanduser().resolve()
    subset_suffix = f"_views{args.train_views}" if args.train_views else ""
    if init_cap != cap_max:
        subset_suffix += f"_init{init_cap}"
    if lidar is not None:
        subset_suffix += "_lidar"
    if args.position_policy != "free":
        subset_suffix += f"_{args.position_policy}"
    if profile != "nht":
        subset_suffix += f"_{profile}"
    if args.feature_adam == "host":
        subset_suffix += "_hostadam"
    if args.lidar_planes:
        subset_suffix += "_planar_moge" if args.moge_supervision else "_planar"
    if args.surface_targets:
        subset_suffix += "_surface"
    result = (args.result_dir or DEFAULT_OUTPUT_ROOT /
              f"nht_fused48_{cap_max if cap_max is not None else 'uncapped'}_factor{args.data_factor}_probe_"
              f"{args.variant}_{args.stop_step}{subset_suffix}").expanduser().resolve()
    if result.exists():
        raise FileExistsError(f"Output exists; choose a fresh --result-dir: {result}")
    # Apply the pinned, Python-only experiment hooks before importing Runner.
    subprocess.run(["bash", str(ROOT / "scripts/apply_local_patches.sh")], check=True)
    # Recover/create derived inputs from the explicit raw scene before any
    # GPU setup or creation of the run output directory.
    dataset = prepare_dataset(source, cache, args.data_factor)

    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "gsplat" / "examples"))
    from simple_trainer_nht import Config, Runner
    from gsplat.strategy import MCMCStrategy
    from nht_position_policy import PositionPolicy

    # The fixed/split policies bypass stock MCMC entirely in uncapped runs.
    strategy = MCMCStrategy(cap_max=cap_max, refine_every=args.refine_every, verbose=True)
    if args.refine_stop is not None:
        strategy.refine_stop_iter = args.refine_stop - strategy_origin
        strategy.noise_injection_stop_iter = strategy.refine_stop_iter
    defaults = Config(
        data_dir=str(dataset), data_factor=args.data_factor,
        native_images_factor=True, test_every=8, max_steps=args.max_steps,
        strategy=strategy,
        deferred_opt_feature_dim=48, color_refine_steps=args.color_refine_steps,
        num_workers=2, load_exposure=False, disable_video=True,
    )
    profile_rates(defaults, profile)
    values = make_probe_config(asdict(defaults), args.variant, result, args.stop_step)
    values["strategy"] = MCMCStrategy(**values["strategy"])
    cfg = Config(**values)
    control = None
    if args.sh_control:
        from nht_sh_control import SHControl
        control = SHControl(args.sh_control, cfg)
        print(f"Continuous control: {args.sh_control} | SH degree 0 to 3 | "
              f"with_ut={cfg.with_ut} | with_eval3d={cfg.with_eval3d}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; activate the nht environment")
    if control is not None:
        control.check_cuda()
    full_schedule = args.stop_step == cfg.max_steps

    class ProbeComplete(Exception):
        pass

    class ProbeRunner(Runner):
        sh_control = control

        def create_initial_splats(self, parser, feature_module, **kwargs):
            cloud = parser
            self.lidar_provenance = None
            if lidar is not None:
                from nht_lidar_init import load_lidar_initialization
                cloud, self.lidar_provenance = load_lidar_initialization(
                    lidar, parser.transform, init_cap, seed=42)
                print(f"LiDAR initialization: using {len(cloud.points):,} of "
                      f"{self.lidar_provenance['source_vertex_count']:,} vertices from {lidar}. "
                      "Computing nearest-neighbor scales.", flush=True)
            elif args.colmap_lidar:
                path = validate_scene_paths(source).resolve()
                count = len(parser.points)
                self.lidar_provenance = {
                    "path": str(path), "source_vertex_count": count,
                    "colmap_to_training": parser.transform.tolist(),
                }
                selected = count if init_cap is None else min(count, init_cap)
                self.lidar_provenance["sampling"] = (
                    "all_native_rows_ordered_by_colmap_id" if selected == count else "uniform_without_replacement"
                )
                print(f"LiDAR initialization: using {selected:,} of {count:,} "
                      f"native COLMAP points from {path}. Computing nearest-neighbor scales.",
                      flush=True)
            kwargs["cap_max"] = init_cap
            splats, optimizers = super().create_initial_splats(cloud, feature_module, **kwargs)
            if self.lidar_provenance is not None:
                self.lidar_provenance["sampled_vertex_count"] = len(splats["means"])
                if not torch.isfinite(splats["scales"]).all():
                    raise ValueError("LiDAR KNN produced non-finite log-scales; check for coincident vertices")
            return splats, optimizers

        def eval(self, step, stage="val"):
            if args.lidar_planes:
                diagnostics = self.planar_geometry.diagnostics(self.splats, self.lidar_growth.active_ids)
                (Path(self.stats_dir) / f"planar_step{step:04d}.json").write_text(
                    json.dumps(diagnostics, indent=2) + "\n")
            centers_fixed = not warmup or step < args.warmup_steps
            if split_growth and centers_fixed:
                self.lidar_growth.verify(self)
            elif centers_fixed and args.position_policy in ("fixed", "warmup"):
                checked = self.splats["means"].detach().index_select(0, anchor_indices)
                if len(self.splats["means"]) != initial_count or not torch.equal(checked, initial_anchors):
                    raise RuntimeError("Centers or population changed during the fixed-position phase")
                print(f"Fixed-center check passed at update {step + 1}: "
                      f"{len(checked)} sampled XYZ unchanged, population {initial_count:,}", flush=True)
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

    print(f"Training {args.variant}: {args.stop_step} updates of the "
          f"{cfg.max_steps}-step schedule; opacity_reg={cfg.opacity_reg}", flush=True)
    print(f"Fresh initialization; outputs: {result}", flush=True)
    limit = (f"Initial point cap {init_cap:,}, MCMC cap {cap_max:,}" if cap_max is not None
             else "All native LiDAR points at initialization, uncapped population")
    print(f"{limit}, centers={args.position_policy}, scene profile={profile}", flush=True)
    # Exclusive directory creation prevents an accidental rerun overwriting data.
    result.mkdir(parents=True, exist_ok=False)
    # Pass the actual output path back to the shell logger when auto-naming.
    if os.environ.get("NHT_PROBE_RESULT_FILE"):
        Path(os.environ["NHT_PROBE_RESULT_FILE"]).write_text(str(result) + "\n")
    for filename, command in (
        ("source_commit.txt", ["git", "rev-parse", "HEAD"]),
        ("submodule_commits.txt", ["git", "submodule", "status", "--recursive"]),
        ("packages.txt", [sys.executable, "-m", "pip", "freeze"]),
    ):
        (result / filename).write_text(subprocess.check_output(command, cwd=ROOT, text=True))
    # The upstream Runner resets all RNGs to seed 42 before initializing.
    runner = ProbeRunner(0, 0, 1, cfg)
    initial_count = len(runner.splats["means"])
    if control is not None:
        if (set(runner.splats) != {"means", "scales", "quats", "opacities", "sh0", "shN"}
                or initial_count != len(runner.parser.points) or runner.deferred_optimizers):
            raise RuntimeError("Invalid SH initialization or an unexpected deferred optimizer")
    if args.feature_adam == "host":
        from nht_host_feature_adam import HostFeatureAdam
        host_gib = runner.splats["features"].numel() * 12 / (1024 ** 3)
        print(f"Feature Adam on CPU: {host_gib:.2f} GiB of host RAM for FP32 "
              "weights and two moments. The fused renderer runs on CUDA.", flush=True)
        feature_adam = HostFeatureAdam.from_optimizer(runner.optimizers["features"])
        runner.optimizers["features"] = feature_adam
        runner.checkpoint_features = feature_adam.checkpoint_features
    if args.position_policy != "free":
        class SplitPositionPolicy(PositionPolicy):
            def allow_mcmc(self, step):
                # Both split variants use the same adaptive split. MCMC relocation
                # and position noise would introduce a second treatment on GPU 2.
                return False

        policy_cls = SplitPositionPolicy if split_growth else PositionPolicy
        runner.position_policy = policy_cls("warmup" if warmup else "fixed",
                                            freeze_steps=args.warmup_steps, ramp_steps=args.ramp_steps)
        if not split_growth:
            means = runner.splats["means"].detach()
            anchor_indices = torch.arange(0, initial_count, max(1, (initial_count + 1023)//1024),
                                          device=means.device)
            initial_anchors = means.index_select(0, anchor_indices)
            del means
        if warmup and args.stop_step <= args.warmup_steps:
            print("This probe ends during the fixed-position warmup.", flush=True)
    if split_growth:
        from nht_discrete_lidar import LidarSplitGrowth
        runner.lidar_growth = LidarSplitGrowth(
            runner.parser.points, mode="continuous" if warmup else "discrete",
            seed=42, fraction=0.01, min_opacity=cfg.strategy.min_opacity,
        )

        def after_position_update(step):
            update = step + 1
            if update == args.stop_step and args.position_policy == "fixed-split":
                # The trainer saved this update's checkpoint before the optimizer
                # step. Its topology still matches until the growth callback below.
                np.save(result / "lidar_row_indices.npy", runner.lidar_growth.active_ids, allow_pickle=False)
            since_warmup = update - strategy_origin
            if (0 < since_warmup < cfg.strategy.refine_stop_iter
                    and since_warmup % cfg.strategy.refine_every == 0
                    and step < cfg.max_steps - cfg.color_refine_steps):
                runner.lidar_growth.grow(runner, step=update)
                if args.surface_targets:
                    surface_growth.refine(runner, update)

        runner.after_position_update = after_position_update
    # Subsetting views leaves the selected initial cloud and normalization intact.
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
    if args.lidar_planes:
        from nht_planar_precompute import build_prior, load_precomputed
        from nht_plane_geometry import PlanarGeometry
        from nht_plane_preview import save_plane_preview

        points = runner.parser.points
        selected_images = np.asarray(original_trainset.indices)[train_indices]
        fit_settings = dict(voxel_fraction=args.plane_voxel_fraction,
                            tolerance_fraction=args.plane_tolerance_fraction)
        if args.plane_prior_dir:
            print(f"Loading inspected LiDAR plane prior from {args.plane_prior_dir}", flush=True)
            prior = load_precomputed(args.plane_prior_dir, runner.parser, selected_images,
                                     float(runner.scene_scale), **fit_settings)
        else:
            print(f"Segmenting planar patches in {len(points):,} native LiDAR rows.", flush=True)
            prior = build_prior(runner.parser, selected_images, float(runner.scene_scale),
                                evidence_dirs=args.plane_evidence, discover=args.discover_planes,
                                **fit_settings)
        geometry = PlanarGeometry(prior, device=runner.splats["means"].device, native_points=points)
        initialized = geometry.initialize_splats(runner.splats)
        runner.planar_geometry = geometry
        runner.plane_loss = lambda step: geometry.loss(
            runner.splats, runner.lidar_growth.active_ids, step, args.warmup_steps,
            cfg.max_steps - cfg.color_refine_steps)
        np.savez(result / "lidar_planes.npz", labels=prior["labels"], confidence=prior["confidence"],
                 planes=prior["planes"], tolerance=prior["tolerance"],
                 colmap_to_training=runner.parser.transform)
        save_plane_preview(result / "plane_preview.ply", points, prior, runner.parser.transform)
        plane_summary = {
            "source_points": runner.lidar_provenance["path"], "native_points": len(points),
            "coordinate_frame": "normalized_training_world", "row_order": "native_colmap_point_id_sorted",
            "plane_count": len(prior["planes"]), "labeled_points": int(np.count_nonzero(prior["labels"] >= 0)),
            "effective_points": int(np.count_nonzero(prior["confidence"] > 0)),
            "tolerance_training_units": float(prior["tolerance"]), "voxel_size": float(prior["voxel_size"]),
            "fit_voxel_fraction": args.plane_voxel_fraction, "fit_tolerance_fraction": args.plane_tolerance_fraction,
            "fit_diagnostics": prior.get("fit_diagnostics", {}),
            "image_discovery": prior.get("image_discovery", {}),
            "image_evidence": prior.get("image_evidence", []),
            "evidence_provenance": prior.get("evidence_provenance", []),
            "precomputed_prior": str(args.plane_prior_dir.resolve()) if args.plane_prior_dir else None,
            "geometry": geometry.metadata(),
            "initial_diagnostics": geometry.diagnostics(runner.splats, runner.lidar_growth.active_ids),
        }
        (result / "planar_summary.json").write_text(json.dumps(plane_summary, indent=2) + "\n")
        print(f"LiDAR planes: {plane_summary['plane_count']:,} patches, "
              f"{plane_summary['effective_points']:,}/{len(points):,} supported rows, "
              f"{initialized:,} shape initializations. Preview: {result / 'plane_preview.ply'}", flush=True)
    if args.moge_supervision:
        from nht_moge_targets import MoGeTargets
        from nht_moge_training import MoGeSupervision, resolve_moge_cache

        moge_cache = resolve_moge_cache(args.moge_cache, prior.get("evidence_provenance", []))
        targets = MoGeTargets(runner.parser, selected_images, moge_cache, max_side=args.moge_max_side, work_dir=result)
        moge = MoGeSupervision(targets, directory=result, near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                               geometry_stop=cfg.max_steps - cfg.color_refine_steps, every=args.moge_every,
                               depth_weight=args.moge_depth_weight, normal_weight=args.moge_normal_weight)
        runner.moge_prior_loss = lambda step: moge.loss(step, runner.splats)
        (result / "moge_geometry.json").write_text(json.dumps(targets.metadata(), indent=2) + "\n")
        print(f"Direct MoGe-3 depth/normal supervision: {len(targets.views)} calibrated training views, "
              f"every {args.moge_every} updates, max side {args.moge_max_side}px. Cache: {moge_cache}", flush=True)
    if args.surface_targets:
        from nht_surface_growth import SurfaceGrowth
        from nht_surface_targets import SurfaceTargets
        from nht_surface_training import SurfaceSupervision

        targets = SurfaceTargets(args.surface_targets, parser=runner.parser,
                                 train_indices=np.asarray(original_trainset.indices))
        surface_growth = SurfaceGrowth(targets, scene_scale=float(runner.scene_scale),
                                      near_plane=cfg.near_plane, far_plane=cfg.far_plane)
        surface = SurfaceSupervision(targets, directory=result, near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                                     geometry_stop=cfg.max_steps - cfg.color_refine_steps, growth=surface_growth)
        surface_growth.initialize(runner)
        runner.surface_prior_loss = lambda step: surface.loss(step, runner.splats)
        print(f"Full-mask geometry supervision and coverage-driven densification: "
              f"{len(targets.views):,} training cameras; {len(runner.splats['means']):,} initial Gaussians.",
              flush=True)
    original_valset = runner.valset
    indices = np.linspace(0, len(original_valset) - 1,
                          min(args.eval_views, len(original_valset)), dtype=int).tolist()
    fixed_valset = torch.utils.data.Subset(original_valset, indices)
    runner.valset = fixed_valset
    metadata = {
        "source_scene": str(source), "dataset_view": str(dataset),
        "initialization": "aligned_lidar_ply" if lidar else "colmap_points3D", "variant": args.variant,
        "lidar": runner.lidar_provenance,
        "initial_point_cap": init_cap, "initial_points": initial_count,
        "mcmc_cap": cap_max, "position_policy": args.position_policy,
        "scene_profile": profile, "scene_scale": float(runner.scene_scale),
        "base_means_lr": cfg.means_lr, "means_lr_times_scene_scale": cfg.means_lr * float(runner.scene_scale),
        "scales_lr": cfg.scales_lr, "feature_adam": args.feature_adam,
        "stop_step": args.stop_step, "schedule_max_steps": cfg.max_steps,
        "save_steps": cfg.save_steps, "color_refine_updates": cfg.color_refine_steps,
        "refine_every": cfg.strategy.refine_every, "strategy_clock_origin": strategy_origin,
        "refine_stop_local": cfg.strategy.refine_stop_iter,
        "noise_stop_local": cfg.strategy.noise_injection_stop_iter,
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
    if args.position_policy != "free":
        metadata["position_schedule"] = runner.position_policy.metadata(runner)
    if control is not None:
        metadata["sh_control"] = control.metadata()
    if split_growth:
        metadata["position_schedule"]["mcmc_clock_origin"] = None
        metadata["lidar_split_growth"] = runner.lidar_growth.metadata()
    if args.lidar_planes:
        metadata["planar_geometry"] = "planar_summary.json"
    if full_schedule:
        seen_indices = select_training_indices(len(runner.trainset), args.eval_views)
        seen_train_views = torch.utils.data.Subset(runner.trainset, seen_indices)
        metadata.update(
            evaluation_steps=cfg.eval_steps,
            final_validation_views=len(original_valset),
            validation_all_images=[runner.parser.image_names[int(i)] for i in original_valset.indices],
            train_sample_images=[
                runner.parser.image_names[int(original_trainset.indices[train_indices[i]])]
                for i in seen_indices
            ],
        )
    if args.moge_supervision:
        metadata["moge_supervision"] = moge.metadata()
    if args.surface_targets:
        metadata.update(surface_targets=str(args.surface_targets), surface_supervision=surface.metadata(),
                        surface_growth=surface_growth.metadata(), native_initial_points=initial_count,
                        initial_points=len(runner.splats["means"]))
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
    if args.moge_supervision:
        metadata["moge_supervision"] = moge.metadata()
    if args.surface_targets:
        metadata.update(surface_supervision=surface.metadata(), surface_growth=surface_growth.metadata())
    metadata["final_health"] = health_report(runner.splats, cfg.strategy.min_opacity)
    if control is not None:
        metadata["sh_control"] = control.metadata()
    if split_growth:
        metadata["lidar_split_growth"] = runner.lidar_growth.metadata()
    if args.position_policy == "fixed-split":
        metadata["final_lidar_row_indices"] = {
            "file": "lidar_row_indices.npy",
            "indexing": "zero_based_parser_rows_sorted_by_colmap_point_id",
        }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Final health:", json.dumps(metadata["final_health"]), flush=True)
    print(f"Finished {args.stop_step} updates. Results: {result}", flush=True)


if __name__ == "__main__":
    main()
