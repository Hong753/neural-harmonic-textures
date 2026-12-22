#!/usr/bin/env python3
"""128k LiDAR-initialized NHT with joint MILo and layout-only plane losses."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

import joint_model as training
import joint_lidar_cells
import joint_lidar_pairs
from joint_init import shader_config
from joint_layout import Layout, resolve_root
from joint_losses import WEIGHTS, WM_WEIGHT, joint_loss
import joint_sdf
import milo_evaluate
from milo_growth import grow, rebuild
from milo_sampling import select
from nht_disk_losses import ssim
from nht_disk_surface import render_surface
from omega_lidar import LidarData
from train_disk_nht import log, write_json
from train_milo import preflight


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=["orange4f", "orange_office"])
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plane-cache", type=Path, help="Parent of the SAM 3 and PixelwisePlanarity exports")
    p.add_argument("--wm-spawn", action="store_true", default=argparse.SUPPRESS,
                   help="Use WorldMirror normals and add Gaussians in verified structural gaps")
    p.add_argument("--adaptive-lidar", action="store_true", default=argparse.SUPPRESS,
                   help="Add geometry-only sites to the tetrahedral grid at verified LiDAR defects")
    p.add_argument("--lidar-pair-limit", type=int, default=argparse.SUPPRESS,
                   help="Maximum new measurement pairs per adaptive pass (default 196608)")
    p.add_argument("--worldmirror", type=Path, help="Override the full training-view WorldMirror export")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pivot-gaussians", type=int, default=2_000_000)
    p.add_argument("--max-pivot-gaussians", type=int, default=4_000_000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--no-lpips", action="store_true")
    p.set_defaults(steps=128_000, fixed=7000, ramp=2000, geometry=30_000, mesh=45_000,
                   color=120_000, refine_every=2000, rebuild_every=4000, grow_every=12_000,
                   grow_count=500_000, growth_views=256, fusion_views=0, refresh_views=256,
                   refresh_every=8000, triangulator="tetgenpy", paint_views=256)
    a = p.parse_args(argv)
    if getattr(a, "wm_spawn", False):
        a.geometry = 15_000
        # Warm up normal supervision before the first coverage pass. Once mesh
        # owners exist, append only and align births with the four pivot updates.
        a.spawn_early = [18_000, 24_000, 30_000, 36_000, 42_000]
        a.spawn_late = [a.mesh + j*a.grow_every for j in range(1, 5)]
        a.early_limit, a.late_limit = 131_072, 65_536
    elif a.worldmirror is not None:
        p.error("--worldmirror requires --wm-spawn")
    if getattr(a, "adaptive_lidar", False):
        if not getattr(a, "wm_spawn", False):
            p.error("--adaptive-lidar requires --wm-spawn")
        a.lidar_pair_limit = getattr(a, "lidar_pair_limit", 196608)
        if not 1 <= a.lidar_pair_limit <= 196608:
            p.error("--lidar-pair-limit must be in [1, 196608]")
        # Use existing rebuilds. Avoid the four rounds that change the Gaussian
        # prefix and leave 11k geometry updates after the last insertion.
        a.lidar_passes = [s for s in range(a.mesh+a.rebuild_every, a.color-10000, a.rebuild_every)
                          if s not in a.spawn_late]
    elif hasattr(a, "lidar_pair_limit"):
        p.error("--lidar-pair-limit requires --adaptive-lidar")
    a.source, a.output = [q.expanduser().resolve() for q in (a.source, a.output)]
    if a.output.is_relative_to(a.source) or a.source.is_relative_to(a.output):
        p.error("Use separate source and output directories")
    if not 1 <= a.pivot_gaussians <= a.max_pivot_gaussians <= 4_000_000 or a.save_every < 1 or a.seed < 0:
        p.error("Invalid mesh owner counts, save interval or seed")
    return a


def configuration(a, data, layout):
    ignore = {"source", "output", "plane_cache", "worldmirror", "resume", "save_every", "no_lpips"}
    weights = dict(WEIGHTS, plane_sdf=.005)
    if getattr(a, "wm_spawn", False):
        weights.update(wm_normal=WM_WEIGHT)
    if getattr(a, "adaptive_lidar", False):
        weights.update(joint_lidar_pairs.WEIGHTS)
    return dict(version=1, streamed=True, initialization="all_native_points3D",
                train_views=len(data.train), val_views=len(data.val), inputs=data.identity,
                layout=layout.identity, weights=weights,
                **{k: v for k, v in vars(a).items() if k not in ignore})


def existing(a):
    path = next((a.output/name for name in ("final.pt", "checkpoint.pt", "initial.pt")
                 if (a.output/name).is_file()), None)
    if path is None and a.resume:
        raise FileNotFoundError("No joint snapshot to resume. Use train to initialize from LiDAR.")
    if not a.resume and (path is not None or (a.output/"training.jsonl").exists()):
        raise FileExistsError(f"Preserving {a.output}. Use resume or set OUTPUT to a new run.")
    return path


def mask_root(a):
    """Use complete exports, or prepare only the two mask backends in the new run."""
    scene = Path("/data/3dgs_outputs")/a.scene
    local = a.output/"masks"
    if a.plane_cache is not None:
        return resolve_root(scene, a.plane_cache)
    try:
        return resolve_root(scene, local if local.exists() else None)
    except FileNotFoundError:
        if a.resume:
            raise
    print(f"Preparing full training-view masks in {local}", flush=True)
    # Retain competing prompts to exclude e.g. windows and tables. Only
    # wall/floor/ceiling IDs pass the structural filter in joint_layout.
    env = dict(os.environ, SOURCE=str(a.source), OUTPUT_ROOT=str(a.output), VIEWS="0",
               PLANE_CACHE=str(local), PIXELWISE_CACHE=str(local/"pixelwise"),
               PLANE_PROMPT_SET="planargs")
    # Empty ordinal preserves the launcher's CUDA_VISIBLE_DEVICES across conda switches.
    subprocess.run(["bash", "scripts/prepare_office_planes.sh", "", "masks"], env=env,
                   cwd=Path(__file__).resolve().parents[1], check=True)
    return resolve_root(scene, local)


def phase(a, step):
    if step < a.fixed:
        return "fixed_xyz"
    if step < a.geometry:
        return "continuous"
    if step < a.mesh:
        return "lidar_wm" if getattr(a, "wm_spawn", False) else "lidar_layout"
    return "joint" if step < a.color else "color"


def check_backends(a, device):
    """Test the actual training shader, depth and mesh backends before scanning all images."""
    torch.manual_seed(a.seed)
    cfg = shader_config()
    frame = dict(rotation=np.eye(3).tolist(), inverse_quat=[1., 0., 0., 0.],
                 shift=[0., 0., 0.], scale=1.)
    base = dict(means=torch.zeros(2, 3, device=device),
                features=torch.rand(2, cfg["feature_dim"], device=device) - .5)
    model = training.JointModel(base, training.create_shader(cfg, device), cfg, frame)
    preflight(model, a.triangulator)


def optimize(a, run, frame, layout):
    """Train on a single camera. Surface and scan predictions use camera Z in metres."""
    training.schedule(a, run)
    model, step = run.model, run.done
    K, pose = frame["K"], frame["c2w"]
    h, w = frame["rgb"].shape[:2]
    raw = model.splats()
    rgb, _ = model.rgb(K, pose, w, h, raw)
    kw = dict(color_only=step >= a.color)
    nf = 0
    if a.geometry <= step < a.color:
        depth, alpha = model.depth(K, pose, w, h, raw)
        kw.update(depth=depth, alpha=alpha, layout=layout,
                  geometry_weight=min(1., (step+1-a.geometry)/a.ramp))
        if step >= a.mesh:
            xyz, radii = model.sites()
            signed = model.sdf()
            vertices, faces = model.mesh((K, pose, w, h), field_data=(xyz, radii, signed))
            nf = len(faces)
            surface = render_surface(vertices, faces, K, pose, w, h)
            kw.update(surface=surface, sdf=signed[:len(model.field)], target=model.target,
                      confidence=model.confidence, mesh_weight=min(1., (step+1-a.mesh)/a.ramp))
    terms = joint_loss(rgb, frame, raw, **kw)
    if "surface" in kw:
        site_frame = dict(frame, gs_depth=depth.detach(), gs_alpha=alpha.detach(), mesh_depth=surface[0].detach())
        loss, count = joint_sdf.loss(model, site_frame, layout, step-a.mesh)
        terms.update(plane_sdf=loss, plane_sites=count)
        terms["total"] = terms["total"] + .005 * kw["mesh_weight"] * loss
        if model.lidar_pairs is not None:
            value, angle, valid = joint_lidar_cells.loss(
                model, model.lidar_links, step-a.mesh, xyz, signed, radii)
            terms.update(lidar_zero=value, lidar_gradient=angle, lidar_cells=valid,
                         lidar_offset=model.lidar_shift.tanh().square().mean())
            direct = sum(terms[k] * v for k, v in joint_lidar_pairs.WEIGHTS.items())
            terms["total"] = terms["total"] + kw["mesh_weight"] * direct
    if not torch.isfinite(terms["total"]):
        raise FloatingPointError(f"Nonfinite loss at update {step+1}")
    terms["total"].backward()
    training.update(run)
    return {k: v.detach() for k, v in terms.items()}, nf


def spawn_pass(a, train, step):
    """Disjoint interleaved passes over training cameras, reproducible on resume."""
    if not getattr(a, "wm_spawn", False):
        return None
    if step in a.spawn_early:
        return train[a.spawn_early.index(step)::len(a.spawn_early)], a.early_limit
    if step in a.spawn_late:
        subset = train[a.spawn_late.index(step)::len(a.spawn_late)]
        if len(subset) > a.growth_views:
            subset = [subset[j] for j in np.linspace(0, len(subset)-1, a.growth_views, dtype=int)]
        return subset, a.late_limit
    return None


def lidar_pass(a, train, step):
    passes = getattr(a, "lidar_passes", ())
    if step in passes:
        return train[passes.index(step)::len(passes)]
    return None


@torch.no_grad()
def refine(a, run, data, layout):
    """Freeze row identities before spawning. Never reorder or delete a live mesh owner."""
    model, step = run.model, run.done
    if a.fixed < step < a.geometry and (step-a.fixed) % a.refine_every == 0:
        runner = SimpleNamespace(splats=model.gaussians, optimizers=run.opts)
        run.growth.grow(runner, step=step)
        log(a, step=step, refinement=run.growth.metadata())
    if step == a.geometry:
        run.growth = None
    event = spawn_pass(a, data.train, step)
    if event is not None and len(event[0]):
        from joint_plane_spawn import spawn
        from joint_wm_field import register
        if run.growth is not None or step >= a.color:
            raise RuntimeError("Plane spawning requires stable Gaussian row IDs during geometry training")
        indices, limit = event
        count = model.count
        rows, stats, planes = spawn(run, data, layout, indices, limit, a.seed+step)
        if model.count != count + len(rows):
            raise RuntimeError("Plane spawning must only append new Gaussian rows")
        if len(rows):
            register(model, rows, planes)
        log(a, step=step, plane_spawn=stats, spawned_gaussians=len(rows), gaussians=model.count)
        counts = ", ".join(f"{name} {n:,}" for name, n in stats["by_class"].items())
        tqdm.write(f"Step {step:,} · {len(indices):,} camera probes · "
                   f"{stats['deficit_pixels']:,} undercovered pixels · "
                   f"{len(rows):,} new plane Gaussians ({counts}) · {model.count:,} total")
        del rows, planes
    if step < a.mesh or step > a.color:
        return
    elapsed = step - a.mesh
    added = 0
    if not elapsed:
        print(f"Building MILo from {model.count:,} live NHT Gaussians", flush=True)
        owners = select(*model.metric(), model.base_opacities.sigmoid(), data, a.pivot_gaussians, a.seed)
        anchored = hasattr(model, "plane_anchors")
        if anchored:
            from joint_wm_field import prioritize, site_factors
            owners = prioritize(model, owners, min(model.count, a.pivot_gaussians), initial=True)
        model.attach(owners)
        if anchored:
            model.site_factor = site_factors(model, owners, model.factor)
        model.fuse(data, views=a.fusion_views, initial=True)
        run.field = model.field_optimizer()
    elif step < a.color:
        if elapsed % a.grow_every == 0 and elapsed <= 4*a.grow_every:
            added = grow(model, run.field, data, a, step, layout)
        if elapsed % a.refresh_every == 0 and not added:
            model.fuse(data, views=a.refresh_views)
    probes = lidar_pass(a, data.train, step)
    if probes is not None:
        results = joint_lidar_pairs.refine_pairs(model, run.field, data, probes, a.lidar_pair_limit,
                                                 a.seed+step)
        log(a, step=step, lidar_refinement=results)
        tqdm.write(f"Step {step:,} · {results['views']:,} training views · "
                   f"{results['added']:,} new LiDAR pairs · {results['total']:,} total · "
                   f"{model.count:,} RGB Gaussians")
    if probes is not None or added or elapsed % a.rebuild_every == 0 or step == a.color:
        rebuild(model, a.triangulator)
        stats = dict(step=step, pivot_owners=len(model.selected), sites=model.site_count,
                     tetrahedra=len(model.cells), gaussians=model.count,
                     observed_fraction=float((model.confidence > 0).float().mean()))
        if getattr(a, "adaptive_lidar", False):
            if model.lidar_pairs is not None:
                model.lidar_links = joint_lidar_cells.build(model)
            stats.update(lidar_pairs=0 if model.lidar_pairs is None else len(model.lidar_pairs),
                         lidar_links=0 if model.lidar_links is None else len(model.lidar_links))
        if hasattr(model, "plane_anchors"):
            stats["spawned_owners"] = int((model.selected >= model._plane_start).sum())
            tqdm.write(f"Step {step:,} · {stats['spawned_owners']:,} spawned Gaussians "
                       f"own mesh pivots out of {len(model.plane_anchors):,} spawned")
        if not elapsed:
            vertices, faces = model.mesh()
            stats.update(vertices=len(vertices), faces=len(faces))
            write_json(a.output/"initial_mesh.json", stats)
        log(a, **stats, added_owners=added)


@torch.no_grad()
def evaluate(a, data, run):
    with training.averaged(run):
        if run.done >= a.mesh:
            return milo_evaluate.evaluate(a, data, run.model, run.done)
        dest = a.output / "renders" / f"{run.done:06d}"
        dest.mkdir(exist_ok=True, parents=True)
        sample = milo_evaluate._sample(data.val, 16)
        scores = []
        for i in tqdm(sample, desc="Held-out NHT sample", leave=False):
            frame = data.frame(i, supervision=False)
            gt = frame["rgb"]
            h, w = gt.shape[:2]
            rgb, _ = run.model.rgb(frame["K"], frame["c2w"], w, h)
            rgb = rgb.float().clamp(0., 1.)
            scores.append(torch.stack((-10*(rgb-gt).square().mean().clamp_min(1e-12).log10(), ssim(rgb, gt))))
            pair = torch.cat((gt, rgb), 1).mul(255).round().byte().cpu().numpy()
            Image.fromarray(pair).save(dest/f"{i:06d}.jpg", quality=95)
        psnr, score = torch.stack(scores).mean(0).tolist()
        stats = dict(step=run.done, num_GS=run.model.count, stage="val_subset",
                     views=len(sample), indices=sample, psnr=psnr, ssim=score)
        write_json(a.output/"stats"/f"val_subset_step{run.done-1}.json", stats)
        tqdm.write(f"Held-out {len(sample)} views · PSNR {psnr:.3f} · SSIM {score:.4f}")
        return stats


def run(a, data, layout, path):
    torch.manual_seed(a.seed)
    config = configuration(a, data, layout)
    state = training.restore(a, data, path, config) if path else training.fresh(a, data)
    model = state.model
    print(f"{len(data.train):,} training / {len(data.val):,} held out · {model.count:,} Gaussians · "
          f"{state.done:,}/{a.steps:,} updates", flush=True)
    if path is None:
        write_json(a.output/"config.json", config)
        training.save(a, data, state, config)
    epoch = None
    bar = tqdm(total=a.steps, initial=state.done, unit="step")
    while state.done < a.steps:
        step = state.done
        current, j = divmod(step, len(data.train))
        if current != epoch:
            epoch = current
            order = np.random.default_rng(a.seed+epoch).permutation(data.train)
        i = int(order[j])
        geometry = a.geometry <= step < a.color
        frame = data.frame(i, supervision=geometry)
        frame["scene_scale"] = data.scene_scale
        targets = layout.targets(i, frame) if geometry else None
        terms, faces = optimize(a, state, frame, targets)
        del frame, targets
        refine(a, state, data, layout)
        done = state.done
        bar.update()
        milestone = done in (1, 1000, a.fixed, a.geometry, a.mesh, a.color, a.steps)
        if milestone or done % 50 == 0:
            vals = dict(zip(terms, torch.stack([v.float() for v in terms.values()]).cpu().tolist()))
            bar.set_description(f"{phase(a, step)} loss {vals['total']:.4f} GS {model.count:,} pivots {len(model.selected):,}")
            log(a, step=done, phase=phase(a, step), image=data.names[i], gaussians=model.count,
                pivot_owners=len(model.selected), view_faces=faces, **vals,
                peak_gib=torch.cuda.max_memory_allocated(data.device)/2**30 if model.base_means.is_cuda else None)
        if (done % a.save_every == 0 or (milestone and done != 1) or done == a.mesh-1
                or spawn_pass(a, data.train, done) is not None or lidar_pass(a, data.train, done) is not None):
            training.save(a, data, state, config)
        if done < a.steps and ((milestone and done != 1) or done % 4000 == 0):
            evaluate(a, data, state)
    bar.close()
    # Free all Adam moments before the full mesh, LPIPS and PLY export.
    state.opts.clear()
    state.field = state.decoder = None
    evaluate(a, data, state)
    milo_evaluate.export(a, data, model)


def main():
    a = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for joint training")
    torch.cuda.set_device(0)
    print(f"{torch.cuda.get_device_name()} · {a.scene} · {a.steps:,} updates · {a.output}", flush=True)
    a.output.mkdir(exist_ok=True, parents=True)
    with (a.output/".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another trainer is writing {a.output}") from None
        path = existing(a)
        print(f"Free space on output volume: {shutil.disk_usage(a.output).free/2**30:.1f} GiB", flush=True)
        check_backends(a, torch.device("cuda", 0))
        root = mask_root(a)
        print(f"Building wall, floor and ceiling targets from {root} and native LiDAR", flush=True)
        data = LidarData(a.source, a.output/"scan", torch.device("cuda", 0))
        normals = None
        if getattr(a, "wm_spawn", False):
            from joint_wm_normals import Normals, resolve_cache
            cache = resolve_cache(Path("/data/3dgs_outputs") / a.scene, a.scene, a.source, a.worldmirror)
            normals = Normals(data, cache)
            print("WorldMirror normals + metric LiDAR planes · spawn checks at updates "
                  + ", ".join(str(x) for x in a.spawn_early + a.spawn_late), flush=True)
        layout = Layout(data, root, a.output/"layout", normals=normals)
        run(a, data, layout, path)


if __name__ == "__main__":
    main()
