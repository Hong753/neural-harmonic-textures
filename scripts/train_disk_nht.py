#!/usr/bin/env python3
"""Train a LiDAR mesh with face-bound neural harmonic textures on one GPU."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from nht_disk_data import DiskData
from nht_disk_gaps import propose_gaps
from nht_disk_losses import loss_terms, ssim
from nht_disk_model import DiskModel
from nht_disk_refine import Evidence, refine
from nht_disk_repair import RepairQueue, repair_batch
from nht_disk_support import diagnostics, observed_gaps, support_loss
from nht_disk_surface import render_surface
from prepare_nht_plane_evidence import write_atomic


WEIGHTS = dict(rgb=1., lidar=1., depth=.35, normal=.04, planar=.35, consistency=.15, coverage=.03)
REPAIR_WEIGHT = .05


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("orange4f", "orange_office"))
    p.add_argument("--gpu", type=int, default=0, help="Ordinal among visible CUDA devices")
    p.add_argument("--source", type=Path, help="Raw metric COLMAP scene containing LiDAR points3D.bin")
    p.add_argument("--root", type=Path, default=Path("/data/3dgs_outputs"))
    p.add_argument("--output", type=Path, help="New run directory, default <root>/<scene>/nht/mesh_nht120k")
    p.add_argument("--joint", type=Path, help="Complete WorldMirror training export, default worldmirror_covis32")
    p.add_argument("--prepare-missing", action="store_true",
                   help="Resume missing covis32 predictions with the nht-worldmirror environment")
    p.add_argument("--plane-dir", type=Path, help="Optional directory with pixelwise and/or sam3 exports")
    p.add_argument("--mesh", type=Path, help="Optional world-space binary PLY initialization")
    p.add_argument("--voxel", type=float, default=.018, help="Minimum LiDAR seed grid pitch in metres")
    p.add_argument("--init-faces", type=int, default=1600000)
    p.add_argument("--max-faces", type=int, default=4000000)
    p.add_argument("--max-disks", type=int, default=8000000)
    p.add_argument("--max-side", type=int, default=0, help="Longest RGB side in pixels, 0 for native")
    p.add_argument("--steps", type=int, default=120000)
    p.add_argument("--warmup", type=int, default=7000, help="Initial steps with fixed mesh vertices")
    p.add_argument("--refine-every", type=int, default=400)
    p.add_argument("--repair-surfaces", action="store_true",
                   help="Use training-camera gap repair, surface support loss and edge bisection")
    p.add_argument("--repair-views", type=int, default=16, help="Cameras revisited per repair round")
    p.add_argument("--repair-budget", type=int, default=65536, help="Maximum inserted patch faces per round")
    p.add_argument("--reuse-inputs", type=Path, help="Read matching preprocessed inputs from another run read-only")
    p.add_argument("--save-every", type=int, default=3000)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--resume", action="store_true", help="Continue from the last atomic checkpoint, if present")
    p.add_argument("--no-lpips", action="store_true", help="Skip final VGG LPIPS (no pretrained weights needed)")
    a = p.parse_args(argv)
    if a.prepare_missing and a.joint:
        p.error("--prepare-missing is only for the default covis32 export. Drop it to use --joint.")
    a.freeze = int(.90 * a.steps)
    a.stop_refine = int(.80 * a.steps)
    if not (0 <= a.warmup < a.stop_refine and a.stop_refine <= a.freeze < a.steps):
        p.error("Require 0 <= warmup < 80% of steps")
    if min(a.refine_every, a.save_every, a.voxel) <= 0 or min(a.max_side, a.gpu, a.seed) < 0:
        p.error("Invalid interval, voxel spacing, image size, seed or GPU")
    if not 1 <= a.init_faces <= a.max_faces <= a.max_disks:
        p.error("Require 1 <= init-faces <= max-faces <= max-disks")
    if a.repair_views < 1 or a.repair_budget < 2:
        p.error("Need at least one repair camera and two patch faces")
    a.parent = a.root.expanduser().resolve() / a.scene
    if not a.source:
        a.source = Path("/data/colmap_scenes") / a.scene
        if a.scene == "orange4f" and not (a.source / "images").is_dir():
            a.source = Path("/data/gh_workspace/data/orange_4F_first_gs_input")
    a.source = a.source.expanduser().resolve()
    name = "mesh_nht_repair120k" if a.repair_surfaces else "mesh_nht120k"
    a.output = (a.output or a.parent / "nht" / name).expanduser().resolve()
    if a.output.is_relative_to(a.source):
        p.error("Use an output folder outside the raw capture")
    return a


def prepare_joint(a):
    joint = a.joint or a.parent / "nht/priors/worldmirror_covis32"
    if (joint.expanduser() / "manifest.json").is_file():
        return joint
    if not a.prepare_missing:
        raise FileNotFoundError(f"Expected completed joint priors in {joint}. Use --prepare-missing "
                                "or pass --joint for another complete WorldMirror export.")
    # The legacy exporter sets its own CUDA_VISIBLE_DEVICES from a physical
    # integer GPU ID. Translate the trainer's visible ordinal exactly once.
    gpu = str(a.gpu)
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        gpu = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[a.gpu].strip()
        if not gpu.isdecimal():
            raise ValueError("WorldMirror preparation requires numeric GPU IDs. Supply a completed --joint.")
    print(f"Preparing all training priors in {joint} on physical GPU {gpu}", flush=True)
    script = Path(__file__).resolve().with_name("prepare_worldmirror.py")
    subprocess.run([os.environ.get("CONDA_EXE", "conda"), "run", "--no-capture-output",
                    "-n", "nht-worldmirror", "python", "-u", str(script), a.scene,
                    "--root", str(a.parent.parent), "--source", str(a.source),
                    "--grouping", "covis", "--gpu", gpu], check=True)
    return joint


def check_kernels(device):
    """Catch driver or compiler problems before loading millions of points."""
    from nht_disk_render import rasterize
    K = torch.tensor([[14., 0., 5.5], [0., 13., 4.5], [0., 0., 1.]], device=device)
    centers = torch.tensor([[.14, .08, 2.31], [0., 0., 1.66]], device=device)
    u = torch.tensor([[.27, 0., .03], [.15, 0., -.018]], device=device)
    v = torch.tensor([[0., .20, 0.], [0., .17, 0.]], device=device)
    phase = torch.linspace(-1., 1., 48, device=device).reshape(2, 3, 8)
    opacity = torch.tensor([.4, .7], device=device)
    inputs = [x.requires_grad_() for x in (centers, u, v, phase, opacity)]
    def check(backend):
        out = rasterize(*inputs, K, 11, 9, backend=backend)
        grads = torch.autograd.grad(sum(v.square().mean() for v in out), inputs)
        return out, grads
    torch.testing.assert_close(check("triton"), check("torch"), atol=2.e-5, rtol=1.e-3)
    tri = torch.tensor([[-1., -1., 2.], [1., -1., 2.], [0., 1., 2.]], device=device, requires_grad=True)
    ids = torch.arange(3, device=device)[None]
    z, _, faces = render_surface(tri, ids, K, torch.eye(4, device=device), 11, 9)
    z[4, 5].backward()
    if faces[4, 5] != 0 or abs(z[4, 5].item() - 2.) > 1.e-5:
        raise RuntimeError("Failed first-hit triangle depth check")
    torch.testing.assert_close(tri.grad[:, 2], tri.new_tensor([.25, .25, .5]))
    print("Disk forward/backward and triangle first-hit checks passed", flush=True)


def write_json(path, payload):
    encoded = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    write_atomic(path, lambda f: f.write(encoded))


def log(a, **event):
    with (a.output / "training.jsonl").open("a") as f:
        print(json.dumps(event, allow_nan=False), file=f)


def configuration(a, data):
    keys = ("scene", "seed", "steps", "warmup", "stop_refine", "freeze", "refine_every",
            "init_faces", "max_faces", "max_disks", "voxel")
    config = dict(version=1, **{k: getattr(a, k) for k in keys}, inputs=data.identity,
                  initial_mesh=str(a.mesh.expanduser().resolve()) if a.mesh else None,
                  loss_weights=WEIGHTS, train_views=len(data.train), held_out_views=len(data.val))
    if a.repair_surfaces:
        config.update(version=2, repair_views=a.repair_views, repair_budget=a.repair_budget,
                      repair_surfaces=True, loss_weights=dict(WEIGHTS, support=REPAIR_WEIGHT))
    return config


def snapshot(a, step, data, model, optimizer, evidence, paint, config, queue=None):
    state = dict(step=step, source=str(data.source), center=data.center.tolist(), config=config,
                 model=model.state_dict(), optimizer=optimizer.state_dict(), evidence=evidence.values,
                 paint=paint, cpu_rng=torch.get_rng_state(),
                 gpu_rng=torch.cuda.get_rng_state(data.device) if data.device.type == "cuda" else None)
    if queue is not None:
        state["repair_queue"] = queue.state_dict()
    target = a.output / ("final.pt" if step == a.steps else "checkpoint.pt")
    write_atomic(target, lambda f: torch.save(state, f))
    tqdm.write(f"Step {step:,} • saved {target}")


def setup(a, data, config):
    from nht_disk_init import initial_mesh
    resume = next((p for p in (a.output / "final.pt", a.output / "checkpoint.pt") if p.exists()), None)
    if resume is not None:
        if not a.resume:
            raise FileExistsError(f"Already trained here. Use --resume or another --output ({resume})")
        state = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint settings, scan or priors changed. Use a new --output.")
        model = DiskModel.restore(state["model"], data.device)
        optimizer = model.optimizer()
        optimizer.load_state_dict(state["optimizer"])
        evidence = Evidence(model, state["evidence"])
        paint = None if state["paint"] is None else state["paint"].to(data.device).clone()
        torch.set_rng_state(state["cpu_rng"])
        if state["gpu_rng"] is not None:
            torch.cuda.set_rng_state(state["gpu_rng"], data.device)
        print(f"Restored step {state['step']:,} from {resume}", flush=True)
        queue = RepairQueue(data, state["repair_queue"]) if a.repair_surfaces else None
        return model, optimizer, evidence, paint, state["step"], queue

    arrays = initial_mesh(data, a.output, mesh=a.mesh, max_faces=a.init_faces, voxel=a.voxel)
    model = DiskModel(*(torch.as_tensor(v, device=data.device) for v in arrays))
    return model, model.optimizer(), Evidence(model), None, 0, RepairQueue(data) if a.repair_surfaces else None


def geometry(model, frame):
    h, w = frame["rgb"].shape[:2]
    return render_surface(model.vertices, model.faces, frame["K"], frame["c2w"], w, h)


def render(model, frame):
    h, w = frame["rgb"].shape[:2]
    return model(frame["K"], frame["c2w"], w, h)


@torch.no_grad()
def accumulate_color(paint, model, frame, surface):
    # Paint export-only vertex colors during the frozen portion. Restrict to
    # visible, supported train observations. Never sample validation photos.
    if paint is None:
        paint = model.vertices.new_zeros((len(model.vertices), 4))
    z, n, ids = surface
    pose, K = frame["c2w"], frame["K"]
    p = (model.vertices - pose[:3, 3]) @ pose[:3, :3]
    uv = ((p @ K.T)[:, :2] / p[:, 2:].clamp_min(.01)).floor().long()
    x, y = uv.unbind(-1)
    use = (p[:, 2] > .01) & (x >= 0) & (y >= 0) & (x < z.size(1)) & (y < z.size(0))
    y, x = y.clamp(0, z.size(0)-1), x.clamp(0, z.size(1)-1)
    use &= (ids[y, x] >= 0) & ((z[y, x] - p[:, 2]).abs() < .01 + .003*p[:, 2])
    scan = frame["lidar"][y, x]
    prior = torch.where(scan > 0, scan, frame["depth"][y, x]) if "depth" in frame else scan
    use &= (prior == 0) | ((prior - p[:, 2]).abs() < .06 + .04*p[:, 2])
    facing = -(n[y, x]*torch.nn.functional.normalize(p, dim=-1)).sum(1)
    weight = torch.where(use, facing.clamp_min(0.).square() / p[:, 2].clamp_min(.5), 0.)
    paint[:, :3].add_(weight[:, None] * frame["rgb"][y, x])
    paint[:, 3].add_(weight)
    return paint


@torch.no_grad()
def export(a, model, data, paint):
    from nht_disk_init import export_mesh
    colors = model.colors
    if paint is not None:
        colors = torch.where(paint[:, 3:] > 0, paint[:, :3] / paint[:, 3:].clamp_min(1.e-9), colors)
    export_mesh(a.output / "mesh.ply", model.vertices.cpu().numpy(), model.faces.cpu().numpy(),
                colors.cpu().numpy(), data.center)
    write_json(a.output / "report.json", dict(scene=a.scene, source_scene=str(data.source),
               coordinate_frame="original COLMAP world", vertices=len(model.vertices),
               triangles=len(model.faces), disks=len(model.owner), step=a.steps,
               vertex_colors="training observations with seed fallback", neural_appearance="final.pt"))
    print(f"Saved {a.output / 'mesh.ply'}", flush=True)


def scan_counts(z, measured):
    """Count missing triangles against recall, without treating missing LiDAR as free space."""
    valid = measured > 0
    shared = valid & (z > 0)
    error = (z - measured).abs()
    return torch.stack([valid.sum(), shared.sum(), (shared & (error < .03)).sum(),
                        (shared & (error < .05)).sum(), (shared & (z < measured - .1)).sum()])


def scan_summary(totals):
    n, common, cm3, cm5, front = totals.tolist()
    return dict(projected_returns=n, mesh_overlap=common/n if n else None,
                within_3cm=cm3/n if n else None, within_5cm=cm5/n if n else None,
                mesh_in_front_over_10cm=front/n if n else None)


@torch.no_grad()
def evaluate(a, data, model, step, *, scan_metrics=False):
    scan_metrics = scan_metrics or getattr(a, "repair_surfaces", False)
    final = step == a.steps
    sample = [data.val[i] for i in np.linspace(0, len(data.val)-1, min(8, len(data.val)), dtype=int)]
    indices = data.val if final else sample
    folder = a.output / "renders" / f"{step:06d}"
    folder.mkdir(exist_ok=True, parents=True)
    metric = None
    compare = final and (a.output / "initial_mesh.ply").is_file()
    check_scan = torch.zeros(3, device=data.device, dtype=torch.long)
    if compare:
        from nht_disk_init import _read, _arrays
        v, f, _ = _arrays(_read(a.output / "initial_mesh.ply", data.center))
        base = torch.as_tensor(v, device=data.device), torch.as_tensor(f, device=data.device)
        counts = torch.zeros((2, 5), device=data.device, dtype=torch.long)
    if final and not a.no_lpips:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        metric = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(data.device).eval()
    values = []
    model.eval()
    for i in tqdm(indices, desc="All held-out views" if final else "Validation sample", leave=False):
        frame = data.frame(i, supervision=False)
        rgb, alpha, disk_z, _ = render(model, frame)
        gt = frame["rgb"]
        z, normal, ids = geometry(model, frame)
        if compare or scan_metrics:
            scan = torch.from_numpy(data.project_lidar(i)).to(data.device)
        if scan_metrics:
            # Reference only, never used for insertion or gradient updates.
            measured = scan > 0
            miss = (ids < 0) | (z > scan + .05 + .03 * scan)
            close = (ids >= 0) & ((z - scan).abs() < .03)
            check_scan += torch.stack([measured.sum(), (measured & miss).sum(), (measured & close).sum()])
        if compare:
            z0 = render_surface(*base, frame["K"], frame["c2w"], z.size(1), z.size(0))[0]
            counts[0] += scan_counts(z0, scan)
            counts[1] += scan_counts(z, scan)
        if i in sample:
            shading = torch.where((ids >= 0)[..., None], .5 + normal*.5, 0.)
            grid = torch.cat([gt, rgb, shading, alpha[..., None].expand_as(gt)], 1)
            array = (grid.clamp(0., 1.) * 255).round().byte().cpu().numpy()
            Image.fromarray(array).save(folder / f"{i:06d}.jpg", quality=94, subsampling=0)
        mse = (gt-rgb).square().mean()
        vals = dict(psnr=-10*mse.clamp_min(1.e-12).log10(), ssim=ssim(rgb, gt),
                    mesh_pixel_fraction=(ids >= 0).float().mean(), mean_alpha=alpha.mean())
        vals.update(diagnostics(z, ids, alpha, disk_z))
        if metric is not None:
            metric.update(rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        values.append(torch.stack(list(vals.values())))
    stats = dict(zip(vals.keys(), torch.stack(values).mean(0).tolist()))
    if scan_metrics:
        total, missed, close = check_scan.tolist()
        if total:
            stats.update(scan_gap_fraction=missed/total, scan_within_3cm=close/total)
    if metric is not None:
        stats["lpips"] = metric.compute().item()
        stats["lpips_net"] = "vgg"
    if compare:
        diagnostic = dict(views=len(indices), reference="training LiDAR projected into held-out cameras",
                          initial=scan_summary(counts[0]), optimized=scan_summary(counts[1]))
        write_json(a.output / "stats" / f"mesh_step{step-1}.json", diagnostic)
        tqdm.write(json.dumps(diagnostic))
    model.train()
    stage = "val" if final else "val_subset"
    stats.update(step=step, stage=stage, views=len(indices), triangles=len(model.faces), disks=len(model.owner))
    filename = f"{stage}_step{step-1}.json" if step else "val_initial.json"
    write_json(a.output / "stats" / filename, stats)
    tqdm.write(json.dumps(stats))
    return stats


def optimize(model, optimizer, frame, evidence, step, a):
    optimizer.zero_grad(set_to_none=True)
    model.schedule(optimizer, step, a.steps, a.warmup, a.freeze)
    pred = render(model, frame)
    surface = geometry(model, frame)
    gap = None
    if a.repair_surfaces:
        gap, ref = observed_gaps(surface[0], surface[2], frame["lidar"], frame["depth"])
    terms, stats = loss_terms(frame, *pred, *surface, len(model.faces), missing_surface=gap)
    terms["binding"] = model.regularize()
    loss = sum(value * WEIGHTS.get(key, 1.) for key, value in terms.items())
    if gap is not None:
        terms["support"] = support_loss(surface[0], surface[2], pred[1], pred[2], gap, ref)
        # Allow verified geometry to arrive before fully weighting spill.
        ramp = min(1., max(0., (step - a.warmup) / (4 * a.refine_every)))
        loss = loss + (REPAIR_WEIGHT * ramp) * terms["support"]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    model.constrain()
    if a.warmup <= step < a.stop_refine:
        evidence.add(stats)
    with torch.no_grad():
        z = surface[0]
        scan = frame["lidar"]
        near = (z - scan).abs() < .03
        terms["lidar_within_3cm"] = ((near & (scan > 0) & (z > 0)).sum() / (scan > 0).sum().clamp_min(1))
        terms["mesh_pixel_fraction"] = (z > 0).float().mean()
        if gap is not None:
            terms["observed_gap_fraction"] = gap.float().mean()
            terms.update(diagnostics(z, surface[2], pred[1], pred[2]))
        terms["loss"] = loss
    return {k: v.detach() for k, v in terms.items()}, tuple(v.detach() for v in surface)


def run(a, data):
    config = configuration(a, data)
    torch.manual_seed(a.seed)
    model, optimizer, evidence, paint, start, queue = setup(a, data, config)
    write_json(a.output / "config.json", config)
    print(f"{a.scene} | {len(data.train):,} train, {len(data.val):,} held out | "
          f"{len(model.faces):,} faces | {len(model.owner):,} disks | {a.output}", flush=True)
    if queue is not None:
        print(f"Surface repair on | up to {a.repair_views} training cameras and "
              f"{a.repair_budget:,} gap triangles per round | first round at "
              f"{a.warmup + a.refine_every:,} | conforming edge bisection", flush=True)
    epoch = -1
    n = len(data.train)
    paint_start = ((a.freeze + n - 1) // n) * n
    if paint_start + n > a.steps:
        paint_start = a.freeze
    bar = tqdm(range(start, a.steps), initial=start, total=a.steps, unit="step")
    window = None
    for step in bar:
        if step // len(data.train) != epoch:
            epoch = step // len(data.train)
            order = np.random.default_rng(a.seed + epoch).permutation(data.train)
        i = int(order[step % len(order)])
        frame = data.frame(i)
        terms, surface = optimize(model, optimizer, frame, evidence, step, a)
        if queue is not None and step < a.stop_refine:
            queue.observe(i, terms["observed_gap_fraction"])
        done = step + 1
        if paint_start <= step < paint_start + n:
            paint = accumulate_color(paint, model, frame, surface)
        if a.warmup < done <= a.stop_refine and (done - a.warmup) % a.refine_every == 0:
            optimizer.zero_grad(set_to_none=True)
            space = min(a.max_faces - len(model.faces), a.max_disks - len(model.owner))
            reserve, report = 0, {}
            if queue is None:
                gaps = propose_gaps(data, i, frame, surface[0], surface[2],
                                    max_faces=min(4096, space)) if space >= 4 else None
            else:
                def gaps(free_faces, free_disks):
                    budget = min(a.repair_budget, free_faces, free_disks)
                    patch, info = repair_batch(data, model, queue, a.repair_views, budget)
                    report.update(info, free_faces_after_pruning=free_faces,
                                  free_disks_after_pruning=free_disks, repair_slots=budget,
                                  repair_depth="local_plane")
                    return patch
                # Reserve up to 10% of capacity for verified additions. Release
                # it as the last remaining repair opportunities pass.
                remaining = (a.stop_refine - done) // a.refine_every
                reserve = min(a.max_faces // 10, remaining * a.repair_budget)
            changes = refine(model, optimizer, evidence, a.max_faces, a.max_disks,
                             gaps=gaps, repair=queue is not None, reserve=reserve)
            del gaps
            evidence = Evidence(model)
            log(a, step=done, faces=len(model.faces), disks=len(model.owner), **changes, **report)
            report.pop("repair_cameras", None)
            tqdm.write(f"Step {done:,} • refinement {dict(changes, **report)}")
        del frame, surface
        row = torch.stack(list(terms.values()))
        if window is None:
            window, size = torch.zeros_like(row), 0
        window.add_(row)
        size += 1
        if done == 1 or done % 50 == 0 or done == a.steps:
            metrics = dict(zip(terms.keys(), (window/size).tolist()))
            log(a, step=done, faces=len(model.faces), disks=len(model.owner), **metrics)
            bar.set_postfix(loss=f"{metrics['loss']:.4f}", mesh=f"{metrics['mesh_pixel_fraction']:.1%}",
                            scan3cm=f"{metrics['lidar_within_3cm']:.1%}", disks=len(model.owner))
            window = None
        if done == 1000 or done % a.save_every == 0 or done == a.steps:
            snapshot(a, done, data, model, optimizer, evidence, paint, config, queue)
            if done < a.steps:
                log(a, **evaluate(a, data, model, done))
    export(a, model, data, paint)
    result = evaluate(a, data, model, a.steps)
    log(a, **result)
    return result


def main():
    a = arguments()
    if not torch.cuda.is_available() or a.gpu >= torch.cuda.device_count():
        raise RuntimeError(f"GPU {a.gpu} unavailable. Visible CUDA device count: {torch.cuda.device_count()}")
    torch.cuda.set_device(a.gpu)
    device = torch.device("cuda", a.gpu)
    import triton
    print(f"GPU {a.gpu} • {torch.cuda.get_device_name()} • Torch {torch.__version__} • Triton {triton.__version__}")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    a.output.mkdir(exist_ok=True, parents=True)
    with (a.output / ".training.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        joint = prepare_joint(a)
        check_kernels(device)
        data = DiskData(a.source, a.parent, a.output / "inputs", device, a.max_side,
                        joint=joint, plane_dir=a.plane_dir, reuse_inputs=a.reuse_inputs)
        started = time.monotonic()
        run(a, data)
        print(f"Finished in {(time.monotonic() - started)/3600:.2f} hours • {a.output}")


if __name__ == "__main__":
    main()
