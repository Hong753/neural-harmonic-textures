"""Fit OMeGa-style mesh-bound NHT disks to native RGB and metric LiDAR."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from nht_disk_losses import ssim
from omega_lidar import LidarData
from omega_model import OmegaModel, create_shader
from omega_refine import refine
from omega_regularize import MeshTerms
import omega_transfer
from prepare_nht_plane_evidence import write_atomic
from train_disk_nht import accumulate_color, evaluate, export, geometry, log, render, write_json


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("orange4f", "orange_office"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--continuous", type=Path, help="Full 120k Continuous run directory or checkpoint")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--steps", type=int, default=120_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--voxel", type=float, default=.01, help="Requested minimum grid spacing in metres")
    p.add_argument("--init-faces", type=int, default=16_000_000)
    p.add_argument("--max-faces", type=int, default=24_000_000)
    p.add_argument("--max-disks", type=int, default=32_000_000)
    p.add_argument("--vertex-scale", type=float, default=.02)
    p.add_argument("--max-offset", type=float, default=.03, help="Maximum vertex drift in metres")
    p.add_argument("--save-every", type=int, default=3000)
    p.add_argument("--no-lpips", action="store_true")
    a = p.parse_args(argv)
    a.source, a.output = (path.expanduser().resolve() for path in (a.source, a.output))
    if (a.steps < 2 or a.seed < 0 or a.save_every < 1 or
            not 1 <= a.init_faces <= min(a.max_faces, 20_000_000) or
            not a.max_faces <= a.max_disks or 36*a.max_disks + 4 >= 2**31 or
            any(not 0 < v < math.inf for v in (a.voxel, a.max_offset, a.vertex_scale))):
        p.error("Invalid schedule, metric dimensions or resource limits")
    if a.output.is_relative_to(a.source) or a.source.is_relative_to(a.output):
        p.error("Use a separate output directory outside the raw scene")
    return a


class Schedule:
    """Scale the 30k OMeGa schedule in update units, including edit intervals."""
    def __init__(self, steps):
        def at(t):
            return max(1, round(t * steps / 30_000))
        self.splat_start, self.end = at(500), at(15_000)
        self.splat_interval, self.mesh_interval = at(100), at(500)
        self.smooth_start, self.normal_start = at(1_000), at(3_000)
        self.prune_start, self.reset_interval = at(5_000), at(3_000)

    def edit(self, done):
        if self.splat_start < done < self.end and done % self.splat_interval == 0:
            return "mesh" if done > self.normal_start and done % self.mesh_interval == 0 else "splat"
        return None


class Evidence:
    """Accumulate per-view support, face-normal gradients and projected disk gradients."""
    def __init__(self, model, state=None):
        self.values = {}
        if state is None:
            self.reset(model, True)
        else:
            self.values = {k: v.to(model.vertices.device, copy=True) for k, v in state.items()}

    def reset(self, model, faces):
        for key in ("grad", "seen"):
            self.values[key] = model.vertices.new_zeros(len(model.owner))
        if faces:
            for key in ("score", "count", "conflict", "support"):
                self.values[key] = model.vertices.new_zeros(len(model.faces))

    @torch.no_grad()
    def add(self, model, surface, frame):
        state = self.values
        z, _, ids = surface
        idx, point = model.screen
        model.screen = None
        if point.grad is not None:
            # Convert camera-space gradients to a derivative in normalized image coordinates.
            factor = point.new_tensor([z.size(1), z.size(0)]) / (2.*frame["K"].diagonal()[:2])
            g = (point.grad[:, :2] * point[:, 2:] * factor).norm(dim=1)
            state["grad"][idx] += g
            state["seen"][idx] += (g > 0).float()
        marked = torch.zeros_like(state["score"], dtype=torch.bool)
        scan = frame["lidar"]
        known = (ids >= 0) & (scan > 0)
        # Count each camera once per face, regardless of projected area.
        for key, mask in (("support", (z-scan).abs() <= .03 + .005*scan),
                          ("conflict", z < scan - .10 - .04*scan)):
            marked.zero_()
            marked[ids[known & mask]] = True
            state[key] += marked
        if model.vertices.grad is not None:
            marked.zero_()
            marked[ids[ids >= 0]] = True
            hit = marked.nonzero().flatten()
            tri = model.faces[hit]
            a, b, c = model.vertices[tri].unbind(1)
            normal = F.normalize(torch.linalg.cross(b-a, c-a), dim=1)
            grad = model.vertices.grad[tri]
            score = (grad * normal[:, None]).sum(-1).abs().sum(-1)
            state["score"][hit] += score
            state["count"][hit] += (score > 0).float()

    def means(self):
        s = self.values
        return dict(s, score=s["score"]/s["count"].clamp_min(1), grad=s["grad"]/s["seen"].clamp_min(1))


def scan_losses(surface, frame):
    """Use the first mesh hit and the nearest return. Ignore unmatched depth layers."""
    z, normal, ids = surface
    scan = frame["lidar"]
    match = (ids >= 0) & (scan > 0) & ((z-scan).abs() < .10 + .04*scan)
    depth = F.smooth_l1_loss(z, scan, beta=.02, reduction="none")
    depth = (depth * match).sum() / match.sum().clamp_min(1)
    n = frame["normal"]
    valid = match & (n.square().sum(-1) > .5)
    diff = (normal - n).abs()
    # OMeGa's componentwise focal error with scanner normals.
    focal = (2 * (1 - torch.exp(-2 * diff)) * diff).mean(-1)
    return depth, (focal * valid).sum() / valid.sum().clamp_min(1)


def update(model, optimizer, evidence, ema, frame, step, schedule, a, scene_scale, paint, painting):
    done = step + 1
    model.schedule(optimizer, step, a.steps, scene_scale, warmup=schedule.smooth_start,
                   vertex_scale=a.vertex_scale)
    if model.vertices.requires_grad and model.mesh_terms is None:
        model.mesh_terms = MeshTerms(model.faces, len(model.vertices))
    rgb, alpha, _, _ = render(model, frame)
    gt = frame["rgb"]
    rgb_loss = .8 * (gt-rgb).abs().mean() + .2 * (1-ssim(rgb, gt))
    loss = rgb_loss
    depth = focal = lap = normal = loss.new_zeros(())
    surface = geometry(model, frame)
    if model.vertices.requires_grad:
        depth, focal = scan_losses(surface, frame)
        lap, normal = model.mesh_terms(model.vertices)
        loss = loss + depth + (40. / scene_scale)*lap + normal
        if done >= schedule.normal_start:
            loss = loss + .5*focal
    loss.backward()
    if done < schedule.end:
        evidence.add(model, surface, frame)
    else:
        model.screen = None
    if painting:
        paint = accumulate_color(paint, model, frame, surface)
    values = torch.stack((loss, rgb_loss, depth, focal, lap, normal, alpha.mean())).detach()
    if not torch.isfinite(values).all():
        raise FloatingPointError(f"Nonfinite loss at update {done}")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.constrain(a.max_offset)
    with torch.no_grad():
        for name, param in model.shader.named_parameters():
            ema[name].lerp_(param, .05)
    return values, paint


@torch.no_grad()
def adapt(model, optimizer, evidence, done, schedule, a, scene_scale):
    kind = schedule.edit(done)
    if kind:
        mesh = kind == "mesh"
        report = refine(model, optimizer, evidence.means(), mesh=mesh, max_faces=a.max_faces,
                        max_disks=a.max_disks, scene_scale=scene_scale,
                        prune_mesh=done >= schedule.prune_start)
        evidence.reset(model, mesh)
        event = dict(step=done, edit=kind, faces=len(model.faces), disks=len(model.owner), **report)
        log(a, **event)
        tqdm.write(json.dumps(event))
    if done < schedule.end and done % schedule.reset_interval == 0:
        model.opacity.clamp_max_(math.log(.1/.9))
        state = optimizer.state.get(model.opacity, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key].zero_()
        log(a, step=done, opacity_cap=.1)


@contextmanager
def use_ema(model, ema):
    shader = model.shader
    raw = {k: v.detach().clone() for k, v in shader.named_parameters()}
    try:
        shader.load_state_dict({**shader.state_dict(), **ema})
        yield
    finally:
        shader.load_state_dict({**shader.state_dict(), **raw})
        model.train()


def save(a, done, data, config, model, optimizer, evidence, ema, paint):
    name = "initial.pt" if done == 0 else "final.pt" if done == a.steps else "checkpoint.pt"
    target = a.output / name
    obj = dict(kind="omega_lidar", step=done, source=str(data.source), center=data.center.tolist(),
               config=config, model=model.state_dict(), optimizer=optimizer.state_dict(), ema=ema,
               evidence=evidence.values if 0 < done < Schedule(a.steps).end else None, paint=paint,
               cpu_rng=torch.get_rng_state(),
               gpu_rng=torch.cuda.get_rng_state(data.device) if data.device.type == "cuda" else None)
    write_atomic(target, lambda f: torch.save(obj, f))
    tqdm.write(f"Saved update {done:,} to {target}")


def restore(obj, device, shader):
    model = OmegaModel.restore(obj["model"], device, obj["config"]["shader"], shader=shader)
    opt = model.optimizer()
    opt.load_state_dict(obj["optimizer"])
    evidence = Evidence(model, obj["evidence"]) if obj["step"] < Schedule(obj["config"]["steps"]).end else None
    paint = obj["paint"].to(device, copy=True) if obj["paint"] is not None else None
    ema = {k: v.to(device, copy=True) for k, v in obj["ema"].items()}
    torch.set_rng_state(obj["cpu_rng"])
    if obj["gpu_rng"] is not None:
        torch.cuda.set_rng_state(obj["gpu_rng"], device)
    return model, opt, evidence, ema, paint, obj["step"]


def check_shader(shader, device):
    """Exercise the actual shader and 12-channel renderer before meshing."""
    xyz = torch.tensor([[-.8, -.6, 2.], [.8, -.6, 2.], [0., .9, 2.]], device=device)
    model = OmegaModel(xyz, torch.arange(3, device=device)[None], torch.ones_like(xyz), shader)
    with torch.no_grad():
        model.opacity.zero_()
    K = xyz.new_tensor([[18., 0., 8.], [0., 18., 8.], [0., 0., 1.]])
    pose = torch.eye(4, device=device)
    rgb, alpha, z, _ = model(K, pose, 16, 16)
    first, _, ids = geometry(model, dict(rgb=rgb, K=K, c2w=pose))
    if ids[8, 8] != 0 or abs(first[8, 8].item() - 2.) > 1.e-5:
        raise RuntimeError("Invalid triangle visibility or camera Z")
    from omega_lidar import _project
    scan, rows = _project(xyz.new_tensor([[0., 0., 3.], [0., 0., 2.]]), K, pose, 16, 16)
    if rows[8, 8] != 1 or scan[8, 8] != 2.:
        raise RuntimeError("LiDAR projection did not select the nearest return")
    (rgb.mean() + (alpha*z).mean() + first[8, 8]).backward()
    grads = [p.grad for p in (model.vertices, model.phases, model.opacity, *shader.parameters())]
    if (not torch.isfinite(rgb).all() or any(g is None or not torch.isfinite(g).all() for g in grads)
            or not grads[1].abs().max() > 0 or not grads[-1].abs().max() > 0):
        raise RuntimeError("Invalid NHT shader or disk gradients")
    model.zero_grad(set_to_none=True)
    print("NHT shader, tangent disk gradients, triangle depth and LiDAR projection passed", flush=True)


def setup(a, data):
    from nht_disk_init import initial_mesh
    keys = ("scene", "steps", "seed", "voxel", "init_faces", "max_faces", "max_disks",
            "vertex_scale", "max_offset")
    config = dict(version=1, inputs=data.identity, train_views=len(data.train),
                  held_out_views=len(data.val), scene_scale=data.scene_scale,
                  schedule=vars(Schedule(a.steps)), **{k: getattr(a, k) for k in keys})
    path = next((a.output / name for name in ("final.pt", "checkpoint.pt", "initial.pt")
                 if (a.output / name).is_file()), None)
    if a.resume:
        if path is None:
            raise FileNotFoundError("No OMeGa snapshot to resume. Use train for first initialization.")
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        saved = obj["config"]
        if (obj.get("kind") != "omega_lidar" or any(saved.get(k) != v for k, v in config.items())
                or not 0 <= obj["step"] <= a.steps):
            raise ValueError("OMeGa run, scan, cameras or schedule differ from checkpoint")
        if a.continuous:
            checkpoint = omega_transfer.find_continuous(a.output.parent, a.continuous)
            if omega_transfer.signature(checkpoint) != saved["continuous"]:
                raise ValueError("Continuous override disagrees with the saved initialization")
        print(f"Restoring {path} at update {obj['step']:,}", flush=True)
        shader = create_shader(saved["shader"], data.device)
        return saved, restore(obj, data.device, shader)
    if path is not None or (a.output / "training.jsonl").exists():
        raise FileExistsError(f"Preserving existing run at {a.output}. Use resume or another OUTPUT.")
    root = Path("/data/3dgs_outputs") / a.scene
    checkpoint = omega_transfer.find_continuous(root, a.continuous)
    print(f"Continuous appearance source {checkpoint}", flush=True)
    config.update(continuous=omega_transfer.signature(checkpoint),
                  shader=omega_transfer.shader_config(checkpoint, data))
    shader = create_shader(config["shader"], data.device)
    check_shader(shader, data.device)
    print(f"Meshing raw points3D.bin with up to {a.init_faces:,} seed faces", flush=True)
    arrays = initial_mesh(data, a.output, max_faces=a.init_faces, voxel=a.voxel)
    info = json.loads((a.output / "initial_mesh.json").read_text())
    print(f"Actual grid {1000*info['effective_voxel_m']:.2f} mm, "
          f"{len(arrays[0]):,} vertices, {len(arrays[1]):,} faces", flush=True)
    model = OmegaModel(*(torch.as_tensor(x, device=data.device) for x in arrays), shader)
    del arrays
    stats = omega_transfer.initialize(model, checkpoint, data)
    if stats["checkpoint"] != config["continuous"]:
        raise RuntimeError("Continuous checkpoint changed during initialization")
    if stats["match_fraction"] < .1:
        print("Warning: fewer than 10% of seed disks matched. Inspect step 0 and transfer.json.", flush=True)
    write_json(a.output / "transfer.json", stats)
    write_json(a.output / "config.json", config)
    ema = {k: v.detach().clone() for k, v in shader.named_parameters()}
    state = (model, model.optimizer(), Evidence(model), ema, None)
    save(a, 0, data, config, *state)
    return config, (*state, 0)


def run(a, data):
    torch.manual_seed(a.seed)
    config, (model, opt, evidence, ema, paint, start) = setup(a, data)
    schedule = Schedule(a.steps)
    print(f"{len(data.train):,} training / {len(data.val):,} held out, "
          f"{len(model.faces):,} faces, {len(model.owner):,} disks", flush=True)
    if start == 0:
        with use_ema(model, ema):
            evaluate(a, data, model, 0, scan_metrics=True)
    if start < a.steps:
        print("Preparing per-return LiDAR normals and nearest-hit supervision", flush=True)
        data.scan()
    order = None
    progress = tqdm(range(start, a.steps), initial=start, total=a.steps, desc="OMeGa + NHT")
    for step in progress:
        done = step + 1
        epoch, pos = divmod(step, len(data.train))
        if order is None or pos == 0:
            order = np.random.default_rng(a.seed + epoch).permutation(data.train)
        i = int(order[pos])
        painting = step >= max(a.steps-len(data.train), schedule.end)
        values, paint = update(model, opt, evidence, ema, data.frame(i), step, schedule, a,
                               data.scene_scale, paint, painting)
        if done < schedule.end:
            adapt(model, opt, evidence, done, schedule, a, data.scene_scale)
        else:
            evidence = None
        if done == 1 or done % 50 == 0:
            total, rgb, depth, focal, lap, normal, alpha = values.tolist()
            progress.set_postfix(loss=f"{total:.4f}", alpha=f"{alpha:.3f}",
                                 faces=f"{len(model.faces):,}", disks=f"{len(model.owner):,}")
            log(a, step=done, view=data.names[i], loss=total, rgb=rgb, lidar_depth=depth,
                lidar_normal=focal, laplacian=lap, consistency=normal, alpha=alpha,
                faces=len(model.faces), disks=len(model.owner),
                peak_gib=torch.cuda.max_memory_allocated(data.device)/2**30 if model.vertices.is_cuda else None)
        if done in (1000, a.steps) or done % a.save_every == 0:
            save(a, done, data, config, model, opt, evidence, ema, paint)
        if done < a.steps and (done in (1000, 3000, 7000) or done % 12000 == 0):
            with use_ema(model, ema):
                evaluate(a, data, model, done, scan_metrics=True)
    # A completed .pt can also be resumed to finish an interrupted export/evaluation.
    del opt, evidence
    export(a, model, data, paint)
    with use_ema(model, ema):
        evaluate(a, data, model, a.steps, scan_metrics=True)


def main():
    a = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU in the nht-a100 environment")
    torch.cuda.set_device(0)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda", 0)
    print(f"{torch.cuda.get_device_name()} · {a.source} · {a.steps:,} additional updates", flush=True)
    a.output.mkdir(exist_ok=True, parents=True)
    with (a.output / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another trainer is writing {a.output}") from None
        data = LidarData(a.source, a.output / "scan", device)
        run(a, data)


if __name__ == "__main__":
    main()
