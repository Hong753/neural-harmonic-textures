"""MILo-style surface refinement of a trained native Continuous NHT scene."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from milo_losses import WEIGHTS, loss_terms
from milo_growth import grow, rebuild
from milo_model import MiloModel, read_continuous
from milo_sampling import select
from milo_surface import extract, triangulate
from nht_disk_surface import render_surface
from omega_lidar import LidarData
from omega_transfer import find_continuous, signature
from prepare_nht_plane_evidence import write_atomic
from train_disk_nht import log, write_json


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("orange4f", "orange_office"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--continuous", type=Path, help="Native 120k run directory or rank-0 checkpoint")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dense", action="store_true", help="Stream surface extraction and adaptively add mesh sites")
    p.add_argument("--steps", type=int)
    p.add_argument("--warmup", type=int, default=1000, help="Initial signed-field-only updates")
    p.add_argument("--pivot-gaussians", type=int,
                   help="Number of nine-site owners. All Gaussians remain in the renderer.")
    p.add_argument("--max-pivot-gaussians", type=int, help="Upper bound after adaptive growth in dense mode")
    p.add_argument("--grow-count", type=int, default=500_000, help="Maximum extra mesh Gaussians per round")
    p.add_argument("--grow-every", type=int, default=4000, help="Grow through two thirds of training, 0 disables")
    p.add_argument("--growth-views", type=int, default=256, help="Diagnostic training cameras per round, 0 for all")
    p.add_argument("--triangulator", choices=("auto", "tetgenpy", "scipy"), default="auto")
    p.add_argument("--rebuild-every", type=int, default=2000)
    p.add_argument("--fusion-views", type=int, default=0, help="Initial training views (0 for all)")
    p.add_argument("--refresh-every", type=int, default=4000, help="0 disables depth refresh")
    p.add_argument("--refresh-views", type=int, default=256, help="Training views on refresh (0 for all)")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--paint-views", type=int, default=256, help="Training photos for PLY colors (0 for all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-lpips", action="store_true")
    a = p.parse_args(argv)
    a.streamed = a.dense
    if a.steps is None:
        a.steps = 24_000 if a.dense else 12_000
    if a.pivot_gaussians is None:
        a.pivot_gaussians = 2_000_000 if a.dense else 600_000
    if a.max_pivot_gaussians is None:
        a.max_pivot_gaussians = 4_000_000 if a.dense else a.pivot_gaussians
    if not a.dense and a.max_pivot_gaussians != a.pivot_gaussians:
        p.error("Use --dense to enable adaptive growth")
    if (not 0 <= a.warmup < a.steps or a.rebuild_every <= 0 or a.save_every <= 0 or
            not 1 <= a.pivot_gaussians <= a.max_pivot_gaussians <= (4_000_000 if a.dense else 2_000_000) or
            a.grow_every < 0 or a.grow_count < 1 or a.growth_views < 0 or a.growth_views == 1 or
            min(a.fusion_views, a.refresh_views, a.refresh_every, a.paint_views, a.seed) < 0):
        p.error("Check pivot count, growth settings, intervals, seed, training steps and view counts")
    a.source, a.output = [path.expanduser().resolve() for path in (a.source, a.output)]
    if a.output.is_relative_to(a.source) or a.source.is_relative_to(a.output):
        p.error("Keep output separate from the raw capture")
    return a


def config_for(a, data):
    keys = ("scene", "steps", "warmup", "pivot_gaussians", "rebuild_every", "fusion_views",
            "refresh_every", "refresh_views", "seed")
    if a.dense:
        keys += ("streamed", "max_pivot_gaussians", "grow_count", "grow_every", "growth_views")
    return dict(version=1, inputs=data.identity, train_views=len(data.train), val_views=len(data.val),
                weights=WEIGHTS, **{key: getattr(a, key) for key in keys})


def snapshot(a, data, model, optimizer, config, done):
    name = "initial.pt" if done == 0 else "final.pt" if done == a.steps else "checkpoint.pt"
    state = dict(kind="milo_lidar", version=1, source=str(data.source), center=data.center.tolist(),
                 step=done, config=config, shader=model.shader_config, frame=model.frame,
                 model=model.state_dict(), optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(),
                 gpu_rng=torch.cuda.get_rng_state(data.device) if model.base_means.is_cuda else None)
    write_atomic(a.output / name, lambda f: torch.save(state, f))
    tqdm.write(f"Saved {a.output / name} at update {done:,}")


def resume(a, data, file, config):
    obj = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
    if obj.get("kind") != "milo_lidar" or not 0 <= obj["step"] <= a.steps:
        raise ValueError("Expected a compatible MILo snapshot")
    saved = obj["config"]
    if a.dense != saved.get("streamed", False):
        raise ValueError("Resume with the same dense or standard launch mode")
    mismatch = [k for k, v in config.items() if saved.get(k) != v]
    if mismatch:
        raise ValueError(f"Capture or MILo configuration changed: {', '.join(mismatch)}")
    if a.continuous and signature(find_continuous(a.output.parent, a.continuous)) != saved["continuous"]:
        raise ValueError("Continuous source override differs from the initialization")
    model = MiloModel.from_snapshot(obj, data.device)
    optimizer = model.optimizer()
    optimizer.load_state_dict(obj["optimizer"])
    torch.set_rng_state(obj["cpu_rng"])
    if obj["gpu_rng"] is not None:
        torch.cuda.set_rng_state(obj["gpu_rng"], data.device)
    print(f"Restored {file} at update {obj['step']:,}", flush=True)
    return model, optimizer, saved, obj["step"]


def check_surface(K, backend, streamed=False):
    """Exercise Delaunay, marching and first-hit autograd before a large fusion."""
    xyz = K.new_tensor([[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.], [0., 0., 3.]])
    xyz.requires_grad_()
    signed = K.new_tensor([.5, .5, .5, -.5], requires_grad=True)
    cells = triangulate(xyz, backend=backend)
    if streamed:
        from milo_cull import visible_cells
        from milo_surface import extract_streamed
        cells = visible_cells(xyz, cells, signed, K, torch.eye(4, device=K.device), 16, 16)
        vertices, faces = extract_streamed(xyz, cells, signed)
    else:
        vertices, faces = extract(xyz, cells, signed)
    z, _, ids = render_surface(vertices, faces, K, torch.eye(4, device=K.device), 16, 16)
    grads = torch.autograd.grad(z[8, 8], (xyz, signed))
    if (ids[8, 8] < 0 or abs(z[8, 8].item() - 2.) > 1e-5 or
            any(not g.isfinite().all() or not g.abs().max() > 0 for g in grads)):
        raise RuntimeError("MILo surface depth or gradient check failed")


def preflight(model, backend):
    """Run tiny CUDA jobs using the real NHT shader before multi-view fusion."""
    from gsplat.nht import nht_fused_supported
    from milo_fusion import _integrate_gpu
    from omega_lidar import _project
    supported, reason = nht_fused_supported(model.shader, for_training=True)
    if not supported:
        raise RuntimeError(f"Native fused NHT support is required: {reason}")
    x = model.base_means.new_tensor
    K = x([[20., 0., 8.], [0., 20., 8.], [0., 0., 1.]])
    pose = torch.eye(4, device=K.device)
    pose[:3, :3] = model.rotation.T
    pose[:3, 3] = -model.rotation.T @ model.shift / model.unit
    means = x([[-.06, -.03, 1.5], [.12, .04, 1.7]]).requires_grad_()
    raw = dict(means=means, scales=x([[.22,.15,.10],[.18,.12,.25]]).log(),
               quats=x([[1., .14, .28, .12], [1., -.24, .13, -.1]]),
               opacities=x([.4, .7]).logit(), features=model.base_features[:2].detach())
    inputs = [means]
    if model.shader.backbone.params.requires_grad:
        inputs.extend([raw["features"].requires_grad_(), model.shader.backbone.params])
    rgb, alpha = model.rgb(K, pose, 16, 16, raw)
    depth, _ = model.depth(K, pose, 16, 16, raw)
    grad_rgb = torch.autograd.grad(rgb.mean(), inputs)
    grad_z = torch.autograd.grad(depth[alpha > .1].mean(), means)[0]
    if (not (alpha > .1).any() or not torch.isfinite(rgb).all() or not torch.isfinite(depth).all()
            or any(not g.isfinite().all() or not g.abs().max() > 0 for g in (*grad_rgb, grad_z))):
        raise RuntimeError("NHT RGB/depth GPU forward or gradient check failed")
    sites = x([[0.,0.,1.99],[.02,0.,2.01],[0.,.04,2.],[0.,0.,1.95],[.05,.05,2.1]])
    eye = torch.eye(4, device=K.device)
    scan = _project(sites, K, eye, 16, 16)[0]
    accum = sites.new_zeros((3, len(sites)))
    _integrate_gpu(sites, sites.new_full((len(sites),), .06), K, eye, scan,
                   torch.full_like(scan, 2.), accum)
    if not accum.isfinite().all() or not (accum[2] > 0).any():
        raise RuntimeError("Depth fusion GPU check failed")
    check_surface(K, backend, model.streamed)
    print("NHT RGB and depth gradients, scan projection, fusion and mesh gradients passed", flush=True)


def setup(a, data):
    config = config_for(a, data)
    file = next((a.output/name for name in ("final.pt", "checkpoint.pt", "initial.pt")
                 if (a.output/name).is_file()), None)
    seed = a.output/"fused_seed.pt"
    if file:
        if not a.resume:
            raise FileExistsError(f"Preserving {file}. Use resume or set OUTPUT to a new run.")
        return resume(a, data, file, config)
    if a.resume and not seed.is_file():
        raise FileNotFoundError("No snapshot or fused MILo seed yet. Use train for first initialization.")
    if (a.output/"training.jsonl").exists():
        raise FileExistsError("Training log without a checkpoint. Preserve it and choose a fresh OUTPUT.")
    path = find_continuous(Path("/data/3dgs_outputs")/a.scene, a.continuous)
    print(f"Continuous appearance and geometry source {path}", flush=True)
    model, config["continuous"] = read_continuous(path, data)
    model.streamed = a.streamed
    if model.base_means.is_cuda:
        preflight(model, a.triangulator)
    if seed.is_file():
        saved = torch.load(seed, map_location="cpu", mmap=True, weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"Fused seed does not match inputs or settings. Choose another OUTPUT than {a.output}")
        model.attach(saved["selected"].to(data.device, copy=True))
        with torch.no_grad():
            for key in ("target", "confidence", "field"):
                getattr(model, key).copy_(saved[key])
        print(f"Reusing {seed}", flush=True)
    else:
        selected = select(*model.metric(), model.base_opacities.sigmoid(), data, a.pivot_gaussians, a.seed)
        model.attach(selected)
        print(f"{len(selected):,} Gaussian owners · {len(model.field):,} sites · "
              f"{model.count:,} RGB Gaussians", flush=True)
        model.fuse(data, views=a.fusion_views, initial=True)
        payload = dict(config=config, selected=selected, target=model.target,
                       confidence=model.confidence, field=model.field.detach())
        write_atomic(seed, lambda f: torch.save(payload, f))
        print(f"Saved {seed} before triangulation", flush=True)
    rebuild(model, a.triangulator)
    with torch.no_grad():
        vertices, faces = model.mesh()
        print(f"Initial MILo mesh · {len(vertices):,} vertices · {len(faces):,} faces", flush=True)
        write_json(a.output/"initial_mesh.json", dict(vertices=len(vertices), faces=len(faces),
                   tetrahedra=len(model.cells), pivot_owners=len(model.selected), sites=len(model.field),
                   gaussians=model.count, observed_fraction=float((model.confidence>0).float().mean())))
        del vertices, faces
    optimizer = model.optimizer()
    write_json(a.output/"config.json", config)
    snapshot(a, data, model, optimizer, config, 0)
    return model, optimizer, config, 0


def optimize(model, optimizer, frame, step, a):
    model.schedule(optimizer, step, a.steps, a.warmup)
    K, pose = frame["K"], frame["c2w"]
    h, w = frame["rgb"].shape[:2]
    raw = model.splats()
    rgb, _ = model.rgb(K, pose, w, h, raw)
    depth, alpha = model.depth(K, pose, w, h, raw)
    vertices, faces = model.mesh((K, pose, w, h)) if model.streamed else model.mesh()
    surface = render_surface(vertices, faces, K, pose, w, h)
    losses = loss_terms(rgb, depth, alpha, surface, frame, model.sdf(), model.target, model.confidence)
    if not torch.isfinite(losses["total"]):
        raise FloatingPointError(f"Nonfinite loss at update {step+1}")
    losses["total"].backward()
    # Clip the field separately from geometry to avoid occasional grazing
    # intersections overwhelming updates on otherwise reliable surfaces.
    for group in optimizer.param_groups:
        torch.nn.utils.clip_grad_norm_(group["params"], 5., error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.constrain()
    return {k: v.detach() for k, v in losses.items()}, len(vertices), len(faces)


def run(a, data):
    from milo_evaluate import evaluate, export
    torch.manual_seed(a.seed)
    model, optimizer, config, start = setup(a, data)
    print(f"Continuous + MILo · {model.count:,} Gaussians · {len(model.field):,} sites · "
          f"{len(data.train):,} train / {len(data.val):,} held out", flush=True)
    if start == 0:
        evaluate(a, data, model, 0)
    order = None
    model.train()
    progress = tqdm(range(start, a.steps), initial=start, total=a.steps, desc="MILo + NHT")
    for step in progress:
        done = step+1
        epoch, pos = divmod(step, len(data.train))
        if order is None or pos == 0:
            order = np.random.default_rng(a.seed+epoch).permutation(data.train)
        if step == a.warmup:
            tqdm.write(f"Step {step:,} · enabling selected Gaussian positions, rotations and scales")
        if a.refresh_every and step > 0 and step % a.refresh_every == 0:
            model.fuse(data, views=a.refresh_views)
        added = 0
        if (a.dense and a.grow_every and a.warmup < step and step*3 <= a.steps*2
                and step % a.grow_every == 0):
            added = grow(model, optimizer, data, a, step)
            log(a, event="growth", step=step, added=added, pivot_owners=len(model.selected),
                sites=len(model.field))
        if added or (step > a.warmup and step % a.rebuild_every == 0):
            rebuild(model, a.triangulator)
        i = int(order[pos])
        values, nv, nf = optimize(model, optimizer, data.frame(i), step, a)
        if done == 1 or done % 25 == 0:
            vals = {k: float(v) for k, v in values.items()}
            geometry = dict(view_vertices=nv, view_faces=nf) if a.streamed else dict(vertices=nv, faces=nf)
            progress.set_postfix(loss=f"{vals['total']:.4f}", rgb=f"{vals['rgb']:.4f}",
                                 **{"view_faces" if a.streamed else "faces": f"{nf:,}"})
            log(a, step=done, image=data.names[i], **geometry, **vals,
                pivot_owners=len(model.selected), sites=len(model.field), tetrahedra=len(model.cells),
                peak_gib=torch.cuda.max_memory_allocated(data.device)/2**30 if model.base_means.is_cuda else None)
        if done == a.steps or done == a.warmup or done % a.save_every == 0:
            snapshot(a, data, model, optimizer, config, done)
        if done < a.steps and (done == a.warmup or done % 2000 == 0):
            evaluate(a, data, model, done)
            model.train()
    del optimizer
    # The self-contained final snapshot also allows restarting interrupted export/metrics.
    export(a, data, model)
    evaluate(a, data, model, a.steps)


def main():
    a = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU in the nht-a100 environment")
    torch.cuda.set_device(0)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    print(f"{torch.cuda.get_device_name()} · {a.source} · {a.steps:,} additional updates", flush=True)
    a.output.mkdir(exist_ok=True, parents=True)
    with (a.output/".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another trainer is writing {a.output}") from None
        data = LidarData(a.source, a.output/"scan", torch.device("cuda", 0))
        run(a, data)


if __name__ == "__main__":
    main()
