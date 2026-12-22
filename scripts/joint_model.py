"""Shared Gaussian geometry for the scratch NHT and MILo objectives."""

from contextlib import contextmanager
import math
from types import SimpleNamespace

import torch
from torch import nn

from joint_init import initialize, make_optimizers
import joint_lidar_pairs as pairs
from milo_model import MiloModel
from nht_discrete_lidar import LidarSplitGrowth
from nht_position_policy import PositionPolicy
from omega_model import create_shader
from prepare_nht_plane_evidence import write_atomic


class JointModel(MiloModel):
    """Gaussian pivot boxes follow the splats. Optional LiDAR pairs stay in the scan frame."""

    def __init__(self, base, shader, config, frame):
        nn.Module.__init__(self)
        self.frame, self.shader_config = frame, config
        self.gaussians = nn.ParameterDict(base)
        self.shader = shader.requires_grad_(True).train()
        self._init_geometry(frame)
        self.streamed = True

    train = nn.Module.train
    attach = MiloModel._attach_field

    # The Continuous growth code replaces Parameters when resizing the cloud.
    # Always resolve the current rows, including for inherited metric transforms.
    @property
    def base_means(self):
        return self.gaussians["means"]

    @property
    def base_scales(self):
        return self.gaussians["scales"]

    @property
    def base_quats(self):
        return self.gaussians["quats"]

    @property
    def base_opacities(self):
        return self.gaussians["opacities"]

    @property
    def base_features(self):
        return self.gaussians["features"]

    def _active(self):
        return tuple(self.gaussians[k].index_select(0, self.selected)
                     for k in ("means", "scales", "quats"))

    def splats(self):
        return self.gaussians

    @torch.no_grad()
    def measurements(self, data, views, sites, *, rows=None):
        target, weight = super().measurements(data, views, sites)
        # The first fusion has zero prior confidence. Partial refreshes must
        # never overwrite real observations from an earlier camera batch.
        if hasattr(self, "plane_anchors") and (rows is not None or not self.confidence.any()):
            from joint_wm_field import supplement
            owners = self.selected if rows is None else rows
            return supplement(self, data, owners, sites, target, weight)
        return target, weight

    def field_optimizer(self):
        group = dict(params=[self.field], name="field", lr=.015, initial_lr=.015)
        groups = [group]
        if self.lidar_shift is not None:
            groups.append(pairs.group(self.lidar_shift))
        return torch.optim.Adam(groups, eps=1e-9, fused=self.field.is_cuda)

    @torch.no_grad()
    def viewer_state(self, ema):
        state = {"base_" + k: v.detach() for k, v in self.gaussians.items()}
        state.update({"shader." + k: ema.get(k, v) for k, v in self.shader.state_dict().items()})
        if len(self.selected):
            for name in ("field", "target", "confidence", "selected", "cells", "site_factor"):
                value = getattr(self, name)
                if value is not None:
                    state[name] = value.detach()
            # Legacy MILo readers apply deltas to a frozen checkpoint. Here the
            # Gaussian geometry already contains all updates. Share zero storage.
            zero = self.base_means.new_zeros((len(self.selected), 3))
            state.update(displacement=zero, log_stretch=zero, spin=zero)
            pairs.save_pairs(self, state)
        return state


def _growth(a, data, state=None):
    points = data.scan()[0].detach().cpu().numpy()
    ids = None if state is None else state["ids"].numpy()
    g = LidarSplitGrowth(points, ids, mode="continuous", seed=a.seed)
    if state is not None:
        g.selection_rng.bit_generator.state = state["selection"]
        g.placement_rng.bit_generator.state = state["placement"]
        for key in ("initial_count", "events", "pruned_total", "cloned_total"):
            setattr(g, key, state[key])
    return g


def _growth_state(g):
    if g is None:
        return None
    return dict(ids=torch.from_numpy(g.active_ids), selection=g.selection_rng.bit_generator.state,
                placement=g.placement_rng.bit_generator.state, initial_count=g.initial_count,
                events=g.events, pruned_total=g.pruned_total, cloned_total=g.cloned_total)


def fresh(a, data):
    base, cfg, frame, scale = initialize(data, a.seed)
    model = JointModel(base, create_shader(cfg, data.device), cfg, frame)
    opts, shader = make_optimizers(model.gaussians, model.shader, scale)
    ema = {k: v.detach().clone() for k, v in model.shader.named_parameters()}
    return SimpleNamespace(model=model, opts=opts, decoder=shader, ema=ema, field=None,
                           growth=_growth(a, data), done=0)


def save(a, data, run, config):
    model, done = run.model, run.done
    path = a.output / ("initial.pt" if done == 0 else "final.pt" if done == a.steps else "checkpoint.pt")
    state = dict(kind="milo_lidar", version=1, joint=True, mesh_ready=bool(len(model.selected)),
                 step=done, config=config, center=data.center.tolist(), source=str(data.source),
                 frame=model.frame, shader=model.shader_config, model=model.viewer_state(run.ema),
                 live_shader=model.shader.state_dict(), growth=_growth_state(run.growth),
                 cpu_rng=torch.get_rng_state(),
                 gpu_rng=torch.cuda.get_rng_state(data.device) if model.base_means.is_cuda else None)
    if config.get("wm_spawn"):
        anchors = getattr(model, "plane_anchors", None)
        state["plane_anchors"] = anchors if anchors is not None else model.base_means.new_empty(0, 6)
        state["plane_start"] = model.count - len(state["plane_anchors"])
    if done < a.steps:
        state.update(optimizers={k: opt.state_dict() for k, opt in run.opts.items()},
                     decoder=run.decoder.state_dict(), field=run.field.state_dict() if run.field else None)
        if model.lidar_pairs is not None:
            state["lidar_links"] = model.lidar_links
    write_atomic(path, lambda f: torch.save(state, f))
    print(f"Saved {path} at {done:,} updates", flush=True)


def restore(a, data, path, config):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (not ck.get("joint") or ck.get("kind") != "milo_lidar" or ck.get("version") != 1
            or ck.get("config") != config or not 0 <= ck["step"] <= a.steps):
        raise ValueError("Resume requires a matching scratch run, capture, layout and training schedule")
    done = ck["step"]
    if (ck["mesh_ready"] != (done >= a.mesh) or (ck["growth"] is not None) != (done < a.geometry)):
        raise ValueError("Checkpoint does not match its recorded training phase")
    saved = ck["model"]

    def load(key):
        return saved[key].to(data.device, copy=True)

    base = {k[5:]: load(k) for k in saved if k.startswith("base_")}
    model = JointModel(base, create_shader(ck["shader"], data.device), ck["shader"], ck["frame"])
    if config.get("wm_spawn"):
        anchors = ck.get("plane_anchors")
        if (not torch.is_tensor(anchors) or anchors.ndim != 2 or anchors.shape[1] != 6
                or len(anchors) > model.count or model.count-len(anchors) != ck.get("plane_start")
                or (len(anchors) and done < a.spawn_early[0])):
            raise ValueError("Checkpoint is missing valid plane anchors for the spawned Gaussian rows")
        if len(anchors):
            from joint_wm_field import register
            rows = torch.arange(ck["plane_start"], model.count, device=data.device)
            register(model, rows, anchors.to(data.device, copy=True))
    model.shader.load_state_dict(ck["live_shader"])
    ema = {k: load("shader." + k) for k, _ in model.shader.named_parameters()}
    opts, shader = make_optimizers(model.gaussians, model.shader, data.scene_scale * model.unit)
    field = growth = None
    if done < a.geometry:
        growth = _growth(a, data, ck["growth"])
        if len(growth.active_ids) != model.count:
            raise ValueError("Gaussian ancestry does not match checkpoint")
    if ck["mesh_ready"]:
        model.attach(load("selected"))
        with torch.no_grad():
            model.field.copy_(saved["field"])
        for key in ("cells", "target", "confidence", "site_factor"):
            if key in saved:
                setattr(model, key, load(key))
        pairs.restore_pairs(model, saved)
        if model.lidar_pairs is not None:
            if not config.get("adaptive_lidar") or done < a.lidar_passes[0]:
                raise ValueError("Unexpected LiDAR sites in joint checkpoint")
            if done < a.steps:
                links = ck["lidar_links"]
                if (links.dtype != torch.int32 or links.ndim != 2 or links.shape[1] != 2
                        or (links < 0).any() or (links[:, 0] >= len(model.lidar_pairs)).any()
                        or (links[:, 1] >= len(model.cells)).any()):
                    raise ValueError("Invalid LiDAR cell links")
                model.lidar_links = links.to(data.device, copy=True)
        field = model.field_optimizer()
    if done < a.steps:
        for k, opt in opts.items():
            opt.load_state_dict(ck["optimizers"][k])
        shader.load_state_dict(ck["decoder"])
        if field is not None:
            field.load_state_dict(ck["field"])
    torch.set_rng_state(ck["cpu_rng"])
    if model.base_means.is_cuda:
        torch.cuda.set_rng_state(ck["gpu_rng"], data.device)
    return SimpleNamespace(model=model, opts=opts, decoder=shader, ema=ema, field=field,
                           growth=growth, done=done)


@contextmanager
def averaged(run):
    shader = run.model.shader
    params = dict(shader.named_parameters())
    live = {k: v.detach().clone() for k, v in params.items()}
    mode = run.model.training
    try:
        run.model.eval()
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(run.ema[k])
            yield
    finally:
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(live[k])
        run.model.train(mode)


def _cosine(t):
    return .55 + .45 * math.cos(math.pi * min(1., max(0., t)))


def schedule(a, run):
    """Configure the next update. done is the number of completed updates."""
    step, model = run.done, run.model
    color_only = step >= a.color
    policy = PositionPolicy("warmup", a.fixed, a.ramp)
    for k, opt in run.opts.items():
        group = opt.param_groups[0]
        lr = group["initial_lr"]
        if k == "means":
            lr = policy.learning_rate(step, a.steps, lr)
        elif k == "features":
            lr *= _cosine(step/(a.steps-1))
        else:
            lr *= _cosine((step-a.mesh)/(a.color-a.mesh))
        if color_only and k != "features":
            lr = 0.
        group["lr"] = lr
        model.gaussians[k].requires_grad_(bool(lr > 0))
    decoder = run.decoder.param_groups[0]
    decoder["lr"] = decoder["initial_lr"] * _cosine(step/(a.steps-1))
    if run.field is not None:
        for group in run.field.param_groups:
            group["lr"] = 0. if color_only else group["initial_lr"] * _cosine((step-a.mesh)/(a.color-a.mesh))
            group["params"][0].requires_grad_(not color_only)


@torch.no_grad()
def update(run):
    model = run.model
    active = [o for o in run.opts.values() if o.param_groups[0]["lr"]] + [run.decoder]
    if run.field is not None and model.field.requires_grad:
        active.append(run.field)
    for opt in active:
        for group in opt.param_groups:
            if group["name"] != "features":
                torch.nn.utils.clip_grad_norm_(group["params"], 5., error_if_nonfinite=True)
    for opt in active:
        opt.step()
        opt.zero_grad(set_to_none=True)
    if run.field is not None and model.field.requires_grad:
        model.field.clamp_(-3., 3.)
        if model.lidar_shift is not None:
            model.lidar_shift.clamp_(-3., 3.)
    for k, p in model.shader.named_parameters():
        run.ema[k].lerp_(p.detach(), .05)
    run.done += 1
