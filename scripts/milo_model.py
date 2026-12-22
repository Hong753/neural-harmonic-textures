"""Dense Continuous NHT rendering and a differentiable MILo surface.

Camera poses, mesh vertices, and LiDAR are centered metric COLMAP coordinates.
The original splats and the view-dependent decoder stay in the checkpoint's
normalized frame. Only geometry deltas on the selected rows are optimized.
"""
import math

from scipy.spatial.transform import Rotation
import torch
from torch import nn
import torch.nn.functional as F

import milo_surface as surface
import joint_lidar_pairs as pairs
from nht_prior_depth_render import render_prior_depth
from omega_model import create_shader
import omega_transfer as continuous


def quaternion_product(q, r):
    """Hamilton product, real component first."""
    s, u = q[..., :1], q[..., 1:]
    t, v = r[..., :1], r[..., 1:]
    return torch.cat((s*t - (u*v).sum(-1, keepdim=True),
                      s*v + t*u + torch.linalg.cross(u.expand_as(v), v)), -1)


def frame_transform(meta, data):
    A, shift, scale = continuous._scene_frame(meta, data)
    R = A / scale
    qw = Rotation.from_matrix(R.T).as_quat()[[3, 0, 1, 2]]
    return dict(rotation=R.tolist(), inverse_quat=qw.tolist(), shift=shift.tolist(), scale=scale)


def read_continuous(path, data):
    """Check legacy/new camera manifests and retain every NHT channel and Gaussian."""
    stamp = continuous.signature(path)
    config = continuous.shader_config(path, data)
    frame = frame_transform(continuous._probe(path), data)
    ck = continuous._load(path)
    if ck.get("appearance_renderer", "native") != "native":
        raise ValueError("Expected a native Continuous checkpoint")
    shader = create_shader(config, data.device)
    ema = continuous._restore_shader(shader, ck)
    shader.requires_grad_(False).eval()
    raw = ck["splats"]
    n = len(raw["means"])
    fields = dict(means=(3,), scales=(3,), quats=(4,), opacities=(), features=(48,))
    if not n or any(tuple(raw[k].shape) != (n, *size) for k, size in fields.items()):
        raise ValueError("Expected native 48-feature Continuous splats")
    base = {}
    for k in fields:
        value = raw[k].to(data.device, dtype=torch.float16 if k == "features" else torch.float32,
                          copy=True).contiguous()
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite input in {k}")
        base[k] = value
    if not (base["quats"].norm(dim=-1) > 1e-8).all():
        raise ValueError("Invalid zero-length Continuous quaternion")
    if stamp != continuous.signature(path):
        raise RuntimeError("Continuous input changed during loading")
    print(f"Loaded all {n:,} Gaussians with {'EMA' if ema else 'saved'} NHT decoder", flush=True)
    return MiloModel(base, shader, config, frame), stamp


class MiloModel(nn.Module):
    def __init__(self, base, shader, config, frame):
        super().__init__()
        self.frame = frame
        self.shader_config = config
        self.shader = shader.requires_grad_(False).eval()
        for key, value in base.items():
            self.register_buffer("base_" + key, value)
        self._init_geometry(frame)

    def _init_geometry(self, frame):
        for key in ("rotation", "shift", "inverse_quat"):
            self.register_buffer(key, self.base_means.new_tensor(frame[key]), persistent=False)
        self.unit = float(frame["scale"])
        self.register_buffer("selected", torch.empty(0, device=self.base_means.device, dtype=torch.long))
        self.register_buffer("cells", torch.empty((0, 4), device=self.base_means.device, dtype=torch.int32))
        self.register_buffer("target", self.base_means.new_empty(0))
        self.register_buffer("confidence", self.base_means.new_empty(0))
        # Preserve the original extent of each existing pivot group as density
        # increases. Rescaling old groups would move the learned zero surface.
        self.register_buffer("site_factor", None)
        self.register_buffer("lidar_pairs", None)
        self.register_parameter("lidar_shift", None)
        self.lidar_latest, self.lidar_links = 0, None
        self.streamed = False
        self.topology = None

    @property
    def count(self):
        return len(self.base_means)

    @property
    def factor(self):
        return (self.count / len(self.selected)) ** (1./3.)

    def train(self, mode=True):
        super().train(mode)
        self.shader.eval()
        return self

    @torch.no_grad()
    def attach(self, indices):
        self._attach_field(indices)
        n = len(indices)
        self.displacement = nn.Parameter(self.base_means.new_zeros(n, 3))
        self.log_stretch = nn.Parameter(self.base_means.new_zeros(n, 3))
        self.spin = nn.Parameter(self.base_means.new_zeros(n, 3))

    @torch.no_grad()
    def _attach_field(self, indices):
        if (indices.ndim != 1 or not len(indices) or indices.dtype != torch.long
                or indices.min() < 0 or indices.max() >= self.count
                or len(torch.unique(indices)) != len(indices)):
            raise ValueError("Expected unique nonempty pivot Gaussian indices")
        self.selected = indices
        self.site_factor = None
        n = len(indices)
        self.field = nn.Parameter(self.base_means.new_zeros(9*n))
        self.target = torch.zeros_like(self.field)
        self.confidence = torch.zeros_like(self.field)

    def camera(self, pose):
        # A similarity scales only the translation of a camera-to-world pose.
        p = pose.clone()
        p[:3, :3] = self.rotation @ pose[:3, :3]
        p[:3, 3] = self.unit * (self.rotation @ pose[:3, 3]) + self.shift
        return p

    def _active(self):
        rows = self.selected
        means = self.base_means[rows] + self.unit*self.displacement
        scales = self.base_scales[rows] + self.log_stretch
        # Quaternion chart near the identity, applied in normalized world axes.
        rot = F.normalize(torch.cat((torch.ones_like(self.spin[:, :1]), self.spin), 1), dim=1)
        quats = quaternion_product(rot, self.base_quats[rows])
        return means, scales, quats

    def splats(self):
        raw = dict(means=self.base_means, scales=self.base_scales, quats=self.base_quats,
                   opacities=self.base_opacities, features=self.base_features)
        if len(self.selected):
            for k, val in zip(("means", "scales", "quats"), self._active()):
                raw[k] = raw[k].index_copy(0, self.selected, val)
        return raw

    def metric(self, active=False):
        mu, log_s, q = self._active() if active else (self.base_means, self.base_scales, self.base_quats)
        means = ((mu - self.shift) @ self.rotation) / self.unit
        quat = quaternion_product(self.inverse_quat, F.normalize(q, dim=1))
        return means, log_s.exp()/self.unit, quat

    def _box(self, means, scales, quat, factor):
        # Keep extremely thin Gaussians numerically distinct during triangulation
        # and limit long bridges near glass. This bound affects only the mesh.
        half_axes = (scales * (3.*factor)).clamp(.002, .12)
        return surface.pivots(means, half_axes / 3., quat)

    @property
    def site_count(self):
        return 9 * len(self.selected) + (0 if self.lidar_pairs is None else 2*len(self.lidar_pairs))

    def gaussian_sites(self):
        factor = self.factor if self.site_factor is None else self.site_factor
        return self._box(*self.metric(active=True), factor)

    def sites(self):
        xyz, radii = self.gaussian_sites()
        if self.lidar_pairs is None:
            return xyz, radii
        extra, support = pairs.sites(self.lidar_pairs)
        return torch.cat((xyz, extra)), torch.cat((radii, support))

    def candidate_sites(self, rows, factor):
        mu = ((self.base_means[rows] - self.shift) @ self.rotation) / self.unit
        quat = quaternion_product(self.inverse_quat, F.normalize(self.base_quats[rows], dim=1))
        return self._box(mu, self.base_scales[rows].exp()/self.unit, quat, factor)

    def sdf(self):
        # Keep signed values in the same order as the positions in sites().
        sdf = torch.tanh(self.field)
        if self.lidar_pairs is None:
            return sdf
        extra = pairs.signed(self.lidar_pairs, self.lidar_shift, self.lidar_band)
        return torch.cat((sdf, extra))

    @torch.no_grad()
    def measurements(self, data, views, sites):
        from milo_fusion import fuse
        raw = self.splats()

        def render_depth(i):
            K, pose, h, w = data.camera(i)
            z, alpha = self.depth(K, pose, w, h, raw)
            return torch.where((alpha >= .5) & z.isfinite() & (z > 0), z, 0.)

        return fuse(*sites, data, render_depth, views=views)

    @torch.no_grad()
    def fuse(self, data, views=0, *, initial=False):
        measured, weight = self.measurements(data, views, self.gaussian_sites())
        if (measured.shape != self.field.shape or weight.shape != self.field.shape
                or not torch.isfinite(measured).all() or not torch.isfinite(weight).all()
                or not (weight > 0).any()):
            raise ValueError("Invalid or empty pivot depth fusion. Check poses, units and opacity.")
        weight = weight.clamp(0., 1.)
        measured = measured.clamp(-1., 1.)
        if initial:
            self.target.copy_(measured)
            self.confidence.copy_(weight)
            self.field.copy_(torch.atanh(measured.clamp(-.97, .97)))
        else:
            # Only update observed sites. A refresh can miss entire rooms.
            amount = torch.where(self.confidence > 0, .4 * weight, (weight > 0).float())
            self.target.lerp_(measured, amount)
            self.confidence.copy_(torch.maximum(weight, self.confidence))
            refreshed = self.field.tanh().lerp(measured, amount)
            self.field.copy_(torch.where(amount > 0, torch.atanh(refreshed.clamp(-.97, .97)), self.field))
        print(f"Fused {int((weight > 0).sum()):,}/{len(weight):,} observed sites, "
              f"{int((self.field > 0).sum()):,} exterior", flush=True)

    @torch.no_grad()
    def retriangulate(self, backend="auto"):
        self.topology = None
        xyz, _ = self.sites()
        self.cells = surface.triangulate(xyz, backend=backend)
        if not len(self.cells):
            raise ValueError("Empty Delaunay triangulation")
        if not self.streamed:
            self.topology = surface.prepare(self.cells, len(xyz))
        print(f"Delaunay graph refreshed with {len(self.cells):,} tetrahedra", flush=True)

    def mesh(self, camera=None, *, field_data=None):
        # Direct LiDAR losses reuse these exact tensors in the joint training pass.
        xyz, radii, signed = (*self.sites(), self.sdf()) if field_data is None else field_data
        if self.streamed:
            cells = self.cells
            if camera is not None:
                from milo_cull import visible_cells
                cells = visible_cells(xyz, cells, signed, *camera)
            vertices, faces = surface.extract_streamed(xyz, cells, signed, radii)
        else:
            if self.topology is None:
                self.topology = surface.prepare(self.cells, len(xyz))
            vertices, faces = surface.extract(xyz, self.topology, signed, radii)
        if not len(faces) and camera is None:
            raise RuntimeError("No crossing triangles. Inspect LiDAR and Gaussian coverage.")
        return vertices, faces

    def rgb(self, K, pose, width, height, raw=None):
        from gsplat.nht import nht_fused_render
        s = self.splats() if raw is None else raw
        return nht_fused_render(
            means=s["means"], quats=F.normalize(s["quats"], dim=1),
            scales=s["scales"].exp(), opacities=s["opacities"].sigmoid(),
            features=s["features"], mlp_params=self.shader.backbone.params,
            viewmat=torch.linalg.inv(self.camera(pose)).contiguous(), K=K.contiguous(),
            width=width, height=height, tile_size=16, near_plane=.01, far_plane=1.e10,
            ray_dir_scale=self.shader.ray_dir_scale, center_ray_mode=False,
            mlp_hidden_dim=self.shader.mlp_hidden_dim, mlp_num_layers=self.shader.mlp_num_layers)

    def depth(self, K, pose, width, height, raw=None):
        z, alpha = render_prior_depth(self.splats() if raw is None else raw, self.camera(pose), K,
                                      width=width, height=height)
        return z/self.unit, alpha

    def optimizer(self):
        groups = [dict(params=[getattr(self, k)], name=k, lr=lr, initial_lr=lr)
                  for k, lr in (("field", .015), ("displacement", .00005),
                                ("spin", .00025), ("log_stretch", .0004))]
        return torch.optim.Adam(groups, eps=1e-9, fused=self.base_means.is_cuda)

    def schedule(self, optimizer, step, steps, warmup):
        for group in optimizer.param_groups:
            start = 0 if group["name"] == "field" else warmup
            group["params"][0].requires_grad_(step >= start)
            q = max(0., (step-start)/max(1, steps-start-1))
            group["lr"] = group["initial_lr"]*(.1 + .45*(1 + math.cos(math.pi*q)))

    @torch.no_grad()
    def constrain(self):
        for par, limit in ((self.displacement, .02), (self.spin, .12)):
            par.mul_(limit/par.norm(dim=-1, keepdim=True).clamp_min(limit))
        self.log_stretch.clamp_(-math.log(1.25), math.log(1.25))
        self.field.clamp_(-3., 3.)

    @classmethod
    def from_snapshot(cls, obj, device, shader=None):
        if obj.get("kind") != "milo_lidar" or obj.get("version") != 1:
            raise ValueError("Expected a MILo + NHT + LiDAR snapshot")
        cfg, saved = obj["shader"], obj["model"]
        shader = create_shader(cfg, device) if shader is None else shader
        # Copy each storage once, keeping optimizer pages out of the viewer.
        base = {k[5:]: v.to(device, copy=True) for k, v in saved.items() if k.startswith("base_")}
        m = cls(base, shader, cfg, obj["frame"])
        m.attach(saved["selected"].to(device, copy=True))
        m.streamed = obj.get("config", {}).get("streamed", False)
        if "site_factor" in saved:
            m.site_factor = m.base_means.new_empty((len(m.selected), 1))
        m.cells = saved["cells"].to(device, copy=True)
        state = {k: v for k, v in saved.items() if not k.startswith("base_")
                 and k not in ("cells", "selected", *pairs._STATE)}
        result = m.load_state_dict(state, strict=False)
        expected = {"base_" + k for k in base} | {"selected", "cells"}
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise ValueError(f"Incompatible MILo checkpoint {result}")
        pairs.restore_pairs(m, saved)
        return m
