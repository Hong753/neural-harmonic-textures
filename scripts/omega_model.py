"""OMeGa face-local 2D Gaussians with the Continuous run's NHT RGB shader."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from nht_disk_render import rasterize


def transform(tri, shape):
    """Released OMeGa binding. Axes include one standard deviation in metres."""
    a, b, c = tri.unbind(1)
    ab, ac = b - a, c - a
    s, t = shape[:, :2].sigmoid().unbind(-1)
    center = a + (s*t)[:, None]*ab + (s*(1.-t))[:, None]*ac
    cross = torch.linalg.cross(ab, ac)
    length = cross.norm(dim=1, keepdim=True)
    perimeter = sum(x.norm(dim=1, keepdim=True) for x in (ab, ac, b-c))
    radius = length / perimeter.clamp_min(1.e-9)
    normal = cross / length.clamp_min(1.e-12)
    x = F.normalize(ab, dim=1, eps=1.e-9)
    y = torch.linalg.cross(normal, x)
    cs = F.normalize(shape[:, 4:6], dim=1, eps=1.e-7)
    u = cs[:, :1]*x + cs[:, 1:]*y
    v = -cs[:, 1:]*x + cs[:, :1]*y
    sigma = radius * (.1 + 1.4 * shape[:, 2:4].sigmoid())
    return center, u * sigma[:, :1], v * sigma[:, 1:]


def create_shader(config, device):
    from gsplat.nht import DeferredShaderModule
    shader = DeferredShaderModule(**config).to(device)
    if (shader.encoded_dim != 24 or not shader.enable_view_encoding
            or shader.center_ray_encoding or shader.auxiliary_output_dim):
        raise ValueError("Expected the per-ray Continuous 48-feature RGB shader")
    return shader


def shader_input(harmonics, pose, K, rotation, scale):
    """Pair sin/cos for each phase, followed by mapped normalized training rays."""
    h, w = harmonics.shape[:2]
    y = (torch.arange(h, device=K.device) + .5 - K[1, 2]) / K[1, 1]
    x = (torch.arange(w, device=K.device) + .5 - K[0, 2]) / K[0, 0]
    rays = torch.stack((x.expand(h, w), y[:, None].expand(h, w), x.new_ones((h,w))), -1)
    direction = F.normalize(rays @ (rotation @ pose[:3, :3]).T, dim=-1)
    pairs = torch.stack(harmonics.chunk(2, dim=-1), dim=-1).flatten(-2)
    return torch.cat((pairs, (.5 * scale) * direction + .5), dim=-1).unsqueeze(0)


class OmegaModel(nn.Module):
    def __init__(self, vertices, faces, colors, shader, *, state=None):
        super().__init__()
        self.shader = shader
        self.vertices = nn.Parameter(vertices)
        self.register_buffer("faces", faces.long())
        self.register_buffer("colors", colors)
        if state is None:
            state = dict(reference=vertices.clone(), ray_rotation=torch.eye(3, device=vertices.device),
                         owner=torch.arange(len(faces), device=vertices.device),
                         shape=vertices.new_zeros((len(faces), 6)),
                         opacity=vertices.new_full((len(faces),), math.log(.01/.99)),
                         phases=vertices.new_empty((len(faces), 3, 12)).uniform_(-math.pi/2, math.pi/2))
            state["shape"][:, 0] = math.log(2.)
            state["shape"][:, 4] = 1.
        for key in ("reference", "ray_rotation", "owner"):
            self.register_buffer(key, state[key])
        for key in ("shape", "opacity", "phases"):
            setattr(self, key, nn.Parameter(state[key]))
        self.invalidate()

    def invalidate(self):
        self.mesh_terms = None
        self.screen = None

    @classmethod
    def restore(cls, state, device, config, shader=None):
        shader = create_shader(config, device) if shader is None else shader
        # Do not retain the memory-mapped optimizer or alias a CPU checkpoint.
        geometry = {k: v.to(device, copy=True) for k, v in state.items() if not k.startswith("shader.")}
        obj = cls(geometry["vertices"], geometry["faces"], geometry["colors"], shader, state=geometry)
        obj.load_state_dict(state)
        return obj

    def optimizer(self):
        groups = []
        for name, lr in (("vertices", .00016), ("shape", .01), ("opacity", .05),
                         ("phases", .015), ("shader", .00068)):
            params = list(self.shader.parameters()) if name == "shader" else [getattr(self, name)]
            groups.append(dict(params=params, name=name, lr=lr, initial_lr=lr))
        return torch.optim.Adam(groups, eps=1.e-15, fused=self.vertices.is_cuda)

    def schedule(self, optimizer, step, steps, scene_scale, *, warmup, vertex_scale):
        q = step / max(steps - 1, 1)
        for group in optimizer.param_groups:
            name = group["name"]
            lr = group["initial_lr"]
            if name == "vertices":
                # Retain the Continuous large-scene rate reduction on metric LiDAR.
                progress = max(0., (step-warmup) / max(steps-warmup-1, 1))
                lr *= scene_scale * vertex_scale * .01 ** progress
                self.vertices.requires_grad_(step >= warmup)
                if step < warmup:
                    lr = 0.
            elif name in ("phases", "shader"):
                lr *= .1 + .45 * (1. + math.cos(math.pi*q))
            group["lr"] = lr

    @torch.no_grad()
    def visible(self, K, pose, width, height):
        # Cull once per face. Any center lies inside its triangle. The inradius
        # is at most the radius of this bounding sphere. Keep disk tails and
        # allow for the half-pixel filter, including near-plane crossings.
        cam = (self.vertices - pose[:3, 3]) @ pose[:3, :3]
        fx, fy = K[0, 0], K[1, 1]
        ox, oy = K[0, 2], K[1, 2]
        keep = torch.empty(len(self.faces), device=cam.device, dtype=torch.bool)
        for start in range(0, len(self.faces), 1_048_576):
            tri = cam[self.faces[start:start+1_048_576]]
            low, high = tri.amin(1), tri.amax(1)
            p = (low + high) * .5
            r = (high-low).norm(dim=-1)*.5
            radius = r + 3.5 * torch.maximum(1.5*r, high[:, 2] / (fx+fy))
            z = p[:, 2]
            ok = high[:, 2] > .001
            for j, f, o, size in ((0, fx, ox, width), (1, fy, oy, height)):
                a, b = -o/f, (size-o)/f
                ok &= p[:, j] >= a*z - radius*(1.+a*a).sqrt()
                ok &= p[:, j] <= b*z + radius*(1.+b*b).sqrt()
            keep[start:start+len(tri)] = ok
        return keep[self.owner].nonzero().flatten()

    def forward(self, K, pose, width, height):
        idx = self.visible(K, pose, width, height)
        tri = self.vertices[self.faces[self.owner[idx]]]
        center, u, v = transform(tri, self.shape[idx])
        rot = pose[:3, :3]
        point = (center - pose[:3, 3]) @ rot
        if self.training and torch.is_grad_enabled():
            point.retain_grad()
            self.screen = (idx, point)
        harmonics, alpha, z, normal = rasterize(point, u @ rot, v @ rot, self.phases[idx],
                                               self.opacity[idx].sigmoid(), K, width, height)
        inputs = shader_input(harmonics, pose, K, self.ray_rotation, self.shader.ray_dir_scale)
        rgb, _ = self.shader(inputs)
        return rgb[0].float(), alpha, z / alpha.clamp_min(1.e-6), F.normalize(normal, dim=-1, eps=1.e-6)

    @torch.no_grad()
    def constrain(self, max_offset):
        # Bound motion of the reconstructed scan surface. No independent XYZ.
        if self.vertices.requires_grad and max_offset > 0:
            delta = self.vertices - self.reference
            delta *= max_offset / delta.norm(dim=1, keepdim=True).clamp_min(max_offset)
            self.vertices.copy_(self.reference + delta)
        self.shape[:, :4].clamp_(-12., 12.)
        self.opacity.clamp_(-12., 12.)
