"""A metric triangle mesh carrying continuous, face-bound neural texture disks."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nht_disk_render import rasterize


# Shape columns: centre logits (3), log tangent sigmas in m (2), rotation,
# and signed offset in units of the maximum distance from the triangle.
OFFSET = .004
MIN_SIGMA = .00075
MAX_SIGMA = .25


def basis(tri):
    a, b, c = tri.unbind(1)
    x = F.normalize(b - a, dim=-1)
    normal = F.normalize(torch.linalg.cross(x, c - a), dim=-1)
    return x, torch.linalg.cross(normal, x), normal


def transform(tri, shape):
    x, y, n = basis(tri)
    center = (tri * shape[:, :3].softmax(-1)[..., None]).sum(1)
    center = center + n * (OFFSET * shape[:, 6:7].tanh())
    angle = shape[:, 5:6]
    sc = shape[:, 3:5].exp().clamp(MIN_SIGMA, MAX_SIGMA)
    u = (angle.cos() * x + angle.sin() * y) * sc[:, :1]
    v = (angle.cos() * y - angle.sin() * x) * sc[:, 1:]
    return center, u, v


def seed_disks(tri, rgb):
    shape = tri.new_zeros((len(tri), 7))
    x, y, _ = basis(tri)
    local = (tri - tri[:, :1]) @ torch.stack([x, y], -1)
    extent = local.amax(1) - local.amin(1)
    shape[:, 3:5] = (.43 * extent).clamp(.002, MAX_SIGMA).log()
    phase = tri.new_empty((len(tri), 1, 8)).normal_(std=.15)
    phase[:, 0, :3] = (rgb - .5) * 2
    phases = phase + tri.new_empty((len(tri), 3, 8)).normal_(std=.04)
    return shape, tri.new_full((len(tri),), 1.6), phases


def ray_encoding(K, c2w, width, height):
    x = (torch.arange(width, device=K.device) + .5 - K[0, 2]) / K[0, 0]
    y = (torch.arange(height, device=K.device) + .5 - K[1, 2]) / K[1, 1]
    rays = torch.stack([x.expand(height, -1), y[:, None].expand(-1, width),
                        x.new_ones((height, width))], -1)
    x, y, z = F.normalize(rays @ c2w[:3, :3].T, dim=-1).unbind(-1)
    # Real spherical harmonics through degree two, with the DC carried by bias.
    return torch.stack([x, y, z, x*y, y*z, x*z, x*x-y*y, 3*z*z-1], -1)


class DiskModel(nn.Module):
    def __init__(self, vertices, faces, colors, *, state=None):
        super().__init__()
        self.vertices = nn.Parameter(vertices)
        self.register_buffer("faces", faces.long())
        self.register_buffer("reference", vertices.detach().clone())
        self.register_buffer("colors", colors)
        if state is None:
            owner = torch.arange(len(faces), device=faces.device)
            shape, opacity, phases = seed_disks(vertices[faces], colors[faces].mean(1))
        else:
            owner, shape, opacity, phases = (state[k] for k in ("owner", "shape", "opacity", "phases"))
        self.register_buffer("owner", owner)
        self.shape = nn.Parameter(shape)
        self.opacity = nn.Parameter(opacity)
        self.phases = nn.Parameter(phases)
        self.decoder = nn.Sequential(nn.Linear(25, 64), nn.ReLU(), nn.Linear(64, 64),
                                     nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                                     nn.Linear(64, 3), nn.Sigmoid()).to(vertices.device)
        if state is not None:
            self.load_state_dict(state)
        self.register_buffer("neighbors", None, persistent=False)

    @classmethod
    def restore(cls, state, device):
        state = {key: value.to(device).clone() for key, value in state.items()}
        return cls(state["vertices"], state["faces"], state["colors"], state=state)

    def optimizer(self):
        groups = []
        for name, lr in (("vertices", .00008), ("shape", .0025), ("opacity", .009),
                         ("phases", .006), ("decoder", .001)):
            params = list(self.decoder.parameters()) if name == "decoder" else [getattr(self, name)]
            groups.append(dict(params=params, name=name, lr=lr, initial_lr=lr))
        return torch.optim.Adam(groups, eps=1e-10, fused=self.vertices.is_cuda)

    def schedule(self, optimizer, step, steps, warmup, freeze):
        # step is zero-based. Do not let Adam momentum move frozen parameters.
        for group in optimizer.param_groups:
            name = group["name"]
            start = warmup if name == "vertices" else 0
            stop = steps if name in ("decoder", "phases") else freeze
            active = start <= step < stop
            decay = (step - start) / max(1, stop - start)
            ramp = min(1., (step - start + 1) / 3000) if name == "vertices" else 1.
            group["lr"] = group["initial_lr"] * (.08 ** decay) * ramp if active else 0.
            for param in group["params"]:
                param.requires_grad_(bool(active))

    @torch.no_grad()
    def visible(self, K, c2w, width, height):
        # Conservative enclosing spheres before differentiable recomputation.
        tri = self.vertices[self.faces[self.owner]]
        p = (tri * self.shape[:, :3].softmax(-1)[..., None]).sum(1)
        camera = (p - c2w[:3, 3]) @ c2w[:3, :3]
        z = camera[:, 2]
        sigma = self.shape[:, 3:5].amax(-1).exp().clamp(MIN_SIGMA, MAX_SIGMA)
        radius = OFFSET + 3.5 * torch.maximum(sigma, (z + OFFSET) / (K[0, 0] + K[1, 1]))
        valid = z > .001 - OFFSET
        for axis, bound in enumerate((width, height)):
            q = camera[:, axis]
            lower = -K[axis, 2] / K[axis, axis]
            upper = (bound - K[axis, 2]) / K[axis, axis]
            valid &= (q >= lower*z - radius * (1 + lower.square()).sqrt())
            valid &= (q <= upper*z + radius * (1 + upper.square()).sqrt())
        return valid.nonzero().flatten()

    def forward(self, K, c2w, width, height):
        idx = self.visible(K, c2w, width, height)
        tri = self.vertices[self.faces[self.owner[idx]]]
        center, u, v = transform(tri, self.shape[idx])
        rot = c2w[:3, :3]
        h, alpha, z, n = rasterize((center - c2w[:3, 3]) @ rot, u @ rot, v @ rot,
                                   self.phases[idx], self.opacity[idx].sigmoid(), K, width, height)
        encoding = torch.cat([h, alpha[..., None], ray_encoding(K, c2w, width, height)], -1)
        # Keep intersections, phases, transmittance and losses in fp32.
        with torch.autocast(K.device.type, dtype=torch.bfloat16,
                            enabled=K.is_cuda and torch.cuda.is_bf16_supported()):
            rgb = self.decoder(encoding)
        return rgb.float(), alpha, z / alpha.clamp_min(1.e-6), F.normalize(n, dim=-1, eps=1.e-6)

    @torch.no_grad()
    def adjacency(self):
        # Consecutive equal edge keys identify shared mesh edges. Preserve
        # sharp creases and tolerate opposite windings in imported meshes.
        a, b = self.faces, self.faces.roll(-1, dims=1)
        keys, order = (a.minimum(b)*len(self.vertices) + a.maximum(b)).flatten().sort()
        mask = keys[1:] == keys[:-1]
        self.neighbors = torch.stack((order[:-1][mask], order[1:][mask]), -1) // 3

    def regularize(self, count=65536):
        def sample(n):
            if n <= count:
                return slice(None)
            return torch.randint(n, (count,), device=self.faces.device)
        params = self.shape[sample(len(self.shape))]
        reg = .0003 * params[:, 6].tanh().square().mean()
        if not self.vertices.requires_grad:
            return reg
        face = self.faces[sample(len(self.faces))]
        p, ref = self.vertices[face], self.reference[face]
        e, e0 = p - p.roll(1, 1), ref - ref.roll(1, 1)
        # Differential coordinates preserve local shape without shrinking
        # the entire mesh to reduce the loss.
        length = e0.norm(dim=-1).clamp_min(.005)
        strain = ((e - e0).norm(dim=-1) / length).mean()
        anchor = (p - ref).norm(dim=-1).mean()
        flipped = (.2 - (basis(p)[2]*basis(ref)[2]).sum(-1)).relu().mean()
        reg = reg + .003*strain + .04*anchor + .02*flipped
        if self.neighbors is None:
            self.adjacency()
        if len(self.neighbors):
            ids = self.faces[self.neighbors[sample(len(self.neighbors))].flatten()]
            def cosine(verts):
                normals = basis(verts[ids])[2].reshape(-1, 2, 3)
                return (normals[:, 0]*normals[:, 1]).sum(-1).abs().clamp_max(1.)
            reg = reg + .005 * ((1 - cosine(self.vertices)) * (cosine(self.reference) > .94)).mean()
        return reg

    @torch.no_grad()
    def constrain(self):
        if self.shape.requires_grad:
            self.shape[:, 3:5].clamp_(math.log(MIN_SIGMA), math.log(MAX_SIGMA))
            self.opacity.clamp_(-9., 7.)
        if self.vertices.requires_grad:
            d = self.vertices - self.reference
            self.vertices.copy_(self.reference + d * (.05 / d.norm(dim=-1, keepdim=True).clamp_min(.05)))
