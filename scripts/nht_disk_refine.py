"""Independent surface and appearance refinement with Adam-state transport."""

import math

import torch
import torch.nn as nn

from nht_disk_model import MIN_SIGMA, basis, transform, seed_disks


class Evidence:
    """Collect per-face observations over one topology interval."""
    def __init__(self, model, saved=None):
        self.values = {k: model.vertices.new_zeros(len(model.faces))
                       for k in ("hits", "evidence", "texture", "geometry", "conflict", "views", "shortage")}
        if saved is not None:
            for k, v in self.values.items():
                v.copy_(saved[k])

    @torch.no_grad()
    def add(self, stats):
        for k, v in self.values.items():
            v.add_(stats["evidence"] >= 4 if k == "views" else stats.get(k, 0))


def _best(score, mask, limit):
    ids = mask.nonzero().flatten()
    if len(ids) > limit:
        ids = ids[score[ids].topk(limit).indices]
    return ids


def _winner(owner, value, n):
    """One disk per face, deterministically break ties by original index."""
    maximum = value.new_full((n,), -torch.inf)
    maximum.scatter_reduce_(0, owner, value, "amax")
    index = torch.arange(len(owner), device=owner.device)
    return owner.new_full((n,), len(owner)).scatter_reduce_(
        0, owner, torch.where(value == maximum[owner], index, len(owner)), "amin")


def _replace(model, optimizer, key, tensor, src):
    """Carry moments for unchanged rows only. -1 denotes a new parameter."""
    old = getattr(model, key)
    new = nn.Parameter(tensor, requires_grad=old.requires_grad)
    group = next(g for g in optimizer.param_groups if g["name"] == key)
    group["params"][0] = new
    if old in optimizer.state:
        state = optimizer.state.pop(old)
        for name, data in state.items():
            if torch.is_tensor(data) and data.ndim:
                updated = data[src.clamp_min(0)]
                updated[src < 0] = 0
                state[name] = updated
        optimizer.state[new] = state
    setattr(model, key, new)


def _duplicate(tri, shape, logits, phases, undercovered):
    # Divide an ellipse along its major axis. Use convex motion towards the
    # extreme vertices so both new centers lie on the same triangle.
    center, u, v = transform(tri, shape)
    axes = torch.stack([u, v], 1)
    major = shape[:, 3:5].argmax(-1)
    direction = axes.gather(1, major[:, None, None].expand(-1, 1, 3))
    proj = (direction * (tri - center[:, None])).sum(-1)
    corners = torch.stack([proj.argmin(-1), proj.argmax(-1)], dim=0).flatten()
    wide = direction.norm(dim=-1).flatten().repeat(2)
    distance = (tri - center[:, None]).norm(dim=-1).repeat(2, 1)
    delta = (.45*wide / distance.gather(1, corners[:, None]).flatten().clamp_min(1.e-7)).clamp_max(.35)
    new = shape.repeat(2, 1)
    bary = new[:, :3].softmax(-1) * (1 - delta[:, None])
    bary.scatter_add_(1, corners[:, None], delta[:, None])
    new[:, :3] = bary.clamp_min(1.e-7).log()
    # Maintain overlap on undercovered surfaces. For texture detail alone,
    # shrink along the split axis and conserve combined central opacity.
    shrink = torch.where(undercovered, -.06, -.36)
    new[:, 3:5].scatter_add_(1, major.repeat(2)[:, None], shrink.repeat(2)[:, None])
    new[:, 3:5].clamp_min_(math.log(MIN_SIGMA))
    # Transport the affine phase field, including the intercept shift.
    p, nu, nv = transform(tri.repeat(2, 1, 1), new)
    old_axes = axes.repeat(2, 1, 1)
    inv = old_axes / old_axes.square().sum(-1, keepdim=True).clamp_min(1.e-12)
    diff = (phases[:, 1:] - phases[:, :1]).repeat(2, 1, 1)
    intercept = phases[:, 0].repeat(2, 1) + (((p - center.repeat(2, 1))[:, None]*inv).sum(-1)[..., None]*diff).sum(1)
    slope = (torch.stack([nu, nv], 1)*inv).sum(-1)[..., None]*diff
    out = torch.cat([intercept[:, None], intercept[:, None]+slope], 1)
    opacity = torch.where(undercovered, logits.sigmoid(), 1 - (1 - logits.sigmoid()).sqrt())
    return new, torch.logit(opacity, eps=1.e-6).repeat(2), out


@torch.no_grad()
def refine(model, optimizer, evidence, max_faces, max_disks, *, gaps=None):
    faces, vertices, owner = model.faces, model.vertices, model.owner
    nf, nd = len(faces), len(owner)
    if not (nf <= max_faces <= max_disks and nd <= max_disks):
        raise ValueError("Invalid topology limits")
    s = evidence.values
    obs = s["evidence"].clamp_min(1)
    geom = s["geometry"] / obs
    photo = s["texture"] / s["hits"].clamp_min(1)
    conflict = s["conflict"] / obs
    # A scan hole or an unseen face is not evidence that a triangle is wrong.
    remove = _best(conflict, (s["views"] >= 4) & (obs >= 64) & (conflict > .8),
                   min(nf-1, max(1, nf//100)))
    keep = torch.ones(nf, device=faces.device, dtype=torch.bool)
    keep[remove] = False
    p = model.opacity.sigmoid()
    alive = p >= .01
    alive[_winner(owner, p, nf)] = True
    alive &= keep[owner]
    kept_ids = alive.nonzero().flatten()
    dead = nd - len(kept_ids)
    f_left = max_faces - nf + len(remove)
    d_left = max_disks - len(kept_ids)
    if gaps is None:
        gaps = (vertices.new_empty((0, 3)), faces.new_empty((0, 3)), vertices.new_empty((0, 3)))
    gv, gf, gc = gaps
    gf = gf[:min(f_left, d_left)]
    tri = vertices[faces]
    edges = tri - tri.roll(-1, 1)
    area2 = torch.linalg.cross(edges[:, 0], edges[:, 1]).norm(dim=-1)
    quality = area2 / edges.square().sum(-1).amax(1).clamp_min(1.e-10)
    support = (s["views"] >= 2) & (obs >= 32) & (conflict < .4) & keep
    # Three-way centroid subdivision leaves all shared boundary edges intact.
    # Reserve at most two extra carrier disks for each subdivision.
    split = _best(geom*area2.sqrt(), support & (geom > .45) & (area2 > .0008) & (quality > .18),
                  min((min(f_left, d_left) - len(gf))//2, max(1, nf//100)))
    simple = keep.clone()
    simple[split] = False
    unchanged = simple.nonzero().flatten()
    compact = faces.new_full((nf,), -1)
    compact[unchanged] = torch.arange(len(unchanged), device=faces.device)
    compact[split] = len(unchanged) + 3*torch.arange(len(split), device=faces.device)
    # Only add texture disks to surfaces already supported by geometry.
    sc = model.shape[:, 3:5].exp()
    winner = _winner(owner, torch.where(alive, p*sc.prod(-1), -1.), nf)
    candidate = winner.clamp_max(nd-1)
    shortage = s["shortage"] / obs
    texture_ok = (simple & support & (geom < .35) & ((photo > .055) | (shortage > .3)) &
                  (sc[candidate].amax(1) > .0018) & (p[candidate] > .06))
    texture_faces = _best((photo + .15*shortage)*s["hits"].sqrt(), texture_ok,
                          min(d_left - len(gf) - 2*len(split), max(1, nd//50)))
    double = winner[texture_faces]
    counts = dict(removed_faces=len(remove), pruned_disks=dead, gap_faces=len(gf),
                  split_faces=len(split), split_disks=len(double))
    if not any(counts.values()):
        return counts

    device = faces.device
    new_ids = len(vertices) + torch.arange(len(split), device=device)
    old = faces[split]
    children = torch.stack([old.roll(-1, 1), old.roll(-2, 1),
                            new_ids[:, None].expand(-1, 3)], -1).reshape(-1, 3)
    new_faces = torch.cat([faces[unchanged], children, gf + len(vertices) + len(split)])
    used, remap = new_faces.flatten().unique(sorted=True, return_inverse=True)
    new_faces = remap.view(-1, 3)

    def extend(attr, extra):
        return torch.cat([attr, attr[old].mean(1), extra])[used]

    xyz = extend(vertices, gv)
    colors = extend(model.colors, gc)
    ref = extend(model.reference, gv)
    vertex_src = torch.where(used < len(vertices), used, -1)
    alive[double] = False
    src = alive.nonzero().flatten()
    target = compact[owner[src]]
    relocated = ~simple[owner[src]]
    shape = model.shape[src]
    if relocated.any():
        index = src[relocated]
        b = shape[relocated, :3].softmax(-1)
        k = b.argmin(-1)
        target[relocated] += k
        # With k opposite the chosen child, b[k] is one third of the
        # centroid weight, leaving the other two vertex weights unchanged
        # except for the centroid contribution.
        local = b.gather(1, (k[:, None] + k.new_tensor([1, 2, 0])) % 3)
        local[:, :2] -= local[:, 2:]
        local[:, 2] *= 3
        shape[relocated, :3] = local.clamp_min(1.e-5).log()
        _, u, _ = transform(tri[owner[index]], model.shape[index])
        x, y, _ = basis(xyz[new_faces[target[relocated]]])
        shape[relocated, 5] = torch.atan2((u*y).sum(-1), (u*x).sum(-1))
    params = [shape, model.opacity[src], model.phases[src]]
    src[relocated] = -1
    if len(double):
        twins = _duplicate(tri[texture_faces], model.shape[double], model.opacity[double],
                           model.phases[double], shortage[texture_faces] > .3)
        params = [torch.cat([a, b]) for a, b in zip(params, twins)]
        target = torch.cat([target, compact[texture_faces].repeat(2)])
    empty = torch.ones(len(new_faces), device=device, dtype=torch.bool)
    empty[target] = False
    seed = empty.nonzero().flatten()
    if len(seed):
        add = new_faces[seed]
        fresh = seed_disks(xyz[add], colors[add].mean(1))
        params = [torch.cat([a, b]) for a, b in zip(params, fresh)]
        target = torch.cat([target, seed])
    src = torch.cat([src, src.new_full((len(target) - len(src),), -1)])
    _replace(model, optimizer, "vertices", xyz, vertex_src)
    for key, tensor in zip(("shape", "opacity", "phases"), params):
        _replace(model, optimizer, key, tensor, src)
    model.owner, model.faces, model.colors, model.reference = target, new_faces, colors, ref
    model.neighbors = None
    return counts
