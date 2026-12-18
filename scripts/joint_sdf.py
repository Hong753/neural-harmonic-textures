"""Direct structural supervision for a rotating subset of the MILo field."""

import torch
import torch.nn.functional as F


_OWNERS = 32768  # at most 294,912 sites per step, independent of mesh size


@torch.no_grad()
def _targets(model, owners, frame, layout):
    """Gather signed distances on detached geometry, in the fusion convention."""
    factor = model.factor if model.site_factor is None else model.site_factor[owners]
    xyz, radii = model.candidate_sites(model.selected[owners], factor)
    K, pose = frame["K"], frame["c2w"]
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    rays = camera / z[:, None].clamp_min(1e-6)
    u = K[0, 0]*rays[:, 0] + K[0, 1]*rays[:, 1] + K[0, 2]
    v = K[1, 1]*rays[:, 1] + K[1, 2]
    h, w = frame["lidar"].shape
    valid = (z > 0) & (u >= 1) & (v >= 1) & (u < w-1) & (v < h-1)
    x, y = u.long().clamp(0, w-1), v.long().clamp(0, h-1)
    depth = layout["depth"][y, x]
    n = layout["normal"][y, x]
    weight = layout["weight"][y, x]
    valid &= (weight > 0) & weight.isfinite() & (depth > 0) & depth.isfinite()

    # Require an interior pixel. Never interpolate labels across a corner,
    # doorway or foreground silhouette, even within one semantic instance.
    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        i, j = (y+dy).clamp(0, h-1), (x+dx).clamp(0, w-1)
        valid &= layout["weight"][i, j] > 0
        valid &= (layout["normal"][i, j] * n).sum(-1) > .985
        valid &= (layout["depth"][i, j] - depth).abs() < .02 + .005*depth

    # Measured returns take precedence. Also veto foreground hits where the
    # laser is sparse. A missing measurement is not evidence of free space.
    laser = frame["lidar"][y, x]
    valid &= (laser <= 0) | ((laser - depth).abs() <= .025 + .003*depth)
    if "gs_depth" in frame and "gs_alpha" in frame:
        gs, alpha = frame["gs_depth"][y, x], frame["gs_alpha"][y, x]
        valid &= ~((alpha > .35) & (gs > 0) & (gs < depth - .03 - .01*depth))

    if "mesh_depth" in frame:
        mesh = frame["mesh_depth"][y, x]
        valid &= ~((mesh > 0) & (mesh < depth - .03 - .01*depth))

    # Intersect the subpixel ray with the exact plane through the pixel
    # center. Use camera-Z distances and the same truncation as milo_fusion.
    ry = (y + .5 - K[1, 2])/K[1, 1]
    rx = (x + .5 - K[0, 2] - K[0, 1]*ry)/K[0, 0]
    offset = -depth * (n[:, 0]*rx + n[:, 1]*ry + n[:, 2])
    incidence = -(n*rays).sum(-1)
    valid &= (offset > 0) & (incidence > .2*rays.norm(dim=1))
    base = min(.05, max(.02, .002*float(frame["scene_scale"])))
    sdf = (offset / incidence.clamp_min(.1) - z) / radii.clamp(min=base, max=.08)
    valid &= sdf.abs() <= 1.

    # Only constrain corners if the owner center (site 8) is also supported
    # by the same structural plane. Avoid pulling nearby furniture onto it.
    normals = n.view(-1, 9, 3)
    distances = offset.view(-1, 9)
    same = (normals * normals[:, -1:]).sum(-1) > .985
    same &= (distances - distances[:, -1:]).abs() < .01
    same &= valid.view(-1, 9)[:, -1:]
    valid &= same.flatten()
    return torch.where(valid, sdf, 0.), torch.where(valid, weight.clamp_max(1.), 0.), valid.sum()


def loss(model, frame, layout, step):
    """Return the normalized structural SDF loss and eligible site count.

    The layout provider admits only verified walls, floors and ceilings.
    Only the sampled field logits receive gradients. Interleaving owners
    gives each group of nine sites one opportunity per sweep.
    """
    if layout is None or not len(model.selected):
        return model.field[:0].sum(), model.field.new_zeros((), dtype=torch.long)
    stride = (len(model.selected) + _OWNERS - 1) // _OWNERS
    owners = slice(step % stride, None, stride)
    target, weight, count = _targets(model, owners, frame, layout)
    field = model.field.view(-1, 9)[owners].reshape(-1).tanh()
    error = F.smooth_l1_loss(field, target, beta=.1, reduction="none")
    return (error * weight).sum()/count.clamp_min(1), count
