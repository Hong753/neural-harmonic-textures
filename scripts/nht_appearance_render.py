"""Pinhole renderers for NHT appearance on fixed, pretrained 3DGS geometry."""

import torch
import torch.nn.functional as F


MODES = ("native", "ewa-bins", "ewa")


def activate(raw):
    return dict(means=raw["means"], quats=F.normalize(raw["quats"], dim=-1),
                scales=raw["scales"].exp(), opacities=raw["opacities"].sigmoid())


def _singular(scales):
    # Match ProjectionUT3DGSFused.cu before the native ray kernel takes 1 / scale.
    return scales.amin(-1) < torch.finfo(torch.float32).eps


@torch.no_grad()
def projection_info(geometry, pose, K, width, height):
    """Inspect the exact UT tile list used by the pinned fused kernel."""
    from gsplat.nht._fused_train import _binning
    _, ids = _binning(**geometry, viewmat=torch.linalg.inv(pose).contiguous(), K=K.contiguous(),
                      width=width, height=height, tile_size=16, near_plane=.01, far_plane=1.e10, eps2d=.3)
    return dict(ut_tile_entries=ids.numel(), below_ut_scale_epsilon=int(_singular(geometry["scales"]).sum()))


@torch.no_grad()
def _project(geometry, view, K, w, h, tile, aa, *, compact):
    """Use the same pinhole projection and pixel variance as the 3DGS control."""
    from gsplat.cuda._wrapper import fully_fused_projection, isect_offset_encode, isect_tiles
    radii, uv, z, conics, comp = fully_fused_projection(
        **geometry, covars=None, viewmats=view[None], Ks=K[None], width=w, height=h,
        eps2d=.3, near_plane=.01, far_plane=1.e10, packed=False, calc_compensations=aa)
    visible = None
    opacity = geometry["opacities"][None]
    if compact:
        # Only valid projected rows have initialized conics and depths.
        visible = (radii[0] > 0).all(-1).nonzero().flatten()
        radii, uv, z, conics, opacity = [t[:, visible] for t in (radii, uv, z, conics, opacity)]
        if aa:
            opacity = opacity * comp[:, visible]
    else:
        radii.masked_fill_(_singular(geometry["scales"])[None, :, None], 0)
    nx, ny = (w + tile - 1) // tile, (h + tile - 1) // tile
    if not radii.numel():
        offsets = radii.new_zeros(1, ny, nx)
        return offsets, radii.new_empty(0), visible, uv[0], z[0], conics[0], opacity[0]
    _, keys, ids = isect_tiles(uv, radii, z, tile, nx, ny, packed=False, n_images=1,
                               conics=conics if compact else None,
                               opacities=opacity if compact else None)
    offsets = isect_offset_encode(keys, 1, nx, ny)
    return offsets, ids, visible, uv[0], z[0], conics[0], opacity[0]


def _phase_plane(features, quats, scales, uv, z, conics, view, K, w, h):
    """Evaluate the NHT tetrahedron under the 3DGS linearized pinhole model.

    A maps local unit Gaussian coordinates to pixels. For a pixel offset d,
    its conditional mean in the splat is A.T @ inv(A @ A.T + .3 I) @ d.
    The conic already contains that inverse. The tetrahedral weights are
    affine in local coordinates, so phase = base + dx * du + dy * dv.
    No division by the thickness of a frozen, nearly flat splat is needed.
    """
    # Match gsplat's clamped perspective Jacobian at off-screen centers.
    u = uv[:, 0].clamp(-.15*w, 1.15*w) - K[0, 2]
    v = uv[:, 1].clamp(-.15*h, 1.15*h) - K[1, 2]
    J = torch.stack((K[0, 0].expand_as(u), torch.zeros_like(u), -u,
                     torch.zeros_like(v), K[1, 1].expand_as(v), -v), 1).view(-1, 2, 3)
    rows = (J / z[:, None, None]) @ view[:3, :3]
    # Rotate each row into the local wxyz quaternion frame.
    vector = quats[:, None, 1:].expand_as(rows)
    cross = torch.linalg.cross(vector, rows)
    A = (rows + 2 * (torch.linalg.cross(vector, cross) - quats[:, None, :1]*cross)) * scales[:, None]
    inverse = conics[:, [0, 1, 1, 2]].view(-1, 2, 2)
    # The regular tetrahedron in gsplat/cuda/csrc/Interpolation.cuh has height 4.
    normals = A.new_tensor([[.81649658, -.47140452, -1/3], [-.81649658, -.47140452, -1/3],
                            [0., .94280904, -1/3], [0., 0., 1.]])
    slopes = ((inverse @ A) @ normals.T) * .25
    values = features.float().view(-1, 4, 12)
    return torch.cat((values.mean(1, keepdim=True), slopes @ values), 1).contiguous()


def render(geometry, features, shader, params, pose, K, width, height, mode, aa=False, stats=None):
    """Render one HWC image and HW alpha. Only features and params can receive gradients."""
    if mode not in MODES:
        raise ValueError(f"Unknown appearance renderer {mode}")
    view = torch.linalg.inv(pose).contiguous()
    K = K.contiguous()
    if mode == "native":
        from gsplat.nht import nht_fused_render
        return nht_fused_render(
            **geometry, features=features, mlp_params=params, viewmat=view, K=K, width=width, height=height,
            tile_size=16, ray_dir_scale=shader.ray_dir_scale, center_ray_mode=False,
            mlp_hidden_dim=128, mlp_num_layers=3, near_plane=.01, far_plane=1.e10)

    tile = 16 if mode == "ewa-bins" else 8
    offsets, ids, visible, uv, z, conics, opacity = _project(
        geometry, view, K, width, height, tile, aa and mode == "ewa", compact=mode == "ewa")
    if stats is not None:
        stats["tile_entries"] = ids.numel()
    if mode == "ewa-bins":
        # Retain native indices and the native NHT forward/backward. Moving the
        # origin to the eye preserves world directions and Gaussian-local hits.
        from gsplat.nht._fused_train import DEFAULT_LOSS_SCALE, _NHTFusedRasterize
        centered = geometry["means"] - pose[:3, 3]
        view[:3, 3] = 0.
        return _NHTFusedRasterize.apply(
            centered, geometry["quats"], geometry["scales"], features, geometry["opacities"],
            params, view, K, width, height, tile, offsets, ids, shader.ray_dir_scale, False,
            128, 3, DEFAULT_LOSS_SCALE)

    from nht_appearance_ewa import composite
    from omega_model import shader_input
    planes = _phase_plane(features[visible], geometry["quats"][visible], geometry["scales"][visible],
                          uv, z, conics, view, K, width, height)
    footprint = torch.cat((uv, conics, opacity[:, None]), 1)
    harmonics, alpha = composite(footprint, planes, offsets, ids, width, height, tile)
    inputs = shader_input(harmonics, pose, K, torch.eye(3, device=K.device), shader.ray_dir_scale)
    if params is shader.backbone.params:
        rgb, _ = shader(inputs)
    else:
        rgb, _ = torch.func.functional_call(shader, {"backbone.params": params}, (inputs,))
    return rgb[0].float(), alpha
