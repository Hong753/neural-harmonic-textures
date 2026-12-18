"""Differentiable single-camera geometry pass for the LiDAR-initialized NHT trainer."""

import torch
import torch.nn.functional as F


def _single_matrix(matrix, size):
    if matrix.shape == (1, size, size):
        return matrix[0]
    if matrix.shape != (size, size):
        raise ValueError(f"Expected one {size}x{size} camera matrix, got {tuple(matrix.shape)}")
    return matrix


def _pixel_slopes(K, width, height):
    # OpenCV pinhole coordinates. The gsplat kernel shoots through pixel centers.
    x = (torch.arange(width, device=K.device, dtype=K.dtype) + .5 - K[0, 2]) / K[0, 0]
    y = (torch.arange(height, device=K.device, dtype=K.dtype) + .5 - K[1, 2]) / K[1, 1]
    return x, y


@torch.no_grad()
def _frustum_rows(means, log_scales, viewmat, K, width, height, chunk_size=262144):
    """Keep any Gaussian whose finite opacity support can intersect a camera ray."""
    # Planes face the interior. An extra pixel of margin also accommodates
    # numerical roundoff at the image boundary. Native pinhole cameras are rigid.
    slopes = torch.stack(((K[0, 2] + 1) / K[0, 0], (width + 1 - K[0, 2]) / K[0, 0],
                          (K[1, 2] + 1) / K[1, 1], (height + 1 - K[1, 2]) / K[1, 1]))
    normal_length = torch.sqrt(1 + slopes.square())
    masks = []
    for start in range(0, len(means), chunk_size):
        points = means[start:start + chunk_size]
        # Explicit dot products avoid TF32 precision loss in the culling predicate.
        cam = tuple((points * axis[:3]).sum(-1) + axis[3] for axis in viewmat[:3])
        x, y, z = cam
        # gsplat drops alpha < 1/255. A contributing ray therefore comes
        # within sqrt(2 log(255)) < 3.34 standard deviations of the mean.
        # The largest principal scale bounds support for every orientation.
        radius = 3.5 * log_scales[start:start + chunk_size].amax(dim=-1).exp()
        keep = ((z >= -radius)
                & (x + slopes[0] * z >= -normal_length[0] * radius)
                & (-x + slopes[1] * z >= -normal_length[1] * radius)
                & (y + slopes[2] * z >= -normal_length[2] * radius)
                & (-y + slopes[3] * z >= -normal_length[3] * radius))
        masks.append(keep)
    # Materializing CUDA indices synchronizes the host. Do this once per
    # camera instead of once per 262k rows in a multi-million point scan.
    return torch.where(torch.cat(masks))[0] if masks else means.new_empty(0, dtype=torch.long)


def render_prior_depth(splats, camtoworld, K, *, width, height, near_plane=.01, far_plane=1e10):
    """Return expected camera-z depth and alpha [H,W] on the supplied pinhole grid.

    Inputs are the trainer's raw splat parameters. K is already scaled to this
    grid. The CUDA pass uses the ray/ellipsoid response, UT binning and classic
    rasterization of the fused NHT forward pass, with no positional encoding,
    appearance features or shader. Depth is the expected closest hit along
    the ray converted to optical-axis depth in the normalized training world.
    """
    if min(width, height) <= 0 or not 0 < near_plane < far_plane:
        raise ValueError("Expected positive dimensions and 0 < near_plane < far_plane")
    means = splats["means"]
    K = _single_matrix(K, 3).to(means)
    c2w = _single_matrix(camtoworld, 4).to(means)
    viewmat = torch.linalg.inv(c2w)
    rows = _frustum_rows(means, splats["scales"], viewmat, K, width, height)
    if not rows.numel():
        zero = splats["opacities"][:0].sum().expand(height, width)
        return zero, zero

    from gsplat.rendering import rasterization

    depth, alpha, _ = rasterization(
        means=means.index_select(0, rows),
        quats=F.normalize(splats["quats"].index_select(0, rows), dim=-1),
        scales=splats["scales"].index_select(0, rows).exp(),
        opacities=splats["opacities"].index_select(0, rows).reshape(-1).sigmoid(),
        colors=None, viewmats=viewmat[None], Ks=K[None], width=width, height=height,
        near_plane=near_plane, far_plane=far_plane, render_mode="Ed", camera_model="pinhole",
        with_ut=True, with_eval3d=True, rasterize_mode="classic", tile_size=16,
        packed=False, sparse_grad=False,
    )
    x, y = _pixel_slopes(K, width, height)
    distance_to_z = torch.rsqrt(1 + x.square()[None, :] + y.square()[:, None])
    return depth[0, :, :, 0] * distance_to_z, alpha[0, :, :, 0]


def depth_normals(depth, K):
    """Unproject camera-z, then estimate camera-facing OpenCV normals and valid cross stencils."""
    if depth.ndim != 2 or not depth.is_floating_point():
        raise ValueError("Expected a floating-point HxW camera-z map")
    height, width = depth.shape
    K = _single_matrix(K, 3).to(depth)
    finite = depth.isfinite() & (depth > 0)
    if min(height, width) < 3:
        return depth.new_zeros(height, width, 3), torch.zeros_like(finite)
    z = torch.where(finite, depth, 0)
    x, y = _pixel_slopes(K, width, height)
    points = torch.stack((z * x[None, :], z * y[:, None], z), dim=-1)
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    normal = torch.linalg.cross(dy, dx, dim=-1)
    length = torch.linalg.vector_norm(normal, dim=-1)
    valid = (finite[1:-1, 1:-1] & finite[1:-1, 2:] & finite[1:-1, :-2]
             & finite[2:, 1:-1] & finite[:-2, 1:-1] & length.isfinite() & (length > 1e-12))
    normal = torch.where(valid[..., None], normal, 0) / torch.where(valid, length, 1)[..., None]
    facing_away = (normal * points[1:-1, 1:-1]).sum(dim=-1, keepdim=True) > 0
    normal = torch.where(facing_away, -normal, normal)
    return F.pad(normal, (0, 0, 1, 1, 1, 1)), F.pad(valid, (1, 1, 1, 1))
