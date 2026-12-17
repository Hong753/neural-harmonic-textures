"""Perspective-correct Gaussian disks with per-hit Neural Harmonic Textures.

Geometry, opacity, and all three phase anchors are differentiable. Camera
intrinsics, tile assignment, clipping and center-depth order are fixed for
each forward/backward pair. Pixels use OpenCV rays with centers at i+0.5.
"""

import os

import torch
import torch.nn.functional as F


_RADIUS = 3.5
_TILE = 8


def _geometry(centers, u, v, K):
    # Give distant subpixel disks a half-pixel minimum sigma in world units.
    # Retain each direction so oblique disks still have the right foreshortening.
    min_sigma = centers[:, 2:3].clamp_min(0) / (K[0, 0] + K[1, 1])

    def guard(axis):
        return axis * (min_sigma / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_min(1.)

    u, v = guard(u), guard(v)
    n = F.normalize(torch.linalg.cross(u, v), dim=-1, eps=1e-12)
    n = torch.where((n * centers).sum(-1, keepdim=True) > 0, -n, n)
    return torch.cat((centers, u, v, n), dim=-1)


def _coarse(width, height):
    # At most a 16 x 16 coarse grid, independent of render resolution.
    return max(4, (max(width, height) + _TILE * 16 - 1) // (_TILE * 16))


@torch.no_grad()
def _tiles(geometry, K, width, height):
    """Conservative projected support, packed tile/Z sort, and CSR offsets."""
    nx, ny = (width + _TILE - 1) // _TILE, (height + _TILE - 1) // _TILE
    c, u, v, _ = geometry.split(3, dim=-1)
    focal, principal = K.diagonal()[:2], K[:2, 2]
    z = c[:, 2:3]
    q = c[:, :2] / z.clamp_min(1e-3)
    screen = q * focal + principal
    # Bound (Cxy + s Uxy + t Vxy) / (Cz + s Uz + t Vz) about Cxy / Cz
    # over s² + t² <= R². If the support intersects the camera plane the
    # projection is unbounded, so use the full image for that disk.
    near = z - _RADIUS * torch.hypot(u[:, 2:3], v[:, 2:3])
    radius = _RADIUS * focal * torch.hypot(
        u[:, :2] - q * u[:, 2:3], v[:, :2] - q * v[:, 2:3]
    ) / near.clamp_min(1e-6)
    # Intersect the bound with the projection of the support's 3D AABB.
    # This also bounds off-axis disks that cross the eye plane.
    reach = _RADIUS * torch.hypot(u[:, :2], v[:, :2])
    far = (2 * z - near).clamp_min(1e-3)
    mn, mx = c[:, :2] - reach, c[:, :2] + reach
    lower = mn / torch.where(mn > 0, far, near.clamp_min(1e-3)) * focal + principal
    upper = mx / torch.where(mx < 0, far, near.clamp_min(1e-3)) * focal + principal
    lower = torch.where(near > 0, lower.maximum(screen - radius), lower)
    upper = torch.where(near > 0, upper.minimum(screen + radius), upper)
    limits = geometry.new_tensor([nx, ny])
    lo = ((lower - .01) / _TILE).floor().clamp_min(0).minimum(limits).long()
    hi = ((upper + .01) / _TILE).ceil().clamp_min(0).minimum(limits).long()

    # Use a second, coarser grid for giant projected footprints. The lists are
    # merged in order at render time. A single disk now needs at most 256
    # entries even if its support crosses the eye plane and spans the image.
    block = _coarse(width, height)
    bx, by = (nx + block - 1) // block, (ny + block - 1) // block
    coarse = (hi - lo).prod(1) > min(256, block * block)
    lo = torch.where(coarse[:, None], lo // block, lo)
    hi = torch.where(coarse[:, None], (hi + block - 1) // block, hi)
    dx, dy = (hi - lo).clamp_min(0).unbind(1)
    counts = torch.where(z[:, 0] > 1e-3, dx * dy, 0)
    ids = torch.repeat_interleave(counts)
    span = torch.arange(ids.numel(), device=c.device) - (counts.cumsum(0) - counts)[ids]
    stride = dx[ids]
    row_width = torch.where(coarse, bx, nx)
    first = lo[:, 1] * row_width + lo[:, 0] + coarse.long() * (nx * ny)
    tiles = first[ids] + span % stride + (span // stride) * row_width[ids]
    del span, stride
    # Positive float32 depths sort in the same order as their bits. Stable
    # ordering breaks ties by disk index, also used to merge the grid lists.
    depth_bits = z[:, 0].float().contiguous().view(torch.int32)
    keys = (tiles << 32) | depth_bits[ids].long()
    del tiles
    keys, order = keys.sort(stable=True)
    offsets = torch.searchsorted(keys, torch.arange(nx * ny + bx * by + 1, device=c.device) << 32)
    return offsets, (keys << 32) | ids[order]


def _reference(geometry, features, opacity, K, width, height):
    """Dense PyTorch oracle for small tests. Memory scales as N * W * H."""
    order = geometry[:, 2].argsort(stable=True)
    c, u, v, normal = (p[:, None, None, :] for p in geometry[order].split(3, dim=-1))
    x = (torch.arange(width, device=c.device, dtype=c.dtype) + .5 - K[0, 2]) / K[0, 0]
    y = (torch.arange(height, device=c.device, dtype=c.dtype) + .5 - K[1, 2]) / K[1, 1]

    def project(a):
        return a[..., 0] - a[..., 2] * x, a[..., 1] - a[..., 2] * y[:, None]

    dx, dy = project(c)
    px, py = project(u)
    qx, qy = project(v)
    det = px * qy - py * qx
    good = det.abs() > 1e-12
    det = torch.where(good, det, 1.)
    s = (qx * dy - qy * dx) / det
    t = (py * dx - px * dy) / det
    z = c[..., 2] + u[..., 2] * s + v[..., 2] * t
    valid = good & (z > 1e-3) & (c[..., 2] > 1e-3) & (s.square() + t.square() <= _RADIUS**2)
    s, t, z = (torch.where(valid, a, 0.) for a in (s, t, z))
    a = opacity[order, None, None] * torch.exp(-.5 * (s.square() + t.square()))
    a = torch.where(valid, a.clamp_max(.99), 0.)
    trans = torch.cat((torch.ones_like(a[:1]), (1 - a).cumprod(0)[:-1]), 0)
    weights = torch.where(trans > 1e-4, trans * a, 0.)
    f0, fu, fv = (p[:, None, None, :] for p in features[order].unbind(1))
    phase = f0 + s[..., None] * (fu - f0) + t[..., None] * (fv - f0)
    harmonics = torch.cat((phase.sin(), phase.cos()), -1)
    return ((weights[..., None] * harmonics).sum(0), weights.sum(0),
            (weights * z).sum(0), (weights[..., None] * normal).sum(0))


class _Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, geometry, features, opacity, K, offsets, ids, width, height):
        if __package__:
            from .nht_disk_kernels import disk_kernel
        else:
            from nht_disk_kernels import disk_kernel
        channels = features.shape[-1]
        image = geometry.new_empty((height, width, 2 * channels + 5))
        grid = (((width + _TILE - 1) // _TILE) * ((height + _TILE - 1) // _TILE),)
        with torch.cuda.device_of(geometry):
            disk_kernel[grid](geometry, features, opacity, K, offsets, ids, image,
                              None, None, None, None, width, height, _TILE, _coarse(width, height), _RADIUS,
                              False, channels, num_warps=4 if channels == 12 else 2)
        ctx.save_for_backward(geometry, features, opacity, K, offsets, ids, image)
        ctx.kernel, ctx.grid = disk_kernel, grid
        return image

    @staticmethod
    def backward(ctx, grad_image):
        geometry, features, opacity, K, offsets, ids, image = ctx.saved_tensors
        gg, gf, ga = map(torch.zeros_like, (geometry, features, opacity))
        height, width = image.shape[:2]
        with torch.cuda.device_of(geometry):
            ctx.kernel[ctx.grid](
                geometry, features, opacity, K, offsets, ids, image,
                grad_image.contiguous(), gg, gf, ga, width, height, _TILE, _coarse(width, height), _RADIUS,
                True, features.shape[-1], num_warps=2)
        return gg, gf, ga, None, None, None, None, None


def rasterize(centers, axis_u, axis_v, features, opacity, K, width, height, *, backend="auto"):
    """Render pre-culled camera-space disks with one-sigma tangent axes.

    Inputs are N x 3 centers and axes, N x 3 x C phase features (origin, +U,
    +V) with C=8 or 12, N opacity probabilities and 3 x 3 pinhole intrinsics.
    Outputs are H x W x 2C (sin then cos), H x W alpha, H x W axial depth and H x W x 3
    camera-facing normals. All are unnormalized visibility-weighted sums.
    """
    n = len(centers)
    if (centers.shape != (n, 3) or axis_u.shape != centers.shape or axis_v.shape != centers.shape
            or features.shape not in ((n, 3, 8), (n, 3, 12)) or opacity.numel() != n or K.shape != (3, 3)
            or width < 1 or height < 1):
        raise ValueError("Expected Nx3 centers and axes, Nx3x8 or Nx3x12 features, N opacities, 3x3 K and positive dimensions")
    if backend == "auto":
        backend = "triton" if centers.is_cuda else "torch"
    if backend not in ("torch", "triton"):
        raise ValueError("backend must be 'auto', 'torch' or 'triton'")
    if any(a.device != centers.device or a.dtype != centers.dtype for a in (axis_u, axis_v, features, opacity, K)):
        raise ValueError("All disk tensors and intrinsics must share dtype and device")
    K = K.detach().contiguous()
    opacity = opacity.reshape(-1)
    geometry = _geometry(centers, axis_u, axis_v, K)
    if backend == "torch":
        return _reference(geometry, features, opacity, K, width, height)
    if not centers.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        raise ValueError("Triton needs CUDA. Use backend='torch' for small CPU tests.")
    if centers.dtype != torch.float32:
        raise ValueError("The Triton kernel requires float32")
    offsets, ids = _tiles(geometry, K, width, height)
    image = _Raster.apply(geometry, features.contiguous(), opacity.contiguous(), K, offsets, ids, width, height)
    aux = 2 * features.shape[-1]
    return image[..., :aux], image[..., aux], image[..., aux+1], image[..., aux+2:]
