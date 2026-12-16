"""Camera-space first hits on the explicit support mesh.

Visibility is discrete. After the Z test, ray/plane intersections and normals
remain differentiable with respect to the three vertices of the winning face.
"""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


_NEAR = .01  # metres
_EMPTY = torch.iinfo(torch.int64).max


if triton is not None:
    @triton.jit
    def _bounds(a, b, c, za, zb, zc, center, extent: tl.constexpr, near: tl.constexpr):
        # Homogeneous frustum rejection also works for faces crossing the eye.
        if (a + center * za < 0) & (b + center * zb < 0) & (c + center * zc < 0):
            return 0, 0
        if (a > (extent - center) * za) & (b > (extent - center) * zb) & (c > (extent - center) * zc):
            return 0, 0
        if tl.minimum(za, tl.minimum(zb, zc)) <= near:
            return 0, extent
        x, y, z = center + a / za, center + b / zb, center + c / zc
        lo = tl.minimum(x, tl.minimum(y, z))
        hi = tl.maximum(x, tl.maximum(y, z))
        return tl.maximum(lo, 0.).to(tl.int32), tl.minimum(hi + 1., extent).to(tl.int32)

    @triton.jit
    def _raster(tri, plane, intrinsic, keys, W: tl.constexpr, H: tl.constexpr,
                NEAR: tl.constexpr, BLOCK: tl.constexpr):
        # One warp per triangle. Positive float depth bits sort numerically.
        # Combining depth and ID in one atomic gives deterministic tie breaks.
        f = tl.program_id(0)
        p = tri + f * 9
        az, bz, cz = tl.load(p + 2), tl.load(p + 5), tl.load(p + 8)
        if tl.maximum(az, tl.maximum(bz, cz)) <= NEAR:
            return
        ay, by, cy = tl.load(p + 1), tl.load(p + 4), tl.load(p + 7)
        fy, oy = tl.load(intrinsic + 4), tl.load(intrinsic + 5)
        top, bottom = _bounds(fy * ay, fy * by, fy * cy, az, bz, cz, oy, H, NEAR)
        if bottom <= top:
            return
        ax, bx, cx = tl.load(p), tl.load(p + 3), tl.load(p + 6)
        fx, ox, skew = tl.load(intrinsic), tl.load(intrinsic + 2), tl.load(intrinsic + 1)
        left, right = _bounds(fx * ax + skew * ay, fx * bx + skew * by, fx * cx + skew * cy,
                              az, bz, cz, ox, W, NEAR)
        if right <= left:
            return
        q = plane + f * 4
        nx, ny, nz, d = tl.load(q), tl.load(q + 1), tl.load(q + 2), tl.load(q + 3)
        stride = right - left
        size = stride * (bottom - top)
        start = 0
        while start < size:
            lane = start + tl.arange(0, BLOCK)
            ix, iy = left + lane % stride, top + lane // stride
            y = (iy + .5 - oy) / fy
            x = (ix + .5 - ox - skew * y) / fx
            # Project along the pixel ray. Edge tests avoid dividing by the
            # individual vertex depths and work on both triangle windings.
            u, v = ax - x * az, ay - y * az
            s, t = bx - x * bz, by - y * bz
            g, h = cx - x * cz, cy - y * cz
            a, b, c = s * h - t * g, g * v - h * u, u * t - v * s
            inside = ((a >= 0) & (b >= 0) & (c >= 0)) | ((a <= 0) & (b <= 0) & (c <= 0))
            denom = nx * x + ny * y + nz
            z = d / tl.where(tl.abs(denom) > 1e-8, denom, 1.)
            hit = (lane < size) & inside & (tl.abs(denom) > 1e-8) & (z > NEAR)
            key = (z.to(tl.int32, bitcast=True).to(tl.int64) << 32) | f.to(tl.int64)
            tl.atomic_min(keys + iy * W + ix, key, mask=hit, sem="relaxed")
            start += BLOCK


@torch.no_grad()
def _visibility_gpu(tri, plane, K, width, height):
    if triton is None:
        raise RuntimeError("CUDA mesh supervision requires Triton from the PyTorch installation")
    keys = torch.full((height, width), _EMPTY, dtype=torch.int64, device=tri.device)
    _raster[(len(tri),)](tri, plane, K.contiguous(), keys, width, height, _NEAR, 64, num_warps=1)
    return torch.where(keys == _EMPTY, -1, keys & 0xffffffff)


@torch.no_grad()
def _visibility_cpu(tri, plane, x, y):
    """Small-scene PyTorch reference with bounded temporary storage."""
    nearest = torch.full_like(x, torch.inf)
    ids = torch.full_like(x, -1, dtype=torch.long)
    chunk = max(1, 1_000_000 // x.numel())
    for start in range(0, len(tri), chunk):
        p = tri[start:start + chunk, :, None, None]
        u, s, g = (p[..., 0] - x * p[..., 2]).unbind(1)
        v, t, h = (p[..., 1] - y * p[..., 2]).unbind(1)
        a, b, c = s * h - t * g, g * v - h * u, u * t - v * s
        inside = ((a >= 0) & (b >= 0) & (c >= 0)) | ((a <= 0) & (b <= 0) & (c <= 0))
        nx, ny, nz, d = plane[start:start + chunk, None, None].unbind(-1)
        denom = nx * x + ny * y + nz
        z = d / denom
        hit = inside & (denom.abs() > 1e-8) & (z > _NEAR)
        distance, index = torch.where(hit, z, torch.inf).min(0)
        ids = torch.where(distance < nearest, index + start, ids)
        nearest = torch.minimum(nearest, distance)
    return ids


def render_surface(vertices, faces, K, c2w, width, height):
    """Return HxW camera Z, HxWx3 camera-facing unit normals, and HxW face IDs.

    OpenCV camera-to-world pose, pixel centers at (x+.5, y+.5), metres.
    Background is zero for geometry and -1 for IDs. CUDA uses float32.
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Expected Vx3 vertices and Fx3 triangular faces")
    if faces.dtype not in (torch.int32, torch.int64) or faces.device != vertices.device:
        raise ValueError("Integer face indices must share the vertex device")
    if K.shape != (3, 3) or c2w.shape != (4, 4) or min(width, height) < 1:
        raise ValueError("Expected 3x3 K, 4x4 camera pose and positive image dimensions")
    if vertices.dtype != torch.float32 and (vertices.is_cuda or vertices.dtype != torch.float64):
        raise ValueError("Use float32 vertices, or float64 on CPU")
    if not len(faces):
        zero = vertices.sum() * 0.
        ids = torch.full((height, width), -1, device=vertices.device, dtype=torch.long)
        return zero.expand(height, width), zero.expand(height, width, 3), ids

    K, c2w = K.to(vertices), c2w.to(vertices)
    with torch.autocast(device_type=vertices.device.type, enabled=False):
        camera = (vertices - c2w[:3, 3]) @ c2w[:3, :3]
    tri = camera[faces].contiguous()
    a, b, c = tri.unbind(1)
    n = F.normalize(torch.linalg.cross(b - a, c - a), dim=1, eps=1e-12)
    d = (n * a).sum(1, keepdim=True)
    plane = torch.cat((n, d), 1)
    plane = torch.where(d > 0, -plane, plane).contiguous()

    cols = torch.arange(width, device=vertices.device, dtype=vertices.dtype)
    rows = torch.arange(height, device=vertices.device, dtype=vertices.dtype)
    y = (rows[:, None] + .5 - K[1, 2]) / K[1, 1]
    x = (cols + .5 - K[0, 2] - K[0, 1] * y) / K[0, 0]
    if vertices.is_cuda:
        with torch.cuda.device(vertices.device):
            ids = _visibility_gpu(tri, plane, K, width, height)
    else:
        ids = _visibility_cpu(tri, plane, x, y)

    # Recompute only the winning depth with autograd. Avoid division by a
    # grazing or invalid plane even at masked pixels, for a finite backward.
    pixels = plane[ids.clamp_min(0)]
    normals = pixels[..., :3]
    denom = normals[..., 0] * x + normals[..., 1] * y + normals[..., 2]
    valid = (ids >= 0) & (denom.abs() > 1e-8)
    z = pixels[..., 3] / torch.where(valid, denom, 1.)
    valid = valid & (z > _NEAR) & z.isfinite()
    return (torch.where(valid, z, 0.), torch.where(valid[..., None], normals, 0.),
            torch.where(valid, ids, -1))
