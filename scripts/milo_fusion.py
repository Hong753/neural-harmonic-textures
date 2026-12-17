"""MILo field initialization by streaming training views over irregular pivots.

All positions and first-hit camera Z values are metric in the centered COLMAP
frame. Distances are positive in front of a surface. A pivot hidden behind all
observations starts inside (-1) with zero confidence, never a hard inside label.
"""
import numpy as np
import torch
from tqdm import tqdm

from omega_lidar import _project

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


# One scanner return carries the same weight as four rendered observations.
_RENDER_WEIGHT = .25
_CHUNK = 262144


if triton is not None:
    @triton.jit
    def _integrate_kernel(P, Tau, K, Pose, Scan, Render, Sum, Square, Weight, n, h, w,
                          RENDER_WEIGHT: tl.constexpr, BLOCK: tl.constexpr):
        # One thread owns a pivot. Views execute on the same CUDA stream.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(P + i*3, i < n, 0.) - tl.load(Pose + 3)
        y = tl.load(P + i*3+1, i < n, 0.) - tl.load(Pose + 7)
        z = tl.load(P + i*3+2, i < n, 0.) - tl.load(Pose + 11)
        u = x*tl.load(Pose) + y*tl.load(Pose + 4) + z*tl.load(Pose + 8)
        v = x*tl.load(Pose + 1) + y*tl.load(Pose + 5) + z*tl.load(Pose + 9)
        d = x*tl.load(Pose + 2) + y*tl.load(Pose + 6) + z*tl.load(Pose + 10)
        divisor = tl.where(d > 0., d, 1.)
        a = (u*tl.load(K) + v*tl.load(K + 1)) / divisor + tl.load(K + 2)
        b = v*tl.load(K + 4) / divisor + tl.load(K + 5)
        hit = (i < n) & (d > 0.) & (a >= 0.) & (a < w) & (b >= 0.) & (b < h)
        if tl.max(hit.to(tl.int32), 0) == 0:
            return
        px = tl.where(hit, a, 0.).to(tl.int32)
        py = tl.where(hit, b, 0.).to(tl.int32)
        pixel = py*w + px
        # LiDAR is sparse: sample the nearest hit at this pixel without
        # interpolating through foreground edges or across missing returns.
        laser = tl.load(Scan + pixel, hit, 0.)
        ref = tl.load(Render + pixel, hit, 0.)
        measured = (laser > 0.) & (laser < float("inf"))
        rendered = (ref > 0.) & (ref < float("inf"))
        ref = tl.where(rendered, ref, 0.)
        # Depth pixels have centers (i+0.5, j+0.5). Bilinear reconstruction
        # only on the same depth layer as the containing pixel.
        dx = a - (px + .5)
        dy = b - (py + .5)
        fx = tl.abs(dx)
        fy = tl.abs(dy)
        nx = px + tl.where(dx > 0., 1, -1)
        ny = py + tl.where(dy > 0., 1, -1)
        norm = (1. - fx)*(1. - fy)
        total = ref*norm
        for k in tl.static_range(3):
            cx = px if k == 1 else nx
            cy = py if k == 0 else ny
            wx = 1. - fx if k == 1 else fx
            wy = 1. - fy if k == 0 else fy
            ok = rendered & (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
            dep = tl.load(Render + cy*w + cx, ok, 0.)
            use = (dep > 0.) & (tl.abs(dep-ref) <= .01 + .005*ref)
            norm += tl.where(use, wx*wy, 0.)
            total += tl.where(use, dep*wx*wy, 0.)
        gs = tl.where(rendered, total / norm, 0.)
        # A far scan return seen through a sampling gap must not carve out
        # a closer layer on the rendered ray.
        take_scan = measured & ((rendered == 0) | (laser <= gs + .02 + .005*gs))
        depth = tl.where(take_scan, laser, gs)
        weight = tl.where(take_scan, 1., RENDER_WEIGHT)
        sdf = tl.minimum(1., (depth - d) / tl.load(Tau + i, hit, 1.))
        keep = hit & (measured | rendered) & (sdf >= -1.)
        tl.store(Sum + i, tl.load(Sum + i, keep, 0.) + weight*sdf, keep)
        tl.store(Square + i, tl.load(Square + i, keep, 0.) + weight*sdf*sdf, keep)
        tl.store(Weight + i, tl.load(Weight + i, keep, 0.) + weight, keep)


def _integrate_torch(positions, tau, K, pose, scan, render, moments):
    """Chunked CPU implementation and numerical reference for Triton."""
    h, w = render.shape
    for start in range(0, len(positions), _CHUNK):
        x, y, z = ((positions[start:start+_CHUNK] - pose[:3, 3]) @ pose[:3, :3]).unbind(1)
        a = (x*K[0, 0] + y*K[0, 1]) / z + K[0, 2]
        b = y*K[1, 1] / z + K[1, 2]
        hit = ((z > 0.) & (a >= 0.) & (a < w) & (b >= 0.) & (b < h)).nonzero().flatten()
        ix = start + hit
        px, py = a[hit].long(), b[hit].long()
        laser = scan[py, px]
        ref = render[py, px]
        measured = (laser > 0.) & laser.isfinite()
        rendered = (ref > 0.) & ref.isfinite()
        ref = torch.where(rendered, ref, 0.)
        dx, dy = a[hit]-px-.5, b[hit]-py-.5
        nx = px + torch.where(dx > 0., 1, -1)
        ny = py + torch.where(dy > 0., 1, -1)
        fx, fy = dx.abs(), dy.abs()
        norm = (1.-fx)*(1.-fy)
        total = ref*norm
        for cx, cy, weight in ((nx, py, fx*(1.-fy)), (px, ny, (1.-fx)*fy), (nx, ny, fx*fy)):
            dep = render[cy.clamp(0, h-1), cx.clamp(0, w-1)]
            ok = rendered & (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
            ok &= (dep > 0.) & ((dep-ref).abs() <= .01 + .005*ref)
            total += torch.where(ok, dep * weight, 0.)
            norm += torch.where(ok, weight, 0.)
        gs = total / norm
        take_scan = measured & (~rendered | (laser <= gs + .02 + .005*gs))
        depth = torch.where(take_scan, laser, gs)
        weight = torch.where(take_scan, 1., _RENDER_WEIGHT)
        sdf = ((depth-z[hit])/tau[ix]).clamp_max(1.)
        keep = (measured | rendered) & (sdf >= -1.)
        ix, weight, sdf = ix[keep], weight[keep], sdf[keep]
        moments[0, ix] += weight*sdf
        moments[1, ix] += weight*sdf.square()
        moments[2, ix] += weight


def _integrate_gpu(positions, tau, K, pose, scan, render, moments):
    h, w = render.shape
    with torch.cuda.device_of(positions):
        _integrate_kernel[(triton.cdiv(len(positions), 256),)](
            positions, tau, K, pose, scan, render, *moments.unbind(0),
            len(positions), h, w, _RENDER_WEIGHT, 256)


@torch.no_grad()
def fuse(positions, radii, data, render_depth, views=0):
    """Return flat normalized signed distances and confidence, both float32.

    render_depth(index) must supply camera Z in metres at data.camera(index)'s
    resolution with nonpositive values for missing hits. A positive views count
    selects evenly spaced training views. Zero uses the entire training split.
    No images, validation data, dense grids or per-view observations are cached.
    This computes targets only. Optimize a separate differentiable field.
    """
    n = len(positions)
    if positions.shape != (n, 3) or radii.numel() != n or not 0 < n < 2**31 // 3:
        raise ValueError("Expected one position (N,3) and radius per pivot")
    device = positions.device
    if radii.device != device:
        raise ValueError("Pivots and radii must share a device")
    positions = positions.float().contiguous()
    radii = radii.float().reshape(-1)
    if not (positions.isfinite().all() and radii.isfinite().all() and (radii >= 0.).all()):
        raise ValueError("Expected finite pivot geometry and nonnegative radii")
    train = list(data.train)
    if not train or views < 0 or set(train).intersection(data.val):
        raise ValueError("Expected disjoint training and validation sets and a nonnegative view limit")
    if 0 < views < len(train):
        train = [train[i] for i in np.linspace(0, len(train)-1, views, dtype=int)]

    # Keep MILo's extent-based tolerance for typical surfaces, with a metric
    # floor for scanner uncertainty and a cap for oversized Gaussian pivots.
    base = min(.05, max(.02, .002*float(data.scene_scale)))
    tau = radii.clamp(min=base, max=.08).contiguous()
    moments = positions.new_zeros((3, n))
    xyz = data.scan()[0].float().contiguous()
    if xyz.device != device:
        raise ValueError("Pivots and LiDAR data must share a device")
    integrate = _integrate_gpu if positions.is_cuda and triton is not None else _integrate_torch
    with torch.autocast(device.type, enabled=False):
        for index in tqdm(train, desc="Fusing LiDAR and Gaussian depths", unit="view"):
            K, pose, h, w = data.camera(index)
            if K.device != device or pose.device != device:
                raise ValueError("Pivots and camera matrices must share a device")
            depth = render_depth(index)
            if depth.shape != (h, w) or depth.device != device:
                raise ValueError(f"Expected Gaussian camera Z of shape {(h,w)} on {device} for view {index}")
            K, pose = K.float().contiguous(), pose.float().contiguous()
            scan = _project(xyz, K, pose, h, w)[0]
            integrate(positions, tau, K, pose, scan, depth.float().contiguous(), moments)
            del depth, scan

    total, square, weight = moments
    normalizer = weight.clamp_min(_RENDER_WEIGHT)
    mean = total / normalizer
    variance = (square / normalizer - mean.square()).clamp(0., 1.)
    confidence = (weight / (weight + 1.)) * (1. - variance)
    return torch.where(weight > 0., mean.clamp(-1., 1.), -1.), confidence
