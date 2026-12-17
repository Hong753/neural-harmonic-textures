"""Conservative camera culling before differentiable marching tetrahedra."""

import torch

from nht_disk_surface import _NEAR

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


# Each pivot has five frustum bits and one of two sign bits. Linear
# interpolation stays inside the convex hull, so any bit common to all four
# endpoints rules out a visible crossing. Expand the frustum by one pixel and
# the near plane by ten micrometres to tolerate projection roundoff.
_MIN_Z = _NEAR - 1.e-5


def _torch_mask(xyz, cells, sdf, K, pose, width, height):
    x, y, z = ((xyz - pose[:3, 3]) @ pose[:3, :3]).unbind(1)
    u = K[0, 0]*x + K[0, 1]*y + K[0, 2]*z
    v = K[1, 1]*y + K[1, 2]*z
    code = torch.where(sdf < 0, 32, 64).byte()
    code |= (u < -z).byte()
    code |= (u > (width + 1)*z).byte() << 1
    code |= (v < -z).byte() << 2
    code |= (v > (height + 1)*z).byte() << 3
    code |= (z < _MIN_Z).byte() << 4
    keep = torch.empty(len(cells), device=cells.device, dtype=torch.bool)
    for block, out in zip(cells.split(1 << 20), keep.split(1 << 20)):
        a, b, c, d = code[block].unbind(1)
        out.copy_((a & b & c & d) == 0)
    return keep


if triton is not None:
    @triton.jit
    def _outcodes(X, SDF, K, Pose, Codes, n, width, height, near,
                  BLOCK: tl.constexpr):
        i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
        a = tl.load(X + 3*i, i < n, 0.) - tl.load(Pose + 3)
        b = tl.load(X + 3*i + 1, i < n, 0.) - tl.load(Pose + 7)
        c = tl.load(X + 3*i + 2, i < n, 0.) - tl.load(Pose + 11)
        x = a*tl.load(Pose) + b*tl.load(Pose + 4) + c*tl.load(Pose + 8)
        y = a*tl.load(Pose + 1) + b*tl.load(Pose + 5) + c*tl.load(Pose + 9)
        z = a*tl.load(Pose + 2) + b*tl.load(Pose + 6) + c*tl.load(Pose + 10)
        # Keep homogeneous coordinates, including for sites behind the eye.
        u = tl.load(K)*x + tl.load(K + 1)*y + tl.load(K + 2)*z
        v = tl.load(K + 4)*y + tl.load(K + 5)*z
        code = tl.where(tl.load(SDF + i, i < n, 0.) < 0., 32, 64)
        code |= tl.where(u < -z, 1, 0)
        code |= tl.where(u > (width + 1)*z, 2, 0)
        code |= tl.where(v < -z, 4, 0)
        code |= tl.where(v > (height + 1)*z, 8, 0)
        code |= tl.where(z < near, 16, 0)
        tl.store(Codes + i, code, i < n)

    @triton.jit
    def _filter(Cells, Codes, Keep, n, count, BLOCK: tl.constexpr):
        # Read consecutive indices once. Never materialize four arrays of
        # per-cell site coordinates or int64 copies of the full cell list.
        i = tl.program_id(0)*BLOCK*4 + tl.arange(0, BLOCK*4)
        idx = tl.load(Cells + i, i < count*4, -1)
        code = tl.load(Codes + idx, (idx >= 0) & (idx < n), 128).to(tl.int32)
        ac, bd = tl.split(tl.reshape(code, (BLOCK, 2, 2)))
        a, c = tl.split(ac)
        b, d = tl.split(bd)
        valid = ((a | b | c | d) & 128) == 0
        j = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
        tl.store(Keep + j, valid & ((a & b & c & d) == 0), j < count)


def _gpu_mask(xyz, cells, sdf, K, pose, width, height):
    code = torch.empty(len(xyz), device=xyz.device, dtype=torch.uint8)
    keep = torch.empty(len(cells), device=cells.device, dtype=torch.bool)
    with torch.cuda.device_of(xyz):
        _outcodes[(triton.cdiv(len(xyz), 256),)](
            xyz.contiguous(), sdf.contiguous(), K.contiguous(), pose.contiguous(), code,
            len(xyz), width, height, _MIN_Z, 256)
        _filter[(triton.cdiv(len(cells), 256),)](
            cells.contiguous(), code, keep, len(xyz), len(cells), 256)
    return keep


@torch.no_grad()
def visible_cells(xyz, cells, sdf, K, pose, width, height):
    """Keep sign-changing tetrahedra that may hit the camera, in input order.

    Inputs use the metric scene frame and an OpenCV camera-to-world pose.
    The integer selection leaves the original sites available for autograd.
    A visible triangle can have *all* its corners outside the image.
    """
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or sdf.numel() != len(xyz)
            or cells.ndim != 2 or cells.shape[1] != 4 or cells.dtype not in (torch.int32, torch.int64)
            or xyz.device != sdf.device or xyz.device != cells.device):
        raise ValueError("Expected aligned 3D sites, signed values and integer tetrahedra")
    if K.shape != (3, 3) or pose.shape != (4, 4) or min(width, height) < 1:
        raise ValueError("Expected 3x3 intrinsics, a 4x4 pose and positive image dimensions")
    if not len(cells):
        return cells
    if not len(xyz) or len(xyz) >= 2**31 // 3 or len(cells) >= 2**31 // 4:
        raise ValueError("Expected nonempty sites and 32-bit indexable buffers")
    mask = _gpu_mask if xyz.is_cuda and triton is not None else _torch_mask
    with torch.autocast(xyz.device.type, enabled=False):
        keep = mask(xyz, cells, sdf.reshape(-1), K.to(xyz), pose.to(xyz), width, height)
    # Stable selection also preserves first-hit ties at shared triangle edges.
    return cells[keep]
