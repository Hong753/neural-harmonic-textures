"""3DGS front-to-back blending of spatially varying NHT phases on fixed splats."""

import torch
import triton
import triton.language as tl


@triton.jit
def _blend(Footprint, Planes, Offsets, Ids, Out, Alpha, Grad, DPlanes,
           W: tl.constexpr, H: tl.constexpr, TILE: tl.constexpr, BACKWARD: tl.constexpr):
    tile = tl.program_id(0)
    nx: tl.constexpr = (W + TILE - 1) // TILE
    pixel = tl.arange(0, TILE*TILE)
    x = tile % nx * TILE + pixel % TILE
    y = tile // nx * TILE + pixel // TILE
    live = (x < W) & (y < H)
    ch = tl.arange(0, 16)
    mask = live[:, None] & (ch[None, :] < 12)
    base = ((y * W + x) * 24)[:, None] + ch[None, :]
    if BACKWARD:
        gs = tl.load(Grad + base, mask, 0.)
        gc = tl.load(Grad + base + 12, mask, 0.)
    else:
        hs = tl.full((TILE*TILE, 16), 0., tl.float32)
        hc = tl.full((TILE*TILE, 16), 0., tl.float32)
    trans = tl.full((TILE*TILE,), 1., tl.float32)
    i = tl.load(Offsets + tile)
    end = tl.load(Offsets + tile + 1)
    while i < end:
        index = tl.load(Ids + i)
        g = Footprint + index * 6
        dx, dy = x + .5 - tl.load(g), y + .5 - tl.load(g + 1)
        sigma = .5 * (tl.load(g + 2)*dx*dx + tl.load(g + 4)*dy*dy) + tl.load(g + 3)*dx*dy
        a = tl.minimum(.99, tl.load(g + 5) * tl.exp(-sigma))
        accept = live & (sigma >= 0.) & (a >= 1./255.)
        # As in gsplat, exclude the hit that would cross the termination threshold.
        next_t = trans * (1. - a)
        live = live & ~((next_t <= 1.e-4) & accept)
        accept = accept & live
        if tl.sum(accept.to(tl.int32), axis=0) > 0:
            weight = tl.where(accept, trans * a, 0.)
            p = index * 36 + ch
            phi = tl.load(Planes + p, ch < 12, 0.)[None, :] + (
                dx[:, None] * tl.load(Planes + p + 12, ch < 12, 0.)[None, :] +
                dy[:, None] * tl.load(Planes + p + 24, ch < 12, 0.)[None, :])
            sn, cs = tl.sin(phi), tl.cos(phi)
            if BACKWARD:
                grad = weight[:, None] * (gs * cs - gc * sn)
                tl.atomic_add(DPlanes + p, tl.sum(grad, axis=0), mask=ch < 12, sem="relaxed")
                tl.atomic_add(DPlanes + p + 12, tl.sum(grad * dx[:, None], axis=0), mask=ch < 12, sem="relaxed")
                tl.atomic_add(DPlanes + p + 24, tl.sum(grad * dy[:, None], axis=0), mask=ch < 12, sem="relaxed")
            else:
                hs += weight[:, None] * sn
                hc += weight[:, None] * cs
            trans = tl.where(accept, next_t, trans)
        i += 1
        if tl.sum(live.to(tl.int32), axis=0) == 0:
            i = end
    if not BACKWARD:
        tl.store(Out + base, hs, mask)
        tl.store(Out + base + 12, hc, mask)
        tl.store(Alpha + y * W + x, 1. - trans, (x < W) & (y < H))


class _Composite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, footprint, planes, offsets, ids, width, height, tile):
        offsets = torch.cat((offsets.flatten(), offsets.new_full((1,), ids.numel())))
        out = planes.new_empty(height, width, 24)
        alpha = planes.new_empty(height, width)
        grid = (offsets.numel() - 1,)
        with torch.cuda.device_of(planes):
            _blend[grid](footprint, planes, offsets, ids, out, alpha, None, None,
                         width, height, tile, False, num_warps=2)
        ctx.mark_non_differentiable(alpha)
        ctx.save_for_backward(footprint, planes, offsets, ids)
        ctx.tile = tile
        return out, alpha

    @staticmethod
    def backward(ctx, grad, _):
        footprint, planes, offsets, ids = ctx.saved_tensors
        dplanes = torch.zeros_like(planes)
        grid = (offsets.numel() - 1,)
        with torch.cuda.device_of(planes):
            _blend[grid](footprint, planes, offsets, ids, None, None, grad.contiguous(), dplanes,
                         grad.shape[1], grad.shape[0], ctx.tile, True, num_warps=2)
        return None, dplanes, None, None, None, None, None


composite = _Composite.apply
