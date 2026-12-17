"""Triton kernels for nht_disk_render. One program per image tile."""

import triton
import triton.language as tl


@triton.jit
def disk_kernel(Geo, Feat, Opacity, K, Offsets, Ids, Out, Grad, DGeo, DFeat, DOpacity,
                W: tl.constexpr, H: tl.constexpr, TILE: tl.constexpr, BLOCK: tl.constexpr, R: tl.constexpr,
                BACKWARD: tl.constexpr, C: tl.constexpr = 8):
    tile = tl.program_id(0)
    nx: tl.constexpr = (W + TILE - 1) // TILE
    idx = tl.arange(0, TILE * TILE)
    # Triton vector widths are powers of two. Mask the four spare lanes
    # for C=12, including atomics, without padding the global scene tensors.
    LANES: tl.constexpr = 8 if C == 8 else 16
    AUX: tl.constexpr = 2 * C
    ch = tl.arange(0, LANES)
    active = ch < C
    x = tile % nx * TILE + idx % TILE
    y = tile // nx * TILE + idx // TILE
    ok = (x < W) & (y < H)
    rx = (x + .5 - tl.load(K + 2)) / tl.load(K)
    ry = (y + .5 - tl.load(K + 5)) / tl.load(K + 4)
    valid_ch = ok[:, None] & active[None, :]
    pixel = (y * W + x) * (AUX + 5)
    harm = pixel[:, None] + ch[None, :]
    aux = pixel + AUX
    trans = tl.full((TILE * TILE,), 1., tl.float32)
    if BACKWARD:
        gs = tl.load(Grad + harm, valid_ch, 0.)
        gc = tl.load(Grad + harm + C, valid_ch, 0.)
        ga = tl.load(Grad + aux, ok, 0.)
        gz = tl.load(Grad + aux + 1, ok, 0.)
        gnx = tl.load(Grad + aux + 2, ok, 0.)
        gny = tl.load(Grad + aux + 3, ok, 0.)
        gnz = tl.load(Grad + aux + 4, ok, 0.)
        # Gradient dotted with the suffix of the composited attributes.
        # Subtracting a hit on each iteration avoids storing per-hit tensors.
        tail = tl.sum(gs * tl.load(Out + harm, valid_ch, 0.) +
                      gc * tl.load(Out + harm + C, valid_ch, 0.), axis=1)
        tail += ga * tl.load(Out + aux, ok, 0.)
        tail += gz * tl.load(Out + aux + 1, ok, 0.)
        tail += gnx * tl.load(Out + aux + 2, ok, 0.)
        tail += gny * tl.load(Out + aux + 3, ok, 0.)
        tail += gnz * tl.load(Out + aux + 4, ok, 0.)
    else:
        hs = tl.full((TILE * TILE, LANES), 0., tl.float32)
        hc = tl.full((TILE * TILE, LANES), 0., tl.float32)
        alpha = tl.full((TILE * TILE,), 0., tl.float32)
        depth = tl.full((TILE * TILE,), 0., tl.float32)
        normal_x = tl.full((TILE * TILE,), 0., tl.float32)
        normal_y = tl.full((TILE * TILE,), 0., tl.float32)
        normal_z = tl.full((TILE * TILE,), 0., tl.float32)

    i = tl.load(Offsets + tile)
    end = tl.load(Offsets + tile + 1)
    ny: tl.constexpr = (H + TILE - 1) // TILE
    bx: tl.constexpr = (nx + BLOCK - 1) // BLOCK
    coarse = nx * ny + (tile // nx // BLOCK) * bx + tile % nx // BLOCK
    big = tl.load(Offsets + coarse)
    big_end = tl.load(Offsets + coarse + 1)
    while (i < end) | (big < big_end):
        # Entries encode positive Z bits over the original disk index.
        # Compare both as one signed int64 and consume exactly one cursor.
        small_key = tl.load(Ids + i, i < end, 0x7fffffffffffffff)
        big_key = tl.load(Ids + big, big < big_end, 0x7fffffffffffffff)
        disk = (tl.minimum(small_key, big_key) & 0xffffffff).to(tl.int32)
        i += (small_key < big_key).to(tl.int64)
        big += (big_key <= small_key).to(tl.int64)
        g = Geo + disk * 12
        ox, oy, oz = tl.load(g), tl.load(g + 1), tl.load(g + 2)
        ux, uy, uz = tl.load(g + 3), tl.load(g + 4), tl.load(g + 5)
        vx, vy, vz = tl.load(g + 6), tl.load(g + 7), tl.load(g + 8)
        # Solve O + s U + t V = z (rx, ry, 1) in local coordinates.
        dx, dy = ox - rx * oz, oy - ry * oz
        px, py = ux - rx * uz, uy - ry * uz
        qx, qy = vx - rx * vz, vy - ry * vz
        det = px * qy - py * qx
        good = tl.abs(det) > 1e-12
        inv = 1. / tl.where(good, det, 1.)
        s0, t0 = (qx * dy - qy * dx) * inv, (py * dx - px * dy) * inv
        z0 = oz + uz * s0 + vz * t0
        visible = ok & good & (z0 > 1e-3) & (trans > 1e-4) & (s0*s0 + t0*t0 <= R*R)
        if tl.sum(visible.to(tl.int32), axis=0) > 0:
            s, t, z = tl.where(visible, s0, 0.), tl.where(visible, t0, 0.), tl.where(visible, z0, 0.)
            nx0, ny0, nz0 = tl.load(g + 9), tl.load(g + 10), tl.load(g + 11)
            density = tl.exp(-.5 * (s*s + t*t))
            raw_a = tl.load(Opacity + disk) * density
            a = tl.where(visible, tl.minimum(.99, raw_a), 0.)
            weight = trans * a
            f = disk * (3 * C) + ch
            base = tl.load(Feat + f, active, 0.)
            du = tl.load(Feat + f + C, active, 0.) - base
            dv = tl.load(Feat + f + 2 * C, active, 0.) - base
            phi = base[None, :] + s[:, None] * du[None, :] + t[:, None] * dv[None, :]
            sn, cs = tl.sin(phi), tl.cos(phi)
            if BACKWARD:
                dot = tl.sum(gs * sn + gc * cs, axis=1) + ga + gz*z + gnx*nx0 + gny*ny0 + gnz*nz0
                tail -= weight * dot
                da = tl.where(visible & (raw_a <= .99), trans * dot - tail / (1. - a), 0.)
                dphi = weight[:, None] * (gs * cs - gc * sn)
                tl.atomic_add(DOpacity + disk, tl.sum(da * density, axis=0), sem="relaxed")
                tl.atomic_add(DFeat + f, tl.sum((1.-s-t)[:, None] * dphi, axis=0), mask=active, sem="relaxed")
                tl.atomic_add(DFeat + f + C, tl.sum(s[:, None] * dphi, axis=0), mask=active, sem="relaxed")
                tl.atomic_add(DFeat + f + 2 * C, tl.sum(t[:, None] * dphi, axis=0), mask=active, sem="relaxed")
                dz = weight * gz
                ds = tl.sum(dphi * du[None, :], axis=1) - da*a*s + dz*uz
                dt = tl.sum(dphi * dv[None, :], axis=1) - da*a*t + dz*vz
                # Implicit derivative of the ray/disk intersection.
                lx, ly = (qy*ds - py*dt)*inv, (px*dt - qx*ds)*inv
                d_center = (-lx, -ly, dz + rx*lx + ry*ly)
                d_normal = (gnx, gny, gnz)
                for j in tl.static_range(3):
                    dg = DGeo + disk * 12 + j
                    tl.atomic_add(dg, tl.sum(d_center[j], axis=0), sem="relaxed")
                    tl.atomic_add(dg + 3, tl.sum(d_center[j] * s, axis=0), sem="relaxed")
                    tl.atomic_add(dg + 6, tl.sum(d_center[j] * t, axis=0), sem="relaxed")
                    tl.atomic_add(dg + 9, tl.sum(d_normal[j] * weight, axis=0), sem="relaxed")
            else:
                hs += weight[:, None] * sn
                hc += weight[:, None] * cs
                alpha += weight
                depth += weight * z
                normal_x += weight * nx0
                normal_y += weight * ny0
                normal_z += weight * nz0
            trans *= 1. - a
        # End the tile as soon as all in-frame pixels saturate.
        if tl.sum((ok & (trans > 1e-4)).to(tl.int32), axis=0) == 0:
            i = end
            big = big_end

    if not BACKWARD:
        tl.store(Out + harm, hs, valid_ch)
        tl.store(Out + harm + C, hc, valid_ch)
        tl.store(Out + aux, alpha, ok)
        tl.store(Out + aux + 1, depth, ok)
        tl.store(Out + aux + 2, normal_x, ok)
        tl.store(Out + aux + 3, normal_y, ok)
        tl.store(Out + aux + 4, normal_z, ok)
