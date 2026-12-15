"""Read a binary Graphdeco Gaussian PLY in its original world coordinates."""

import math
import os
from pathlib import Path

import numpy as np


_CHUNK = 131_072
_ENDIAN = {b"binary_little_endian": "<f4", b"binary_big_endian": ">f4"}


def _layout(stream):
    """Validate the complete vertex payload by size without reading any tensors."""
    if stream.readline(16).strip() != b"ply":
        raise ValueError("Expected a PLY file")
    count = dtype = None
    names = []
    while True:
        line = stream.readline(65536)
        if not line.endswith(b"\n") or stream.tell() > 65536:
            raise ValueError("Truncated or oversized Gaussian PLY header")
        fields = line.split()
        if not fields or fields[0] in (b"comment", b"obj_info"):
            continue
        if fields == [b"end_header"]:
            break
        if fields[0] == b"format" and dtype is None and len(fields) == 3 and fields[2] == b"1.0":
            dtype = _ENDIAN.get(fields[1])
            if dtype is None:
                raise ValueError("Expected a binary Graphdeco PLY")
        elif count is None and len(fields) == 3 and fields[:2] == [b"element", b"vertex"]:
            count = int(fields[2])
        elif (count is not None and len(fields) == 3 and fields[0] == b"property"
              and fields[1] in (b"float", b"float32")):
            names.append(fields[2].decode("ascii"))
        else:
            raise ValueError("Expected one vertex element with float32 properties")
    if dtype is None or not count or count < 0 or len(set(names)) != len(names):
        raise ValueError("Invalid Gaussian PLY format, vertex count or duplicate property")
    if os.fstat(stream.fileno()).st_size != stream.tell() + 4 * count * len(names):
        raise ValueError("Incomplete or mismatched Gaussian PLY payload")

    # Graphdeco writes all red SH terms, then all green, then all blue.
    # gsplat takes one RGB triplet per SH term. DC comes first in both.
    rest = sum(name.startswith("f_rest_") for name in names)
    degree = math.isqrt(1 + rest // 3) - 1
    terms = (degree + 1) ** 2
    if degree > 4 or rest != 3 * (terms - 1):
        raise ValueError("Expected SH degree 0 through 4 with three complete color channels")
    order = ["x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3",
             "scale_0", "scale_1", "scale_2", "opacity", "f_dc_0", "f_dc_1", "f_dc_2"]
    order.extend(f"f_rest_{c * (terms - 1) + i}" for i in range(terms - 1) for c in range(3))
    index = {name: i for i, name in enumerate(names)}
    if not set(order).issubset(index) or any(
            n.startswith(("f_dc_", "scale_", "rot_")) and n not in order for n in names):
        raise ValueError("Missing or incompatible Graphdeco Gaussian or SH properties")
    return count, dtype, len(names), [index[n] for n in order], degree


def is_gaussian_ply(path):
    """Cheap discovery check. Ignore raw scans, meshes and unfinished writes."""
    try:
        path = Path(path)
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            _layout(stream)
        return True
    except (ValueError, OSError):
        return False


def load_ply(path, device="cuda"):
    """Stream directly into dense render tensors. Keep log scales and opacity logits."""
    import torch

    with Path(path).open("rb") as stream:
        stamp = os.fstat(stream.fileno()).st_mtime_ns
        count, dtype, width, order, degree = _layout(stream)
        columns = torch.tensor(order, dtype=torch.long, device=device)
        tensors = {"dtype": torch.float32, "device": device}
        splats = {"means": torch.empty(count, 3, **tensors),
                  "quats": torch.empty(count, 4, **tensors),
                  "scales": torch.empty(count, 3, **tensors),
                  "opacities": torch.empty(count, **tensors)}
        coeffs = torch.empty(count, (degree + 1) ** 2, 3, **tensors)
        for start in range(0, count, _CHUNK):
            n = min(_CHUNK, count - start)
            raw = np.fromfile(stream, dtype=dtype, count=n * width)
            if raw.size != n * width:
                raise ValueError("Gaussian PLY truncated during loading")
            block = torch.from_numpy(raw.astype(np.float32, copy=False)).view(n, width).to(device)
            rows = block.index_select(1, columns)
            if not torch.isfinite(rows).all() or not rows[:, 3:7].any(dim=1).all():
                raise ValueError(f"Non-finite Gaussian or zero rotation near row {start}")
            dest = slice(start, start + n)
            splats["means"][dest] = rows[:, :3]
            splats["quats"][dest] = rows[:, 3:7]
            splats["scales"][dest] = rows[:, 7:10]
            splats["opacities"][dest] = rows[:, 10]
            coeffs[dest] = rows[:, 11:].view(n, -1, 3)
        if os.fstat(stream.fileno()).st_mtime_ns != stamp:
            raise ValueError("Gaussian PLY changed during loading. Try again when the write completes.")
    return splats, coeffs, degree
