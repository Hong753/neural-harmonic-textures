"""Load an aligned LiDAR point PLY for the pinned NHT Gaussian initializer."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "int64": "i8", "uint64": "u8", "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}
_CHUNK_SIZE = 65_536


def _vertex_header(stream, *, min_vertices=4):
    if stream.readline().strip() != b"ply":
        raise ValueError("LiDAR input must be a PLY file")
    fmt = None
    element = None
    total = None
    fields = []
    for line in stream:
        if stream.tell() > 1024 * 1024:
            raise ValueError("LiDAR PLY header exceeds 1 MiB")
        words = line.split()
        if not words or words[0] in (b"comment", b"obj_info"):
            continue
        if words[0] == b"end_header":
            break
        if words[0] == b"format":
            if len(words) != 3 or words[2] != b"1.0":
                raise ValueError("LiDAR input requires PLY format version 1.0")
            fmt = words[1].decode("ascii")
        elif words[0] == b"element":
            if len(words) != 3 or int(words[2]) < 0:
                raise ValueError("Malformed PLY element")
            element = words[1]
            if element == b"vertex":
                if total is not None:
                    raise ValueError("Multiple vertex elements in LiDAR PLY")
                total = int(words[2])
            elif total is None and int(words[2]):
                raise ValueError("LiDAR point PLY must place vertex data first")
        elif words[0] == b"property" and element == b"vertex":
            if len(words) != 3:
                raise ValueError("LiDAR PLY requires scalar vertex properties")
            field_type, name = (w.decode("ascii") for w in words[1:])
            if field_type not in _PLY_TYPES:
                raise ValueError(f"Unsupported LiDAR PLY property type {field_type}")
            fields.append((name, _PLY_TYPES[field_type]))
    else:
        raise ValueError("LiDAR PLY lacks end_header")
    byte_orders = {"ascii": "=", "binary_little_endian": "<", "binary_big_endian": ">"}
    if fmt not in byte_orders:
        raise ValueError(f"Unsupported LiDAR PLY format {fmt}")
    if total is None or total < min_vertices:
        raise ValueError(f"LiDAR PLY must declare a vertex element with at least {min_vertices} vertices")
    dtype = np.dtype([(name, byte_orders[fmt] + number) for name, number in fields])
    if not set("xyz") <= set(dtype.names or ()):
        raise ValueError("LiDAR PLY vertex properties must include x, y and z")
    if {"f_dc_0", "scale_0"}.issubset(dtype.names):
        raise ValueError("This PLY contains learned Gaussian parameters; supply the original scan")
    return fmt, total, dtype


def load_lidar_initialization(path, transform, init_cap, seed=42):
    """Uniformly sample original COLMAP-frame vertices and apply its scene transform.

    Returns an initializer input with points/points_rgb and JSON-ready provenance.
    Only the selected cloud and one vertex chunk are resident. NHT's harmonic
    features initialize randomly and use only the row count of points_rgb.
    """
    path = Path(path).expanduser().resolve()
    if init_cap < 4:
        raise ValueError("LiDAR initialization requires init_cap >= 4")
    matrix = np.asarray(transform, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], (0, 0, 0, 1))):
        raise ValueError("Expected a finite affine COLMAP-to-training transform")

    rng = np.random.default_rng(seed)
    with path.open("rb") as stream:
        fmt, total, dtype = _vertex_header(stream)
        if fmt != "ascii" and path.stat().st_size - stream.tell() < total * dtype.itemsize:
            raise ValueError(f"Truncated binary LiDAR vertex data in {path}")
        count = min(total, init_cap)
        points = np.empty((count, 3), dtype=np.float32)
        columns = tuple(dtype.names.index(axis) for axis in "xyz")
        written = 0
        for start in range(0, total, _CHUNK_SIZE):
            remaining = total - start
            rows = min(remaining, _CHUNK_SIZE)
            if fmt == "ascii":
                xyz = np.loadtxt(stream, usecols=columns, max_rows=rows, ndmin=2)
            else:
                block = np.fromfile(stream, dtype=dtype, count=rows)
                xyz = np.column_stack([block[axis] for axis in "xyz"])
            if len(xyz) != rows:
                raise ValueError(f"Truncated vertex data after row {start + len(xyz)}")
            finite = np.isfinite(xyz).all(axis=1)
            if not finite.all():
                bad = start + int(np.flatnonzero(~finite)[0])
                raise ValueError(f"Non-finite XYZ at vertex {bad} in {path}")

            # Draw the number of samples assigned to this chunk, then select
            # those rows uniformly. This samples without replacement across the
            # complete cloud without allocating an index per source vertex.
            needed = count - written
            if needed == remaining:
                take = rows
            elif not needed or rows == remaining:
                take = needed
            else:
                take = int(rng.hypergeometric(rows, remaining - rows, needed))
            if not take:
                continue
            if take < rows:
                keep = np.sort(rng.choice(rows, take, replace=False))
                xyz = xyz[keep]
            points[written:written + take] = xyz @ matrix[:3, :3].T + matrix[:3, 3]
            written += take
    if written != count or not np.isfinite(points).all():
        raise ValueError("LiDAR sampling or conversion to float32 training coordinates failed")
    provenance = {
        "path": str(path), "coordinate_frame": "original_colmap_world",
        "source_vertex_count": total, "sampled_vertex_count": count,
        "sampling": "uniform_without_replacement", "seed": seed,
        "sampling_chunk_size": _CHUNK_SIZE,
        "colmap_to_training": matrix.tolist(),
        "training_xyz_min": points.min(axis=0).tolist(),
        "training_xyz_max": points.max(axis=0).tolist(),
    }
    cloud = SimpleNamespace(points=points, points_rgb=np.zeros((count, 3), dtype=np.uint8))
    return cloud, provenance
