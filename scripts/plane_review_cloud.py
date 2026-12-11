"""Export the sampled plane PLY as an offline, orbitable WebGL point cloud."""

import base64
import json
from pathlib import Path

import numpy as np

from nht_lidar_init import _vertex_header


def write_cloud(path, output):
    """Write cloud.html under output. Preserve the preview's native RGB and plane IDs."""
    path, output = Path(path), Path(output)
    with path.open("rb") as stream:
        fmt, count, dtype = _vertex_header(stream, min_vertices=0)
        if fmt != "binary_little_endian" or count > 400_000 or dtype.itemsize > 128:
            raise ValueError(f"Expected an NHT binary preview of at most 400,000 points: {path}")
        fields = {"x", "y", "z", "red", "green", "blue", "plane_id", "confidence"}
        if (not fields.issubset(dtype.names) or dtype["plane_id"] != np.dtype("<i4")
                or any(dtype[name] != np.uint8 for name in ("red", "green", "blue"))):
            raise ValueError(f"Missing or invalid NHT plane preview properties: {path}")
        data = np.fromfile(stream, dtype=dtype, count=count)
        if len(data) != count:
            raise ValueError(f"Truncated plane preview in {path}")

    xyz = np.column_stack([data[name] for name in "xyz"]).astype(np.float64, copy=False)
    labels, confidence = data["plane_id"], data["confidence"]
    if (not np.isfinite(xyz).all() or not np.isfinite(confidence).all()
            or np.any((confidence < 0) | (confidence > 1)) or np.any(labels < -1)):
        raise ValueError(f"Invalid coordinates, plane labels or confidence in {path}")

    # Center before converting to float32 so large world-coordinate offsets
    # do not collapse nearby returns to a single position. Keep all outliers.
    fit_radius = full_radius = 1.0
    if count:
        xyz -= np.median(xyz, axis=0)
        distances = np.linalg.norm(xyz, axis=1)
        full_radius = max(float(np.max(distances)), 1e-12)
        fit_radius = float(np.quantile(distances, .995)) if count >= 200 else full_radius
        if fit_radius <= 1e-12:
            fit_radius = full_radius
        xyz /= fit_radius
    if not np.isfinite(xyz).all() or not np.isfinite(full_radius) or np.any(np.abs(xyz) > np.finfo("f4").max):
        raise ValueError(f"Preview coordinate extent exceeds the viewer range: {path}")

    # Sorting allows drawArrays to display any plane or all assigned rows
    # in one call, without uploading another per-point attribute.
    order = np.argsort(labels, kind="stable")
    ids, counts = np.unique(labels, return_counts=True)
    packed = np.zeros(count, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3), ("pad", "u1")])
    packed["xyz"] = xyz[order]
    for axis, name in enumerate(("red", "green", "blue")):
        packed["rgb"][:, axis] = data[name][order]
    metadata = {"groups": list(zip(ids.tolist(), counts.tolist())), "fullRadius": full_radius / fit_radius}
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    page = template.replace("{{CLOUD_METADATA}}", json.dumps(metadata, allow_nan=False, separators=(",", ":")))
    page = page.replace("{{CLOUD_POINTS}}", base64.b64encode(packed.tobytes()).decode("ascii"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "cloud.html").write_text(page, encoding="utf-8")
    return "cloud.html"
