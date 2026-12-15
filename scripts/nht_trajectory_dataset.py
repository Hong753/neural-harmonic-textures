"""Read recorded pinhole cameras in the training coordinate system from an A100 run."""

from dataclasses import dataclass
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gsplat" / "examples"))
from datasets.normalize import transform_cameras


@dataclass
class RecordedCameras:
    names: list[str]
    camtoworlds: np.ndarray
    Ks: np.ndarray
    sizes: np.ndarray  # [N, 2] in width, height order
    paths: list[Path]
    camera_ids: np.ndarray


def _read(stream, fmt):
    record = struct.Struct("<" + fmt)
    data = stream.read(record.size)
    if len(data) != record.size:
        raise ValueError(f"Truncated COLMAP record in {stream.name}")
    return record.unpack(data)


def _cameras(path):
    cameras = {}
    with path.open("rb") as stream:
        for _ in range(_read(stream, "Q")[0]):
            camera_id, model, width, height = _read(stream, "iiQQ")
            if model == 0:  # SIMPLE_PINHOLE
                fx, cx, cy = _read(stream, "3d")
                fy = fx
            elif model == 1:  # PINHOLE
                fx, fy, cx, cy = _read(stream, "4d")
            else:
                raise ValueError(f"Expected undistorted pinhole cameras. Camera {camera_id} has model ID {model}")
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            cameras[camera_id] = (K, (width, height))
    return cameras


def _registered_images(path):
    rows = []
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        for _ in range(_read(stream, "Q")[0]):
            _, qw, qx, qy, qz, tx, ty, tz, camera_id = _read(stream, "i7di")
            name = bytearray()
            while (ch := stream.read(1)) != b"\0":
                if not ch:
                    raise ValueError(f"Truncated image name in {path}")
                name.extend(ch)
            # Skip the (x, y, point3D_id) observations. Only image poses matter here.
            point_count = _read(stream, "Q")[0]
            end = stream.tell() + point_count * 24
            if end > file_size:
                raise ValueError(f"Truncated image observations in {path}")
            stream.seek(end)
            w2c = np.eye(4)
            w2c[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            w2c[:3, 3] = [tx, ty, tz]
            rows.append((name.decode("utf-8"), camera_id, w2c))
    if not rows:
        raise ValueError(f"No registered images in {path}")
    return sorted(rows, key=lambda r: r[0])


def load_recorded_cameras(run_dir: Path, *, source=None) -> RecordedCameras:
    """Use registered image poses and the run's saved similarity. Skip LiDAR and point tracks."""
    with (Path(run_dir) / "probe.json").open() as stream:
        probe = json.load(stream)
    scene = Path(probe["dataset_view"])
    if scene.resolve() != Path(probe["source_scene"]).resolve():
        raise ValueError("Trajectory export expects the full-resolution A100 dataset view")
    if source is not None:
        scene = Path(source).expanduser().resolve()
    lidar = probe.get("lidar") or {}
    transform = np.asarray(lidar.get("colmap_to_training"), dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Missing or invalid lidar.colmap_to_training in probe.json")

    model = scene / "sparse" / "0"
    if not model.exists():
        model = scene / "sparse"
    if not (model / "images.bin").is_file() or not (model / "cameras.bin").is_file():
        raise FileNotFoundError(f"Expected binary COLMAP images.bin and cameras.bin under {model}")
    cameras = _cameras(model / "cameras.bin")
    rows = _registered_images(model / "images.bin")
    names, camera_ids, w2cs = zip(*rows)
    Ks, sizes = zip(*(cameras[cid] for cid in camera_ids))
    paths = [scene / "images" / name for name in names]
    with Image.open(paths[0]) as image:
        if image.size != sizes[0]:
            raise ValueError(f"Expected native camera size {sizes[0]}, got {image.size} for {paths[0]}")
    return RecordedCameras(list(names), transform_cameras(transform, np.linalg.inv(np.stack(w2cs))),
                           np.stack(Ks), np.asarray(sizes), paths, np.asarray(camera_ids))
