"""Seeded novel camera paths in the same OpenCV world frame as the training poses."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline


def random_camera_path(camtoworlds, camera_ids, *, seed=42, num_frames=240):
    """Return novel C2W poses and their nearest recorded indices for calibration.

    Follow a contiguous section of one camera's filename-ordered capture, with
    a smooth lateral offset bounded by one typical frame-to-frame translation
    and up to three degrees of local yaw. Distances are in training coordinates.
    """
    poses = np.asarray(camtoworlds, dtype=np.float64)
    ids = np.asarray(camera_ids)
    if poses.shape != (len(ids), 4, 4) or ids.ndim != 1 or not len(ids):
        raise ValueError("Expected nonempty aligned (N,4,4) poses and (N,) camera IDs")
    if num_frames < 1 or not np.isfinite(poses).all():
        raise ValueError("Expected finite camera poses and a positive number of frames")

    rng = np.random.default_rng(seed)
    ids_for_camera = np.flatnonzero(ids == rng.choice(ids))
    track = poses[ids_for_camera]
    positions = track[:, :3, 3]
    rotations = Rotation.from_matrix(track[:, :3, :3])

    # Avoid interpolating across capture cuts or abrupt changes of direction.
    distance = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    moving = distance[distance > 0]
    typical_step = float(np.median(moving)) if moving.size else 0.0
    turn = (rotations[:-1].inv() * rotations[1:]).magnitude() if len(track) > 1 else distance
    cuts = np.flatnonzero((distance > 5 * typical_step) | (turn > np.deg2rad(45))) + 1
    spans = np.split(np.arange(len(track)), cuts)
    length = min(max(2, num_frames // 4 + 1), max(map(len, spans)))
    # Sample uniformly among legal start indices without crossing a cut.
    starts = np.concatenate([s[:len(s) - length + 1] for s in spans if len(s) >= length])
    start = int(rng.choice(starts))
    keep = slice(start, start + length)
    t = (np.arange(num_frames) + 0.5) / num_frames
    sample = t * (length - 1)
    if length > 1:
        knots = np.arange(length)
        centers = PchipInterpolator(knots, positions[keep])(sample)
        axes = RotationSpline(knots, rotations[keep])(sample)
    else:
        centers = np.broadcast_to(positions[start], (num_frames, 3))
        axes = rotations[np.full(num_frames, start)]

    local_steps = distance[start:start + length - 1]
    radius = min(typical_step, float(np.median(local_steps))) if local_steps.size else 0.0
    phase = 2 * np.pi * t + rng.uniform(0, 2 * np.pi)
    envelope = np.sin(np.pi * t) ** 2
    # X/Y are image right/down. Avoid translating along the viewing direction.
    local_offset = np.stack((np.cos(phase), 0.5 * np.sin(phase), np.zeros_like(t)), axis=-1)
    yaw = Rotation.from_euler("y", (3 * envelope * np.sin(phase))[:, None], degrees=True)
    out = np.tile(np.eye(4), (num_frames, 1, 1))
    out[:, :3, 3] = centers + axes.apply(local_offset * (radius * envelope[:, None]))
    out[:, :3, :3] = (axes * yaw).as_matrix()
    return out, ids_for_camera[start + np.rint(sample).astype(int)]
