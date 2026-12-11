"""Generate a seeded off-track indoor camera tour from registered OpenCV poses."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from nht_coverage_path import _frame_counts


def _sections(centers, rotations, ids):
    """Only consecutive, same-camera observations supply traversable edges."""
    for cid in np.unique(ids):
        track = np.flatnonzero(ids == cid)
        if len(track) == 1:
            yield track
            continue
        step = np.linalg.norm(np.diff(centers[track], axis=0), axis=1)
        turn = (rotations[track[:-1]].inv() * rotations[track[1:]]).magnitude()
        positive = step[step > 0]
        # A single exceptional jump should not inflate the median on short tracks.
        median = np.sort(positive)[(len(positive) - 1) // 2] if positive.size else 0.
        cut = (step > 5 * median) | (turn > np.deg2rad(45))
        if len(positive) == 1 and len(track) > 2:
            cut |= step > 0
        yield from np.split(track, np.flatnonzero(cut) + 1)


def _plan_section(indices, centers, rotations, rng, step_unit):
    points = centers[indices]
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    turns = (rotations[indices[:-1]].inv() * rotations[indices[1:]]).magnitude() if len(step) else step
    arc = np.r_[0., np.cumsum(step / step_unit + turns / np.deg2rad(10))]
    keep = np.r_[True, np.diff(arc) > 0]
    arc, indices = arc[keep], indices[keep]
    size = np.linalg.norm(np.percentile(points, 95, axis=0) - np.percentile(points, 5, axis=0))
    moving = step[step > 0]
    spacing = np.median(moving) if moving.size else 0.
    # A few percent of the section's extent gives meaningful parallax on dense
    # tracks. Bound the radius on short, sparsely captured sections.
    radius = min(max(8 * spacing, .04 * size), .15 * size)
    if len(indices) == 1:
        return indices, arc, arc, radius
    if len(indices) == 2:
        itinerary = np.arange(2)
        if rng.integers(2):
            itinerary = itinerary[::-1]
    else:
        # Start inside the capture. Include both ends and a point spatially
        # far from the start and ends, then visit the latter three in seeded order.
        interior = np.arange(1, len(arc) - 1)
        start = interior[np.argmin(abs(arc[interior] - rng.uniform(.2, .8) * arc[-1]))]
        anchors = [0, len(arc) - 1]
        distance = np.min([np.linalg.norm(centers[indices] - centers[indices[i]], axis=1)
                           for i in [start, *anchors]], axis=0)
        if distance.max() > 0:
            candidates = np.flatnonzero(distance >= .85 * distance.max())
            anchors.append(int(rng.choice(candidates)))
        itinerary = np.r_[start, rng.permutation(anchors)]
    return indices, arc, arc[itinerary], radius


def _camera_offsets(rng, t, keys, radius, angle_deg):
    """Interpolate independently drawn camera shifts and optical-axis directions."""
    knots = np.linspace(0, 1, keys)
    phi = rng.uniform(-np.pi, np.pi, keys)
    xyz = np.stack((np.cos(phi), rng.uniform(-.45, .45, keys), .75 * np.sin(phi)), axis=1)
    theta = rng.uniform(-np.pi, np.pi, keys)
    pitch_yaw = np.stack((.65 * np.cos(theta), np.sin(theta)), axis=1)

    def vary(directions):
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        directions *= rng.uniform(.7, 1., (keys, 1))
        smooth = PchipInterpolator(knots, directions)(t)
        return smooth / np.maximum(1., np.linalg.norm(smooth, axis=1, keepdims=True))

    shift = radius * vary(xyz)
    tilt = np.deg2rad(angle_deg) * vary(pitch_yaw)
    return shift, np.column_stack((tilt, np.zeros(len(t))))


def explore_camera_path(camtoworlds, camera_ids, *, seed=42, num_frames=3539,
                        offset_scale=1.0, angle_deg=24.0):
    """Return off-track C2W poses and recorded indices for per-frame calibration.

    offset_scale multiplies a per-section radius based on camera spacing and
    extent. angle_deg bounds the optical-axis deviation from the local recorded
    orientation. Large gaps produce cuts; geometry/visibility is not queried.
    """
    poses = np.asarray(camtoworlds, dtype=np.float64)
    ids = np.asarray(camera_ids)
    if ids.ndim != 1 or not ids.size or poses.shape != (len(ids), 4, 4):
        raise ValueError("Expected aligned nonempty (N,4,4) poses and (N,) camera IDs")
    if num_frames < 1 or not np.isfinite(poses).all():
        raise ValueError("Expected finite poses and a positive frame count")
    if not np.isfinite(offset_scale) or offset_scale < 0 or not 0 <= angle_deg <= 90:
        raise ValueError("Expected nonnegative finite offset scale and an angle between 0 and 90 degrees")

    rng = np.random.default_rng(seed)
    centers, rotations = poses[:, :3, 3], Rotation.from_matrix(poses[:, :3, :3])
    sections = list(_sections(centers, rotations, ids))
    steps = np.concatenate([np.linalg.norm(np.diff(centers[idx], axis=0), axis=1) for idx in sections])
    moving = steps[steps > 0]
    step_unit = np.median(moving) if moving.size else 1.
    plans = [_plan_section(sections[i], centers, rotations, rng, step_unit)
             for i in rng.permutation(len(sections))]
    lengths = np.array([np.sum(abs(np.diff(waypoints))) for _, _, waypoints, _ in plans])
    counts = _frame_counts(lengths, num_frames)
    out = np.tile(np.eye(4), (num_frames, 1, 1))
    references = np.empty(num_frames, dtype=int)
    deviations = np.empty(num_frames)
    start = 0
    for (idx, arc, waypoints, radius), length, n in zip(plans, lengths, counts):
        if not n:
            continue
        t = np.linspace(0, 1, n) if n > 1 else np.array([.5])
        if length:
            # Each leg follows recorded edges; a monotone cubic clock eases
            # through reversals without overshooting the selected waypoints.
            waypoint_times = np.r_[0., np.cumsum(abs(np.diff(waypoints)))]
            along = PchipInterpolator(waypoint_times / waypoint_times[-1], waypoints)(t)
            along = np.clip(along, arc[0], arc[-1])
            position = np.column_stack([np.interp(along, arc, centers[idx, axis]) for axis in range(3)])
            rotation = Slerp(arc, rotations[idx])(along)
            nearest = idx[np.rint(np.interp(along, arc, np.arange(len(idx)))).astype(int)]
        else:
            nearest = np.full(n, idx[0])
            position, rotation = centers[nearest], rotations[nearest]
        keys = int(np.clip(np.ceil(length / 75) + 1, 4, 96))
        shift, aim = _camera_offsets(rng, t, keys, offset_scale * radius, angle_deg)
        frames = slice(start, start + n)
        out[frames, :3, 3] = position + rotation.apply(shift)
        out[frames, :3, :3] = (rotation * Rotation.from_rotvec(aim)).as_matrix()
        references[frames] = nearest
        deviations[frames] = np.rad2deg(np.linalg.norm(aim, axis=1))
        start += n

    distance, _ = cKDTree(centers).query(out[:, :3, 3])
    visited = np.count_nonzero(counts)
    print(f"Explore path: {num_frames:,} frames, {visited}/{len(plans)} camera sections, "
          f"{visited - 1} cuts. Nearest recorded center distance (training units) "
          f"P50/P90: {np.median(distance):.4g}/{np.percentile(distance, 90):.4g}. "
          f"View deviation from local track P50/P90: {np.median(deviations):.1f}/"
          f"{np.percentile(deviations, 90):.1f} degrees.", flush=True)
    return out, references
