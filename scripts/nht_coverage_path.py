"""Seeded novel views along an entire ordered capture, with cuts between disconnected tracks."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _frame_counts(lengths, frames):
    """Give each shot a frame, preserve moving endpoints, then apportion by arc length."""
    counts = np.zeros(len(lengths), dtype=int)
    if frames < len(lengths):
        # A short preview still samples sections across the full traversal.
        slots = np.linspace(0, len(lengths) - 1, frames) if frames > 1 else [(len(lengths) - 1) / 2]
        counts[np.rint(slots).astype(int)] = 1
        return counts
    counts[:] = 1
    moving = lengths > 0
    if frames - counts.sum() >= moving.sum():
        counts[moving] += 1
    weights = lengths if moving.any() else np.ones_like(lengths)
    shares = (frames - counts.sum()) * weights / weights.sum()
    whole = np.floor(shares).astype(int)
    counts += whole
    leftover = frames - counts.sum()
    counts[np.argsort(-(shares - whole), kind="stable")[:leftover]] += 1
    return counts


def coverage_camera_path(camtoworlds, camera_ids, *, seed=42, num_frames=1800, passes=1):
    """Return perturbed OpenCV C2W poses and recorded indices for their intrinsics.

    Use the entire filename-ordered track for each camera ID. Large steps or
    turns start new shots. Within a shot, the clock combines travel distance
    and rotation, so stationary duplicates consume no extra time. The seed
    controls smooth local right/down shifts and yaw along the captured route.
    Multiple passes alternate direction and share the recorded turnaround pose.
    """
    if passes < 1 or (passes > 1 and num_frames < 2 * passes):
        raise ValueError("Use a positive number of passes and at least two frames per pass for a multi-pass path")
    per_pass, extra = divmod(num_frames, passes)
    poses, references = [], []
    for i in range(passes):
        if passes > 1:
            print(f"Coverage pass {i + 1}/{passes} (seed {seed + i})", flush=True)
        path, refs = _coverage_pass(camtoworlds, camera_ids, seed + i, per_pass + int(i < extra),
                                    join_ends=passes > 1)
        if i % 2:
            path, refs = path[::-1], refs[::-1]
        poses.append(path)
        references.append(refs)
    if passes == 1:
        return poses[0], references[0]
    return np.concatenate(poses), np.concatenate(references)


def _coverage_pass(camtoworlds, camera_ids, seed, num_frames, *, join_ends):
    poses = np.asarray(camtoworlds, dtype=np.float64)
    ids = np.asarray(camera_ids)
    if ids.ndim != 1 or not ids.size or poses.shape != (len(ids), 4, 4):
        raise ValueError("Expected nonempty aligned (N,4,4) poses and (N,) camera IDs")
    if num_frames < 1 or not np.isfinite(poses).all():
        raise ValueError("Expected a positive frame count and finite recorded poses")
    rng = np.random.default_rng(seed)
    tracks = [np.flatnonzero(ids == cid) for cid in np.unique(ids)]
    centers = poses[:, :3, 3]
    axes = Rotation.from_matrix(poses[:, :3, :3])
    distances = [np.linalg.norm(np.diff(centers[track], axis=0), axis=1) for track in tracks]
    all_steps = np.concatenate(distances)
    steps = all_steps[all_steps > 0]
    typical = float(np.median(steps)) if steps.size else 1.0

    shots = []
    for track, distances_for_camera in zip(tracks, distances):
        turns = ((axes[track[:-1]].inv() * axes[track[1:]]).magnitude()
                 if len(track) > 1 else np.empty(0))
        motion = distances_for_camera[distances_for_camera > 0]
        # Use the lower median to avoid a single cut inflating the threshold on short tracks.
        median_index = (len(motion) - 1) // 2
        scale = np.partition(motion, median_index)[median_index] if motion.size else 0.0
        jumps = (distances_for_camera > 5 * scale) | (turns > np.deg2rad(45))
        if motion.size == 1 and len(track) > 2:
            # Two stationary clusters with one transition provide no measured route between them.
            jumps |= distances_for_camera > 0
        cuts = np.flatnonzero(jumps) + 1
        for section in np.split(np.arange(len(track)), cuts):
            idx = track[section]
            walk = distances_for_camera[section[:-1]]
            arc = np.r_[0., np.cumsum(walk / typical + turns[section[:-1]] / np.deg2rad(10))]
            keep = np.r_[True, np.diff(arc) > 0]
            # Stay within one typical frame spacing even on a sparsely captured section.
            radius = min(typical, np.median(walk[walk > 0])) if np.any(walk > 0) else 0.
            shots.append((idx[keep], arc[keep], radius))
    shots.sort(key=lambda shot: shot[0][0])
    counts = _frame_counts(np.array([arc[-1] for _, arc, _ in shots]), num_frames)
    visited = np.count_nonzero(counts)
    print(f"Coverage path: {visited:,}/{len(shots):,} camera sections, hard cuts: {visited - 1:,}, "
          f"frames: {num_frames:,}, registered poses: {len(poses):,}.", flush=True)

    out = np.tile(np.eye(4), (num_frames, 1, 1))
    references = np.empty(num_frames, dtype=int)
    offset = 0
    for (idx, arc, radius), count in zip(shots, counts):
        phase0 = rng.uniform(0, 2 * np.pi)
        if count == 0:
            continue
        sample = np.linspace(0., arc[-1], count) if count > 1 else np.array([arc[-1] / 2])
        # Slow the base path into/out of a turnaround and fade the seeded offsets
        # there. Adjacent passes can then change seed without a camera jump.
        envelope = np.ones(count)
        if join_ends and count > 1:
            ease = min(15, max(1, (count - 1) // 2))
            ramp = np.linspace(0., 1., ease + 1)
            smooth = ramp * ramp * (2 - ramp)  # starts at rest, ends at normal speed
            distance = sample[ease]
            if offset == 0:
                sample[:ease + 1] = distance * smooth
                envelope[:ease + 1] *= ramp * ramp * (3 - 2 * ramp)
            if offset + count == num_frames:
                sample[-ease - 1:] = arc[-1] - distance * smooth[::-1]
                envelope[-ease - 1:] *= (ramp * ramp * (3 - 2 * ramp))[::-1]
        elif join_ends and (offset == 0 or offset + count == num_frames):
            envelope[:] = 0
            sample[0] = 0. if offset == 0 else arc[-1]
        if len(idx) > 1:
            clock = np.interp(sample, arc, np.arange(len(idx)))
            left = np.minimum(clock.astype(int), len(idx) - 2)
            fraction = (clock - left)[:, None]
            position = centers[idx[left]] + fraction * (centers[idx[left + 1]] - centers[idx[left]])
            rotation = Slerp(np.arange(len(idx)), axes[idx])(clock)
            nearest = idx[np.rint(clock).astype(int)]
        else:
            nearest = np.repeat(idx, count)
            position, rotation = centers[nearest], axes[nearest]

        # One gentle excursion per ~90 units of travel (one unit = one typical
        # translation step or a ten-degree turn). Stay in the camera's local XY plane.
        phase = phase0 + 2 * np.pi * sample / 90.
        lateral = (radius * envelope[:, None]
                   * np.stack((np.cos(phase), 0.5 * np.sin(phase), np.zeros(count)), axis=1))
        yaw = Rotation.from_euler("y", (3 * np.sin(phase) * envelope)[:, None], degrees=True)
        window = slice(offset, offset + count)
        out[window, :3, 3] = position + rotation.apply(lateral)
        out[window, :3, :3] = (rotation * yaw).as_matrix()
        references[window] = nearest
        offset += count
    return out, references
