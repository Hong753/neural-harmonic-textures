"""WorldMirror view selection for registered captures with a native LiDAR scan."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter
import torch
from tqdm import tqdm

from nht_moge_fusion import project_scan
from prepare_nht_plane_evidence import write_atomic


DEFAULTS = {"local": 8, "covis": 32, "planargs": 40}
VERSIONS = {"local": "frustum-overlap-v1", "covis": "lidar-interleave-v1", "planargs": "global-interleave-v1"}


def add_group_options(parser):
    parser.add_argument("--grouping", choices=tuple(DEFAULTS),
                        help="WorldMirror view selection: local (legacy), covis (LiDAR) or planargs (global)")
    parser.add_argument("--group-size", type=int, help="View cap, defaults to 8 local, 32 covis or 40 planargs")


def configure_groups(args, parser):
    args.explicit_groups = args.grouping is not None or args.group_size is not None
    if getattr(args, "model", "worldmirror") != "worldmirror":
        if args.explicit_groups:
            parser.error("Select --model worldmirror to set view groups")
        return
    args.grouping = args.grouping or "local"
    if args.group_size is None:
        args.group_size = DEFAULTS[args.grouping]
    if not 2 <= args.group_size <= 64:
        parser.error("Group size must be between 2 and 64")
    if args.explicit_groups and hasattr(args, "cache") and args.cache is None:
        args.cache = args.root / args.scene / "nht/priors" / ("worldmirror_" + group_tag(args))


def group_tag(args):
    policy = getattr(args, "grouping", "local")
    size = getattr(args, "group_size", None) or DEFAULTS[policy]
    return "all" if (policy, size) == ("local", 8) else f"{policy}{size}"


def interleave(cameras, limit):
    """PlanarGS modulo split on the training subset, using native numeric image order."""
    keys = list(cameras)
    stems = [Path(cameras[i]["name"]).stem for i in keys]
    if all(s.isdecimal() for s in stems):
        keys = [i for _, i in sorted(zip(map(int, stems), keys))]
    n = (len(keys) + limit - 1) // limit
    for offset in range(n):
        targets = keys[offset::n]
        # With a cap of two an odd number of cameras leaves a singleton.
        ids = targets if len(targets) > 1 else targets + [keys[offset - 1]]
        yield ids, targets


def lidar_probes(cameras, points):
    """Get one actual first-surface depth sample per occupied image tile."""
    # Work in normalized image coordinates on a fixed-aspect selection grid.
    # The network and final LiDAR fusion still use their own calibrated grids.
    h, w = 120, 160
    cams = list(cameras.values())
    Ks = np.stack([np.diag([w / c["size"][0], h / c["size"][1], 1.]) @ c["K"] for c in cams])
    depth = np.empty((len(cams), h, w), np.float32)
    samples = np.zeros((len(cams), 12 * 16, 3), np.float32)
    valid = np.zeros(samples.shape[:2], bool)
    y, x = np.indices((h, w))
    weight = ((x % 10 - 4.5)**2 + (y % 10 - 4.5)**2)
    bins = np.arange(h*w).reshape(12, 10, 16, 10).transpose(0, 2, 1, 3).reshape(-1, 100)
    for i, cam in enumerate(tqdm(cams, desc="Projecting LiDAR for camera selection", unit="view")):
        pose = cam["c2w"]
        z = project_scan(points, pose, Ks[i], (h, w), 20.)
        # Only fill an empty lookup pixel from the nearest foreground Z
        # in its 3x3 neighborhood. Probe origins below stay on real returns.
        depth[i] = np.where(np.isfinite(z), z, minimum_filter(z, size=3))
        costs = np.where(np.isfinite(z) & (z > 0), weight, np.inf)
        rows = bins[np.arange(len(bins)), costs.ravel()[bins].argmin(1)]
        valid[i] = np.isfinite(costs.ravel()[rows])
        indices = rows[valid[i]]
        uv = np.stack([x.ravel()[indices] + .5, y.ravel()[indices] + .5, np.ones(len(indices))], axis=1)
        xyz = (uv @ np.linalg.inv(Ks[i]).T) * z.ravel()[indices, None]
        samples[i, valid[i]] = xyz @ pose[:3, :3].T + pose[:3, 3]
    return depth, samples, valid, Ks


@torch.no_grad()
def visibility(cameras, points):
    """Evaluate visibility in both directions, including cameras from nonadjacent passes."""
    depth, samples, valid, Ks = lidar_probes(cameras, points)
    count, h, w = depth.shape
    device = points.device
    poses = np.stack([c["c2w"] for c in cameras.values()])
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    scan = tensor(depth.reshape(count, -1))
    xyz = tensor(samples)
    centers = tensor(poses[:, :3, 3])
    project = tensor(poses[:, :3, :3] @ Ks.transpose(0, 2, 1))
    offset = (centers[:, None, :] @ project)
    visible = torch.as_tensor(valid, device=device)
    coverage, useful = (np.zeros((count, count), np.float32) for _ in range(2))
    # Each block projects up to about 4 million rays. Only two N*N
    # score matrices survive after selection, even for a whole floor.
    batch = max(1, min(128, 4_000_000 // (count * xyz.shape[1])))
    for start in tqdm(range(0, count, batch), desc="Checking shared surfaces", unit="block"):
        s = slice(start, start + batch)
        loc = xyz[s]
        batch_n = len(loc)
        uvz = loc.reshape(-1, 3) @ project - offset
        u, v, z = uvz.unbind(-1)
        x, y = u / z.clamp_min(1.e-5), v / z.clamp_min(1.e-5)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0)
        index = y.clamp(0, h-1).long() * w + x.clamp(0, w-1).long()
        match = inside & ((scan.gather(1, index) - z).abs() <= (.04 + .02 * z))
        match = match.view(count, batch_n, -1) & visible[s][None]
        # Law of cosines for the triangulation angle at each shared surface sample.
        r = (loc - centers[s, None]).square().sum(-1)[None]
        q = (loc[None] - centers[:, None, None]).square().sum(-1)
        b = (centers[:, None] - centers[None, s]).square().sum(-1)[:, :, None]
        cos = (r + q - b) * .5 / torch.sqrt((r * q).clamp_min(1.e-10))
        parallax = (cos < .999390827) & (cos > .34202014)  # between 2 and 70 degrees
        denom = visible[s].sum(1).clamp_min(12)
        coverage[s] = (match.sum(2) / denom).T.cpu().numpy()
        useful[s] = ((match & parallax).sum(2) / denom).T.cpu().numpy()
    np.fill_diagonal(coverage, 0)
    np.fill_diagonal(useful, 0)
    return np.sqrt(coverage * coverage.T), np.sqrt(useful * useful.T)


def covisible(cameras, cap, overlap, useful):
    """Interleave diverse targets inside a shared region, then reserve seats for context."""
    keys = list(cameras)
    poses = np.stack([c["c2w"] for c in cameras.values()])
    centers, forward = poses[:, :3, 3], poses[:, :3, 2]
    remaining = np.ones(len(keys), bool)
    # Give hard-to-cover views the first choice of remaining targets.
    priority = np.argsort((overlap >= .20).sum(1), kind="stable")
    positions = np.arange(len(keys))
    for a in priority:
        if not remaining[a]:
            continue
        targets = [int(a)]
        remaining[a] = False
        pool = np.flatnonzero(remaining & (overlap[a] >= .20))
        slots = max(1, cap // 2)
        # At high FPS, spread targets through the available trajectory instead
        # of consuming the window with consecutive near-identical photos.
        gap = np.clip(len(pool) / slots, 2., 32.)
        novelty = np.ones(len(pool))
        while len(targets) < slots and len(pool):
            last = targets[-1]
            motion = np.linalg.norm(centers[pool] - centers[last], axis=1)
            angle = np.linalg.norm(forward[pool] - forward[last], axis=1)
            diversity = np.minimum(1., motion / .5 + angle / .4)
            spread = np.minimum(np.abs(pool - last) / gap, 1.)
            novelty = np.minimum(novelty, (.08 + .92 * diversity) * (.3 + .7 * spread))
            score = novelty * (.2 + .4 * overlap[a, pool] + .4 * useful[a, pool]) * remaining[pool]
            best = int(np.argmax(score))
            if score[best] <= 0:
                break
            target = int(pool[best])
            remaining[target] = False
            targets.append(target)

        chosen = targets.copy()
        candidates = np.flatnonzero(np.max(overlap[targets], axis=0) >= .075)
        if len(candidates):
            utility = (.2 * overlap[targets][:, candidates] + .8 * useful[targets][:, candidates])
            utility[overlap[targets][:, candidates] < .075] = 0
            support = useful[np.ix_(targets, targets)].sum(1)
            novelty = np.ones(len(candidates))
            def update(last):
                d = np.linalg.norm(centers[candidates] - centers[last], axis=1)
                angle = np.linalg.norm(forward[candidates] - forward[last], axis=1)
                np.minimum(novelty, np.minimum(1., d / .35 + angle / .45), out=novelty)
                novelty[candidates == last] = -1.
            for i in targets:
                update(i)
            while len(chosen) < cap:
                # Favor measured support for the least-covered targets and
                # retain already exported cameras as bridges to adjacent groups.
                credit = utility / (.3 + support[:, None])
                score = (.5 * credit.max(0) + .5 * credit.mean(0)) * (.05 + .95 * novelty)
                j = int(np.argmax(score))
                if score[j] <= 0:
                    break
                i = int(candidates[j])
                chosen.append(i)
                support += useful[targets, i]
                update(i)
        if len(chosen) == 1:
            # Keep isolated targets visible in the audit, with exactly one
            # weak context view. No silent dropping of training photos.
            nearest = np.linalg.norm(centers - centers[a], axis=1) + 2 * (1 - forward @ forward[a])
            nearest[positions == a] = np.inf
            peer = np.argmax(overlap[a]) if overlap[a].max() > 0 else np.argmin(nearest)
            chosen.append(int(peer))
        yield [keys[i] for i in chosen], [keys[i] for i in targets]


def audit(cameras, groups, overlap, useful):
    index = {key: i for i, key in enumerate(cameras)}
    shared, parallax, gaps = [], [], []
    for ids, targets in groups:
        cols = np.array([index[i] for i in ids])
        for target in targets:
            i = index[target]
            peers = cols[cols != i]
            shared.append(int((overlap[i, peers] >= .075).sum()))
            parallax.append(int((useful[i, peers] >= .075).sum()))
            gaps.append(np.median(np.abs(peers-i)))
    return dict(groups=len(groups), mean_views=float(np.mean([len(ids) for ids, _ in groups])),
                median_shared_peers=float(np.median(shared)), median_parallax_peers=float(np.median(parallax)),
                three_or_more_parallax_peers_pct=float(100 * np.mean(np.asarray(parallax) >= 3)),
                median_train_index_gap=float(np.median(gaps)), targets_without_shared_peers=shared.count(0),
                targets_without_parallax_peers=parallax.count(0))


def plan(cameras, points, output, spec, encoded, legacy):
    """Persist the exact groups so partial exports resume without reprojecting the scan."""
    file = output / "groups.json"
    fingerprint = hashlib.sha256(encoded).hexdigest()
    if file.exists():
        data = json.loads(file.read_text())
        if data.get("config_sha256") != fingerprint:
            raise ValueError(f"Group plan belongs to a different configuration: {file}")
    else:
        size = spec["group_size"]
        if spec["grouping"] == VERSIONS["covis"]:
            overlap, useful = visibility(cameras, points)
            selected = list(covisible(cameras, size, overlap, useful))
            alternatives = {f"covis{size}": selected, "local8": list(legacy(cameras, 8)),
                            "planargs40": list(interleave(cameras, 40))}
            if size != 8:
                alternatives[f"local{size}"] = list(legacy(cameras, size))
            stats = {name: audit(cameras, batch, overlap, useful) for name, batch in alternatives.items()}
            isolated = [i for j, i in enumerate(cameras) if overlap[j].max() < .075]
        else:
            selected = list(interleave(cameras, size))
            stats, isolated = {}, []
        data = dict(config_sha256=fingerprint, audit=stats, weak_context_indices=isolated,
                    groups=[dict(inputs=ids, targets=targets) for ids, targets in selected])
        write_atomic(file, lambda f: f.write((json.dumps(data, indent=2) + "\n").encode()))
    batches = [(group["inputs"], group["targets"]) for group in data["groups"]]
    if (sorted(i for _, targets in batches for i in targets) != sorted(cameras)
            or any(not targets or len(set(ids)) != len(ids) or not 2 <= len(ids) <= spec["group_size"]
                   or not set(targets).issubset(ids) or not set(ids).issubset(cameras) for ids, targets in batches)):
        raise ValueError(f"Invalid group plan: {file}")
    for name, stats in data["audit"].items():
        print(f"{name} | {stats['groups']} groups | {stats['mean_views']:.1f} mean views | "
              f"{stats['median_parallax_peers']:g} median parallax peers | "
              f"{stats['three_or_more_parallax_peers_pct']:.1f}% have 3+ | "
              f"{stats['targets_without_shared_peers']} targets without shared peers", flush=True)
    print(f"View plan: {file}", flush=True)
    return batches
