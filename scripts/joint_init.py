"""Fresh NHT parameters for joint MILo training from a native LiDAR scan.

This mirrors simple_trainer_nht's 3DGS defaults and the Continuous large50
profile, with one Gaussian per input row. The caller creates the shader from
the returned kwargs, wraps the tensors as Parameters and schedules Adam.
"""
import math
import os

import numpy as np
from scipy.spatial import cKDTree
import torch
from tqdm import tqdm


def _frame(data):
    # LidarData already subtracts the training camera median in float64.
    # Keep the survey axes for the mesh and normalize the median camera radius
    # to one. Neither this scale nor data.scene_scale uses held-out cameras.
    positions = data._poses[data.train, :3, 3]
    radius = float(np.median(np.linalg.norm(positions, axis=1)))
    if radius < 1.e-6:  # Most captures at a single position.
        radius = float(data.scene_scale)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid camera radius for NHT normalization")
    return dict(rotation=np.eye(3).tolist(), inverse_quat=[1., 0., 0., 0.],
                shift=[0., 0., 0.], scale=1. / radius)


def _log_scales(xyz, unit):
    """0.1 times RMS distance to the three closest other returns, in NHT units."""
    points = xyz.cpu().numpy()
    if len(points) < 4:
        raise ValueError("Need at least four LiDAR returns to initialize scales")
    print(f"Building nearest-neighbor index for {len(points):,} LiDAR returns", flush=True)
    tree = cKDTree(points)
    # Query in chunks so the neighbor tables do not grow with the full scan.
    rms = np.empty(len(points), dtype=np.float32)
    chunk = 1 << 17
    workers = min(8, os.cpu_count() or 1)
    for start in tqdm(range(0, len(points), chunk), desc="Initializing NHT scales"):
        rows = slice(start, start + chunk)
        distances, _ = tree.query(points[rows], k=4, workers=workers)
        rms[rows] = np.sqrt(np.square(distances[:, 1:]).mean(axis=1))
    # Four or more coincident returns can give a zero neighborhood. Keep all
    # rows and initialize only those radii from the typical positive spacing.
    empty = rms == 0
    if empty.all() or not np.isfinite(rms).all():
        raise ValueError("Invalid LiDAR spacing, check for coincident or nonfinite returns")
    if empty.any():
        rms[empty] = np.median(rms[~empty])
    logs = torch.from_numpy(rms).to(xyz.device).mul_(0.1 * unit).log_()
    return logs[:, None].repeat(1, 3)


def shader_config():
    return dict(feature_dim=48, enable_view_encoding=True, view_encoding_type="sh",
                mlp_hidden_dim=128, mlp_num_layers=3, sh_degree=3, sh_scale=3.,
                fourier_num_freqs=4, primitive_type="3dgs", center_ray_encoding=False,
                auxiliary_output_dim=0)


@torch.no_grad()
def initialize(data, seed):
    """Return splats, fresh shader kwargs, metric-to-NHT frame, and NHT scene scale."""
    frame = _frame(data)
    unit = frame["scale"]
    xyz = data.scan()[0].detach().float()
    n = len(xyz)
    scales = _log_scales(xyz, unit)
    config = shader_config()
    # Allocate directly on the target device. At 17.5M rows, even one extra
    # copy of the feature tensor costs more than 3 GiB.
    rng = torch.Generator(device=xyz.device).manual_seed(seed)
    base = dict(means=(xyz * unit).contiguous(), scales=scales,
                quats=xyz.new_empty(n, 4).uniform_(generator=rng),
                opacities=xyz.new_zeros(n),  # sigmoid(0) = 0.5
                features=xyz.new_empty(n, config["feature_dim"]).uniform_(
                    -math.pi / 2, math.pi / 2, generator=rng))
    return base, config, frame, float(data.scene_scale * unit)


def make_optimizers(splats, shader, scene_scale):
    """One Adam per dense field for resize_population, plus the NHT decoder."""
    rates = dict(means=1.6e-4 / 50 * float(scene_scale), scales=.005, quats=.001,
                 opacities=.05, features=.015)
    optimizers = {}
    for name, lr in rates.items():
        p = splats[name]
        group = dict(params=[p], name=name, lr=lr, initial_lr=lr)
        optimizers[name] = torch.optim.Adam([group], lr=lr, eps=1e-15, fused=p.is_cuda)
    lr = 6.8e-4
    decoder = dict(params=list(shader.parameters()), name="shader", lr=lr, initial_lr=lr)
    return optimizers, torch.optim.Adam([decoder], lr=lr)
