"""Add LiDAR and multiview supported Gaussian sites to a running MILo field."""

import fcntl
import math
from pathlib import Path
import time

import torch
from torch import nn

from milo_candidates import choose


def host_available():
    """Available physical bytes, respecting a lower cgroup v2 allowance."""
    available = math.inf
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        root = Path("/sys/fs/cgroup")
        cap = (root / "memory.max").read_text().strip()
        if cap != "max":
            available = min(available, int(cap) - int((root / "memory.current").read_text()))
    except (OSError, ValueError):
        pass
    return available


def rebuild(model, backend):
    if not model.streamed or len(model.selected) < 500_000:
        return model.retriangulate(backend)
    # Serialize only the expensive CPU builds between dense runs launched in
    # the same checkout. Kernel locks are released even on an interrupted run.
    with open(__file__, "rb") as gate:
        print("Waiting for the shared CPU triangulation slot", flush=True)
        fcntl.flock(gate, fcntl.LOCK_EX)
        n = model.site_count
        available = host_available()
        print(f"Building {n:,} sites · host available {available/2**30:.1f} GiB", flush=True)
        if n * 1400 > available:
            print("Warning: limited host RAM for this many TetGen sites. "
                  "A smaller pivot budget may be necessary.", flush=True)
        start = time.monotonic()
        model.retriangulate(backend)
        print(f"Triangulated in {time.monotonic()-start:.1f}s", flush=True)


def site_budget(model, requested):
    """Limit sites for either kind of growth, using all installed sites."""
    if requested <= 0 or not model.selected.is_cuda:
        return max(0, requested)
    device = model.selected.device
    free, total = torch.cuda.mem_get_info(device)
    peak = torch.cuda.max_memory_allocated(device)
    # Include cached pages owned by this process. Leave 15% of the card for
    # larger views, temporary buffers and non-PyTorch allocations.
    usable = free + torch.cuda.memory_reserved(device) - .15 * total
    gpu_limit = int(model.site_count * (usable / max(1, peak) - 1))
    # Conservative TetGen working allowance per site. This is an estimate,
    # not a guarantee. The lock above prevents two simultaneous CPU builds.
    ram = host_available()
    host_limit = int(ram // 1400) - model.site_count if math.isfinite(ram) else requested
    density = max(8., len(model.cells) / max(1, model.site_count))
    index_limit = int(.9 * (2**29-1) / density) - model.site_count
    limit = max(0, min(requested, gpu_limit, host_limit, index_limit))
    print(f"Site budget {limit:,}/{requested:,} · host available {ram/2**30:.1f} GiB · "
          f"CUDA free {free/2**30:.1f} GiB · PyTorch peak {peak/2**30:.1f} GiB", flush=True)
    return limit


def growth_limit(model, requested):
    return site_budget(model, 9 * requested) // 9


@torch.no_grad()
def append(model, optimizer, rows, factor, target, weight):
    """Preserve all existing sites and Adam moments. New rows have zero moments."""
    size = len(rows)
    if (not size or rows.ndim != 1 or rows.dtype != torch.long or rows.min() < 0
            or rows.max() >= model.count or size != len(rows.unique())
            or target.shape != (9*size,) or weight.shape != target.shape):
        raise ValueError("Invalid additional pivot rows")
    used = rows.new_zeros(model.count, dtype=torch.bool)
    used[model.selected] = True
    if used[rows].any():
        raise ValueError("Repeated pivot owner")
    if not target.isfinite().all() or not weight.isfinite().all() or not math.isfinite(factor) or factor <= 0:
        raise ValueError("Invalid pivot observations")
    factors = model.site_factor
    if factors is None:
        factors = model.base_means.new_full((len(model.selected), 1), model.factor)
    if any(group["params"][0] is not getattr(model, group["name"]) or
           group["params"][0].grad is not None for group in optimizer.param_groups):
        raise ValueError("Grow the current optimizer between updates with gradients cleared")
    for group in optimizer.param_groups:
        name = group["name"]
        if name == "lidar_shift":
            continue  # LiDAR sites change index in the grid, never in Adam.
        old = group["params"][0]
        extra = (torch.atanh(target.clamp(-.97, .97)) if name == "field"
                 else old.new_zeros((size, *old.shape[1:])))
        param = nn.Parameter(torch.cat((old, extra)), requires_grad=old.requires_grad)
        setattr(model, name, param)
        group["params"][0] = param
        if old in optimizer.state:
            state = optimizer.state.pop(old)
            for k, v in state.items():
                if torch.is_tensor(v) and v.shape == old.shape:
                    state[k] = torch.cat((v, v.new_zeros(extra.shape)))
            optimizer.state[param] = state
    model.target = torch.cat((model.target, target))
    model.confidence = torch.cat((model.confidence, weight))
    model.site_factor = torch.cat((factors, factors.new_full((size, 1), factor)))
    model.selected = torch.cat((model.selected, rows))
    model.topology = None
    model.lidar_links = None
    model.cells = model.cells.new_empty((0, 4))


@torch.no_grad()
def grow(model, optimizer, data, a, step, layout=None):
    """Promote previously unselected splats in corroborated gaps and detail."""
    n = len(model.selected)
    wanted = min(a.grow_count, min(a.max_pivot_gaussians, model.count) - n)
    limit = growth_limit(model, wanted)
    if limit <= 0:
        return 0
    options = {} if layout is None else {"layout": layout}
    rows = choose(model, data, limit, a.growth_views, a.seed+step, **options)
    anchored = hasattr(model, "plane_anchors")
    if anchored:
        from joint_wm_field import prioritize, site_factors
        rows = prioritize(model, rows, limit)
    if not len(rows):
        return 0
    factor = (model.count / (n + len(rows))) ** (1./3.)
    factors = site_factors(model, rows, factor) if anchored else factor
    sites = model.candidate_sites(rows, factors)
    # Match the initial fusion coverage. A uniformly spaced partial refresh
    # can miss all cameras looking into a small room.
    target, weight = model.measurements(data, a.fusion_views, sites, **({"rows": rows} if anchored else {}))
    values, seen = target.reshape(-1, 9), weight.reshape(-1, 9) > 0
    # Require actual evidence close to the surface and at least one free
    # sample. Never insert a completely unobserved, all-interior box.
    keep = ((seen & (values.abs() < 1.)).any(1) & (seen & (values > 0.)).any(1)
            & (values <= 0.).any(1))
    added = int(keep.sum())
    if added:
        append(model, optimizer, rows[keep], factor, values[keep].reshape(-1),
               weight.reshape(-1, 9)[keep].reshape(-1))
        if anchored:
            model.site_factor[-added:] = factors[keep]
    print(f"Step {step:,} · added {added:,}/{len(rows):,} candidates after depth fusion · "
          f"{len(model.selected):,} mesh Gaussians · {model.count:,} RGB Gaussians", flush=True)
    return added
