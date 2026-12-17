"""Warm-start OMeGa's disk appearance from the full native Continuous NHT run.

The surface stays in centered, metric COLMAP coordinates. Only the appearance
lookup and the shader's viewing directions use NHT's camera normalization.
"""

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree
import torch

from nht_checkpoints import select_checkpoint


_UPDATE = 120_000
_CHUNK = 65_536
_RADIUS_M = 0.05
_NEIGHBORS = 4


def _probe(checkpoint):
    meta = json.loads((checkpoint.parent.parent / "probe.json").read_text())
    lidar = meta.get("lidar") or {}
    if (meta.get("position_policy") != "warmup-split" or
            meta.get("initialization") != "colmap_points3D" or
            any(meta.get(k) for k in ("planar_geometry", "moge_supervision", "surface_targets",
                                     "surface_supervision", "sh_control"))):
        raise ValueError("Expected a native Continuous NHT run without planar priors")
    if (meta.get("stop_step") != _UPDATE or meta.get("schedule_max_steps") != _UPDATE or
            meta.get("evaluation_is_subset") or meta.get("training_selection_file") or
            meta.get("train_views") != meta.get("original_train_views") or
            lidar.get("source_vertex_count") != lidar.get("sampled_vertex_count")):
        raise ValueError("Expected the full 120k run with all training views and LiDAR points")
    return meta


def find_continuous(scene_dir: Path, override=None) -> Path:
    """Find the final rank-0 checkpoint. Accept an explicit run or checkpoint path."""
    base = Path(scene_dir).expanduser()
    if override:
        path = Path(override).expanduser()
        if path.is_file():
            run = path.parent.parent
            if path != run / "ckpts" / f"ckpt_{_UPDATE - 1}_rank0.pt":
                raise ValueError("Specify the final 120k rank-0 Continuous checkpoint")
        else:
            run = path
        runs = [run]
    else:
        preferred = "continuous_retry1" if base.name == "orange4f" else "continuous"
        runs = []
        for root in ("nht", "nht/a100_nht_native120k", "3dgs_finetuning/a100_nht_native120k"):
            options = [p for p in (base / root).glob("continuous*")
                       if re.fullmatch(r"continuous(_retry\d+)?", p.name)]
            runs.extend(sorted(options, key=lambda p: (p.name != preferred, p.name)))
    errors = []
    for run in runs:
        try:
            _, checkpoint = select_checkpoint(run.resolve(), _UPDATE)
            _probe(checkpoint)
            return checkpoint
        except (OSError, ValueError) as exc:
            if override:
                raise
            errors.append(f"{run}: {exc}")
    raise FileNotFoundError(f"No full Continuous 120k run under {base}. " + " / ".join(errors))


def signature(checkpoint: Path) -> dict:
    path = Path(checkpoint).resolve()
    stat = path.stat()
    raw = (path.parent.parent / "probe.json").read_bytes()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                probe_sha256=hashlib.sha256(raw).hexdigest())


def _load(path):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if state.get("step") != _UPDATE - 1 or "pose_adjust" in state or "post_processing" in state:
        raise ValueError("Expected the final Continuous checkpoint with native poses and RGB")
    cfg = state.get("deferred_module_config") or {}
    if (cfg.get("feature_dim") != 48 or cfg.get("primitive_type") != "3dgs" or
            cfg.get("center_ray_encoding") or cfg.get("auxiliary_output_dim") or
            not cfg.get("enable_view_encoding") or cfg.get("view_encoding_type") != "sh"):
        raise ValueError("Expected a 48-feature 3D NHT shader with per-pixel SH encoding")
    return state


def shader_config(checkpoint: Path, data=None) -> dict:
    """Constructor kwargs for the same DeferredShaderModule as the saved teacher."""
    if data is not None:
        meta = _probe(checkpoint)
        _scene_frame(meta, data)
        verification = ("all validation filenames" if "validation_all_images" in meta else
                        f"legacy manifest, {len(meta['train_sample_images'])} training and "
                        f"{len(meta['validation_images'])} validation samples")
        print(f"Continuous split verified against {verification} "
              f"({len(data.train):,} train / {len(data.val):,} held out)", flush=True)
    return dict(_load(checkpoint)["deferred_module_config"])


def _check_split(meta, data):
    """Match both generations of the native 120k Continuous probe.json."""
    val = list(range(0, len(data.names), 8))
    train = [i for i in range(len(data.names)) if i % 8]
    if list(data.val) != val or list(data.train) != train:
        raise ValueError("Expected every eighth sorted COLMAP image held out from index 0")
    for key, count in (("train_views", len(train)), ("final_validation_views", len(val))):
        if meta.get(key) != count:
            raise ValueError(f"Continuous {key} is {meta.get(key)!r}, current capture has {count}")

    def check_names(key, expected):
        saved = meta.get(key)
        if not isinstance(saved, list) or len(saved) != len(expected):
            raise ValueError(f"Expected {len(expected)} filenames in Continuous {key}")
        for pos, (old, new) in enumerate(zip(saved, expected)):
            if old != new:
                raise ValueError(f"Continuous {key}[{pos}] is {old!r}, current capture gives {new!r}")

    if "validation_all_images" in meta:
        check_names("validation_all_images", [data.names[i] for i in val])
        return

    # The first A100 trainer (8dae5be) saved indices into the validation
    # subset, not indices into the full COLMAP list. Both samples used the
    # same eval_views count, clipped independently to the split lengths.
    indices = meta.get("validation_indices")
    seen = meta.get("train_sample_images")
    if (not isinstance(indices, list) or not indices or len(indices) > len(val)
            or any(type(i) is not int for i in indices)
            or not isinstance(seen, list) or not seen or len(seen) > len(train)):
        raise ValueError("Legacy Continuous split needs validation_indices and train_sample_images")
    count = max(len(indices), len(seen))
    expected = np.linspace(0, len(val) - 1, min(count, len(val)), dtype=int).tolist()
    if indices != expected:
        raise ValueError("Legacy Continuous validation_indices differ from the original sample")
    check_names("validation_images", [data.names[val[i]] for i in indices])
    selected = np.linspace(0, len(train) - 1, min(count, len(train)), dtype=int)
    check_names("train_sample_images", [data.names[train[i]] for i in selected])


def _scene_frame(meta, data):
    source = Path(data.source).resolve()
    if any(Path(meta.get(k, "")).resolve() != source for k in ("source_scene", "dataset_view")):
        raise ValueError("Checkpoint source scene differs from the current native LiDAR capture")
    lidar = meta["lidar"]
    if hasattr(data, "scan_path") and Path(lidar["path"]).resolve() != data.scan_path.resolve():
        raise ValueError("Checkpoint and mesh use different points3D files")
    _check_split(meta, data)
    T = np.asarray(lidar.get("colmap_to_training"), dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError("Missing or invalid COLMAP to NHT camera transform")
    A = T[:3, :3]
    scale = float(np.linalg.norm(A) / math.sqrt(3))
    if scale <= 0 or np.linalg.det(A) <= 0 or not np.allclose(
            (A / scale).T @ (A / scale), np.eye(3), atol=1e-5):
        raise ValueError("Expected a proper similarity for COLMAP to NHT camera transform")
    # Compose translation in float64 before projecting centered vertices.
    return A, A @ np.asarray(data.center, dtype=np.float64) + T[:3, 3], scale


def _restore_shader(shader, state):
    for key, expected in state["deferred_module_config"].items():
        field = "view_sh_degree" if key == "sh_degree" else key
        if getattr(shader, field, expected) != expected:
            raise ValueError(f"Continuous shader mismatch for {key}")
    raw = state["deferred_module"]
    ema = state.get("deferred_ema")
    if ema is not None and set(ema) != set(dict(shader.named_parameters())):
        raise ValueError("EMA parameter names differ from the Continuous shader")
    weights = {**raw, **(ema or {})}
    if not all(torch.isfinite(v).all() for v in weights.values() if torch.is_tensor(v)):
        raise ValueError("Nonfinite Continuous shader parameters")
    shader.load_state_dict(weights, strict=True)
    return ema is not None


def tetrahedral_phases(features, local):
    """Evaluate NHT Interpolation.cuh at local points [N, samples, 3]."""
    a, b = math.sqrt(6) / 3, math.sqrt(2) / 3
    normals = local.new_tensor([[a, -b, -1/3], [-a, -b, -1/3],
                                [0, 2*b, -1/3], [0, 0, 1]])
    weights = (1 + local @ normals.T) * 0.25
    return weights @ features.to(local).reshape(-1, 4, 12)


def _local(delta, quat, scales):
    # Conjugate of the NHT local-to-world unit quaternion (w, x, y, z).
    w, v = quat[..., :1], quat[..., 1:]
    cross = torch.linalg.cross(v, delta)
    return (delta + 2 * (torch.linalg.cross(v, cross) - w * cross)) / scales


def _match(splats, tree, center, u, v, scale):
    """Compare nearby ellipsoids by opacity-weighted support at the disk center."""
    distance, index = tree.query(center.cpu().numpy(), k=min(_NEIGHBORS, tree.n),
                                 distance_upper_bound=_RADIUS_M * scale, workers=8)
    ids = torch.from_numpy(index.reshape(len(center), -1)).clamp_max_(tree.n - 1)
    dist = torch.as_tensor(distance, device=center.device).reshape_as(ids)

    def gather(key):
        return splats[key][ids].to(center)

    quat = gather("quats")
    length = torch.linalg.vector_norm(quat, dim=-1, keepdim=True)
    quat = quat / length
    scales = gather("scales").exp()
    logits = gather("opacities")
    local = _local(center[:, None, :] - gather("means"), quat, scales)
    local_u = local + _local(u[:, None, :], quat, scales)
    local_v = local + _local(v[:, None, :], quat, scales)
    r2 = local.square().sum(-1)
    score = logits.sigmoid() * torch.exp(-0.5 * r2)
    # Reject extrapolation beyond a splat's support, including either axis tip.
    valid = (torch.isfinite(dist) & torch.isfinite(logits) & torch.isfinite(scales).all(-1)
             & (r2 <= 9) & (local_u.square().sum(-1) <= 16) & (local_v.square().sum(-1) <= 16)
             & (score >= 0.01))
    best, col = score.masked_fill(~valid, 0).max(1)
    rows = torch.where(best > 0)[0]
    cols = col[rows]
    source_ids = ids[rows.cpu(), cols.cpu()]
    anchors = torch.stack([p[rows, cols] for p in (local, local_u, local_v)], dim=1)
    phase = tetrahedral_phases(splats["features"][source_ids], anchors)
    if not torch.isfinite(phase).all():
        raise ValueError("Nonfinite transferred phases in Continuous checkpoint")
    return rows, phase, logits[rows, cols].clamp(-5, 5), dist[rows, cols] / scale


@torch.no_grad()
def initialize(model, checkpoint: Path, data) -> dict:
    """Transfer appearance only. Unmatched disks keep their trainable initial values."""
    from omega_model import transform

    checkpoint = Path(checkpoint)
    stamp = signature(checkpoint)
    A, offset, scale = _scene_frame(_probe(checkpoint), data)
    state = _load(checkpoint)
    splats = state["splats"]
    total = len(splats["means"])
    for name, dims in {"means": (3,), "quats": (4,), "scales": (3,),
                       "opacities": (), "features": (48,)}.items():
        if not total or tuple(splats[name].shape) != (total, *dims):
            raise ValueError(f"Invalid Continuous splat tensor {name}")
    count = len(model.faces)
    if model.phases.shape != (count, 3, 12) or model.opacity.shape != (count,):
        raise ValueError("Initialize one disk per mesh face before transferring NHT appearance")
    ema = _restore_shader(model.shader, state)
    matrix = model.vertices.new_tensor(A)
    shift = model.vertices.new_tensor(offset)
    model.ray_rotation.copy_(matrix / scale)
    # Keep the large source checkpoint memory-mapped on CPU. Only the current
    # candidate rows and winning features are ever copied to the model device.
    print(f"Indexing {total:,} Continuous Gaussians for {count:,} surface disks", flush=True)
    tree = cKDTree(splats["means"].numpy())
    matched, distance_sum = 0, 0.
    for start in range(0, count, _CHUNK):
        chunk = slice(start, start + _CHUNK)
        center, u, v = transform(model.vertices[model.faces[chunk]], model.shape[chunk])
        rows, phases, logits, distance = _match(
            splats, tree, center @ matrix.T + shift, u @ matrix.T, v @ matrix.T, scale)
        model.phases[start + rows] = phases.to(model.phases)
        model.opacity[start + rows] = logits.to(model.opacity)
        matched += len(rows)
        distance_sum += float(distance.sum())
        done = min(count, start + _CHUNK)
        if done == count or done % 1_048_576 == 0:
            print(f"Transferring Continuous appearance: {done:,}/{count:,} disks, "
                  f"{matched:,} matched ({matched/done:.1%})", flush=True)
    if not matched:
        raise ValueError("No supported Continuous matches. Verify the LiDAR coordinate frame")
    if stamp != signature(checkpoint):
        raise RuntimeError("Continuous checkpoint or probe changed during transfer")
    return dict(checkpoint=stamp, update=_UPDATE, used_ema=ema, gaussians=total, disks=count,
                matched=matched, unmatched=count - matched, match_fraction=matched / count,
                mean_distance_m=distance_sum / matched, search_radius_m=_RADIUS_M,
                colmap_to_nht_scale=scale)
