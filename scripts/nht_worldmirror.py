"""Joint WorldMirror 2.0 geometry inference for calibrated groups of RGB views."""

import json
from pathlib import Path

import numpy as np
import torch


MODEL_ID = "tencent/HY-World-2.0"
MODEL_REVISION = "da0b153b548827231536b7ddf0370f98503de1f4"
SUBFOLDER = "HY-WorldMirror-2.0"


def _model_dir(checkpoint):
    """Use the published weights, or a local repo snapshot or model directory."""
    if checkpoint is None or str(checkpoint) == MODEL_ID:
        from huggingface_hub import snapshot_download

        checkpoint = snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            allow_patterns=[f"{SUBFOLDER}/config.json", f"{SUBFOLDER}/model.safetensors"],
        )
    root = Path(checkpoint).expanduser()
    if root.name == "model.safetensors":
        root = root.parent
    if (root / SUBFOLDER).is_dir():
        root /= SUBFOLDER
    for name in ("config.json", "model.safetensors"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing WorldMirror 2.0 checkpoint file {root / name}")
    return root


def _load_model(root, device):
    from hyworld2.worldrecon.hyworldmirror.models.models.worldmirror import WorldMirror as Network
    from safetensors import safe_open

    config = json.loads((root / "config.json").read_text())
    config.update(enable_cond=True, enable_depth=True, enable_norm=True, enable_cam=False,
                  enable_pts=False, enable_gs=False, enable_bf16=False, sp_size=1)
    model = Network(**config)
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as weights:
        _load_weights(model, weights)
    return model.eval().to(device)


def _load_weights(model, weights):
    # Safetensors may store the shared RoPE periods only once. Restore
    # aliases while still requiring every learned parameter and buffer.
    keys = model.state_dict().keys()
    stored = set(weights.keys())
    state = {k: weights.get_tensor(k) for k in keys & stored}
    if len(state) < len(keys):
        aliases = dict(model.named_buffers(remove_duplicate=False))
        known = {id(buf): state[k] for k, buf in aliases.items() if k in state}
        for k in keys - state.keys():
            if k in aliases and id(aliases[k]) in known:
                state[k] = known[id(aliases[k])]
    missing = keys - state.keys()
    if missing:
        raise ValueError(f"WorldMirror weights missing {len(missing)} keys: {sorted(missing)[:3]}")
    model.load_state_dict(state, strict=True)


class WorldMirror:
    """Input poses are OpenCV c2w. Input K must already match the resized RGB."""

    def __init__(self, device, checkpoint=None):
        self.device = torch.device(device)
        self.model_dir = _model_dir(checkpoint)
        self.model = _load_model(self.model_dir, self.device)

    @torch.inference_mode()
    def __call__(self, rgb, K, c2w):
        """Return camera Z, camera normals and separate raw confidence scores.

        The network normalizes pose translations internally. Recover metric scale
        for the group externally from LiDAR. Confidence is a score, not a probability.
        """
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB [V,H,W,3]")
        v, h, w, _ = rgb.shape
        if v < 2 or min(h, w) < 14 or h % 14 or w % 14:
            raise ValueError("WorldMirror needs at least two views and H,W multiples of 14")
        K = np.asarray(K, dtype=np.float32)
        c2w = np.asarray(c2w, dtype=np.float64)
        if (K.shape != (v, 3, 3) or not np.isfinite(K).all()
                or np.any(K[:, (0, 1), (0, 1)] <= 0)):
            raise ValueError("Expected finite K [V,3,3] with positive focal lengths")
        if (c2w.shape != (v, 4, 4) or not np.isfinite(c2w).all()
                or not np.allclose(c2w[:, 3], [0, 0, 0, 1])):
            raise ValueError("Expected finite homogeneous c2w [V,4,4]")

        # Match upstream WorldMirrorPipeline._run_inference. Rebase in float64
        # to keep small baselines accurate even with large LiDAR coordinates.
        relative = np.linalg.inv(c2w[0]) @ c2w
        images = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device, torch.float32)
        views = {
            "img": images.permute(0, 3, 1, 2).contiguous().div_(255)[None],
            "camera_poses": torch.tensor(relative, dtype=torch.float32, device=self.device)[None],
            "camera_intrs": torch.tensor(K, device=self.device)[None],
        }
        amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            # One sequence and one forward pass. Conditions are pose, depth, K.
            pred = self.model(views=views, cond_flags=[1, 0, 1], is_inference=True)

        def field(key, channels=1):
            value = pred[key]
            if value.shape == (1, v, h, w, 1) and channels == 1:
                value = value[..., 0]
            expected = (1, v, h, w) if channels == 1 else (1, v, h, w, channels)
            if value.shape != expected:
                raise ValueError(f"Unexpected {key} shape {tuple(value.shape)}, expected {expected}")
            return value[0].float()

        depth, normal, confidence = field("depth"), field("normals", 3), field("depth_conf")
        length = torch.linalg.vector_norm(normal, dim=-1)
        valid = (torch.isfinite(depth) & (depth > 0) & torch.isfinite(length) & (length > 1e-6)
                 & torch.isfinite(confidence) & (confidence > 0))
        if "depth_mask" in pred:  # Upstream model mask is probability of non-sky.
            valid &= field("depth_mask") > 0.5
        result = {
            "depth": torch.where(valid, depth, 0).cpu().numpy(),
            "normal": torch.where(valid[..., None], normal / length[..., None].clamp_min(1e-6),
                                  0).cpu().numpy(),
            "confidence": torch.where(valid, confidence, 0).cpu().numpy(),
        }
        if "normals_conf" in pred:
            score = field("normals_conf")
            result["normal_confidence"] = torch.where(
                valid & torch.isfinite(score) & (score > 0), score, 0).cpu().numpy()
        return result
