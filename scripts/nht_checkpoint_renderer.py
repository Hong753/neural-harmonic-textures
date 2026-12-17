"""Offline rendering of single-GPU Orange4F NHT checkpoints."""

from pathlib import Path

import numpy as np
import torch


class CheckpointRenderer:
    """Render normalized OpenCV camera-to-world poses with the trainer's fused shader."""

    # The kernel's geometry cache checks tensor version counters. Loading its
    # persistent tensors under inference_mode would disable those counters.
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, checkpoint_path: Path, cfg: dict):
        from gsplat.nht import (
            DeferredShaderModule,
            NHTInferenceConfig,
            NHTInferenceRenderer,
            nht_fused_supported,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("The NHT checkpoint renderer requires a CUDA GPU.")
        if cfg.get("camera_model", "pinhole") != "pinhole" or cfg.get("post_processing"):
            raise ValueError("The trajectory renderer supports pinhole runs without post-processing.")

        self.device = torch.device("cuda")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        shader = DeferredShaderModule(**checkpoint["deferred_module_config"]).to(self.device).eval()
        shader.load_state_dict(checkpoint["deferred_module"])
        ema = checkpoint.get("deferred_ema")
        self.uses_ema = ema is not None
        if self.uses_ema:
            for name, parameter in shader.named_parameters():
                parameter.copy_(ema[name])
        supported, reason = nht_fused_supported(shader, for_training=False)
        if not supported:
            raise ValueError(f"The fused NHT renderer cannot use this checkpoint: {reason}")

        raw = checkpoint["splats"]
        self.splats = {
            key: raw[key].to(self.device) for key in ("means", "quats", "scales", "opacities")
        }
        self.splats["features"] = raw["features"].to(self.device, dtype=torch.float16)
        self.appearance_renderer = checkpoint.get("appearance_renderer", "native")
        if self.appearance_renderer != "native":
            from nht_appearance_render import activate
            self.geometry = activate(self.splats)
            self.appearance_aa = checkpoint.get("appearance_antialiasing", False)
            self.appearance_shader = shader.requires_grad_(False)
        else:
            self.renderer = NHTInferenceRenderer(shader, NHTInferenceConfig(
                tile_size=cfg.get("tile_size", 16),
                near_plane=cfg.get("near_plane", 0.01),
                far_plane=cfg.get("far_plane", 1e10),
                center_ray_mode=cfg.get("deferred_opt_center_ray_encoding", shader.center_ray_encoding),
            ))
        self.step = int(checkpoint["step"])
        self.num_gaussians = self.splats["means"].shape[0]

    @torch.no_grad()
    def render_float(self, c2w, K, width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw HWC RGB and HW alpha on the rendering device for evaluation."""
        pose = torch.as_tensor(c2w, device=self.device, dtype=torch.float32)
        intrinsics = torch.as_tensor(K, device=self.device, dtype=torch.float32).contiguous()
        if self.appearance_renderer != "native":
            from nht_appearance_render import render
            shader = self.appearance_shader
            rgb, alpha = render(self.geometry, self.splats["features"], shader, shader.backbone.params,
                                pose, intrinsics, width, height, self.appearance_renderer, self.appearance_aa)
            return rgb.float(), alpha.float()
        rgb, alpha, _ = self.renderer.render(
            self.splats, torch.linalg.inv(pose).contiguous(), intrinsics, width, height
        )
        return rgb[0].float(), alpha[0, :, :, 0].float()

    @torch.no_grad()
    def render(self, c2w, K, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Return CPU RGB (H,W,3 uint8) and accumulated alpha (H,W float32)."""
        rgb, alpha = self.render_float(c2w, K, width, height)
        image = rgb.clamp(0, 1).mul(255).to(torch.uint8)
        return image.cpu().numpy(), alpha.cpu().numpy()
