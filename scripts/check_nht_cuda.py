#!/usr/bin/env python3
"""Compare NHT CUDA paths on a small synthetic scene; no scene or training needed.

Run from the repository in the nht environment:
    python scripts/check_nht_cuda.py
For the actual training image size (more GPU memory):
    python scripts/check_nht_cuda.py --width 1024 --height 768

This prints numerical differences, not a claim that a full scene trains correctly.
The reference uses the installed tinycudann network, not an emulated MLP.
"""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--points", type=int, default=512)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    if min(args.width, args.height, args.points) < 1:
        parser.error("width, height, and points must be positive")

    import torch
    import torch.nn.functional as F
    import tinycudann as tcnn

    from gsplat.nht import (
        DeferredShaderModule,
        NHTInferenceConfig,
        NHTInferenceRenderer,
        NHTParams,
        nht_fused_render,
        nht_fused_supported,
    )
    from gsplat.rendering import rasterization

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the active environment")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    shader = DeferredShaderModule(
        feature_dim=48,
        enable_view_encoding=True,
        view_encoding_type="sh",
        mlp_hidden_dim=128,
        mlp_num_layers=3,
        sh_degree=3,
        sh_scale=3.0,
        center_ray_encoding=False,
    ).to(device)
    supported, reason = nht_fused_supported(shader)
    if not supported:
        raise RuntimeError(f"Fused renderer does not support this shader: {reason}")

    n, width, height = args.points, args.width, args.height
    raw = {
        "means": torch.randn(n, 3, device=device) * 0.35,
        "quats": F.normalize(torch.randn(n, 4, device=device), dim=-1),
        "scales": (torch.rand(n, 3, device=device) * 0.10 + 0.05).log(),
        "features": ((torch.rand(n, 48, device=device) - 0.5) * math.pi).half().float(),
        "opacities": torch.logit(torch.rand(n, device=device) * 0.5 + 0.2),
    }
    k = torch.tensor(
        [[width * 1.5, 0.0, width / 2], [0.0, width * 1.5, height / 2], [0.0, 0.0, 1.0]],
        device=device,
    )
    viewmat = torch.eye(4, device=device)
    viewmat[2, 3] = 3.0
    w_rgb = torch.randn(height, width, 3, device=device) / (height * width * 3)
    w_alpha = torch.randn(height, width, device=device) / (height * width)

    def tensor_summary(t):
        t = t.detach().float()
        return {
            "finite": bool(torch.isfinite(t).all().item()),
            "norm": float(t.norm().item()),
            "abs_max": float(t.abs().max().item()),
        }

    def compare(a, b):
        a, b = a.detach().float().flatten(), b.detach().float().flatten()
        delta = a - b
        norm_a, norm_b = float(a.norm().item()), float(b.norm().item())
        return {
            "reference": tensor_summary(a),
            "candidate": tensor_summary(b),
            "mean_abs_error": float(delta.abs().mean().item()),
            "max_abs_error": float(delta.abs().max().item()),
            "relative_l2": float(delta.norm().item()) / max(norm_a, 1e-30),
            "cosine": float(torch.dot(a, b).item()) / max(norm_a * norm_b, 1e-30),
        }

    def run_path(fused):
        splats = {key: value.detach().clone().requires_grad_(True) for key, value in raw.items()}
        shader.zero_grad(set_to_none=True)
        if fused:
            rgb, alpha = nht_fused_render(
                means=splats["means"],
                quats=F.normalize(splats["quats"], dim=-1),
                scales=splats["scales"].exp(),
                features=splats["features"],
                opacities=splats["opacities"].sigmoid(),
                mlp_params=shader.backbone.params,
                viewmat=viewmat,
                K=k,
                width=width,
                height=height,
                tile_size=16,
                ray_dir_scale=shader.ray_dir_scale,
                center_ray_mode=False,
                mlp_hidden_dim=128,
                mlp_num_layers=3,
            )
        else:
            rendered_features, rendered_alpha, _ = rasterization(
                means=splats["means"],
                quats=F.normalize(splats["quats"], dim=-1),
                scales=splats["scales"].exp(),
                opacities=splats["opacities"].sigmoid(),
                colors=splats["features"].half(),
                viewmats=viewmat[None],
                Ks=k[None],
                width=width,
                height=height,
                tile_size=16,
                sh_degree=None,
                near_plane=0.01,
                far_plane=1e10,
                packed=False,
                with_ut=True,
                with_eval3d=True,
                nht_params=NHTParams(enabled=True, ray_dir_scale=shader.ray_dir_scale),
                render_mode="RGB",
            )
            rgb_batch, _ = shader(rendered_features)
            rgb, alpha = rgb_batch[0], rendered_alpha[0, :, :, 0]
        loss = (rgb * w_rgb).sum() + (alpha * w_alpha).sum()
        loss.backward()
        torch.cuda.synchronize()
        grads = {key: value.grad for key, value in splats.items()}
        grads["mlp_params"] = shader.backbone.params.grad
        for key, grad in grads.items():
            if grad is None:
                raise RuntimeError(f"{'fused' if fused else 'reference'}: missing {key} gradient")
            if not torch.isfinite(grad).all() or not torch.count_nonzero(grad):
                raise RuntimeError(f"{'fused' if fused else 'reference'}: non-finite or all-zero {key} gradient")
        if not torch.isfinite(rgb).all() or not torch.isfinite(alpha).all():
            raise RuntimeError(f"{'fused' if fused else 'reference'}: non-finite rendered output")
        return rgb.detach(), alpha.detach(), {key: value.detach().clone() for key, value in grads.items()}

    print("Comparing unfused rasterizer + installed tinycudann against fused CUDA...", flush=True)
    rgb_ref, alpha_ref, grad_ref = run_path(False)
    rgb_fused, alpha_fused, grad_fused = run_path(True)
    renderer = NHTInferenceRenderer(shader, NHTInferenceConfig(center_ray_mode=False))
    rgb_inference, alpha_inference, _ = renderer.render(raw, viewmat, k, width, height)
    report = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "tinycudann": getattr(tcnn, "__version__", "unknown"),
        "gpu": torch.cuda.get_device_name(device),
        "settings": {"points": n, "width": width, "height": height, "seed": args.seed,
                     "feature_dim": 48, "hidden_dim": 128, "hidden_layers": 3,
                     "ray_dir_scale": 3.0, "center_ray_mode": False,
                     "tcnn_jit_fusion": bool(shader.backbone.jit_fusion)},
        "fused_vs_unfused": {"rgb": compare(rgb_ref, rgb_fused), "alpha": compare(alpha_ref, alpha_fused)},
        "gradients_fused_vs_unfused": {key: compare(grad_ref[key], grad_fused[key]) for key in grad_ref},
        "inference_vs_training_forward": {
            "rgb": compare(rgb_fused, rgb_inference[0]),
            "alpha": compare(alpha_fused, alpha_inference[0, :, :, 0]),
        },
        "note": "Finite and nonzero gradients are required. Numerical agreement is reported without declaring an accuracy pass; inspect relative errors and cosine similarities. This does not test scene data or convergence.",
    }
    if not torch.isfinite(rgb_inference).all() or not torch.isfinite(alpha_inference).all():
        raise RuntimeError("Inference renderer produced non-finite output")
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
