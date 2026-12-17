"""Fit the fused NHT appearance of a fixed Graphdeco Gaussian cloud."""

import math

import torch
import torch.nn.functional as F

from nht_disk_losses import ssim
from nht_appearance_render import activate, render
from nht_sh_control import C0


SHADER = dict(feature_dim=48, enable_view_encoding=True, view_encoding_type="sh",
              mlp_hidden_dim=128, mlp_num_layers=3, sh_degree=3, sh_scale=3.,
              center_ray_encoding=False, primitive_type="3dgs")
FROZEN = ("means", "quats", "scales", "opacities")


@torch.no_grad()
def dc_features(dc):
    """Encode a clamped SH base color in three of the twelve phases at every vertex."""
    phases = dc.new_empty(len(dc), 4, 12).uniform_(-math.pi / 2, math.pi / 2)
    # Equal vertex phases survive barycentric interpolation anywhere in a splat.
    # The first three sine channels then composite to 0.9 * premultiplied RGB.
    # Leave room below sin(pi/2), so bright colors still get phase gradients.
    rgb = (dc * C0 + .5).clamp_(0, 1)
    phases[:, :, :3] = (.9 * rgb).asin()[:, None, :]
    return phases.flatten(1)


@torch.no_grad()
def seed_decoder(params):
    """Approximate the identity through the native sigmoid RGB output at step zero.

    The pinned gsplat/nht/_wrapper.py packs tcnn weights as [out, in]. Its
    fused kernel interleaves sin/cos, then appends 9 SH terms and padding ones.
    Represent logit((x+1)/2) as an odd linear spline in x = 2*RGB-1. Each
    ReLU hinge uses a route through the three hidden layers. Leave unallocated
    hidden neurons at tcnn initialization so new paths can learn immediately.
    """
    shapes = [(128, 48), (128, 128), (128, 128), (16, 128)]
    if params.numel() != sum(m*n for m, n in shapes):
        raise ValueError("Expected the pinned fused 48-feature, 128x3 RGB shader")
    w0, w1, w2, out = [w.view(shape) for w, shape in zip(
        params.flatten().split([m*n for m, n in shapes]), shapes)]
    knots = torch.tensor([0., .2, .4, .55, .68, .78, .85, .90, .94, .97, .985, 1.])
    y = torch.logit((knots + 1) * .5, eps=.003)
    slopes = y.diff() / knots.diff()
    # Distribute each slope change across the four layers to keep weights small.
    gains = slopes.diff(prepend=torch.zeros(1)).pow(.25)
    color = torch.arange(3).repeat_interleave(2 * len(gains))
    sign = torch.tensor([1., -1.]).repeat_interleave(len(gains)).repeat(3)
    gain, threshold = gains.repeat(6), knots[:-1].repeat(6)
    idx = torch.arange(len(color))
    first = torch.zeros(len(idx), 48)
    first[idx, 2*color] = sign * (2 / .9) * gain
    first[:, -1] = (-sign - threshold) * gain
    mid = torch.zeros(len(idx), 128)
    mid[idx, idx] = gain
    last = torch.zeros(3, 128)
    last[color, idx] = sign * gain
    w0[:len(idx)].copy_(first)
    w1[:len(idx)].copy_(mid)
    w2[:len(idx)].copy_(mid)
    out[:3].copy_(last)


def create_shader(device):
    from gsplat.nht import DeferredShaderModule, nht_fused_supported
    shader = DeferredShaderModule(**SHADER).to(device)
    supported, reason = nht_fused_supported(shader, for_training=True)
    if not supported or shader.encoded_dim != 24:
        raise RuntimeError(f"Incompatible NHT extension or decoder. {reason}")
    seed_decoder(shader.backbone.params)
    return shader


class Appearance:
    """The only optimizer inputs are the N x 48 phases and the shared decoder."""

    def __init__(self, raw, features, shader):
        self.raw = {k: raw[k].detach() for k in FROZEN}
        self.geometry = activate(self.raw)
        self.renderer = "native"
        self.antialiasing = False
        if not torch.isfinite(self.geometry["scales"]).all() or not (self.geometry["scales"] > 0).all():
            raise ValueError("Invalid Gaussian scales after exponentiation")
        if features.shape != (len(self.raw["means"]), 48):
            raise ValueError("Expected exactly 48 NHT features per input Gaussian")
        self.features = torch.nn.Parameter(features)
        self.shader = shader
        self.ema = shader.backbone.params.detach().clone()
        self.optimizer = torch.optim.Adam([
            dict(params=[self.features], lr=.015, eps=1.e-15),
            dict(params=shader.parameters(), lr=.00068),
        ], fused=features.is_cuda)
        self._versions = [t._version for t in self.raw.values()]

    def render(self, pose, K, width, height, *, evaluation=False, stats=None):
        return render(self.geometry, self.features.detach() if evaluation else self.features,
                      self.shader, self.ema if evaluation else self.shader.backbone.params,
                      pose, K, width, height, self.renderer, self.antialiasing, stats)

    def update(self, pose, K, target, step, steps):
        # The same cosine decay as the native appearance schedule, with a short
        # ramp on the seeded decoder. Step indices in the optimizer are zero-based.
        decay = .55 + .45 * math.cos(math.pi * step / max(1, steps - 1))
        self.optimizer.param_groups[0]["lr"] = .015 * decay
        self.optimizer.param_groups[1]["lr"] = .00068 * decay * min(1., .1 + step / 200.)
        h, w = target.shape[:2]
        rgb, alpha = self.render(pose, K, w, h)
        loss = .9 * F.l1_loss(rgb, target) + .1 * (1. - ssim(rgb, target))
        coverage = alpha.detach().float().mean()
        if not (torch.isfinite(loss) & torch.isfinite(coverage) & (coverage > 0)):
            raise FloatingPointError(f"{self.renderer} at update {step+1} produced loss "
                                     f"{float(loss.detach()):g} and mean alpha {float(coverage):g}")
        loss.backward()
        if step == 0:
            for name, p in (("features", self.features), ("decoder", self.shader.backbone.params)):
                if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().max() > 0:
                    raise RuntimeError(f"Missing or invalid {name} gradient on the first training view")
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.ema.lerp_(self.shader.backbone.params.detach(), .05)
        return float(loss.detach()), float(psnr(rgb.detach(), target))

    def checkpoint(self, updates):
        if [t._version for t in self.raw.values()] != self._versions:
            raise RuntimeError("Frozen PLY tensors changed during optimization")
        features = self.features.detach().half()
        if not torch.isfinite(features).all() or not torch.isfinite(self.ema).all():
            raise FloatingPointError("Refusing to publish nonfinite NHT weights")
        return dict(step=updates - 1, splats={**self.raw, "features": features},
                    appearance_renderer=self.renderer, appearance_antialiasing=self.antialiasing,
                    deferred_module_config=SHADER, deferred_module=self.shader.state_dict(),
                    deferred_ema={"backbone.params": self.ema})


def psnr(pred, rgb):
    return -10. * torch.log10(F.mse_loss(pred, rgb).clamp_min(1.e-12))


def check_fused(shader, device):
    """Verify phase order, MLP layout and both gradient paths on a single splat."""
    color = torch.tensor([[.19, .63, .88]], device=device)
    raw = dict(means=color.new_tensor([[0., 0., 2.]]), quats=color.new_tensor([[1., 0., 0., 0.]]),
               scales=color.new_full((1, 3), math.log(.25)), opacities=color.new_tensor([2.]))
    test = Appearance(raw, dc_features((color - .5) / C0), shader)
    K = color.new_tensor([[48., 0., 16.], [0., 48., 16.], [0., 0., 1.]])
    rgb, alpha = test.render(torch.eye(4, device=device), K, 32, 32)
    error = (rgb - color * alpha[..., None]).abs().max()
    if not alpha.max() > .5 or not error < .02:
        raise RuntimeError(f"Unexpected fused DC colors. Check the pinned gsplat build (max error {float(error.detach())})")
    rgb.mean().backward()
    for p in (test.features, shader.backbone.params):
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().max() > 0:
            raise RuntimeError("NHT fused CUDA gradient check failed")
    shader.zero_grad(set_to_none=True)
    print(f"Fused DC render and gradients passed (max RGB error {float(error.detach()):.5f})")
