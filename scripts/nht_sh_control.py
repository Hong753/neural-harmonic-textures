"""Spherical-harmonic controls for the Continuous LiDAR training and camera pipelines."""

from pathlib import Path

import torch

METHODS = ("3dgs", "3dgut")
DEGREE = 3
C0 = 0.28209479177387814


def render_sh(splats, coefficients, camtoworlds, Ks, width, height, settings, masks=None):
    """One rasterizer call for training, validation and videos. Use the model's saved flags."""
    from gsplat.rendering import rasterization

    rgb, alpha, _ = rasterization(
        means=splats["means"], quats=splats["quats"], scales=splats["scales"].exp(),
        opacities=splats["opacities"].sigmoid(), colors=coefficients,
        viewmats=torch.linalg.inv(camtoworlds.float()), Ks=Ks.float(), width=width, height=height,
        near_plane=settings["near_plane"], far_plane=settings["far_plane"],
        camera_model="pinhole", sh_degree=settings["active_degree"], render_mode="RGB",
        tile_size=settings["tile_size"], packed=False, rasterize_mode=settings.get("rasterize_mode", "classic"),
        with_ut=settings["with_ut"], with_eval3d=settings["with_eval3d"],
    )
    if masks is not None:
        rgb = rgb.masked_fill(~masks[..., None], 0)
    # The Continuous policy uses optimizer moments, so retaining tile lists
    # through the next full-resolution render would waste GPU memory.
    return rgb, alpha, {}


class SHControl:
    """Replace only the NHT appearance and rasterization path of the shared runner."""

    def __init__(self, method, cfg):
        if method not in METHODS:
            raise ValueError(f"Unknown SH renderer {method}")
        if (cfg.packed or cfg.visible_adam or cfg.sparse_grad or cfg.antialiased
                or cfg.camera_model != "pinhole" or cfg.depth_loss
                or cfg.normal_loss or cfg.pose_opt or cfg.post_processing or cfg.save_ply
                or not cfg.disable_viewer or not cfg.disable_video or cfg.sh_degree_interval < 1):
            raise ValueError("SH controls require the headless native pinhole RGB configuration")
        self.method = method
        self.cfg = cfg
        self.active_degree = 0
        cfg.sh_control = method
        cfg.sh_degree = DEGREE
        cfg.nht_fused = cfg.deferred_mlp_ema = False
        cfg.deferred_features_lr_decay = cfg.deferred_mlp_lr_decay = False
        cfg.with_ut = cfg.with_eval3d = method == "3dgut"

    def init_features(self, params, rgbs):
        # Match the CPU generator advance of the replaced NHT feature draw before
        # DataLoader shuffles. Generate in bounded chunks, retaining no latent features.
        for start in range(0, len(rgbs), 65536):
            torch.rand(min(len(rgbs) - start, 65536), self.cfg.deferred_opt_feature_dim, device="cpu")
        dc = ((rgbs - 0.5) / C0).unsqueeze(1).contiguous()
        higher = rgbs.new_zeros((len(rgbs), (DEGREE + 1) ** 2 - 1, 3))
        params.extend([("sh0", torch.nn.Parameter(dc), self.cfg.sh0_lr),
                       ("shN", torch.nn.Parameter(higher), self.cfg.shN_lr)])

    def set_step(self, step):
        self.active_degree = min(step // self.cfg.sh_degree_interval, DEGREE)

    def metadata(self):
        return dict(method=self.method, sh_degree=DEGREE, active_degree=self.active_degree,
                    degree_interval=self.cfg.sh_degree_interval, sh0_lr=self.cfg.sh0_lr,
                    shN_lr=self.cfg.shN_lr, with_ut=self.cfg.with_ut, with_eval3d=self.cfg.with_eval3d,
                    near_plane=self.cfg.near_plane, far_plane=self.cfg.far_plane, tile_size=self.cfg.tile_size)

    def render(self, splats, camtoworlds, Ks, width, height, masks=None):
        coeffs = torch.cat((splats["sh0"], splats["shN"]), dim=1)
        return render_sh(splats, coeffs, camtoworlds, Ks, width, height, self.metadata(), masks)

    def check_cuda(self, device="cuda"):
        """Exercise the installed CUDA kernels before loading a multi-million-point scene."""
        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        xyz = tensor([[-.25, -.12, 2.0], [.2, .1, 2.2], [.05, -.25, 2.1]])
        data = dict(means=xyz, scales=tensor([[.12, .08, .06]]).repeat(3, 1).log(),
                    quats=tensor([[1., 0., 0., 0.]]).repeat(3, 1),
                    opacities=tensor([0., .5, -.5]), sh0=xyz[:, None, :] * .1,
                    shN=xyz.new_zeros((3, 15, 3)))
        params = {key: x.requires_grad_() for key, x in data.items()}
        K = tensor([[[60., 0., 32.], [0., 60., 24.], [0., 0., 1.]]])
        pose = torch.eye(4, device=device)[None]
        try:
            for degree in (0, DEGREE):
                self.active_degree = degree
                rgb, alpha, _ = self.render(params, pose, K, 64, 48)
                if not (torch.isfinite(rgb).all() and torch.isfinite(alpha).all() and alpha.max() > 0):
                    raise RuntimeError(f"{self.method} CUDA check produced an invalid or empty image")
                rgb.square().mean().backward()
                for name, p in params.items():
                    if name == "shN" and degree == 0:
                        continue
                    if (p.grad is None or not torch.isfinite(p.grad).all()
                            or (name in ("sh0", "shN", "opacities", "scales") and not p.grad.any())):
                        raise RuntimeError(f"{self.method} CUDA check failed for {name} at SH degree {degree}")
                for p in params.values():
                    p.grad = None
        finally:
            self.active_degree = 0
        print(f"{self.method} CUDA forward/backward passed at SH degrees 0 and 3.", flush=True)


class SHRenderer:
    """Evaluate dense real SH coefficients in the coordinate frame used at training."""

    def __init__(self, splats, coeffs, settings, device="cuda"):
        self.splats, self.coeffs = splats, coeffs
        self.settings, self.device = settings, device

    @torch.no_grad()
    def render_float(self, pose, K, width, height):
        """Return raw HWC RGB and HW alpha before conversion to video pixels."""
        c2w = torch.as_tensor(pose, dtype=torch.float32, device=self.device)[None]
        intrinsics = torch.as_tensor(K, dtype=torch.float32, device=self.device)[None]
        rgb, alpha, _ = render_sh(self.splats, self.coeffs, c2w, intrinsics, width, height, self.settings)
        return rgb[0].float(), alpha[0, :, :, 0].float()

    @torch.no_grad()
    def render(self, pose, K, width, height):
        rgb, _ = self.render_float(pose, K, width, height)
        return rgb.clamp(0, 1).mul(255).to(torch.uint8).cpu().numpy()


class SHCheckpointRenderer(SHRenderer):
    """Load an SH control checkpoint without a deferred shader or optimizer state."""

    @torch.no_grad()
    def __init__(self, path: Path, method, update, device="cuda"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.settings = checkpoint.get("sh_control", {})
        gut = method == "3dgut"
        if (method not in METHODS or self.settings.get("method") != method
                or self.settings.get("with_ut") != gut or self.settings.get("with_eval3d") != gut
                or checkpoint["step"] + 1 != update):
            raise ValueError(f"Expected a {method} checkpoint from update {update}: {path}")
        self.device = device
        raw = checkpoint["splats"]
        self.splats = {k: raw[k].to(device) for k in ("means", "quats", "scales", "opacities")}
        self.coeffs = torch.cat([raw[k].to(device) for k in ("sh0", "shN")], dim=1)
        if tuple(self.coeffs.shape) != (len(self.splats["means"]), (DEGREE + 1) ** 2, 3):
            raise ValueError(f"Invalid SH coefficient layout in {path}")
