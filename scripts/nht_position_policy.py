"""Optional center schedules for a fresh, single-GPU NHT training run."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PositionPolicy:
    """Control the center optimizer and the independent MCMC position updates.

    The caller configures the peak means_lr on the trainer before creating its
    optimizers. The means optimizer already incorporates scene and batch scale.
    All externally reported update counts are one-based. The trainer passes its
    zero-based loop variable to the methods below.
    """

    mode: str
    freeze_steps: int = 7000
    ramp_steps: int = 2000

    def __post_init__(self):
        if self.mode not in {"fixed", "warmup"}:
            raise ValueError("position policy must be fixed or warmup")
        if self.freeze_steps < 0 or self.ramp_steps < 1:
            raise ValueError("freeze_steps must be nonnegative and ramp_steps positive")

    def learning_rate(self, step, max_steps, base_lr):
        """LR for this optimizer update, prior to the final color-only phase."""
        update = step + 1
        if self.mode == "fixed" or update <= self.freeze_steps:
            return 0.0
        # Scene normalization can leave the optimizer's peak LR as a NumPy scalar.
        base_lr = float(base_lr)
        ramp_end = self.freeze_steps + self.ramp_steps
        if ramp_end >= max_steps:
            raise ValueError("warmup ramp must finish before the end of the full schedule")
        if update <= ramp_end:
            return base_lr * (update - self.freeze_steps) / self.ramp_steps
        decay_progress = (update - ramp_end) / (max_steps - ramp_end)
        return base_lr * 0.01 ** decay_progress

    def before_step(self, runner, step):
        """Called before rendering, so Adam receives no center grad while frozen."""
        cfg = runner.cfg
        group = runner.optimizers["means"].param_groups[0]
        # PyTorch's scheduler stores the initial LR when Runner.train starts.
        # It remains the peak even when MCMC replaces the parameter tensor.
        lr = self.learning_rate(step, cfg.max_steps, group["initial_lr"])
        if (0 < cfg.color_refine_steps < cfg.max_steps
                and step >= cfg.max_steps - cfg.color_refine_steps):
            lr = 0.0
        group["lr"] = lr
        means = runner.splats["means"]
        if means.requires_grad != (lr > 0):
            means.requires_grad_(lr > 0)
            if lr == 0.0:
                means.grad = None
        return lr

    def allow_mcmc(self, step):
        """A frozen center set must skip relocation, population growth and noise."""
        return self.mode == "warmup" and step >= self.freeze_steps

    def mcmc_step(self, step):
        """Start the upstream MCMC refinement clock at release from warmup."""
        return step - self.freeze_steps

    def metadata(self, runner):
        group = runner.optimizers["means"].param_groups[0]
        return {
            "mode": self.mode,
            "freeze_updates": runner.cfg.max_steps if self.mode == "fixed" else self.freeze_steps,
            "ramp_updates": 0 if self.mode == "fixed" else self.ramp_steps,
            "peak_center_lr": (0.0 if self.mode == "fixed"
                               else float(group.get("initial_lr", group["lr"]))),
            "post_ramp_final_factor": 0.01 if self.mode == "warmup" else None,
            "color_refine_updates": runner.cfg.color_refine_steps,
            "mcmc_clock_origin": self.freeze_steps if self.mode == "warmup" else None,
        }
