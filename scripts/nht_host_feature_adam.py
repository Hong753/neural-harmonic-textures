"""Chunked dense Adam for a fixed population of NHT features on one GPU."""

import torch


class HostFeatureAdam(torch.optim.Optimizer):
    """Keep a CPU master and FP32 moments, with one bounded gradient staging buffer.

    The trainer retains its original device parameter for rendering, autograd
    and zero_grad. Only this optimizer may modify its values during training.
    """

    def __init__(self, group, *, chunk_rows=65536):
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be positive")
        if len(group["params"]) != 1:
            raise ValueError("HostFeatureAdam needs one feature parameter")
        param = group["params"][0]
        if (param.ndim != 2 or param.numel() == 0 or
                param.dtype != torch.float32 or not param.is_contiguous() or
                param.device.type not in {"cpu", "cuda"}):
            raise ValueError("features must be a nonempty contiguous FP32 matrix on CPU or CUDA")
        if any(group.get(key) for key in (
            "weight_decay", "amsgrad", "maximize", "differentiable",
            "capturable", "decoupled_weight_decay",
        )):
            raise ValueError("HostFeatureAdam supports standard dense Adam with zero weight decay")
        super().__init__([dict(group)], {})
        self.chunk_rows = chunk_rows
        self._master = None
        self._grad_buffer = None

    @classmethod
    def from_optimizer(cls, optimizer, *, chunk_rows=65536):
        if (type(optimizer) is not torch.optim.Adam or
                len(optimizer.param_groups) != 1 or optimizer.state):
            raise ValueError("install HostFeatureAdam on a fresh, single-group torch.optim.Adam")
        return cls(optimizer.param_groups[0], chunk_rows=chunk_rows)

    @torch.no_grad()
    def checkpoint_features(self):
        """Return an independent FP16 CPU snapshot for the trainer checkpoint."""
        if self._master is not None:
            return self._master.to(dtype=torch.float16)
        param = self.param_groups[0]["params"][0]
        snapshot = torch.empty(param.shape, device="cpu", dtype=torch.float16)
        for start in range(0, param.shape[0], self.chunk_rows):
            rows = slice(start, start + self.chunk_rows)
            snapshot[rows].copy_(param[rows])
        return snapshot

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict normally moves the moments to the parameter
        # device. Restore group metadata through PyTorch and keep moments on CPU.
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != 1 or len(saved_groups[0]["params"]) != 1:
            raise ValueError("expected one saved feature parameter")
        saved = state_dict["state"].get(saved_groups[0]["params"][0])
        param = self.param_groups[0]["params"][0]
        if saved and (saved["exp_avg"].shape != param.shape or
                      saved["exp_avg_sq"].shape != param.shape):
            raise ValueError("saved Adam moment shapes must match the feature matrix")
        super().load_state_dict({**state_dict, "state": {}})
        self._master = None
        if saved:
            self.state[param] = {
                key: saved[key].detach().to(device="cpu", dtype=torch.float32, copy=True)
                for key in ("step", "exp_avg", "exp_avg_sq")
            }

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        group = self.param_groups[0]
        param = group["params"][0]
        grad = param.grad
        if grad is None:
            return loss
        if grad.layout != torch.strided:
            raise ValueError("HostFeatureAdam requires a dense feature gradient")

        if self._master is None:
            self._master = param.detach().to(device="cpu", copy=True)
        if self._grad_buffer is None:
            self._grad_buffer = torch.empty(
                (min(self.chunk_rows, param.shape[0]), param.shape[1]),
                dtype=torch.float32, device="cpu", pin_memory=param.is_cuda,
            )
        state = self.state[param]
        if not state:
            state["step"] = torch.zeros((), device="cpu", dtype=torch.float32)
            state["exp_avg"] = torch.zeros_like(self._master)
            state["exp_avg_sq"] = torch.zeros_like(self._master)
        # This is the native update used by torch.optim.Adam(fused=True) in
        # PyTorch 2.9.1. All slices of one parameter share one bias-correction step.
        state["step"].add_(1)
        beta1, beta2 = group["betas"]
        for start in range(0, param.shape[0], self.chunk_rows):
            rows = slice(start, min(start + self.chunk_rows, param.shape[0]))
            weights = self._master[rows]
            staged_grad = self._grad_buffer[:weights.shape[0]]
            staged_grad.copy_(grad[rows])
            torch._fused_adam_(
                [weights], [staged_grad], [state["exp_avg"][rows]],
                [state["exp_avg_sq"][rows]], [], [state["step"]],
                lr=group["lr"], beta1=beta1, beta2=beta2, eps=group["eps"],
                weight_decay=0.0, amsgrad=False, maximize=False,
            )
            param[rows].copy_(weights)
        return loss
