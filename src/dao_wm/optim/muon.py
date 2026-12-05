"""Newton-Schulz orthogonalized momentum (Muon) paired with AdamW for 1D/head parameters."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(grad_2d: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Compute approximate orthogonal polar factor of a 2D matrix via quintic Newton-Schulz.

    Uses quintic iteration coefficients (3.4445, -4.7750, 2.0315) to drive singular values
    toward unity without eigendecomposition or SVD.

    Args:
        grad_2d: Momentum-accumulated 2D gradient matrix, shape (M, N).
        steps: Number of Newton-Schulz polynomial iterations (default 5).
        eps: Numerical floor for initial Frobenius norm scaling.

    Returns:
        Orthogonalized update matrix matching `grad_2d` shape (M, N) and dtype.
    """
    if grad_2d.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(grad_2d.shape)}")

    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.bfloat16 if grad_2d.is_cuda else torch.float32
    x = grad_2d.to(compute_dtype)

    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    frob_norm = torch.linalg.matrix_norm(x, ord="fro", keepdim=True)
    x = x / (frob_norm + eps)

    for _ in range(steps):
        gram = x @ x.T
        gram_poly = b * gram + c * (gram @ gram)
        x = a * x + gram_poly @ x

    if transposed:
        x = x.T
    return x.to(grad_2d.dtype)


class HybridMuonAdamW(Optimizer):
    """CUDA-graph-safe hybrid optimizer applying Muon to hidden 2D matrices and AdamW elsewhere."""

    def __init__(
        self,
        muon_params: Iterable[nn.Parameter],
        adamw_params: Iterable[nn.Parameter],
        muon_lr: float = 4e-4,
        muon_momentum: float = 0.95,
        newton_schulz_steps: int = 5,
        adamw_lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        use_muon: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        """Initialize parameter groups and persistent device scalar step buffers.

        Args:
            muon_params: Hidden 2D Linear weight matrices updated with Muon (when use_muon=True).
            adamw_params: Biases, LayerNorm weights, and input/output projection parameters.
            muon_lr: Base learning rate for Muon parameter group.
            muon_momentum: Nesterov momentum factor for Muon updates.
            newton_schulz_steps: Number of quintic Newton-Schulz iterations (default 5).
            adamw_lr: Base learning rate for AdamW parameter group.
            betas: First and second moment decay rates for AdamW.
            eps: Denominator stabilizer for AdamW.
            weight_decay: Decoupled weight decay coefficient.
            use_muon: If False, route all parameter groups through standard AdamW (for ablations).
            device: Target device for persistent scalar step/LR tensors.
        """
        muon_list = [p for p in muon_params if p.requires_grad]
        adamw_list = [p for p in adamw_params if p.requires_grad]
        param_groups = [
            {
                "params": muon_list,
                "kind": "muon" if use_muon else "adamw",
                "lr": float(muon_lr if use_muon else adamw_lr),
                "momentum": float(muon_momentum),
                "ns_steps": int(newton_schulz_steps),
                "betas": betas,
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            },
            {
                "params": adamw_list,
                "kind": "adamw",
                "lr": float(adamw_lr),
                "betas": betas,
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            },
        ]
        super().__init__(param_groups, defaults={})
        dev = torch.device(device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu")
        self.lr_multiplier = torch.ones((), device=dev, dtype=torch.float32)

    @torch.no_grad()
    def set_lr_multiplier(self, multiplier: float) -> None:
        """Update the device-resident learning rate scale factor without invalidating CUDA graphs.

        Args:
            multiplier: Multiplicative learning-rate scalar (e.g. 4.0 decaying to 1.0).
        """
        self.lr_multiplier.fill_(float(multiplier))

    @torch.no_grad()
    def step(self, closure: None = None) -> None:  # type: ignore[override]
        """Execute one in-place optimization step across Muon and AdamW parameter groups.

        Args:
            closure: Unused optional closure kept for PyTorch Optimizer API compatibility.
        """
        _ = closure
        for group in self.param_groups:
            kind = group["kind"]
            base_lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if kind == "muon":
                mom = float(group["momentum"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf: Tensor = state["momentum_buffer"]
                    buf.lerp_(g, 1.0 - mom)
                    g_nesterov = g.lerp(buf, mom)
                    g_frob = torch.linalg.matrix_norm(g_nesterov, ord="fro", keepdim=True)
                    trust_gate = torch.tanh(g_frob / 1e-4).to(p.dtype)
                    ortho = zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps)
                    aspect_scale = max(1.0, p.shape[0] / max(1, p.shape[1])) ** 0.5
                    eff_lr = self.lr_multiplier.to(p.device, p.dtype) * base_lr * trust_gate
                    if wd > 0.0:
                        p.mul_(1.0 - self.lr_multiplier.to(p.device, p.dtype) * base_lr * wd)
                    p.add_(ortho * (-eff_lr * aspect_scale))
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = torch.zeros((), device=p.device, dtype=torch.float32)
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    step_t: Tensor = state["step"]
                    exp_avg: Tensor = state["exp_avg"]
                    exp_avg_sq: Tensor = state["exp_avg_sq"]

                    step_t.add_(1.0)
                    eff_lr = self.lr_multiplier.to(p.device, p.dtype) * base_lr
                    if wd > 0.0:
                        p.mul_(1.0 - eff_lr * wd)

                    exp_avg.lerp_(g, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - (beta1**step_t).to(p.dtype)
                    bc2 = 1.0 - (beta2**step_t).to(p.dtype)
                    step_size = eff_lr / bc1
                    denom = (exp_avg_sq / bc2).sqrt().add_(eps)
                    p.sub_(step_size * (exp_avg / denom))


def build_hybrid_optimizer(
    modules: Iterable[nn.Module] | nn.Module,
    use_muon: bool = True,
    muon_lr: float = 4e-4,
    muon_momentum: float = 0.95,
    newton_schulz_steps: int = 5,
    adamw_lr: float = 3e-4,
    weight_decay: float = 1e-4,
    device: torch.device | str = "cpu",
) -> HybridMuonAdamW:
    """Partition module parameters into hidden 2D Muon matrices vs 1D/projection AdamW tensors.

    Args:
        modules: Single nn.Module or iterable of modules to optimize jointly.
        use_muon: Whether to enable Newton-Schulz orthogonalized updates on hidden 2D weights.
        muon_lr: Learning rate for hidden 2D weight matrices.
        muon_momentum: Momentum coefficient for Muon.
        newton_schulz_steps: Number of Newton-Schulz steps.
        adamw_lr: Learning rate for 1D and input/output head parameters.
        weight_decay: Decoupled weight decay coefficient.
        device: Device for persistent optimizer scalar buffers.

    Returns:
        Configured HybridMuonAdamW optimizer instance.
    """
    mod_list = [modules] if isinstance(modules, nn.Module) else list(modules)
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for mod in mod_list:
        for name, param in mod.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            is_io_head = any(
                tag in name for tag in ("in_proj", "out_proj", "net.0.", "log_std")
            ) or (param.ndim == 2 and min(param.shape) < 64)
            if param.ndim == 2 and not is_io_head:
                muon_params.append(param)
            else:
                adamw_params.append(param)

    return HybridMuonAdamW(
        muon_params=muon_params,
        adamw_params=adamw_params,
        muon_lr=muon_lr,
        muon_momentum=muon_momentum,
        newton_schulz_steps=newton_schulz_steps,
        adamw_lr=adamw_lr,
        weight_decay=weight_decay,
        use_muon=use_muon,
        device=device,
    )
