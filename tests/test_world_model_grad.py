"""Numerical float64 Jacobian and context-gradient verification for DifferentiableWorldModel."""

from __future__ import annotations

import torch

from dao_wm.models.world_model import DifferentiableWorldModel
from dao_wm.optim.muon import build_hybrid_optimizer
from dao_wm.utils.seeding import seed_everything


def test_world_model_multistep_analytic_vs_finite_diff_jacobian() -> None:
    """Verify d(s_hat_{t+H}) / d(a_0) matches central finite differences within rtol=1e-3."""
    gen = seed_everything(42)
    horizon = 8
    wm = DifferentiableWorldModel(
        state_dim=29,
        action_dim=8,
        context_dim=3,
        hidden_dim=64,
        num_blocks=3,
        semi_implicit=True,
    ).to(dtype=torch.float64)

    # Set non-tiny output weights so multi-step dynamics exhibit rich coupling.
    with torch.no_grad():
        wm.out_proj.weight.normal_(mean=0.0, std=0.05, generator=gen)

    s0 = torch.randn((1, 29), generator=gen, dtype=torch.float64)
    s0[:, 19:23] = torch.tensor([[1.0, 0.1, -0.05, 0.02]], dtype=torch.float64)
    s0[:, 19:23] /= torch.linalg.vector_norm(s0[:, 19:23], dim=-1, keepdim=True)

    actions = torch.randn((1, horizon, 8), generator=gen, dtype=torch.float64) * 0.4
    actions.requires_grad_(True)
    ctx = torch.randn((1, horizon, 3), generator=gen, dtype=torch.float64) * 0.2

    def _terminal_state_from_a0(a0_vec: torch.Tensor) -> torch.Tensor:
        act_seq = torch.cat([a0_vec.view(1, 1, 8), actions.detach()[:, 1:, :]], dim=1)
        rollout = wm.rollout_open_loop(s0, act_seq, ctx)
        return rollout[0, -1]

    a0 = actions[0, 0].detach().clone().requires_grad_(True)
    analytic_jac = torch.autograd.functional.jacobian(_terminal_state_from_a0, a0)

    eps = 1e-6
    num_jac = torch.zeros((29, 8), dtype=torch.float64)
    with torch.no_grad():
        for j in range(8):
            a_plus = a0.detach().clone()
            a_minus = a0.detach().clone()
            a_plus[j] += eps
            a_minus[j] -= eps
            f_plus = _terminal_state_from_a0(a_plus)
            f_minus = _terminal_state_from_a0(a_minus)
            num_jac[:, j] = (f_plus - f_minus) / (2.0 * eps)

    assert torch.all(torch.isfinite(analytic_jac))
    assert torch.allclose(analytic_jac, num_jac, rtol=1e-3, atol=1e-6)


def test_world_model_context_gradients_and_muon_step() -> None:
    """Verify gradients wrt physical context vector xi are finite and non-zero, and Muon updates."""
    gen = seed_everything(1024)
    wm = DifferentiableWorldModel(
        state_dim=29,
        action_dim=8,
        context_dim=8,
        hidden_dim=128,
        num_blocks=3,
    )
    with torch.no_grad():
        wm.out_proj.weight.normal_(mean=0.0, std=0.02, generator=gen)

    states = torch.randn((16, 8, 29), generator=gen)
    actions = torch.clamp(torch.randn((16, 8, 8), generator=gen), -1.0, 1.0)
    next_states = states + 0.05 * torch.randn((16, 8, 29), generator=gen)
    contexts = torch.randn((16, 8, 8), generator=gen, requires_grad=True)

    opt = build_hybrid_optimizer(wm, use_muon=True, muon_lr=4e-4, adamw_lr=3e-4)
    opt.zero_grad(set_to_none=True)

    total_loss, loss_1, loss_8 = wm.compute_multistep_loss(
        states=states,
        actions=actions,
        next_states=next_states,
        contexts=contexts,
    )
    total_loss.backward()

    assert contexts.grad is not None
    assert torch.all(torch.isfinite(contexts.grad))
    assert float(torch.linalg.vector_norm(contexts.grad).item()) > 1e-6
    assert torch.isfinite(loss_1) and torch.isfinite(loss_8)

    before_w = wm.blocks[0].fc1.weight.detach().clone()
    opt.step()
    after_w = wm.blocks[0].fc1.weight.detach()
    assert not torch.allclose(before_w, after_w)
