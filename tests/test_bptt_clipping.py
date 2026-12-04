"""Unit tests for batch-median cotangent norm clipping under 10^4x contact-release spikes."""

from __future__ import annotations

import torch

from dao_wm.baselines.ppo_trainer import PPOConfig, PPOTrainer
from dao_wm.envs.mjwarp_env import EnvConfig, MJWarpBallisticEnv
from dao_wm.models.actor_critic import (
    GaussianPPOActorCritic,
    ImaginedValueCritic,
    ResidualBallisticActor,
)
from dao_wm.models.world_model import DifferentiableWorldModel
from dao_wm.optim.bptt import (
    BPTTConfig,
    clip_cotangent_to_batch_median,
    compute_imagined_bptt_losses,
    with_cotangent_clip,
)
from dao_wm.utils.seeding import seed_everything


class _StiffSpikeTransition(torch.autograd.Function):
    """Synthetic transition injecting a 10^4x Jacobian spike on sample 0 at step t=15."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        state: torch.Tensor,
        action: torch.Tensor,
        is_spike_step: bool,
    ) -> torch.Tensor:
        ctx.is_spike_step = is_spike_step
        return 0.98 * state + torch.nn.functional.pad(
            action, (0, state.shape[-1] - action.shape[-1])
        )

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        grad_state = 0.98 * grad_out.clone()
        grad_act = grad_out[:, :8].clone()
        if ctx.is_spike_step:
            grad_state[0] = grad_state[0] * 1e4
            grad_act[0] = grad_act[0] * 1e4
        return grad_state, grad_act, None


def test_bptt_spike_at_step_15_clipped_to_batch_median() -> None:
    """Inject 10^4x Jacobian spike at t=15 across B=64 rollouts and verify bounded gradients."""
    gen = seed_everything(2026)
    batch_size = 64
    horizon = 32
    kappa = 3.0

    s_cur = torch.randn((batch_size, 29), generator=gen)
    actions = [
        (torch.randn((batch_size, 8), generator=gen) * 0.2).requires_grad_(True)
        for _ in range(horizon)
    ]

    for t in range(horizon):
        act_c = with_cotangent_clip(actions[t], kappa=kappa)
        s_next = _StiffSpikeTransition.apply(s_cur, act_c, t == 15)
        s_cur = with_cotangent_clip(s_next, kappa=kappa)

    loss = torch.sum(s_cur * s_cur)
    loss.backward()

    for t in range(16):
        g = actions[t].grad
        assert g is not None
        assert torch.all(torch.isfinite(g)), f"Non-finite action gradient at step t={t}"
        sample_norms = torch.linalg.vector_norm(g, ord=2, dim=-1)
        med = torch.median(sample_norms)
        # Every sample norm (including sample 0) must stay bounded near kappa * batch_median.
        assert float(sample_norms.max().item()) <= float((kappa * med).item()) * 1.05 + 1e-6


def test_direct_clip_cotangent_sanitizes_inf_and_nan() -> None:
    """Verify clip_cotangent_to_batch_median removes NaN/Inf outliers without corrupting batch."""
    gen = seed_everything(99)
    raw_grad = torch.randn((64, 8), generator=gen)
    clean_norms = torch.linalg.vector_norm(raw_grad[2:], ord=2, dim=-1)
    expected_med = float(torch.median(clean_norms).item())

    raw_grad[0, 0] = float("nan")
    raw_grad[1, :] = 1e6

    clipped = clip_cotangent_to_batch_median(raw_grad, kappa=3.0)
    assert torch.all(torch.isfinite(clipped))
    max_norm = float(torch.linalg.vector_norm(clipped, ord=2, dim=-1).max().item())
    assert max_norm <= 3.0 * expected_med * 1.15 + 1e-5


def test_end_to_end_imagined_bptt_and_ppo_cpu_step() -> None:
    """Verify imagined BPTT losses and PPO trainer execute cleanly on CPU."""
    gen = seed_everything(123)
    wm = DifferentiableWorldModel(hidden_dim=128, num_blocks=2)
    actor = ResidualBallisticActor(hidden_dims=(128, 64))
    critic = ImaginedValueCritic(hidden_dims=(64, 32))

    s0 = torch.randn((16, 29), generator=gen)
    s0[:, 19:23] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    goal = torch.randn((16, 3), generator=gen)
    ctx = torch.randn((16, 3), generator=gen)
    prev_a = torch.zeros((16, 8))
    norm_buf = torch.zeros(())

    actor_loss, critic_loss, metrics = compute_imagined_bptt_losses(
        world_model=wm,
        actor=actor,
        critic=critic,
        init_state=s0,
        goal=goal,
        context=ctx,
        init_prev_action=prev_a,
        cfg=BPTTConfig(horizon=8, cotangent_clip_kappa=3.0),
        pre_clip_norm_buffer=norm_buf,
    )
    actor_loss.backward()
    critic.zero_grad(set_to_none=True)
    critic_loss.backward()

    assert torch.isfinite(actor_loss) and torch.isfinite(critic_loss)
    assert torch.isfinite(metrics["imagined_err_cm"])

    env = MJWarpBallisticEnv(EnvConfig(num_envs=4, episode_steps=16, device="cpu", seed=7))
    ppo_policy = GaussianPPOActorCritic(actor_dims=(64, 64), critic_dims=(64, 32))
    trainer = PPOTrainer(
        env=env,
        policy=ppo_policy,
        cfg=PPOConfig(horizon=8, num_minibatches=2, update_epochs=2, total_iterations=10),
    )
    stats = trainer.train_iteration()
    assert stats["env_steps"] == 32.0
    assert stats["grad_norm_pre_clip"] >= 0.0
