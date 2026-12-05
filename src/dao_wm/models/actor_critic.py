"""Residual ballistic policy, EMA shadow wrapper, imagined value critic, and PPO policy."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Normal

from dao_wm.envs.fr3_kinodynamics import (
    apply_context_ablation_mask,
    normalize_goal_features,
    normalize_state_features,
)


def _build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
) -> nn.Sequential:
    """Construct a LayerNorm + SiLU multilayer perceptron with small output initialization.

    Args:
        in_dim: Input feature dimension.
        hidden_dims: Sequence of hidden layer widths.
        out_dim: Output projection dimension.

    Returns:
        Configured nn.Sequential module.
    """
    layers: list[nn.Module] = []
    prev = in_dim
    for width in hidden_dims:
        layers.append(nn.Linear(prev, int(width)))
        layers.append(nn.LayerNorm(int(width)))
        layers.append(nn.SiLU())
        prev = int(width)
    head = nn.Linear(prev, out_dim)
    nn.init.uniform_(head.weight, -3e-3, 3e-3)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


class ResidualBallisticActor(nn.Module):
    """Deterministic differentiable policy mapping [s_t, g_target, xi, a_{t-1}] to [-1, 1]^8."""

    def __init__(
        self,
        state_dim: int = 29,
        goal_dim: int = 3,
        context_dim: int = 3,
        action_dim: int = 8,
        hidden_dims: Sequence[int] = (1024, 512, 256),
        use_context: bool = True,
        use_heft_history: bool = True,
    ) -> None:
        """Initialize the residual ballistic actor MLP.

        Args:
            state_dim: Physical state vector dimension (default 29).
            goal_dim: Target pose specification dimension (3 or 6).
            context_dim: Physical context vector dimension (3 or 8).
            action_dim: Normalized action output dimension (default 8).
            hidden_dims: Hidden layer widths (default 1024-512-256).
            use_context: If False, zero out context input for context-blind ablations.
            use_heft_history: If False, zero out mass channel for heft-blind ablations.
        """
        super().__init__()
        self.state_dim = int(state_dim)
        self.goal_dim = int(goal_dim)
        self.context_dim = int(context_dim)
        self.action_dim = int(action_dim)
        self.use_context = bool(use_context)
        self.use_heft_history = bool(use_heft_history)

        in_dim = self.state_dim + self.goal_dim + self.context_dim + self.action_dim
        self.net = _build_mlp(in_dim, hidden_dims, self.action_dim)
        if self.action_dim >= 8:
            last_layer = self.net[-1]
            if isinstance(last_layer, nn.Linear) and last_layer.bias is not None:
                with torch.no_grad():
                    last_layer.bias[7] = -0.85

    def forward_logits(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Compute unbounded pre-tanh action logits u_t in R^8.

        Args:
            state: Current state s_t, shape (..., 29).
            goal: Spatial target g_target in meters, shape (..., D_goal).
            context: Physical context vector xi, shape (..., D_ctx).
            prev_action: Previous normalized action a_{t-1}, shape (..., 8).

        Returns:
            Unbounded pre-tanh logits u_t, shape (..., 8).
        """
        ctx = apply_context_ablation_mask(
            context, use_context=self.use_context, use_heft_history=self.use_heft_history
        )
        s_feat = normalize_state_features(state)
        g_feat = normalize_goal_features(goal)
        inp = torch.cat([s_feat, g_feat, ctx, prev_action], dim=-1)
        return self.net(inp)

    def forward(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Compute normalized bounded policy action a_t = tanh(u_t) in [-1, 1]^8.

        Args:
            state: Current state s_t, shape (..., 29).
            goal: Spatial target g_target in meters, shape (..., D_goal).
            context: Physical context vector xi, shape (..., D_ctx).
            prev_action: Previous normalized action a_{t-1}, shape (..., 8).

        Returns:
            Normalized action tensor in [-1, 1], shape (..., 8).
        """
        return torch.tanh(self.forward_logits(state, goal, context, prev_action))


class PolicyWithEMA(nn.Module):
    """Container pairing an online trainable actor with EMA shadow deployment weights."""

    def __init__(self, actor: ResidualBallisticActor, tau_ema: float = 0.995) -> None:
        """Initialize online actor and frozen exponential moving average copy.

        Args:
            actor: Trainable ResidualBallisticActor module.
            tau_ema: Exponential smoothing decay factor in [0, 1) (default 0.995).
        """
        super().__init__()
        self.online = actor
        self.ema = copy.deepcopy(actor)
        for param in self.ema.parameters():
            param.requires_grad_(False)
        self.tau_ema = float(tau_ema)
        self.register_buffer("ema_step", torch.zeros((), dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def update_ema(self) -> None:
        """Update shadow EMA weights in-place with standard warmup decay."""
        self.ema_step.add_(1.0)
        eff_tau = torch.clamp((1.0 + self.ema_step) / (10.0 + self.ema_step), max=self.tau_ema)
        alpha = 1.0 - eff_tau
        for p_ema, p_online in zip(self.ema.parameters(), self.online.parameters(), strict=True):
            p_ema.add_(alpha.to(p_ema.dtype) * (p_online - p_ema))

    def act_eval(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Evaluate noise-free EMA deployment policy action in [-1, 1]^8.

        Args:
            state: Current state s_t, shape (..., 29).
            goal: Spatial target g_target, shape (..., D_goal).
            context: Physical context vector xi, shape (..., D_ctx).
            prev_action: Previous action a_{t-1}, shape (..., 8).

        Returns:
            Normalized action tensor in [-1, 1], shape (..., 8).
        """
        return self.ema(state, goal, context, prev_action)


class ImaginedValueCritic(nn.Module):
    """Scalar value critic V(s_t, g_target, xi) bootstrapping beyond rollout horizon H."""

    def __init__(
        self,
        state_dim: int = 29,
        goal_dim: int = 3,
        context_dim: int = 3,
        hidden_dims: Sequence[int] = (512, 256, 128),
        use_context: bool = True,
        use_heft_history: bool = True,
    ) -> None:
        """Initialize the 3-layer LayerNorm-SiLU value network.

        Args:
            state_dim: Physical state vector dimension (default 29).
            goal_dim: Target pose specification dimension (3 or 6).
            context_dim: Physical context vector dimension (3 or 8).
            hidden_dims: Hidden layer widths (default 512-256-128).
            use_context: If False, zero out context input.
            use_heft_history: If False, zero out mass context channel.
        """
        super().__init__()
        self.use_context = bool(use_context)
        self.use_heft_history = bool(use_heft_history)
        in_dim = int(state_dim) + int(goal_dim) + int(context_dim)
        self.net = _build_mlp(in_dim, hidden_dims, 1)

    def forward(self, state: Tensor, goal: Tensor, context: Tensor) -> Tensor:
        """Predict scalar value return V(s_t, g_target, xi).

        Args:
            state: State tensor, shape (..., 29).
            goal: Spatial target tensor, shape (..., D_goal).
            context: Physical context tensor, shape (..., D_ctx).

        Returns:
            Predicted scalar state value, shape (...,).
        """
        ctx = apply_context_ablation_mask(
            context, use_context=self.use_context, use_heft_history=self.use_heft_history
        )
        s_feat = normalize_state_features(state)
        g_feat = normalize_goal_features(goal)
        inp = torch.cat([s_feat, g_feat, ctx], dim=-1)
        return self.net(inp).squeeze(-1)


class GaussianPPOActorCritic(nn.Module):
    """Compute- and parameter-matched stochastic Gaussian actor-critic for clipped PPO."""

    def __init__(
        self,
        state_dim: int = 29,
        goal_dim: int = 3,
        context_dim: int = 3,
        action_dim: int = 8,
        actor_dims: Sequence[int] = (1024, 512, 256),
        critic_dims: Sequence[int] = (512, 256, 128),
        init_log_std: float = -0.5,
    ) -> None:
        """Initialize matched stochastic actor and scalar value critic.

        Args:
            state_dim: Physical state vector dimension (default 29).
            goal_dim: Spatial target dimension (3 or 6).
            context_dim: Physical context dimension (3 or 8).
            action_dim: Continuous action dimension (default 8).
            actor_dims: Actor hidden widths (default 1024-512-256).
            critic_dims: Critic hidden widths (default 512-256-128).
            init_log_std: Initial diagonal Gaussian log standard deviation.
        """
        super().__init__()
        self.actor_mean = ResidualBallisticActor(
            state_dim=state_dim,
            goal_dim=goal_dim,
            context_dim=context_dim,
            action_dim=action_dim,
            hidden_dims=actor_dims,
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))
        self.critic = ImaginedValueCritic(
            state_dim=state_dim,
            goal_dim=goal_dim,
            context_dim=context_dim,
            hidden_dims=critic_dims,
        )

    def get_dist_and_value(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> tuple[Normal, Tensor]:
        """Compute diagonal Normal distribution in action space and state value estimate.

        Args:
            state: Current state tensor, shape (..., 29).
            goal: Spatial target tensor, shape (..., D_goal).
            context: Physical context tensor, shape (..., D_ctx).
            prev_action: Previous action tensor, shape (..., 8).

        Returns:
            Tuple of (Normal distribution over R^8, value tensor of shape (...,)).
        """
        mean = self.actor_mean(state, goal, context, prev_action)
        std = torch.exp(torch.clamp(self.log_std, min=-4.0, max=1.0))
        dist = Normal(mean, std.expand_as(mean))
        val = self.critic(state, goal, context)
        return dist, val

    @torch.no_grad()
    def act_deterministic(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Return bounded deterministic mean action in [-1, 1]^8 for evaluation.

        Args:
            state: Current state tensor, shape (..., 29).
            goal: Spatial target tensor, shape (..., D_goal).
            context: Physical context tensor, shape (..., D_ctx).
            prev_action: Previous action tensor, shape (..., 8).

        Returns:
            Clamped mean action tensor in [-1, 1], shape (..., 8).
        """
        return torch.clamp(self.actor_mean(state, goal, context, prev_action), -1.0, 1.0)
