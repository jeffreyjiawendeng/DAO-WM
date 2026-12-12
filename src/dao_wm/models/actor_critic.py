"""Residual ballistic policy, EMA shadow wrapper, imagined value critic, and PPO policy."""

from __future__ import annotations

import copy
import math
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
        context_dim: int = 2,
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
        context_dim: int = 2,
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


class RunningMeanStd(nn.Module):
    """Empirical Welford running mean and variance normalizer stored in persistent buffers."""

    def __init__(self, shape: int, eps: float = 1e-4) -> None:
        """Initialize running mean, variance, and sample count buffers.

        Args:
            shape: Feature vector dimension D.
            eps: Initial sample count stabilizer preventing division by zero.
        """
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        """Update running first and second moments from a batch of observations.

        Args:
            x: Feature batch tensor, shape (..., D).
        """
        flat = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
        if flat.shape[0] == 0:
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta * delta) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-6))
        self.count.fill_(float(tot_count.item()))

    def normalize(self, x: Tensor, clip_range: float = 10.0) -> Tensor:
        """Standardize input features using running mean and variance.

        Args:
            x: Raw input feature tensor, shape (..., D).
            clip_range: Symmetric magnitude ceiling on standardized features.

        Returns:
            Normalized feature tensor matching `x` shape and dtype.
        """
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = torch.sqrt(self.var.to(device=x.device, dtype=x.dtype) + 1e-8)
        return torch.clamp((x - mean) / std, -clip_range, clip_range)


class GaussianPPOActorCritic(nn.Module):
    """Compute-matched stochastic Gaussian actor and separate value critic for clipped PPO."""

    def __init__(
        self,
        state_dim: int = 29,
        goal_dim: int = 3,
        context_dim: int = 2,
        action_dim: int = 8,
        actor_dims: Sequence[int] = (1024, 512, 256),
        critic_dims: Sequence[int] = (1024, 512, 256),
        init_log_std: float = -0.5,
        use_obs_norm: bool = False,
    ) -> None:
        """Initialize matched stochastic actor, separate critic, and optional empirical obs norm.

        Args:
            state_dim: Physical state vector dimension (default 29, SI units).
            goal_dim: Spatial target dimension (3 or 6, meters and unit normal).
            context_dim: Active physical context dimension (default 2, dimensionless).
            action_dim: Continuous action dimension (default 8, normalized [-1, 1]).
            actor_dims: Actor hidden widths (default 1024-512-256).
            critic_dims: Separate critic hidden widths (default 1024-512-256).
            init_log_std: Initial state-independent diagonal Gaussian log standard deviation.
            use_obs_norm: If True, apply running empirical observation normalization on top
                of canonical state/goal feature scaling.
        """
        super().__init__()
        self.state_dim = int(state_dim)
        self.goal_dim = int(goal_dim)
        self.context_dim = int(context_dim)
        self.action_dim = int(action_dim)
        self.use_obs_norm = bool(use_obs_norm)
        self.use_actor_obs_norm = bool(use_obs_norm)

        total_in_dim = self.state_dim + self.goal_dim + self.context_dim + self.action_dim
        self.obs_rms = RunningMeanStd(total_in_dim)

        self.actor_mean = ResidualBallisticActor(
            state_dim=state_dim,
            goal_dim=goal_dim,
            context_dim=context_dim,
            action_dim=action_dim,
            hidden_dims=actor_dims,
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))
        self.critic_net = _build_mlp(total_in_dim, critic_dims, 1)

    def apply_orthogonal_init(self) -> None:
        """Apply standard orthogonal initialization for cold-start PPO training."""
        actor_linears = [m for m in self.actor_mean.net if isinstance(m, nn.Linear)]
        for lin in actor_linears[:-1]:
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)
        if actor_linears:
            head = actor_linears[-1]
            nn.init.orthogonal_(head.weight, gain=0.01)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
                if self.action_dim >= 8:
                    with torch.no_grad():
                        head.bias[7] = -0.85

        critic_linears = [m for m in self.critic_net if isinstance(m, nn.Linear)]
        for lin in critic_linears[:-1]:
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)
        if critic_linears:
            v_head = critic_linears[-1]
            nn.init.orthogonal_(v_head.weight, gain=1.0)
            if v_head.bias is not None:
                nn.init.zeros_(v_head.bias)

    @torch.no_grad()
    def load_warmstart_actor(self, actor_state_dict: dict[str, Tensor]) -> None:
        """Load warm-started `ResidualBallisticActor` weights while deferring actor obs norm.

        Keeps `use_actor_obs_norm = False` during initial frozen-actor critic calibration so
        warm-started actions match the BC checkpoint identically until `obs_rms` is calibrated.

        Args:
            actor_state_dict: State dictionary from a trained `ResidualBallisticActor`.
        """
        self.actor_mean.load_state_dict(actor_state_dict)
        if self.use_obs_norm:
            self.use_actor_obs_norm = False

    @torch.no_grad()
    def enable_actor_obs_norm_preserving_outputs(self) -> None:
        """Fold calibrated `obs_rms` affine transform into `actor_mean.net[0]` seamlessly."""
        if not self.use_obs_norm or self.use_actor_obs_norm:
            return
        first_layer = self.actor_mean.net[0]
        if isinstance(first_layer, nn.Linear):
            w_dev = first_layer.weight.device
            w_dt = first_layer.weight.dtype
            mean = self.obs_rms.mean.to(device=w_dev, dtype=w_dt)
            std = torch.sqrt(self.obs_rms.var.to(device=w_dev, dtype=w_dt) + 1e-8)
            w_orig = first_layer.weight.data.clone()
            first_layer.weight.data.copy_(w_orig * std.unsqueeze(0))
            if first_layer.bias is not None:
                first_layer.bias.data.add_(w_orig @ mean)
        self.use_actor_obs_norm = True

    def _assemble_raw_features(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Assemble canonically scaled `(s_t, g, xi, a_{t-1})` feature vector."""
        s_feat = normalize_state_features(state)
        g_feat = normalize_goal_features(goal)
        return torch.cat([s_feat, g_feat, context, prev_action], dim=-1)

    @torch.no_grad()
    def update_obs_norm(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> None:
        """Update running empirical observation statistics from collected rollout tensors.

        Args:
            state: Rollout state batch in SI units, shape (..., 29).
            goal: Rollout goal batch in meters, shape (..., D_goal).
            context: Rollout physical context batch, shape (..., D_ctx).
            prev_action: Rollout previous action batch, shape (..., 8).
        """
        if not self.use_obs_norm:
            return
        feat = self._assemble_raw_features(state, goal, context, prev_action)
        self.obs_rms.update(feat)

    def forward_actor_mean(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Evaluate bounded deterministic mean action in [-1, 1]^8.

        Args:
            state: Current state tensor in SI units, shape (..., 29).
            goal: Spatial target tensor in meters, shape (..., D_goal).
            context: Physical context tensor, shape (..., D_ctx).
            prev_action: Previous normalized action tensor, shape (..., 8).

        Returns:
            Mean action tensor in [-1, 1], shape (..., 8).
        """
        feat = self._assemble_raw_features(state, goal, context, prev_action)
        if self.use_obs_norm and self.use_actor_obs_norm:
            feat = self.obs_rms.normalize(feat)
        return torch.tanh(self.actor_mean.net(feat))

    def forward_value(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Evaluate scalar value estimate V(s_t, g, xi, a_{t-1}).

        Args:
            state: Current state tensor in SI units, shape (..., 29).
            goal: Spatial target tensor in meters, shape (..., D_goal).
            context: Physical context tensor, shape (..., D_ctx).
            prev_action: Previous normalized action tensor, shape (..., 8).

        Returns:
            Scalar state value tensor, shape (...,).
        """
        feat = self._assemble_raw_features(state, goal, context, prev_action)
        if self.use_obs_norm:
            feat = self.obs_rms.normalize(feat)
        return self.critic_net(feat).squeeze(-1)

    def get_dist_and_value(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> tuple[Normal, Tensor]:
        """Compute diagonal Normal distribution in action space and state value estimate.

        Args:
            state: Current state tensor in SI units, shape (..., 29).
            goal: Spatial target tensor in meters, shape (..., D_goal).
            context: Physical context tensor, shape (..., D_ctx).
            prev_action: Previous action tensor, shape (..., 8).

        Returns:
            Tuple of (Normal distribution over R^8, value tensor of shape (...,)).
        """
        mean = self.forward_actor_mean(state, goal, context, prev_action)
        std = torch.exp(torch.clamp(self.log_std, min=-4.0, max=1.0))
        dist = Normal(mean, std.expand_as(mean))
        val = self.forward_value(state, goal, context, prev_action)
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
            state: Current state tensor in SI units, shape (..., 29).
            goal: Spatial target tensor in meters, shape (..., D_goal).
            context: Physical context tensor, shape (..., D_ctx).
            prev_action: Previous action tensor, shape (..., 8).

        Returns:
            Clamped mean action tensor in [-1, 1], shape (..., 8).
        """
        return torch.clamp(self.forward_actor_mean(state, goal, context, prev_action), -1.0, 1.0)
