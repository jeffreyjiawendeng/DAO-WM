"""Semi-implicit residual MLP arm-object world model and multi-step rollout loss."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from dao_wm.envs.fr3_kinodynamics import CONTROL_DT_SEC


def smooth_normalize_quaternion(quat: Tensor, eps: float = 1e-8) -> Tensor:
    """Smoothly normalize (w, x, y, z) quaternions without piecewise branch discontinuities.

    Args:
        quat: Unnormalized quaternion tensor (w, x, y, z), shape (..., 4), dimensionless.
        eps: Positive regularization scalar preventing division by zero.

    Returns:
        Smoothly unit-normalized quaternion tensor, shape (..., 4).
    """
    sq_norm = torch.sum(quat * quat, dim=-1, keepdim=True)
    inv_norm = torch.rsqrt(sq_norm + eps * eps)
    return quat * inv_norm


def integrate_quaternion_rate(quat: Tensor, ang_vel: Tensor, dt: float) -> Tensor:
    """Integrate body/world angular velocity into quaternion increment 0.5 * dt * q_dot.

    Args:
        quat: Current quaternion (w, x, y, z), shape (..., 4), dimensionless.
        ang_vel: Angular velocity vector (wx, wy, wz) in rad/s, shape (..., 3).
        dt: Integration timestep in seconds.

    Returns:
        First-order unnormalized quaternion update, shape (..., 4).
    """
    qw, qx, qy, qz = quat.unbind(dim=-1)
    wx, wy, wz = ang_vel.unbind(dim=-1)

    dqw = -0.5 * (qx * wx + qy * wy + qz * wz)
    dqx = 0.5 * (qw * wx + qy * wz - qz * wy)
    dqy = 0.5 * (qw * wy - qx * wz + qz * wx)
    dqz = 0.5 * (qw * wz + qx * wy - qy * wx)

    q_dot = torch.stack([dqw, dqx, dqy, dqz], dim=-1)
    return quat + dt * q_dot


class ResidualMLPBlock(nn.Module):
    """Pre-activated residual MLP block with Linear, LayerNorm, and SiLU nonlinearity."""

    def __init__(self, hidden_dim: int) -> None:
        """Initialize residual projection layers.

        Args:
            hidden_dim: Feature width of the residual stream.
        """
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        """Apply residual transformation x + SiLU(LayerNorm(Linear(x))).

        Args:
            x: Latent activation tensor, shape (..., hidden_dim).

        Returns:
            Updated latent tensor, shape (..., hidden_dim).
        """
        return x + self.act(self.ln1(self.fc1(x)))


class DifferentiableWorldModel(nn.Module):
    """Joint arm-object residual MLP surrogate supporting semi-implicit integration."""

    def __init__(
        self,
        state_dim: int = 29,
        action_dim: int = 8,
        context_dim: int = 3,
        hidden_dim: int = 1024,
        num_blocks: int = 3,
        control_dt: float = CONTROL_DT_SEC,
        semi_implicit: bool = True,
        use_context: bool = True,
    ) -> None:
        """Construct the differentiable arm-object transition model.

        Args:
            state_dim: Physical state vector dimension (default 29).
            action_dim: Normalized control action dimension (default 8).
            context_dim: Physical context latent dimension (default 3 or 8).
            hidden_dim: Width of each residual MLP block (default 1024).
            num_blocks: Number of stacked Linear-LayerNorm-SiLU residual blocks (default 3).
            control_dt: Control integration step size in seconds (default 0.02 s).
            semi_implicit: If True, integrate predicted velocities into positions;
                if False, predict next state directly without Euler integration.
            use_context: If False, mask context inputs to zero for context-ablation runs.
        """
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.context_dim = int(context_dim)
        self.hidden_dim = int(hidden_dim)
        self.control_dt = float(control_dt)
        self.semi_implicit = bool(semi_implicit)
        self.use_context = bool(use_context)

        in_dim = self.state_dim + self.action_dim + self.context_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResidualMLPBlock(self.hidden_dim) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(self.hidden_dim, self.state_dim)

        # Initialize output head with small weights so initial transitions stay near identity.
        nn.init.uniform_(self.out_proj.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, state: Tensor, action: Tensor, context: Tensor) -> Tensor:
        """Predict one-step physical state transition s_{t+1} from (s_t, a_t, xi).

        Args:
            state: Current state tensor, shape (..., 29):
                [0:7]   arm joint positions (rad)
                [7:14]  arm joint velocities (rad/s)
                [14:16] gripper aperture (m) and aperture rate (m/s)
                [16:19] projectile Cartesian position (m)
                [19:23] projectile unit quaternion (w, x, y, z)
                [23:26] projectile linear velocity (m/s)
                [26:29] projectile angular velocity (rad/s)
            action: Normalized action tensor in [-1, 1], shape (..., 8).
            context: Normalized physical context vector, shape (..., D_ctx).

        Returns:
            Predicted next physical state tensor s_hat_{t+1}, shape (..., 29).
        """
        ctx = context if self.use_context else torch.zeros_like(context)
        x = torch.cat([state, action, ctx], dim=-1)
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        delta = self.out_proj(h)

        if not self.semi_implicit:
            direct_quat = smooth_normalize_quaternion(delta[..., 19:23])
            return torch.cat([delta[..., :19], direct_quat, delta[..., 23:29]], dim=-1)

        dt = self.control_dt
        q = state[..., 0:7]
        dq = state[..., 7:14]
        g_pos = state[..., 14:15]
        g_vel = state[..., 15:16]
        p_obj = state[..., 16:19]
        r_obj = state[..., 19:23]
        v_obj = state[..., 23:26]
        ang_vel_obj = state[..., 26:29]

        next_dq = dq + delta[..., 7:14]
        next_g_vel = g_vel + delta[..., 15:16]
        next_v_obj = v_obj + delta[..., 23:26]
        next_ang_vel_obj = ang_vel_obj + delta[..., 26:29]

        next_q = q + dt * next_dq + 0.1 * delta[..., 0:7]
        next_g_pos = g_pos + dt * next_g_vel + 0.1 * delta[..., 14:15]
        next_p_obj = p_obj + dt * next_v_obj + 0.1 * delta[..., 16:19]

        quat_integrated = integrate_quaternion_rate(r_obj, next_ang_vel_obj, dt)
        next_r_obj = smooth_normalize_quaternion(quat_integrated + 0.1 * delta[..., 19:23])

        return torch.cat(
            [
                next_q,
                next_dq,
                next_g_pos,
                next_g_vel,
                next_p_obj,
                next_r_obj,
                next_v_obj,
                next_ang_vel_obj,
            ],
            dim=-1,
        )

    def rollout_open_loop(
        self,
        init_state: Tensor,
        actions: Tensor,
        contexts: Tensor,
    ) -> Tensor:
        """Autoregressively unroll world-model predictions across K control steps.

        Args:
            init_state: Starting physical state s_t, shape (B, 29).
            actions: Action sequence a_{t:t+K-1}, shape (B, K, 8).
            contexts: Context sequence xi_{t:t+K-1}, shape (B, K, D_ctx) or (B, D_ctx).

        Returns:
            Predicted state trajectory s_hat_{t+1:t+K}, shape (B, K, 29).
        """
        horizon = actions.shape[1]
        cur_state = init_state
        preds: list[Tensor] = []
        for k in range(horizon):
            ctx_k = contexts[:, k] if contexts.ndim == 3 else contexts
            cur_state = self.forward(cur_state, actions[:, k], ctx_k)
            preds.append(cur_state)
        return torch.stack(preds, dim=1)

    def compute_multistep_loss(
        self,
        states: Tensor,
        actions: Tensor,
        next_states: Tensor,
        contexts: Tensor,
        valid_mask: Tensor | None = None,
        decay_lambda: float = 0.95,
        vel_loss_weight: float = 2.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate K-step discounted autoregressive state and object-velocity MSE loss.

        Args:
            states: Window states, shape (B, K, 29); states[:, 0] initializes rollout.
            actions: Window actions, shape (B, K, 8).
            next_states: Ground-truth target next states, shape (B, K, 29).
            contexts: Window physical contexts, shape (B, K, D_ctx).
            valid_mask: Episode continuity mask in {0, 1}, shape (B, K).
            decay_lambda: Exponential horizon discount factor in (0, 1] (default 0.95).
            vel_loss_weight: Extra weighting factor on projectile linear velocity error.

        Returns:
            Tuple of scalar tensors (total_loss, loss_1step, loss_kstep_unweighted).
        """
        horizon = actions.shape[1]
        pred_seq = self.rollout_open_loop(states[:, 0], actions, contexts)

        if valid_mask is None:
            mask = torch.ones((states.shape[0], horizon), device=states.device, dtype=states.dtype)
        else:
            mask = valid_mask.to(device=states.device, dtype=states.dtype)

        state_sq_err = torch.sum((pred_seq - next_states) ** 2, dim=-1)
        vel_sq_err = torch.sum((pred_seq[..., 23:26] - next_states[..., 23:26]) ** 2, dim=-1)
        step_err = state_sq_err + vel_loss_weight * vel_sq_err

        exponents = torch.arange(horizon, device=states.device, dtype=states.dtype)
        discounts = (decay_lambda**exponents).unsqueeze(0)

        denom_per_step = torch.clamp(torch.sum(mask, dim=0), min=1.0)
        mean_step_losses = torch.sum(step_err * mask, dim=0) / denom_per_step

        total_loss = torch.mean(discounts.squeeze(0) * mean_step_losses)
        loss_1step = torch.sum(state_sq_err[:, 0] * mask[:, 0]) / denom_per_step[0]
        loss_kstep = torch.mean(torch.sum(state_sq_err * mask, dim=0) / denom_per_step)
        return total_loss, loss_1step.detach(), loss_kstep.detach()
