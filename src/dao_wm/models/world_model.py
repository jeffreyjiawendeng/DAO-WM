"""Semi-implicit residual MLP arm-object world model and multi-step rollout loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from dao_wm.envs.fr3_kinodynamics import (
    CONTROL_DT_SEC,
    apply_context_ablation_mask,
    get_cached_constant,
    normalize_state_features,
)

# Per-dimension squared-error weights balancing heterogeneous SI scales in world-model training.
WM_STATE_LOSS_WEIGHTS: tuple[float, ...] = (
    4.0,
    4.0,
    4.0,
    4.0,
    4.0,
    4.0,
    4.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    120.0,
    1.0,
    30.0,
    30.0,
    30.0,
    6.0,
    6.0,
    6.0,
    6.0,
    4.0,
    4.0,
    4.0,
    0.08,
    0.08,
    0.05,
)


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
        context_dim: int = 2,
        hidden_dim: int = 1024,
        num_blocks: int = 3,
        control_dt: float = CONTROL_DT_SEC,
        semi_implicit: bool = True,
        use_grasp_gate: bool = True,
        use_context: bool = True,
        use_heft_history: bool = True,
    ) -> None:
        """Construct the differentiable arm-object transition model.

        Args:
            state_dim: Physical state vector dimension (default 29).
            action_dim: Normalized control action dimension (default 8).
            context_dim: Active physical context vector dimension (default 2).
            hidden_dim: Width of each residual MLP block (default 1024).
            num_blocks: Number of stacked Linear-LayerNorm-SiLU residual blocks (default 3).
            control_dt: Control integration step size in seconds (default 0.02 s).
            semi_implicit: If True, integrate predicted velocities into positions;
                if False, predict next state directly without Euler integration.
            use_grasp_gate: If True, blend coupled trunk and action-invariant flight head via
                smooth grasp gate gamma_t; if False, fix gamma_t = 1 everywhere.
            use_context: If False, mask context inputs to zero for context-ablation runs.
            use_heft_history: If False, mask mass context channel to zero for mass-ablation runs.
        """
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.context_dim = int(context_dim)
        self.hidden_dim = int(hidden_dim)
        self.control_dt = float(control_dt)
        self.semi_implicit = bool(semi_implicit)
        self.use_grasp_gate = bool(use_grasp_gate)
        self.use_context = bool(use_context)
        self.use_heft_history = bool(use_heft_history)

        in_dim = self.state_dim + self.action_dim + self.context_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResidualMLPBlock(self.hidden_dim) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(self.hidden_dim, self.state_dim)

        # Free-flight aerodynamic residual head conditioned strictly on object state & context
        # so post-release arm motion cannot exert spurious forces on mid-air projectiles.
        flight_in_dim = 10 + self.context_dim
        self.flight_net = nn.Sequential(
            nn.Linear(flight_in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 6),
        )

        # Initialize output heads near physical identity / gravitational free-fall prior.
        nn.init.uniform_(self.out_proj.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.out_proj.bias)
        flight_head = self.flight_net[-1]
        if isinstance(flight_head, nn.Linear):
            nn.init.uniform_(flight_head.weight, -1e-3, 1e-3)
            nn.init.zeros_(flight_head.bias)
            with torch.no_grad():
                flight_head.bias[2] = -9.81 * self.control_dt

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
        ctx = apply_context_ablation_mask(
            context, use_context=self.use_context, use_heft_history=self.use_heft_history
        )
        s_norm = normalize_state_features(state)
        x = torch.cat([s_norm, action, ctx], dim=-1)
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
        next_q = q + dt * next_dq + 0.1 * delta[..., 0:7]

        # Smoothly bounded gripper aperture: resists crushing solid payload while opening cleanly.
        g_target = 0.04 * (torch.clamp(action[..., 7:8], -1.0, 1.0) + 1.0)
        g_open_step = 0.50 * F.softplus(g_target - g_pos, beta=40.0) - 0.15 * F.softplus(
            g_pos - g_target - 0.055, beta=40.0
        )
        raw_next_g = g_pos + g_open_step + 0.02 * delta[..., 14:15]
        next_g_pos = F.softplus(raw_next_g, beta=100.0) - F.softplus(raw_next_g - 0.082, beta=100.0)
        next_g_vel = (next_g_pos - g_pos) / dt + 0.1 * g_vel + 0.1 * delta[..., 15:16]

        # Smooth contact-coupling gate: ~1 while grasped inside arm reach, -> 0 in free flight.
        if self.use_grasp_gate:
            shoulder_pos = get_cached_constant(
                "fr3_shoulder_pos", (0.0, 0.0, 0.333), state.device, state.dtype
            )
            d_shoulder = torch.sqrt(
                torch.sum((p_obj - shoulder_pos) ** 2, dim=-1, keepdim=True) + 1e-6
            )
            grasp_gate = (
                torch.sigmoid(280.0 * (0.0745 - g_pos))
                * torch.sigmoid(3.5 * (0.25 - action[..., 7:8]))
                * torch.sigmoid(15.0 * (0.94 - d_shoulder))
            )
        else:
            grasp_gate = torch.ones_like(g_pos)

        flight_inp = torch.cat([r_obj, v_obj * 0.20, ang_vel_obj * 0.05, ctx], dim=-1)
        flight_delta = self.flight_net(flight_inp)

        delta_v_obj = grasp_gate * delta[..., 23:26] + (1.0 - grasp_gate) * flight_delta[..., 0:3]
        delta_w_obj = grasp_gate * delta[..., 26:29] + (1.0 - grasp_gate) * flight_delta[..., 3:6]

        next_v_obj = v_obj + delta_v_obj
        next_ang_vel_obj = ang_vel_obj + delta_w_obj
        next_p_obj = p_obj + dt * next_v_obj + grasp_gate * (0.1 * delta[..., 16:19])

        quat_integrated = integrate_quaternion_rate(r_obj, next_ang_vel_obj, dt)
        next_r_obj = smooth_normalize_quaternion(
            quat_integrated + grasp_gate * (0.1 * delta[..., 19:23])
        )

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

    def step_free_flight_object(
        self,
        p_obj: Tensor,
        r_obj: Tensor,
        v_obj: Tensor,
        ang_vel_obj: Tensor,
        context: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Advance projectile 6-DoF state by 1 step using the action-invariant flight head h_omega.

        Evaluates `h_omega(r_obj, 0.2 * v_obj, 0.05 * ang_vel_obj, xi)` with `gamma_t = 0`
        and smooth floor-impact velocity damping.

        Args:
            p_obj: Projectile 3D position in meters, shape (..., 3).
            r_obj: Projectile unit quaternion (w, x, y, z), shape (..., 4).
            v_obj: Projectile 3D linear velocity in m/s, shape (..., 3).
            ang_vel_obj: Projectile 3D angular velocity in rad/s, shape (..., 3).
            context: Physical context vector xi, shape (..., D_ctx).

        Returns:
            Tuple of `(next_p_obj, next_r_obj, next_v_obj, next_ang_vel_obj)` in SI units.
        """
        ctx = apply_context_ablation_mask(
            context, use_context=self.use_context, use_heft_history=self.use_heft_history
        )
        above_floor = torch.sigmoid(35.0 * (p_obj[..., 2:3] - 0.04))
        flight_inp = torch.cat([r_obj, v_obj * 0.20, ang_vel_obj * 0.05, ctx], dim=-1)
        flight_delta = self.flight_net(flight_inp)

        next_v_obj = above_floor * (v_obj + flight_delta[..., 0:3])
        next_ang_vel_obj = above_floor * (ang_vel_obj + flight_delta[..., 3:6])
        next_p_obj = p_obj + self.control_dt * next_v_obj
        next_r_obj = smooth_normalize_quaternion(
            integrate_quaternion_rate(r_obj, next_ang_vel_obj, self.control_dt)
        )
        return next_p_obj, next_r_obj, next_v_obj, next_ang_vel_obj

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

        diff_sq = (pred_seq - next_states) ** 2
        if diff_sq.shape[-1] == 29:
            w_s = get_cached_constant(
                "wm_state_loss_weights", WM_STATE_LOSS_WEIGHTS, states.device, states.dtype
            )
            weighted_state_err = torch.sum(diff_sq * w_s, dim=-1)
            # Downweight post-impact floor bounces so capacity focuses on swing & flight.
            in_air_w = torch.where(next_states[..., 18] > 0.08, 1.0, 0.15)
        else:
            weighted_state_err = torch.sum(diff_sq, dim=-1)
            in_air_w = torch.ones_like(weighted_state_err)

        raw_state_sq_err = torch.sum(diff_sq, dim=-1)
        vel_sq_err = torch.sum((pred_seq[..., 23:26] - next_states[..., 23:26]) ** 2, dim=-1)
        step_err = in_air_w * (weighted_state_err + vel_loss_weight * vel_sq_err)

        exponents = torch.arange(horizon, device=states.device, dtype=states.dtype)
        discounts = (decay_lambda**exponents).unsqueeze(0)

        denom_per_step = torch.clamp(torch.sum(mask, dim=0), min=1.0)
        mean_step_losses = torch.sum(step_err * mask, dim=0) / denom_per_step

        # Report physically interpretable object+joint MSE in telemetry (excluding floor spin).
        core_sq_err = (
            torch.sum(diff_sq[..., :26], dim=-1) if diff_sq.shape[-1] >= 26 else raw_state_sq_err
        )
        total_loss = torch.mean(discounts.squeeze(0) * mean_step_losses)
        loss_1step = torch.sum(core_sq_err[:, 0] * mask[:, 0]) / denom_per_step[0]
        loss_kstep = torch.mean(torch.sum(core_sq_err * mask, dim=0) / denom_per_step)
        return total_loss, loss_1step.detach(), loss_kstep.detach()
