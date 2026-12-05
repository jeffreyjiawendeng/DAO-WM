"""Differentiable H-step imagined rollout, smooth crossing loss, and cotangent clipping."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from dao_wm.envs.fr3_kinodynamics import FR3_DQ_MAX
from dao_wm.models.actor_critic import ImaginedValueCritic, ResidualBallisticActor
from dao_wm.models.world_model import DifferentiableWorldModel


def clip_cotangent_to_batch_median(
    grad: Tensor,
    kappa: float = 3.0,
    eps: float = 1e-8,
) -> Tensor:
    """Clip per-sample cotangent L2 norm to kappa times the batch median cotangent norm.

    Sanitizes non-finite outlier spikes before computing the median across batch dimension 0,
    preventing contact-release Jacobian spikes from destabilizing earlier rollout steps.

    Args:
        grad: Incoming backward cotangent tensor, shape (B, ...).
        kappa: Multiplicative ceiling relative to batch median norm (default 3.0; inf disables).
        eps: Positive floor preventing division by zero.

    Returns:
        Norm-clipped cotangent tensor matching `grad` shape and dtype.
    """
    if not math.isfinite(kappa) or kappa <= 0.0:
        return grad

    batch_size = grad.shape[0]
    if batch_size <= 1:
        return torch.nan_to_num(grad, nan=0.0, posinf=1e3, neginf=-1e3)

    flat = grad.reshape(batch_size, -1)
    finite_sample_mask = torch.all(torch.isfinite(flat), dim=-1)
    safe_flat = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
    norms = torch.linalg.vector_norm(safe_flat, ord=2, dim=-1)

    # Compute batch median strictly from finite samples when available; fallback to safe norms.
    fallback_med = torch.median(norms)
    valid_norms = torch.where(finite_sample_mask, norms, fallback_med)
    median_norm = torch.median(valid_norms)
    max_norm = kappa * median_norm

    raw_clean = torch.nan_to_num(flat, nan=0.0, posinf=1e4, neginf=-1e4)
    raw_norms = torch.linalg.vector_norm(raw_clean, ord=2, dim=-1, keepdim=True)
    scale = torch.clamp(max_norm / torch.clamp(raw_norms, min=eps), max=1.0)
    clipped = raw_clean * scale
    return clipped.reshape_as(grad)


class _BatchMedianCotangentClipFn(torch.autograd.Function):
    """Identity forward pass with batch-median cotangent norm clipping on backward."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: Tensor,
        kappa: float,
        norm_out: Tensor | None,
    ) -> Tensor:
        ctx.kappa = float(kappa)
        ctx.norm_out = norm_out
        return x

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: Tensor,
    ) -> tuple[Tensor, None, None]:
        if ctx.norm_out is not None and grad_output.shape[0] > 0:
            flat_g = torch.nan_to_num(
                grad_output.detach().reshape(grad_output.shape[0], -1),
                nan=0.0,
                posinf=1e4,
                neginf=-1e4,
            )
            med = torch.median(torch.linalg.vector_norm(flat_g, ord=2, dim=-1))
            ctx.norm_out.copy_(torch.maximum(ctx.norm_out, med))

        clipped_grad = clip_cotangent_to_batch_median(grad_output, kappa=ctx.kappa)
        return clipped_grad, None, None


def with_cotangent_clip(
    x: Tensor,
    kappa: float = 3.0,
    norm_tracker: Tensor | None = None,
) -> Tensor:
    """Attach batch-median backward cotangent norm clipping to tensor `x`.

    Args:
        x: Forward activation/action/state tensor, shape (B, ...).
        kappa: Multiplier on batch median cotangent norm (set float('inf') to disable).
        norm_tracker: Optional 0-D tensor updated with peak pre-clip median norm.

    Returns:
        Tensor identical to `x` in forward pass with clipped backward cotangent.
    """
    return _BatchMedianCotangentClipFn.apply(x, kappa, norm_tracker)


@dataclass
class BPTTConfig:
    """Hyperparameters governing imagined rollouts, smooth crossing loss, and TD(lambda)."""

    horizon: int = 32
    crossing_softmax_beta: float = 25.0
    huber_delta: float = 0.05
    vel_limit_margin: float = 0.95
    vel_reg_weight: float = 0.02
    action_smooth_weight: float = 0.005
    orientation_loss_weight: float = 0.0
    discount_gamma: float = 0.99
    td_lambda: float = 0.95
    critic_bootstrap_weight: float = 0.10
    cotangent_clip_kappa: float = 3.0


def compute_td_lambda_targets(
    rewards: Tensor,
    values: Tensor,
    bootstrap_value: Tensor,
    gamma: float = 0.99,
    td_lambda: float = 0.95,
) -> Tensor:
    """Compute H-step TD(lambda) value targets backward over imagined rollouts.

    Args:
        rewards: Imagined per-step scalar rewards, shape (B, H).
        values: Critic value predictions V(s_t) for t = 1..H, shape (B, H).
        bootstrap_value: Terminal value prediction V(s_H), shape (B,).
        gamma: Discount factor in (0, 1].
        td_lambda: Exponential trace mixing coefficient in [0, 1].

    Returns:
        Detached TD(lambda) target returns, shape (B, H).
    """
    horizon = rewards.shape[1]
    returns = torch.zeros_like(rewards)
    next_return = bootstrap_value
    for t in range(horizon - 1, -1, -1):
        next_val = bootstrap_value if t == horizon - 1 else values[:, t + 1]
        bootstrap_mix = (1.0 - td_lambda) * next_val + td_lambda * next_return
        next_return = rewards[:, t] + gamma * bootstrap_mix
        returns[:, t] = next_return
    return returns.detach()


def compute_imagined_bptt_losses(
    world_model: DifferentiableWorldModel,
    actor: ResidualBallisticActor,
    critic: ImaginedValueCritic,
    init_state: Tensor,
    goal: Tensor,
    context: Tensor,
    init_prev_action: Tensor,
    cfg: BPTTConfig,
    pre_clip_norm_buffer: Tensor | None = None,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Unroll H imagined steps and compute differentiable actor loss and TD(lambda) critic loss.

    Args:
        world_model: Differentiable dynamics model (weights frozen wrt actor loss).
        actor: Policy network mapping (state, goal, context, prev_action) -> action.
        critic: Value critic network mapping (state, goal, context) -> scalar return.
        init_state: Starting state batch s_0, shape (B, 29).
        goal: Target pose specification g_target, shape (B, D_goal).
        context: Physical context vector xi, shape (B, D_ctx).
        init_prev_action: Initial previous action a_{-1}, shape (B, 8).
        cfg: BPTTConfig instance specifying horizon, weights, and clipping threshold.
        pre_clip_norm_buffer: Optional 0-D tensor receiving peak pre-clip median action norm.

    Returns:
        Tuple of (actor_loss, critic_loss, metrics_dict).
    """
    if pre_clip_norm_buffer is not None:
        pre_clip_norm_buffer.zero_()

    cur_state = init_state
    prev_act = init_prev_action

    states_seq: list[Tensor] = []
    actions_seq: list[Tensor] = []
    action_diffs: list[Tensor] = []

    for _ in range(cfg.horizon):
        act = actor(cur_state, goal, context, prev_act)
        act_clipped = with_cotangent_clip(
            act, kappa=cfg.cotangent_clip_kappa, norm_tracker=pre_clip_norm_buffer
        )
        next_state = world_model(cur_state, act_clipped, context)
        next_state = with_cotangent_clip(next_state, kappa=cfg.cotangent_clip_kappa)

        states_seq.append(next_state)
        actions_seq.append(act_clipped)
        action_diffs.append(act_clipped - prev_act)

        cur_state = next_state
        prev_act = act_clipped

    # Stacked trajectory shapes: pred_states (B, H, 29), pred_diffs (B, H, 8).
    pred_states = torch.stack(states_seq, dim=1)
    pred_diffs = torch.stack(action_diffs, dim=1)

    obj_pos = pred_states[:, :, 16:19]
    obj_quat = pred_states[:, :, 19:23]
    obj_vel = pred_states[:, :, 23:26]
    arm_dq = pred_states[:, :, 7:14]

    # Differentiable post-horizon ballistic flight continuation (28 steps = 0.56 s at 50 Hz)
    # so long-range throws and shorter imagination horizons reach the target plane cleanly.
    p_bal = obj_pos[:, -1]
    v_bal = obj_vel[:, -1]
    grav_vec = torch.cat(
        [torch.zeros_like(v_bal[:, :2]), torch.full_like(v_bal[:, 2:3], -9.81)], dim=-1
    )
    bal_pos_seq: list[Tensor] = []
    bal_vel_seq: list[Tensor] = []
    for _ in range(28):
        spd = torch.sqrt(torch.sum(v_bal * v_bal, dim=-1, keepdim=True) + 1e-6)
        v_bal = v_bal + 0.02 * (grav_vec - 0.012 * spd * v_bal)
        p_bal = p_bal + 0.02 * v_bal
        bal_pos_seq.append(p_bal)
        bal_vel_seq.append(v_bal)

    full_pos = torch.cat([obj_pos, torch.stack(bal_pos_seq, dim=1)], dim=1)
    full_vel = torch.cat([obj_vel, torch.stack(bal_vel_seq, dim=1)], dim=1)

    target_xyz = goal[:, :3]
    if goal.shape[-1] >= 6:
        plane_normal = goal[:, 3:6]
    else:
        plane_normal = torch.cat(
            [torch.zeros_like(target_xyz[:, :2]), torch.ones_like(target_xyz[:, 2:3])],
            dim=-1,
        )

    # Gate crossing attention onto post-release forward flight & downward plane entry.
    r_xy = torch.sqrt(full_pos[:, :, 0] ** 2 + full_pos[:, :, 1] ** 2 + 1e-6)
    flight_gate = torch.sigmoid(8.0 * (r_xy - 0.72))
    is_horiz_plane = (torch.abs(plane_normal[:, 2:3]) > 0.5).to(full_pos.dtype)
    down_gate = is_horiz_plane * torch.sigmoid(-2.5 * full_vel[:, :, 2]) + (1.0 - is_horiz_plane)

    plane_dist = torch.abs(
        torch.sum((full_pos - target_xyz.unsqueeze(1)) * plane_normal.unsqueeze(1), dim=-1)
    )
    attn_logits = -cfg.crossing_softmax_beta * plane_dist + 5.0 * torch.log(
        flight_gate * down_gate + 1e-3
    )
    attn_weights = torch.softmax(attn_logits, dim=1)
    soft_crossing_pos = torch.sum(attn_weights.unsqueeze(-1) * full_pos, dim=1)

    # Global softmin closest-approach term provides strong gradient even prior to first hoop reach.
    post_swing_pos = full_pos[:, max(1, cfg.horizon // 2) :, :]
    dist_3d = torch.sqrt(torch.sum((post_swing_pos - target_xyz.unsqueeze(1)) ** 2, dim=-1) + 1e-6)
    closest_weights = torch.softmax(-10.0 * dist_3d, dim=1)
    soft_closest_pos = torch.sum(closest_weights.unsqueeze(-1) * post_swing_pos, dim=1)

    crossing_huber = F.huber_loss(
        soft_crossing_pos, target_xyz, reduction="none", delta=cfg.huber_delta
    ).sum(dim=-1)
    closest_huber = F.huber_loss(
        soft_closest_pos, target_xyz, reduction="none", delta=cfg.huber_delta
    ).sum(dim=-1)
    target_loss_per_sample = 0.70 * crossing_huber + 0.30 * closest_huber

    # Optional smooth disc planar alignment loss 1 - (n_disc . e_z)^2 weighted over WM horizon.
    wm_attn = torch.softmax(-cfg.crossing_softmax_beta * plane_dist[:, : cfg.horizon], dim=1)
    qx, qy = obj_quat[:, :, 1], obj_quat[:, :, 2]
    nz_world = 1.0 - 2.0 * (qx * qx + qy * qy)
    orient_step_err = 1.0 - nz_world * nz_world
    orient_loss_per_sample = cfg.orientation_loss_weight * torch.sum(
        wm_attn * orient_step_err, dim=1
    )

    dq_max = torch.cat(
        [
            torch.full_like(arm_dq[..., :4], FR3_DQ_MAX[0]),
            torch.full_like(arm_dq[..., 4:7], FR3_DQ_MAX[4]),
        ],
        dim=-1,
    )
    vel_excess = torch.relu(torch.abs(arm_dq) - cfg.vel_limit_margin * dq_max)
    vel_reg_step = cfg.vel_reg_weight * torch.sum(vel_excess * vel_excess, dim=-1)
    smooth_reg_step = cfg.action_smooth_weight * torch.sum(pred_diffs * pred_diffs, dim=-1)
    reg_loss_per_sample = torch.mean(vel_reg_step + smooth_reg_step, dim=1)

    # Evaluate critic bootstrap on terminal imagined state without updating critic weights.
    terminal_state = pred_states[:, -1]
    with torch.no_grad():
        pass
    # Keep gradient wrt terminal_state while freezing critic parameters via functional detach trick:
    # We evaluate critic normally; caller zeros critic grads before critic_loss.backward().
    terminal_val = critic(terminal_state, goal, context)
    discount_H = cfg.discount_gamma**cfg.horizon

    actor_loss = torch.mean(
        target_loss_per_sample
        + orient_loss_per_sample
        + reg_loss_per_sample
        - cfg.critic_bootstrap_weight * discount_H * terminal_val
    )

    # Compute detached step rewards and train critic via TD(lambda) regression.
    detached_states = pred_states.detach()
    step_dist_huber = F.huber_loss(
        detached_states[:, :, 16:19],
        target_xyz.unsqueeze(1).expand_as(detached_states[:, :, 16:19]),
        reduction="none",
        delta=cfg.huber_delta,
    ).sum(dim=-1)
    imagined_rewards = -(step_dist_huber + (vel_reg_step + smooth_reg_step).detach())

    flat_B, flat_H, flat_D = detached_states.shape
    goal_rep = goal.unsqueeze(1).expand(flat_B, flat_H, goal.shape[-1])
    ctx_rep = context.unsqueeze(1).expand(flat_B, flat_H, context.shape[-1])
    pred_values = critic(detached_states, goal_rep, ctx_rep)

    with torch.no_grad():
        td_targets = compute_td_lambda_targets(
            rewards=imagined_rewards,
            values=pred_values.detach(),
            bootstrap_value=pred_values[:, -1].detach(),
            gamma=cfg.discount_gamma,
            td_lambda=cfg.td_lambda,
        )
    critic_loss = F.mse_loss(pred_values, td_targets)

    imagined_err_cm = (
        torch.mean(torch.linalg.vector_norm(soft_crossing_pos.detach() - target_xyz, dim=-1))
        * 100.0
    )
    metrics = {
        "actor_loss": actor_loss.detach(),
        "critic_loss": critic_loss.detach(),
        "imagined_err_cm": imagined_err_cm,
    }
    return actor_loss, critic_loss, metrics
