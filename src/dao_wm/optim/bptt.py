"""Differentiable H-step imagined rollout, smooth crossing loss, and cotangent clipping."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from dao_wm.envs.fr3_kinodynamics import (
    FR3_DQ_MAX,
    apply_context_ablation_mask,
    get_cached_constant,
)
from dao_wm.models.actor_critic import ImaginedValueCritic, ResidualBallisticActor
from dao_wm.models.world_model import (
    DifferentiableWorldModel,
    integrate_quaternion_rate,
    smooth_normalize_quaternion,
)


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
    """Hyperparameters governing imagined rollouts, flight continuation, and TD(lambda)."""

    horizon: int = 32
    continuation_mode: str = "learned_free_flight"
    total_episode_steps: int = 60
    crossing_softmax_beta: float = 45.0
    huber_delta: float = 0.05
    vel_limit_margin: float = 0.92
    vel_reg_weight: float = 0.15
    action_smooth_weight: float = 0.005
    orientation_loss_weight: float = 0.0
    discount_gamma: float = 0.99
    td_lambda: float = 0.95
    critic_bootstrap_weight: float = 0.02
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

    # Stacked trajectory shapes: pred_states (B, H, 29), pred_acts/pred_diffs (B, H, 8).
    pred_states = torch.stack(states_seq, dim=1)
    pred_acts = torch.stack(actions_seq, dim=1)
    pred_diffs = torch.stack(action_diffs, dim=1)

    obj_pos = pred_states[:, :, 16:19]
    obj_quat = pred_states[:, :, 19:23]
    obj_vel = pred_states[:, :, 23:26]
    obj_ang_vel = pred_states[:, :, 26:29]
    arm_dq = pred_states[:, :, 7:14]

    target_xyz = goal[:, :3]
    if goal.shape[-1] >= 6:
        plane_normal = goal[:, 3:6]
    else:
        plane_normal = torch.cat(
            [torch.zeros_like(target_xyz[:, :2]), torch.ones_like(target_xyz[:, 2:3])],
            dim=-1,
        )
    is_horiz_plane = (torch.abs(plane_normal[:, 2:3]) > 0.5).to(obj_pos.dtype)
    is_disc_flight = (
        (1.0 - is_horiz_plane) if goal.shape[-1] >= 6 else torch.zeros_like(is_horiz_plane)
    )

    if cfg.continuation_mode not in ("learned_free_flight", "analytic_ode", "none"):
        raise ValueError(
            f"Unsupported continuation_mode {cfg.continuation_mode!r}; expected one of "
            "('learned_free_flight', 'analytic_ode', 'none')."
        )

    cont_steps = (
        0
        if cfg.continuation_mode == "none"
        else max(0, int(cfg.total_episode_steps) - int(cfg.horizon))
    )

    if cont_steps == 0:
        full_pos = obj_pos
        full_vel = obj_vel
        full_quat = obj_quat
        full_ang_vel = obj_ang_vel
    elif cfg.continuation_mode == "learned_free_flight":
        bal_pos_seq: list[Tensor] = []
        bal_vel_seq: list[Tensor] = []
        bal_quat_seq: list[Tensor] = []
        bal_ang_seq: list[Tensor] = []
        if world_model.semi_implicit and world_model.use_grasp_gate:
            p_bal = obj_pos[:, -1]
            q_bal = obj_quat[:, -1]
            v_bal = obj_vel[:, -1]
            w_bal = obj_ang_vel[:, -1]
            for _ in range(cont_steps):
                p_bal, q_bal, v_bal, w_bal = world_model.step_free_flight_object(
                    p_bal, q_bal, v_bal, w_bal, context
                )
                bal_pos_seq.append(p_bal)
                bal_vel_seq.append(v_bal)
                bal_quat_seq.append(q_bal)
                bal_ang_seq.append(w_bal)
        else:
            s_bal = pred_states[:, -1]
            hold_act = pred_acts[:, -1].detach()
            for _ in range(cont_steps):
                above_floor = torch.sigmoid(35.0 * (s_bal[:, 18:19] - 0.04))
                s_next = world_model(s_bal, hold_act, context)
                v_next = above_floor * s_next[:, 23:26]
                w_next = above_floor * s_next[:, 26:29]
                p_next = s_bal[:, 16:19] + above_floor * (s_next[:, 16:19] - s_bal[:, 16:19])
                s_bal = torch.cat(
                    [s_next[:, :16], p_next, s_next[:, 19:23], v_next, w_next], dim=-1
                )
                bal_pos_seq.append(p_next)
                bal_vel_seq.append(v_next)
                bal_quat_seq.append(s_next[:, 19:23])
                bal_ang_seq.append(w_next)

        full_pos = torch.cat([obj_pos, torch.stack(bal_pos_seq, dim=1)], dim=1)
        full_vel = torch.cat([obj_vel, torch.stack(bal_vel_seq, dim=1)], dim=1)
        full_quat = torch.cat([obj_quat, torch.stack(bal_quat_seq, dim=1)], dim=1)
        full_ang_vel = torch.cat([obj_ang_vel, torch.stack(bal_ang_seq, dim=1)], dim=1)
    else:
        # Analytic Equivalence-Principle ballistic ODE (0 free-fall offset, 1/(1+m_tilde) aero).
        p_bal = obj_pos[:, -1]
        v_bal = obj_vel[:, -1]
        q_bal = obj_quat[:, -1]
        w_bal = obj_ang_vel[:, -1]
        ctx_eff = apply_context_ablation_mask(
            context,
            use_context=world_model.use_context,
            use_heft_history=getattr(world_model, "use_heft_history", True),
        )
        mass_rel = ctx_eff[:, 0:1] if ctx_eff.shape[-1] >= 1 else torch.zeros_like(v_bal[:, :1])
        if ctx_eff.shape[-1] == 2:
            drag_rel = ctx_eff[:, 1:2]
        elif ctx_eff.shape[-1] >= 3:
            drag_rel = ctx_eff[:, 2:3]
        else:
            drag_rel = torch.zeros_like(v_bal[:, :1])

        inv_mass_ratio = 1.0 / torch.clamp(1.0 + mass_rel, min=0.25)
        drag_factor = torch.clamp(1.0 + drag_rel, min=0.0, max=3.0)
        has_plane_goal = 1.0 if goal.shape[-1] >= 6 else 0.0
        nom_m0 = (1.0 - has_plane_goal) * 0.15 + has_plane_goal * (
            0.17 * is_disc_flight + 0.25 * is_horiz_plane
        )
        bal_drag_c = (0.0041 / nom_m0) * drag_factor * inv_mass_ratio
        bal_lift_c = (0.088 / 0.17) * drag_factor * inv_mass_ratio * is_disc_flight
        grav_vec = torch.cat(
            [torch.zeros_like(v_bal[:, :2]), torch.full_like(v_bal[:, 2:3], -9.81)], dim=-1
        )

        bal_pos_seq = []
        bal_vel_seq = []
        bal_quat_seq = []
        bal_ang_seq = []
        for _ in range(cont_steps):
            above_floor = torch.sigmoid(35.0 * (p_bal[:, 2:3] - 0.04))
            spd_sq = torch.sum(v_bal * v_bal, dim=-1, keepdim=True) + 1e-6
            spd = torch.sqrt(spd_sq)
            v_h_raw = v_bal[:, 0:1] ** 2 + v_bal[:, 1:2] ** 2
            v_h_sq = torch.clamp(v_h_raw, max=25.0)
            nz_b = torch.abs(1.0 - 2.0 * (q_bal[:, 1:2] ** 2 + q_bal[:, 2:3] ** 2))
            lift_scale = bal_lift_c * nz_b * (v_h_sq / spd_sq)
            a_lift = lift_scale * torch.cat(
                [
                    -v_bal[:, 0:1] * v_bal[:, 2:3],
                    -v_bal[:, 1:2] * v_bal[:, 2:3],
                    v_h_raw,
                ],
                dim=-1,
            )
            v_next = v_bal + 0.02 * (grav_vec + a_lift - bal_drag_c * spd * v_bal)
            v_bal = above_floor * v_next
            p_bal = p_bal + 0.02 * v_bal
            w_xy_damped = w_bal[:, :2] * 0.88
            w_bal = above_floor * torch.cat([w_xy_damped, w_bal[:, 2:3]], dim=-1)
            q_bal = smooth_normalize_quaternion(integrate_quaternion_rate(q_bal, w_bal, 0.02))
            bal_pos_seq.append(p_bal)
            bal_vel_seq.append(v_bal)
            bal_quat_seq.append(q_bal)
            bal_ang_seq.append(w_bal)

        full_pos = torch.cat([obj_pos, torch.stack(bal_pos_seq, dim=1)], dim=1)
        full_vel = torch.cat([obj_vel, torch.stack(bal_vel_seq, dim=1)], dim=1)
        full_quat = torch.cat([obj_quat, torch.stack(bal_quat_seq, dim=1)], dim=1)
        full_ang_vel = torch.cat([obj_ang_vel, torch.stack(bal_ang_seq, dim=1)], dim=1)

    # Gate crossing attention strictly onto post-release aerial flight toward target radius.
    total_traj_len = full_pos.shape[1]
    post_idx = min(13, max(1, min(cfg.horizon, total_traj_len) // 2))
    aerial_pos = full_pos[:, post_idx:, :]
    aerial_vel = full_vel[:, post_idx:, :]

    is_walled_bin = (
        is_horiz_plane.squeeze(-1) if goal.shape[-1] >= 6 else torch.zeros_like(target_xyz[:, 0])
    )
    aim_xyz = target_xyz + torch.stack(
        [
            torch.zeros_like(is_walled_bin),
            torch.zeros_like(is_walled_bin),
            0.11 * is_walled_bin,
        ],
        dim=-1,
    )
    r_targ = torch.sqrt(aim_xyz[:, 0:1] ** 2 + aim_xyz[:, 1:2] ** 2 + 1e-6)
    r_xy = torch.sqrt(aerial_pos[:, :, 0] ** 2 + aerial_pos[:, :, 1] ** 2 + 1e-6)
    flight_gate = torch.sigmoid(8.0 * (r_xy - torch.clamp(0.70 * r_targ, min=0.85)))
    airborne_gate = is_horiz_plane + (1.0 - is_horiz_plane) * torch.sigmoid(
        20.0 * (aerial_pos[:, :, 2] - 0.14)
    )
    down_gate = (
        is_horiz_plane * torch.sigmoid(-2.5 * aerial_vel[:, :, 2])
        + (1.0 - is_horiz_plane) * airborne_gate
    )

    plane_dist = torch.abs(
        torch.sum((aerial_pos - aim_xyz.unsqueeze(1)) * plane_normal.unsqueeze(1), dim=-1)
    )
    attn_logits = -cfg.crossing_softmax_beta * plane_dist + 6.0 * torch.log(
        flight_gate * down_gate + 1e-6
    )
    attn_weights = torch.softmax(attn_logits, dim=1)
    soft_crossing_pos = torch.sum(attn_weights.unsqueeze(-1) * aerial_pos, dim=1)
    soft_crossing_vel = torch.sum(attn_weights.unsqueeze(-1) * aerial_vel, dim=1)

    # Global softmin closest-approach term provides strong gradient prior to first target reach.
    dist_3d = torch.sqrt(torch.sum((aerial_pos - aim_xyz.unsqueeze(1)) ** 2, dim=-1) + 1e-6)
    closest_weights = torch.softmax(-15.0 * dist_3d, dim=1)
    soft_closest_pos = torch.sum(closest_weights.unsqueeze(-1) * aerial_pos, dim=1)

    inv_delta = 1.0 / max(cfg.huber_delta, 1e-4)
    axis_w = torch.cat(
        [
            torch.ones_like(aim_xyz[:, :2]),
            1.0 + 1.5 * is_disc_flight,
        ],
        dim=-1,
    )
    crossing_huber = (
        F.huber_loss(soft_crossing_pos, aim_xyz, reduction="none", delta=cfg.huber_delta) * axis_w
    ).sum(dim=-1) * inv_delta
    closest_huber = (
        F.huber_loss(soft_closest_pos, aim_xyz, reduction="none", delta=cfg.huber_delta) * axis_w
    ).sum(dim=-1) * inv_delta
    bin_speed_excess = is_walled_bin * torch.relu(
        torch.linalg.vector_norm(soft_crossing_vel[:, :2], dim=-1) - 3.4
    )
    target_loss_per_sample = (
        0.75 * crossing_huber + 0.25 * closest_huber + 0.15 * bin_speed_excess**2
    )

    # Bounded planar alignment loss gated on reaching target neighborhood (prevents arm-freeze).
    aerial_quat = full_quat[:, post_idx:, :]
    qx, qy = aerial_quat[:, :, 1], aerial_quat[:, :, 2]
    nz_world = 1.0 - 2.0 * (qx * qx + qy * qy)
    orient_step_err = 1.0 - nz_world * nz_world
    cross_dist_det = torch.linalg.vector_norm(soft_crossing_pos.detach() - aim_xyz, dim=-1)
    near_target_gate = torch.sigmoid(4.0 * (0.65 - cross_dist_det))
    tumble_bounded = torch.tanh(
        0.05 * torch.mean(torch.sum(full_ang_vel[:, post_idx:, :2] ** 2, dim=-1), dim=1)
    )
    orient_loss_per_sample = (
        cfg.orientation_loss_weight
        * near_target_gate
        * (0.80 * torch.sum(attn_weights * orient_step_err, dim=1) + 0.20 * tumble_bounded)
    )

    dq_max = get_cached_constant("fr3_dq_max", FR3_DQ_MAX, arm_dq.device, arm_dq.dtype)
    vel_excess = torch.relu(torch.abs(arm_dq) - cfg.vel_limit_margin * dq_max)
    vel_reg_step = cfg.vel_reg_weight * torch.sum(vel_excess * vel_excess, dim=-1)
    smooth_reg_step = cfg.action_smooth_weight * torch.sum(pred_diffs * pred_diffs, dim=-1)
    rel_tail_start = min(max(1, cfg.horizon - 4), 18)
    rel_w = 0.15 + 0.95 * is_disc_flight.squeeze(-1)
    release_hinge = rel_w * torch.mean(
        F.softplus(0.70 - pred_acts[:, rel_tail_start:, 7], beta=5.0), dim=1
    )
    reg_loss_per_sample = torch.mean(vel_reg_step + smooth_reg_step, dim=1) + release_hinge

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
    imagined_rewards = -(0.25 * step_dist_huber + (vel_reg_step + smooth_reg_step).detach())

    flat_B, flat_H, _ = detached_states.shape
    goal_rep = goal.unsqueeze(1).expand(flat_B, flat_H, goal.shape[-1])
    ctx_rep = context.unsqueeze(1).expand(flat_B, flat_H, context.shape[-1])
    pred_values = critic(detached_states, goal_rep, ctx_rep)

    with torch.no_grad():
        terminal_boot = -target_loss_per_sample.detach()
        td_targets = compute_td_lambda_targets(
            rewards=imagined_rewards,
            values=pred_values.detach(),
            bootstrap_value=terminal_boot,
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
