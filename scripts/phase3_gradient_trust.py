"""MuJoCo Warp finite-difference gradient-trust and post-release Jacobian diagnostic."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor

from dao_wm.envs.fr3_kinodynamics import FR3_DQ_MAX
from dao_wm.envs.mjwarp_env import HAS_MJWARP, MJWarpBallisticEnv, env_config_from_dict
from dao_wm.envs.scripted_thrower import ScriptedHeuristicThrower
from dao_wm.models.actor_critic import ResidualBallisticActor
from dao_wm.models.world_model import DifferentiableWorldModel
from dao_wm.utils.contracts import (
    atomic_write_json,
    enforce_hardware_quarantine,
    get_git_sha,
    get_repo_root,
    get_smoke_root,
    get_work_root,
)
from dao_wm.utils.seeding import seed_everything

if HAS_MJWARP:
    import mujoco_warp as mjwarp  # type: ignore[import-not-found]
    import warp as wp  # type: ignore[import-not-found]

BAND_DEFS: tuple[tuple[str, float, float], ...] = (
    ("0-1", 0.0, 1.0),
    ("1-3", 1.0, 3.0),
    ("3-10", 3.0, 10.0),
    ("10-30", 10.0, 30.0),
    (">30", 30.0, float("inf")),
)

KAPPA_VALUES: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0, 30.0, float("inf"))


def _bootstrap_ci(
    values: np.ndarray,
    stat_fn: Any,
    n_boot: int = 2000,
    seed: int = 42,
) -> list[float]:
    """Compute 95% bootstrap confidence interval `[lo, hi]` for `stat_fn(values)`."""
    if len(values) == 0:
        return [0.0, 0.0]
    if len(values) == 1:
        v = float(values[0])
        return [round(v, 6), round(v, 6)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    samples = values[idx]
    stats = stat_fn(samples, axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def _snapshot_env_state(env: MJWarpBallisticEnv) -> dict[str, Any]:
    """Capture complete simulator state snapshot for exact central finite-difference replay."""
    snap: dict[str, Any] = {
        "step_count": env.step_count.clone(),
        "grip_cmd_history": env.grip_cmd_history.clone(),
        "is_released": env.is_released.clone(),
        "has_crossed": env.has_crossed.clone(),
        "release_step": env.release_step.clone(),
        "obj_mass_kg": env.obj_mass_kg.clone(),
        "obj_drag_coeff": env.obj_drag_coeff.clone(),
        "target_xyz": env.target_xyz.clone(),
        "target_quat": env.target_quat.clone(),
        "target_normal": env.target_normal.clone(),
        "crossing_xyz": env.crossing_xyz.clone(),
        "prev_obj_pos": env.prev_obj_pos.clone(),
        "prev_action": env.prev_action.clone(),
        "peak_torque_ratio": env.peak_torque_ratio.clone(),
        "peak_qdot_ratio": env.peak_qdot_ratio.clone(),
    }
    if env.use_mjwarp:
        snap["qpos"] = wp.to_torch(env.mjw_data.qpos).clone()
        snap["qvel"] = wp.to_torch(env.mjw_data.qvel).clone()
        snap["ctrl"] = wp.to_torch(env.mjw_data.ctrl).clone()
    else:
        snap["cpu_qpos"] = [d.qpos.copy() for d in env.cpu_datas]
        snap["cpu_qvel"] = [d.qvel.copy() for d in env.cpu_datas]
        snap["cpu_ctrl"] = [d.ctrl.copy() for d in env.cpu_datas]
    return snap


def _restore_env_state(env: MJWarpBallisticEnv, snap: dict[str, Any]) -> dict[str, Tensor]:
    """Restore simulator buffers identically before evaluating `+eps` or `-eps` rollout."""
    env.step_count.copy_(snap["step_count"])
    env.grip_cmd_history.copy_(snap["grip_cmd_history"])
    env.is_released.copy_(snap["is_released"])
    env.has_crossed.copy_(snap["has_crossed"])
    env.release_step.copy_(snap["release_step"])
    env.obj_mass_kg.copy_(snap["obj_mass_kg"])
    env.obj_drag_coeff.copy_(snap["obj_drag_coeff"])
    env.target_xyz.copy_(snap["target_xyz"])
    env.target_quat.copy_(snap["target_quat"])
    env.target_normal.copy_(snap["target_normal"])
    env.crossing_xyz.copy_(snap["crossing_xyz"])
    env.prev_obj_pos.copy_(snap["prev_obj_pos"])
    env.prev_action.copy_(snap["prev_action"])
    env.peak_torque_ratio.copy_(snap["peak_torque_ratio"])
    env.peak_qdot_ratio.copy_(snap["peak_qdot_ratio"])
    env.release_delay_substeps.zero_()

    if env.use_mjwarp:
        wp.to_torch(env.mjw_data.qpos).copy_(snap["qpos"])
        wp.to_torch(env.mjw_data.qvel).copy_(snap["qvel"])
        wp.to_torch(env.mjw_data.ctrl).copy_(snap["ctrl"])
        wp.to_torch(env.mjw_data.xfrc_applied).zero_()
        mjwarp.forward(env.mjw_model, env.mjw_data)
    else:
        import mujoco

        for i, d in enumerate(env.cpu_datas):
            d.qpos[:] = snap["cpu_qpos"][i]
            d.qvel[:] = snap["cpu_qvel"][i]
            d.ctrl[:] = snap["cpu_ctrl"][i]
            d.xfrc_applied[:] = 0.0
            mujoco.mj_forward(env.mj_model, d)
    return env.get_obs_dict()


def _soft_crossing_objective(
    obj_pos_seq: Tensor,
    obj_vel_seq: Tensor,
    arm_dq_seq: Tensor,
    act_seq: Tensor,
    init_prev_act: Tensor,
    target_xyz: Tensor,
    beta: float = 45.0,
    huber_delta: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """Evaluate per-sample differentiable Sphere-Hoop target-crossing loss and soft crossing xyz.

    Args:
        obj_pos_seq: Projectile 3D trajectory in meters, shape (B, T, 3).
        obj_vel_seq: Projectile 3D velocity trajectory in m/s, shape (B, T, 3).
        arm_dq_seq: Arm joint velocity sequence in rad/s, shape (B, H, 7).
        act_seq: Executed action sequence in [-1, 1], shape (B, H, 8).
        init_prev_act: Initial previous action at t=0, shape (B, 8).
        target_xyz: Hoop center 3D coordinates in meters, shape (B, 3).
        beta: Softmax temperature on plane distance (default 45.0).
        huber_delta: Huber loss transition radius in meters (default 0.05 m).

    Returns:
        Tuple of `(per_sample_loss (B,), soft_crossing_pos (B, 3))`.
    """
    post_idx = min(13, max(1, obj_pos_seq.shape[1] // 4))
    aerial_pos = obj_pos_seq[:, post_idx:, :]
    aerial_vel = obj_vel_seq[:, post_idx:, :]

    r_targ = torch.sqrt(target_xyz[:, 0:1] ** 2 + target_xyz[:, 1:2] ** 2 + 1e-6)
    r_xy = torch.sqrt(aerial_pos[:, :, 0] ** 2 + aerial_pos[:, :, 1] ** 2 + 1e-6)
    flight_gate = torch.sigmoid(8.0 * (r_xy - torch.clamp(0.70 * r_targ, min=0.85)))
    down_gate = torch.sigmoid(-2.5 * aerial_vel[:, :, 2])

    plane_dist = torch.abs(aerial_pos[:, :, 2] - target_xyz[:, 2:3])
    attn_logits = -beta * plane_dist + 6.0 * torch.log(flight_gate * down_gate + 1e-6)
    attn_weights = torch.softmax(attn_logits, dim=1)
    soft_crossing_pos = torch.sum(attn_weights.unsqueeze(-1) * aerial_pos, dim=1)

    dist_3d = torch.sqrt(torch.sum((aerial_pos - target_xyz.unsqueeze(1)) ** 2, dim=-1) + 1e-6)
    closest_weights = torch.softmax(-15.0 * dist_3d, dim=1)
    soft_closest_pos = torch.sum(closest_weights.unsqueeze(-1) * aerial_pos, dim=1)

    inv_delta = 1.0 / huber_delta
    crossing_huber = (
        F.huber_loss(soft_crossing_pos, target_xyz, reduction="none", delta=huber_delta).sum(dim=-1)
        * inv_delta
    )
    closest_huber = (
        F.huber_loss(soft_closest_pos, target_xyz, reduction="none", delta=huber_delta).sum(dim=-1)
        * inv_delta
    )
    target_loss = 0.75 * crossing_huber + 0.25 * closest_huber

    dq_max = torch.tensor(FR3_DQ_MAX, device=arm_dq_seq.device, dtype=arm_dq_seq.dtype)
    vel_excess = torch.relu(torch.abs(arm_dq_seq) - 0.92 * dq_max)
    vel_reg = 0.15 * torch.sum(vel_excess * vel_excess, dim=-1)

    prev_seq = torch.cat([init_prev_act.unsqueeze(1), act_seq[:, :-1, :]], dim=1)
    diffs = act_seq - prev_seq
    smooth_reg = 0.005 * torch.sum(diffs * diffs, dim=-1)
    reg_loss = torch.mean(vel_reg + smooth_reg, dim=1)

    return target_loss + reg_loss, soft_crossing_pos


@torch.no_grad()
def _evaluate_simulator_objective(
    env: MJWarpBallisticEnv,
    snap: dict[str, Any],
    act_seq: Tensor,
    tail_steps: int = 28,
) -> tuple[Tensor, Tensor]:
    """Roll out `act_seq` (B, H, 8) + `tail_steps` in ground-truth MuJoCo Warp from `snap`."""
    obs = _restore_env_state(env, snap)
    init_pa = obs["prev_action"].clone()
    target_xyz = obs["goal"][:, :3].clone()

    pos_list: list[Tensor] = []
    vel_list: list[Tensor] = []
    dq_list: list[Tensor] = []
    h_steps = act_seq.shape[1]
    info: dict[str, Tensor] = {}

    for t in range(h_steps):
        act_t = torch.clamp(act_seq[:, t, :], -1.0, 1.0)
        obs, _, _, info = env.step(act_t)
        s_t = obs["state"]
        pos_list.append(s_t[:, 16:19].clone())
        vel_list.append(s_t[:, 23:26].clone())
        dq_list.append(s_t[:, 7:14].clone())

    hold_act = torch.clamp(act_seq[:, -1, :], -1.0, 1.0)
    for _ in range(tail_steps):
        obs, _, _, info = env.step(hold_act)
        s_t = obs["state"]
        pos_list.append(s_t[:, 16:19].clone())
        vel_list.append(s_t[:, 23:26].clone())

    full_pos = torch.stack(pos_list, dim=1)
    full_vel = torch.stack(vel_list, dim=1)
    arm_dq = torch.stack(dq_list, dim=1)
    sim_loss, _ = _soft_crossing_objective(full_pos, full_vel, arm_dq, act_seq, init_pa, target_xyz)
    return sim_loss, info["release_step"].clone()


def _unroll_wm_open_loop_with_continuation(
    world_model: DifferentiableWorldModel,
    init_state: Tensor,
    act_seq: Tensor,
    context: Tensor,
    tail_steps: int = 28,
) -> tuple[Tensor, Tensor, Tensor]:
    """Autoregressively unroll `world_model` across `act_seq` (B, H, 8) + `tail_steps`."""
    cur_s = init_state
    h_steps = act_seq.shape[1]
    states_h: list[Tensor] = []
    for t in range(h_steps):
        cur_s = world_model(cur_s, act_seq[:, t, :], context)
        states_h.append(cur_s)
    pred_h = torch.stack(states_h, dim=1)

    obj_pos = pred_h[:, :, 16:19]
    obj_quat = pred_h[:, :, 19:23]
    obj_vel = pred_h[:, :, 23:26]
    obj_ang = pred_h[:, :, 26:29]
    arm_dq = pred_h[:, :, 7:14]

    if tail_steps <= 0:
        return obj_pos, obj_vel, arm_dq

    bal_p_list: list[Tensor] = []
    bal_v_list: list[Tensor] = []
    if world_model.semi_implicit and world_model.use_grasp_gate:
        p_b, q_b, v_b, w_b = obj_pos[:, -1], obj_quat[:, -1], obj_vel[:, -1], obj_ang[:, -1]
        for _ in range(tail_steps):
            p_b, q_b, v_b, w_b = world_model.step_free_flight_object(p_b, q_b, v_b, w_b, context)
            bal_p_list.append(p_b)
            bal_v_list.append(v_b)
    else:
        s_b = pred_h[:, -1]
        hold_a = act_seq[:, -1, :].detach()
        for _ in range(tail_steps):
            above_f = torch.sigmoid(35.0 * (s_b[:, 18:19] - 0.04))
            s_n = world_model(s_b, hold_a, context)
            v_n = above_f * s_n[:, 23:26]
            p_n = s_b[:, 16:19] + above_f * (s_n[:, 16:19] - s_b[:, 16:19])
            s_b = torch.cat([s_n[:, :16], p_n, s_n[:, 19:23], v_n, above_f * s_n[:, 26:29]], dim=-1)
            bal_p_list.append(p_n)
            bal_v_list.append(v_n)

    full_pos = torch.cat([obj_pos, torch.stack(bal_p_list, dim=1)], dim=1)
    full_vel = torch.cat([obj_vel, torch.stack(bal_v_list, dim=1)], dim=1)
    return full_pos, full_vel, arm_dq


def _load_or_build_variant_models(
    runs_root: Path,
    variant_key: str,
    stage_file: str,
    device: torch.device,
    mode: str,
) -> tuple[DifferentiableWorldModel, ResidualBallisticActor]:
    """Load world model and actor weights from checkpoint or initialize smoke fallback."""
    run_id = (
        "main__daowm__sphere_hoop__s42"
        if variant_key == "full"
        else f"abl__{variant_key}__sphere_hoop__s42"
    )
    ckpt_path = runs_root / run_id / stage_file
    if not ckpt_path.exists() and stage_file == "iter_1000.pt":
        alt = runs_root / run_id / "best_det_ckpt.pt"
        if alt.exists():
            ckpt_path = alt

    semi_imp = variant_key != "ablation_no_structure"
    grasp_g = variant_key != "ablation_no_grasp_gate"

    if ckpt_path.exists():
        bundle = torch.load(ckpt_path, map_location=device, weights_only=True)
        actor_dims = tuple(int(x) for x in bundle.get("actor_dims", (1024, 512, 256)))
        wm = DifferentiableWorldModel(
            state_dim=29,
            action_dim=8,
            context_dim=2,
            hidden_dim=1024,
            num_blocks=3,
            semi_implicit=bool(bundle.get("semi_implicit", semi_imp)),
            use_grasp_gate=bool(bundle.get("use_grasp_gate", grasp_g)),
        ).to(device)
        wm.load_state_dict(bundle["world_model_state_dict"])
        actor = ResidualBallisticActor(
            state_dim=29,
            goal_dim=3,
            context_dim=2,
            action_dim=8,
            hidden_dims=actor_dims,
        ).to(device)
        actor.load_state_dict(bundle["actor_ema_state_dict"])
    elif mode == "smoketest":
        wm = DifferentiableWorldModel(
            state_dim=29,
            action_dim=8,
            context_dim=2,
            hidden_dim=256,
            num_blocks=2,
            semi_implicit=semi_imp,
            use_grasp_gate=grasp_g,
        ).to(device)
        with torch.no_grad():
            wm.out_proj.weight.normal_(0.0, 0.02)
        actor = ResidualBallisticActor(
            state_dim=29,
            goal_dim=3,
            context_dim=2,
            action_dim=8,
            hidden_dims=(256, 128),
        ).to(device)
    else:
        raise FileNotFoundError(
            f"Diagnostic requires trained checkpoint {ckpt_path} in manuscript mode."
        )

    wm.eval()
    actor.eval()
    return wm, actor


def _audit_variant_stage(
    env: MJWarpBallisticEnv,
    wm: DifferentiableWorldModel,
    actor: ResidualBallisticActor,
    num_states: int,
    horizon: int = 32,
    eps: float = 0.01,
    compute_jacobian_profile: bool = True,
) -> dict[str, Any]:
    """Compute finite-difference slope bands, kappa SNR sweep, and post-release Jacobian profile."""
    bw = env.num_envs
    dev = env.device
    num_batches = (num_states + bw - 1) // bw
    thrower = ScriptedHeuristicThrower(
        "sphere_hoop", num_envs=bw, device=dev, action_noise_std=0.03
    )

    g_norms_list: list[np.ndarray] = []
    fd_num_list: list[np.ndarray] = []
    rel_jac_buckets: dict[int, list[float]] = {off: [] for off in range(-15, 16)}

    collected = 0
    for b_idx in range(num_batches):
        take = min(bw, num_states - collected)
        ep_seeds = torch.arange(30000 + b_idx * bw, 30000 + (b_idx + 1) * bw, dtype=torch.int64)
        obs = env.reset(episode_seeds=ep_seeds, deterministic_eval=True)
        thrower.resample()

        # Advance 0..6 pre-release steps so replay states span rest and mid-swing grasped states.
        prefix_steps = b_idx % 7
        for _ in range(prefix_steps):
            with torch.no_grad():
                act_pre = thrower.act(obs["goal"], env.step_count)
                act_pre[:, 7] = -0.90
            obs, _, _, _ = env.step(act_pre)

        snap = _snapshot_env_state(env)
        init_s = obs["state"].detach().clone()
        init_g = obs["goal"].detach().clone()
        init_c = obs["context"].detach().clone()
        init_pa = obs["prev_action"].detach().clone()

        # Generate nominal 32-step policy action trajectory (blend with heuristic if untrained).
        with torch.no_grad():
            cur_s = init_s
            cur_pa = init_pa
            acts_nom: list[Tensor] = []
            for t in range(horizon):
                a_pol = actor(cur_s, init_g, init_c, cur_pa)
                if t >= 14 and float(torch.mean(a_pol[:, 7]).item()) < 0.0:
                    # Ensure gripper detaches mid-rollout so post-release flight is exercised.
                    a_whip = thrower.act(init_g, snap["step_count"] + t)
                    a_pol = 0.5 * a_pol + 0.5 * a_whip
                    a_pol[:, 7] = a_whip[:, 7]
                cur_s = wm(cur_s, a_pol, init_c)
                cur_pa = a_pol
                acts_nom.append(a_pol)
            base_act_seq = torch.stack(acts_nom, dim=1)

        act_leaf = base_act_seq.detach().clone().requires_grad_(True)
        wm_pos, wm_vel, wm_dq = _unroll_wm_open_loop_with_continuation(
            wm, init_s, act_leaf, init_c, tail_steps=max(0, 60 - prefix_steps - horizon)
        )
        wm_losses, soft_cross = _soft_crossing_objective(
            wm_pos, wm_vel, wm_dq, act_leaf, init_pa, init_g[:, :3]
        )
        wm_losses.sum().backward()
        assert act_leaf.grad is not None
        grad_seq = act_leaf.grad.detach()
        flat_grad = grad_seq.reshape(bw, -1)
        g_norm = torch.linalg.vector_norm(flat_grad, ord=2, dim=-1)
        u_dir = (flat_grad / torch.clamp(g_norm.unsqueeze(-1), min=1e-12)).reshape_as(base_act_seq)

        tail_rem = max(0, 60 - prefix_steps - horizon)
        loss_plus, rel_steps = _evaluate_simulator_objective(
            env, snap, base_act_seq + eps * u_dir, tail_steps=tail_rem
        )
        loss_minus, _ = _evaluate_simulator_objective(
            env, snap, base_act_seq - eps * u_dir, tail_steps=tail_rem
        )
        fd_slope = (loss_plus - loss_minus) / (2.0 * eps)

        g_norms_list.append(g_norm[:take].detach().cpu().numpy().astype(np.float64))
        fd_num_list.append(fd_slope[:take].detach().cpu().numpy().astype(np.float64))

        # Post-release plane-crossing Jacobian ||d p_cross / d a_t||_2 aligned around t_rel.
        if compute_jacobian_profile and len(rel_jac_buckets[0]) < 256:
            jac_count = min(take, 32)
            act_j = base_act_seq[:jac_count].detach().clone().requires_grad_(True)
            j_pos, j_vel, j_dq = _unroll_wm_open_loop_with_continuation(
                wm,
                init_s[:jac_count],
                act_j,
                init_c[:jac_count],
                tail_steps=tail_rem,
            )
            _, p_cross = _soft_crossing_objective(
                j_pos,
                j_vel,
                j_dq,
                act_j,
                init_pa[:jac_count],
                init_g[:jac_count, :3],
            )
            jac_rows: list[Tensor] = []
            for coord_k in range(3):
                g_k = torch.autograd.grad(
                    p_cross[:, coord_k].sum(),
                    act_j,
                    retain_graph=(coord_k < 2),
                )[0]
                jac_rows.append(g_k.detach())
            # Shape: (jac_count, H, 3, 8) -> spectral 2-norm (jac_count, H).
            jac_mat = torch.stack(jac_rows, dim=2)
            spec_norms = torch.linalg.matrix_norm(jac_mat, ord=2).detach().cpu().numpy()
            rel_np = (rel_steps[:jac_count].detach().cpu().numpy() - prefix_steps).astype(int)
            for s_i in range(jac_count):
                t_rel = int(rel_np[s_i]) if rel_np[s_i] >= 0 else 14
                for t_step in range(horizon):
                    off = t_step - t_rel
                    if -15 <= off <= 15:
                        rel_jac_buckets[off].append(float(spec_norms[s_i, t_step]))

        collected += take

    all_gnorm = np.concatenate(g_norms_list, axis=0)
    all_fd_slope = np.concatenate(fd_num_list, axis=0)
    med_gnorm = max(float(np.median(all_gnorm)), 1e-12)
    r_ratio = all_gnorm / med_gnorm
    trust = all_fd_slope / np.maximum(all_gnorm, 1e-12)
    confirmed_slope = trust * r_ratio

    bands_summary: dict[str, Any] = {}
    for label, r_lo, r_hi in BAND_DEFS:
        mask = (r_ratio >= r_lo) & (r_ratio < r_hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bands_summary[label] = {
                "count": 0,
                "fraction": 0.0,
                "trust_median": 0.0,
                "trust_mean": 0.0,
                "trust_ci95": [0.0, 0.0],
                "confirmed_slope_median": 0.0,
                "confirmed_slope_mean": 0.0,
                "confirmed_slope_ci95": [0.0, 0.0],
                "sign_agreement": 0.0,
            }
        else:
            t_sub = trust[mask]
            cs_sub = confirmed_slope[mask]
            bands_summary[label] = {
                "count": cnt,
                "fraction": round(float(cnt) / float(len(r_ratio)), 6),
                "trust_median": round(float(np.median(t_sub)), 6),
                "trust_mean": round(float(np.mean(t_sub)), 6),
                "trust_ci95": _bootstrap_ci(t_sub, np.mean),
                "confirmed_slope_median": round(float(np.median(cs_sub)), 6),
                "confirmed_slope_mean": round(float(np.mean(cs_sub)), 6),
                "confirmed_slope_ci95": _bootstrap_ci(cs_sub, np.mean),
                "sign_agreement": round(float(np.mean(t_sub > 0.0)), 6),
            }

    kappa_summary: dict[str, Any] = {}
    for kap in KAPPA_VALUES:
        kap_key = "inf" if not np.isfinite(kap) else str(int(kap))
        weights = (
            np.ones_like(r_ratio)
            if not np.isfinite(kap)
            else np.minimum(1.0, kap / np.maximum(r_ratio, 1e-12))
        )
        signal_worth = float(np.mean(weights * confirmed_slope))
        update_energy = float(np.mean((weights * r_ratio) ** 2))
        snr = signal_worth / float(np.sqrt(max(update_energy, 1e-12)))
        kappa_summary[kap_key] = {
            "signal_worth": round(signal_worth, 6),
            "update_energy": round(update_energy, 6),
            "effective_snr": round(snr, 6),
        }

    jac_profile: dict[str, Any] = {}
    if compute_jacobian_profile:
        offsets = list(range(-15, 16))
        means: list[float] = []
        ci_los: list[float] = []
        ci_his: list[float] = []
        for off in offsets:
            arr = np.asarray(rel_jac_buckets[off], dtype=np.float64)
            if len(arr) == 0:
                means.append(0.0)
                ci_los.append(0.0)
                ci_his.append(0.0)
            else:
                means.append(round(float(np.mean(arr)), 6))
                ci = _bootstrap_ci(arr, np.mean, n_boot=1000)
                ci_los.append(ci[0])
                ci_his.append(ci[1])
        jac_profile = {
            "offsets": offsets,
            "mean_norm": means,
            "ci95_low": ci_los,
            "ci95_high": ci_his,
        }

    return {
        "num_states": int(len(r_ratio)),
        "median_grad_norm": round(med_gnorm, 6),
        "overall_sign_agreement": round(float(np.mean(trust > 0.0)), 6),
        "bands": bands_summary,
        "kappa_sweep": kappa_summary,
        "post_release_jacobian": jac_profile,
    }


def run_gradient_trust_diagnostic(
    mode: str = "manuscript",
    runs_root: Path | None = None,
    out_path: Path | None = None,
    num_states: int | None = None,
    batch_envs: int | None = None,
    expected_gpu: str | None = None,
    device: str = "cuda",
) -> Path:
    """Execute full finite-difference gradient-trust and grasp-gate Jacobian audit.

    Args:
        mode: `'smoketest'` or `'manuscript'`.
        runs_root: Root directory containing `main__daowm__sphere_hoop__s42` and ablations.
        out_path: Destination JSON file (`runs/diagnostics/gradient_trust_unity.json`).
        num_states: Number of pre-release states per stage (`2048` manuscript, `64` smoke).
        batch_envs: Parallel `mjwarp` batch width (`256` manuscript, `32` smoke).
        expected_gpu: Required GPU model substring in `'manuscript'` mode.
        device: Target PyTorch device string.

    Returns:
        Resolved path to the written `gradient_trust_unity.json` file.
    """
    if mode == "smoketest":
        smoke_base = get_smoke_root()
        r_root = runs_root.resolve() if runs_root else (smoke_base / "runs")
        target_out = (
            out_path.resolve()
            if out_path
            else (r_root / "diagnostics" / "gradient_trust_unity.json")
        )
        n_states = int(num_states) if num_states is not None else 64
        bw = int(batch_envs) if batch_envs is not None else min(32, n_states)
    else:
        r_root = runs_root.resolve() if runs_root else get_work_root("runs")
        target_out = (
            out_path.resolve()
            if out_path
            else (r_root / "diagnostics" / "gradient_trust_unity.json")
        )
        n_states = int(num_states) if num_states is not None else 2048
        bw = int(batch_envs) if batch_envs is not None else min(256, n_states)

    gpu_name = enforce_hardware_quarantine(
        mode=mode,
        output_paths=[target_out],
        expected_gpu=expected_gpu,
    )
    seed_everything(42, device=device)

    task_yaml = get_repo_root() / "configs" / "env" / "sphere_hoop.yaml"
    task_cfg = dict(yaml.safe_load(task_yaml.read_text(encoding="utf-8")))
    env = MJWarpBallisticEnv(env_config_from_dict(task_cfg, num_envs=bw, device=device, seed=42))

    variants = (
        ("daowm", "full", "Full DAO-WM"),
        ("ablation_no_grasp_gate", "ablation_no_grasp_gate", "w/o Grasp Gate (\u03b3 = 1)"),
        ("ablation_no_structure", "ablation_no_structure", "w/o Structure"),
    )
    stages = (
        ("iter_1000", "iter_1000.pt"),
        ("final", "final_ckpt.pt"),
    )

    results_by_stage: dict[str, Any] = {}
    for stage_key, stage_fname in stages:
        stage_dict: dict[str, Any] = {}
        for out_key, var_key, display_label in variants:
            wm, actor = _load_or_build_variant_models(
                runs_root=r_root,
                variant_key=var_key,
                stage_file=stage_fname,
                device=env.device,
                mode=mode,
            )
            audit = _audit_variant_stage(
                env=env,
                wm=wm,
                actor=actor,
                num_states=n_states,
                horizon=32,
                eps=0.01,
                compute_jacobian_profile=(stage_key == "final"),
            )
            audit["display_name"] = display_label
            stage_dict[out_key] = audit
        results_by_stage[stage_key] = stage_dict

    payload = {
        "task": "sphere_hoop",
        "seed": 42,
        "git_sha": get_git_sha(),
        "gpu_name": gpu_name,
        "fd_epsilon": 0.01,
        "num_states_per_stage": n_states,
        "stages": results_by_stage,
    }
    return atomic_write_json(target_out, payload, mode=mode)


def main() -> None:
    """CLI entry point for running simulator gradient-trust and grasp-gate Jacobian audit."""
    parser = argparse.ArgumentParser(
        description="Run MuJoCo Warp central finite-difference gradient-trust diagnostic."
    )
    parser.add_argument(
        "--mode", type=str, choices=("smoketest", "manuscript"), default="manuscript"
    )
    parser.add_argument("--runs-root", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--num-states", type=int, default=None)
    parser.add_argument("--batch-envs", type=int, default=None)
    parser.add_argument("--expected-gpu", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out = run_gradient_trust_diagnostic(
        mode=args.mode,
        runs_root=Path(args.runs_root) if args.runs_root else None,
        out_path=Path(args.out) if args.out else None,
        num_states=args.num_states,
        batch_envs=args.batch_envs,
        expected_gpu=args.expected_gpu,
        device=args.device,
    )
    print(f"Wrote simulator gradient-trust diagnostic: {out}")


if __name__ == "__main__":
    main()
