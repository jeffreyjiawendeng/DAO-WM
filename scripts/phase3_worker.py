"""Unified execution and 9-regime deterministic evaluation worker for Unity and smoke gates."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from dao_wm.baselines.bc_chunk_trainer import (
    BCChunkConfig,
    BCChunkTrainer,
    ResidualMLPChunkPolicy,
)
from dao_wm.baselines.ppo_trainer import PPOConfig, PPOTrainer
from dao_wm.envs.fr3_kinodynamics import action_to_targets, compute_pd_torques
from dao_wm.envs.mjwarp_env import MJWarpBallisticEnv, env_config_from_dict
from dao_wm.envs.scripted_thrower import (
    ScriptedHeuristicThrower,
    collect_warmup_and_elite_throw_batch,
)
from dao_wm.models.actor_critic import (
    GaussianPPOActorCritic,
    ImaginedValueCritic,
    PolicyWithEMA,
    ResidualBallisticActor,
)
from dao_wm.models.world_model import DifferentiableWorldModel
from dao_wm.optim.bptt import BPTTConfig, compute_imagined_bptt_losses
from dao_wm.optim.muon import build_hybrid_optimizer
from dao_wm.utils.contracts import (
    CURVE_EVAL_EPISODES,
    CURVE_EVAL_SEED_BASE,
    EVAL_POINTS_PER_RUN,
    EVAL_REGIMES,
    FINAL_EVAL_EPISODES,
    FINAL_EVAL_SEED_BASE,
    N_WORLDS,
    atomic_write_json,
    enforce_hardware_quarantine,
    get_git_sha,
    get_repo_root,
    get_smoke_root,
    get_work_root,
    load_and_validate_manifest,
    load_and_validate_metrics_history,
    validate_eval_summary,
    validate_manifest_entry,
    validate_metrics_history_row,
    validate_output_write,
)
from dao_wm.utils.replay_buffer import SequenceReplayBuffer
from dao_wm.utils.seeding import seed_everything

ActFn = Callable[[dict[str, Tensor], int], Tensor]


def _load_yaml(rel_path: str) -> dict[str, Any]:
    """Load a repository YAML file into a standard Python dictionary."""
    full_path = get_repo_root() / rel_path
    with full_path.open("r", encoding="utf-8") as fh:
        return dict(yaml.safe_load(fh))


def _compute_lr_multiplier(
    iteration: int,
    decay_start_iter: int | None,
    high_mult: float,
    span_iters: int,
    low_mult: float = 0.25,
) -> float:
    """Evaluate piecewise-linear learning rate multiplier from `high_mult` down to `low_mult`."""
    if decay_start_iter is None or iteration <= decay_start_iter:
        return float(high_mult)
    progress = min(1.0, float(iteration - decay_start_iter) / float(max(1, span_iters)))
    return float(high_mult + progress * (low_mult - high_mult))


@torch.no_grad()
def evaluate_episode_batch_metrics(
    task_cfg: dict[str, Any],
    condition: str,
    num_episodes: int,
    seed_base: int,
    batch_envs: int,
    device: str,
    act_fn: ActFn,
    reset_policy_fn: Callable[[int], None] | None = None,
    cached_env: MJWarpBallisticEnv | None = None,
) -> dict[str, Any]:
    """Run deterministic seeded evaluation across `num_episodes` and aggregate regime metrics.

    Args:
        task_cfg: Parsed environment YAML dictionary.
        condition: Physical perturbation regime identifier.
        num_episodes: Number of deterministic episodes to evaluate.
        seed_base: Starting integer episode seed (`10000` for curves, `20000` for final eval).
        batch_envs: Parallel evaluation world count.
        device: Target PyTorch device string.
        act_fn: Policy callable `(obs_dict, step_idx) -> action (B, 8)`.
        reset_policy_fn: Optional callback resetting stateful chunk queues before each batch.
        cached_env: Optional reusable `MJWarpBallisticEnv` matching `(task, condition, batch_envs)`.

    Returns:
        Dictionary with `sr`, `feasible_sr`, `err_cm_mean`, `err_cm_iqr`,
        `peak_qdot_ratio_p99`, and `peak_tau_ratio_p99`.
    """
    bw = min(batch_envs, num_episodes)
    env = (
        cached_env
        if (
            cached_env is not None
            and cached_env.num_envs == bw
            and cached_env.cfg.perturbation_condition == condition
        )
        else MJWarpBallisticEnv(
            env_config_from_dict(
                task_cfg, num_envs=bw, device=device, seed=seed_base, condition=condition
            )
        )
    )

    succ_all: list[np.ndarray] = []
    feas_all: list[np.ndarray] = []
    err_all: list[np.ndarray] = []
    qdot_all: list[np.ndarray] = []
    tau_all: list[np.ndarray] = []

    collected = 0
    while collected < num_episodes:
        take = min(bw, num_episodes - collected)
        ep_ids = torch.arange(seed_base + collected, seed_base + collected + bw, dtype=torch.int64)
        obs = env.reset(episode_seeds=ep_ids, deterministic_eval=True)
        if reset_policy_fn is not None:
            reset_policy_fn(bw)

        info: dict[str, Tensor] = {}
        for step_i in range(env.cfg.episode_steps):
            act = act_fn(obs, step_i)
            obs, _, _, info = env.step(act)

        succ_all.append(info["success"][:take].detach().cpu().numpy().astype(np.float64))
        feas_all.append(info["feasible_success"][:take].detach().cpu().numpy().astype(np.float64))
        err_all.append(info["landing_error_cm"][:take].detach().cpu().numpy().astype(np.float64))
        qdot_all.append(info["peak_qdot_ratio"][:take].detach().cpu().numpy().astype(np.float64))
        tau_all.append(info["peak_torque_ratio"][:take].detach().cpu().numpy().astype(np.float64))
        collected += take

    succ_vec = np.concatenate(succ_all, axis=0)
    feas_vec = np.concatenate(feas_all, axis=0)
    err_vec = np.concatenate(err_all, axis=0)
    qdot_vec = np.concatenate(qdot_all, axis=0)
    tau_vec = np.concatenate(tau_all, axis=0)

    sr = float(np.mean(succ_vec))
    feasible_sr = min(sr, float(np.mean(feas_vec)))
    q25, q75 = np.percentile(err_vec, [25.0, 75.0])

    return {
        "sr": round(sr, 6),
        "feasible_sr": round(feasible_sr, 6),
        "err_cm_mean": round(float(np.mean(err_vec)), 4),
        "err_cm_iqr": [round(float(q25), 4), round(float(q75), 4)],
        "peak_qdot_ratio_p99": round(float(np.percentile(qdot_vec, 99.0)), 4),
        "peak_tau_ratio_p99": round(float(np.percentile(tau_vec, 99.0)), 4),
    }


def _diverged_regime_dict(include_laas: bool = False) -> dict[str, Any]:
    """Construct zero-score 9-regime dictionary for a diverged final checkpoint."""
    base: dict[str, Any] = {
        "sr": 0.0,
        "feasible_sr": 0.0,
        "err_cm_mean": 100.0,
        "err_cm_iqr": [100.0, 100.0],
        "peak_qdot_ratio_p99": 0.0,
        "peak_tau_ratio_p99": 0.0,
    }
    if include_laas:
        base["laas_sr"] = 0.0
        base["laas_feasible_sr"] = 0.0
    return {reg: dict(base) for reg in EVAL_REGIMES}


@torch.no_grad()
def measure_policy_inference_ms(
    forward_fn: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor],
    goal_dim: int,
    context_dim: int,
    device: torch.device,
    batch_size: int,
    warmup_steps: int = 50,
    timed_steps: int = 500,
) -> float:
    """Measure per-pass policy forward inference latency in milliseconds using CUDA events.

    Args:
        forward_fn: Policy forward function `(state, goal, context, prev_action) -> action`.
        goal_dim: Spatial target dimension (3 or 6).
        context_dim: Active physical context dimension (2).
        device: Target PyTorch device.
        batch_size: Inference batch size (`64` or `1`).
        warmup_steps: Untimed warmup forward passes (default 50).
        timed_steps: Timed forward passes (default 500).

    Returns:
        Mean forward-pass latency in milliseconds.
    """
    s = torch.zeros((batch_size, 29), device=device, dtype=torch.float32)
    s[:, 19] = 1.0
    g = torch.zeros((batch_size, goal_dim), device=device, dtype=torch.float32)
    c = torch.zeros((batch_size, context_dim), device=device, dtype=torch.float32)
    pa = torch.zeros((batch_size, 8), device=device, dtype=torch.float32)

    for _ in range(warmup_steps):
        _ = forward_fn(s, g, c, pa)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(timed_steps):
            _ = forward_fn(s, g, c, pa)
        ev_end.record()
        torch.cuda.synchronize(device)
        total_ms = float(ev_start.elapsed_time(ev_end))
        return max(1e-4, round(total_ms / float(timed_steps), 4))

    t0 = time.perf_counter()
    for _ in range(timed_steps):
        _ = forward_fn(s, g, c, pa)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return max(1e-4, round(total_ms / float(timed_steps), 4))


def interpolate_threshold_crossing(
    history_rows: list[dict[str, Any]],
    threshold: float = 0.85,
) -> tuple[int | None, float | None]:
    """Compute linear-interpolated `iters_to_85_det_sr` and `gpu_hours_to_85_det_sr`.

    Args:
        history_rows: Ordered 21-row Contract B checkpoint history.
        threshold: Target deterministic evaluation success rate (default 0.85).

    Returns:
        Tuple `(iters_to_85, gpu_hours_to_85)`, or `(None, None)` if threshold is never reached.
    """
    if not history_rows:
        return None, None
    first_sr = float(history_rows[0]["det_eval_sr"])
    if first_sr >= threshold:
        return int(history_rows[0]["iter"]), round(
            float(history_rows[0]["train_wall_sec"]) / 3600.0, 6
        )

    for i in range(1, len(history_rows)):
        prev_r = history_rows[i - 1]
        cur_r = history_rows[i]
        sr0 = float(prev_r["det_eval_sr"])
        sr1 = float(cur_r["det_eval_sr"])
        if sr1 >= threshold:
            span = max(1e-8, sr1 - sr0)
            frac = max(0.0, min(1.0, (threshold - sr0) / span))
            it0, it1 = float(prev_r["iter"]), float(cur_r["iter"])
            w0, w1 = float(prev_r["train_wall_sec"]), float(cur_r["train_wall_sec"])
            interp_iter = int(round(it0 + frac * (it1 - it0)))
            interp_gpu_h = (w0 + frac * (w1 - w0)) / 3600.0
            return interp_iter, round(float(interp_gpu_h), 6)
    return None, None


@torch.no_grad()
def _save_representative_rollout_npz(
    out_npz: Path,
    task_cfg: dict[str, Any],
    actor: ResidualBallisticActor,
    world_model: DifferentiableWorldModel,
    device: str,
    gpu_name: str,
    git_sha: str,
    mode: str,
) -> None:
    """Save 16-episode 1.20 s FR3 kinodynamic and trajectory rollout archive for Mechanism plots."""
    validate_output_write(out_npz, mode=mode)
    num_rep = 16
    env = MJWarpBallisticEnv(
        env_config_from_dict(task_cfg, num_envs=num_rep, device=device, seed=20000)
    )
    ep_ids = torch.arange(20000, 20000 + num_rep, dtype=torch.int64)
    obs = env.reset(episode_seeds=ep_ids, deterministic_eval=True)

    init_s = obs["state"].clone()
    init_g = obs["goal"].clone()
    init_c = obs["context"].clone()
    init_pa = obs["prev_action"].clone()

    q_seq: list[np.ndarray] = []
    dq_seq: list[np.ndarray] = []
    tau_seq: list[np.ndarray] = []
    dq_ratio_seq: list[np.ndarray] = []
    tau_ratio_seq: list[np.ndarray] = []
    pos_true_seq: list[np.ndarray] = []
    info: dict[str, Tensor] = {}

    for _ in range(env.cfg.episode_steps):
        s = obs["state"]
        act = actor(s, obs["goal"], obs["context"], obs["prev_action"])
        q_des, _ = action_to_targets(act, zeta_max=env.cfg.residual_scale_rad)
        tau = compute_pd_torques(q_des, s[:, 0:7], s[:, 7:14])
        dq_rat = torch.amax(torch.abs(s[:, 7:14]) / env.dq_max_tensor, dim=-1)
        tau_rat = torch.amax(torch.abs(tau) / env.tau_max_tensor, dim=-1)

        q_seq.append(s[:, 0:7].detach().cpu().numpy())
        dq_seq.append(s[:, 7:14].detach().cpu().numpy())
        tau_seq.append(tau.detach().cpu().numpy())
        dq_ratio_seq.append(dq_rat.detach().cpu().numpy())
        tau_ratio_seq.append(tau_rat.detach().cpu().numpy())
        pos_true_seq.append(s[:, 16:19].detach().cpu().numpy())
        obs, _, _, info = env.step(act)

    s_im = init_s
    pa_im = init_pa
    pos_im_seq: list[np.ndarray] = []
    for _ in range(env.cfg.episode_steps):
        a_im = actor(s_im, init_g, init_c, pa_im)
        s_im = world_model(s_im, a_im, init_c)
        pa_im = a_im
        pos_im_seq.append(s_im[:, 16:19].detach().cpu().numpy())

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        gpu_name=np.array(gpu_name),
        git_sha=np.array(git_sha),
        q_traj=np.stack(q_seq, axis=1).astype(np.float32),
        dq_traj=np.stack(dq_seq, axis=1).astype(np.float32),
        tau_traj=np.stack(tau_seq, axis=1).astype(np.float32),
        dq_ratio_traj=np.stack(dq_ratio_seq, axis=1).astype(np.float32),
        tau_ratio_traj=np.stack(tau_ratio_seq, axis=1).astype(np.float32),
        obj_pos_true=np.stack(pos_true_seq, axis=1).astype(np.float32),
        obj_pos_imagined=np.stack(pos_im_seq, axis=1).astype(np.float32),
        release_step=info["release_step"].detach().cpu().numpy().astype(np.int32),
        target_xyz=init_g[:, :3].detach().cpu().numpy().astype(np.float32),
    )


def _append_history_row(
    history_path: Path,
    row: dict[str, Any],
    mode: str,
) -> None:
    """Validate and append one Contract B checkpoint line to `metrics_history.jsonl`."""
    validate_output_write(history_path, mode=mode)
    validate_metrics_history_row(row, forbid_5090=(mode == "manuscript"))
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _run_daowm_job(
    entry: dict[str, Any],
    run_dir: Path,
    mode: str,
    gpu_name: str,
    git_sha: str,
    num_envs: int,
    curve_eval_episodes: int,
    final_eval_episodes: int,
    device_str: str,
    use_cuda_graph_flag: bool,
) -> dict[str, Any]:
    """Execute full DAO-WM or leave-one-out ablation job and 9-regime evaluation."""
    t_compile0 = time.perf_counter()
    task = str(entry["task"])
    seed = int(entry["seed"])
    variant = str(entry["variant"])
    total_iters = int(entry["total_iters"])
    eval_every = int(entry["eval_every"])
    overrides = dict(entry.get("config_overrides", {}))

    seed_everything(seed, device=device_str)
    task_cfg = _load_yaml(f"configs/env/{task}.yaml")
    algo_cfg = _load_yaml("configs/algo/dao_wm.yaml")
    wm_cfg = algo_cfg["world_model"]
    pol_cfg = algo_cfg["policy"]
    opt_cfg = algo_cfg["optim"]
    ctx_cfg = algo_cfg["context"]

    env = MJWarpBallisticEnv(
        env_config_from_dict(task_cfg, num_envs=num_envs, device=device_str, seed=seed)
    )
    curve_bw = min(max(32, curve_eval_episodes), num_envs)
    curve_eval_env = MJWarpBallisticEnv(
        env_config_from_dict(
            task_cfg,
            num_envs=min(curve_bw, curve_eval_episodes),
            device=device_str,
            seed=CURVE_EVAL_SEED_BASE,
            condition="nominal",
        )
    )
    dev = env.device

    semi_implicit = bool(overrides.get("semi_implicit", wm_cfg.get("semi_implicit", True)))
    use_grasp_gate = bool(overrides.get("use_grasp_gate", wm_cfg.get("use_grasp_gate", True)))
    use_context = bool(overrides.get("use_context", ctx_cfg.get("use_context", True)))
    use_heft = bool(overrides.get("use_heft_history", ctx_cfg.get("use_heft_history", True)))
    use_muon = bool(overrides.get("use_muon", opt_cfg.get("use_muon", True)))
    cont_mode = str(
        overrides.get("continuation_mode", pol_cfg.get("continuation_mode", "learned_free_flight"))
    )
    horizon = int(overrides.get("imagination_horizon", pol_cfg["imagination_horizon"]))
    kappa_raw = overrides.get("cotangent_clip_kappa", opt_cfg.get("cotangent_clip_kappa", 3.0))
    kappa = float("inf") if str(kappa_raw).lower() in ("inf", "none") else float(kappa_raw)

    actor_dims = tuple(int(x) for x in pol_cfg["actor_dims"])
    critic_dims = tuple(int(x) for x in pol_cfg["critic_dims"])

    world_model = DifferentiableWorldModel(
        state_dim=env.STATE_DIM,
        action_dim=env.ACTION_DIM,
        context_dim=env.cfg.context_dim,
        hidden_dim=int(wm_cfg["hidden_dim"]),
        num_blocks=int(wm_cfg["num_blocks"]),
        control_dt=env.cfg.control_dt,
        semi_implicit=semi_implicit,
        use_grasp_gate=use_grasp_gate,
        use_context=use_context,
        use_heft_history=use_heft,
    ).to(dev)

    online_actor = ResidualBallisticActor(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        action_dim=env.ACTION_DIM,
        hidden_dims=actor_dims,
        use_context=use_context,
        use_heft_history=use_heft,
    ).to(dev)
    actor_ema = PolicyWithEMA(online_actor, tau_ema=float(pol_cfg.get("ema_tau", 0.995))).to(dev)

    critic = ImaginedValueCritic(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        hidden_dims=critic_dims,
        use_context=use_context,
        use_heft_history=use_heft,
    ).to(dev)

    wm_opt = build_hybrid_optimizer(
        world_model,
        use_muon=use_muon,
        muon_lr=float(opt_cfg["muon_lr"]),
        muon_momentum=float(opt_cfg["muon_momentum"]),
        newton_schulz_steps=int(opt_cfg["newton_schulz_steps"]),
        adamw_lr=float(opt_cfg["adamw_lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        device=dev,
    )
    actor_opt = build_hybrid_optimizer(
        online_actor,
        use_muon=use_muon,
        muon_lr=float(opt_cfg["muon_lr"]),
        muon_momentum=float(opt_cfg["muon_momentum"]),
        newton_schulz_steps=int(opt_cfg["newton_schulz_steps"]),
        adamw_lr=float(opt_cfg["adamw_lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        device=dev,
    )
    critic_opt = torch.optim.AdamW(
        critic.parameters(),
        lr=float(opt_cfg["adamw_lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        capturable=(dev.type == "cuda"),
    )

    replay_cap = 1000 if mode == "manuscript" else 256
    replay = SequenceReplayBuffer(
        capacity_steps=replay_cap,
        num_envs=num_envs,
        state_dim=env.STATE_DIM,
        action_dim=env.ACTION_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        device=dev,
    )

    orient_w = float(pol_cfg.get("orientation_loss_weight", 0.20)) if task == "disc_slot" else 0.0
    bptt_cfg = BPTTConfig(
        horizon=horizon,
        continuation_mode=cont_mode,
        crossing_softmax_beta=float(pol_cfg["crossing_softmax_beta"]),
        huber_delta=float(pol_cfg["huber_delta"]),
        vel_limit_margin=float(pol_cfg["vel_limit_margin"]),
        vel_reg_weight=float(pol_cfg["vel_reg_weight"]),
        action_smooth_weight=float(pol_cfg["action_smooth_weight"]),
        orientation_loss_weight=orient_w,
        discount_gamma=float(pol_cfg["discount_gamma"]),
        td_lambda=float(pol_cfg["td_lambda"]),
        cotangent_clip_kappa=kappa,
    )

    seq_len = int(wm_cfg["rollout_loss_steps"])
    wm_batches = int(wm_cfg["batches_per_iter"])
    wm_bs = min(int(wm_cfg["batch_size"]), num_envs * 4)
    imag_bs = min(int(pol_cfg["imagination_batch_size"]), num_envs * 4)

    thrower = ScriptedHeuristicThrower(task, num_envs=num_envs, device=dev)
    elite, warmup_traj = collect_warmup_and_elite_throw_batch(env, thrower)
    for rec in warmup_traj:
        replay.add(**rec)
    total_env_steps = len(warmup_traj) * num_envs

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    compile_wall_sec = round(time.perf_counter() - t_compile0, 4)

    wm_loss_buf = torch.zeros((), device=dev)
    actor_loss_buf = torch.zeros((), device=dev)
    critic_loss_buf = torch.zeros((), device=dev)
    pre_clip_buf = torch.zeros((), device=dev)

    def _learner_step() -> None:
        for _ in range(wm_batches):
            seq_b = replay.sample_sequences(batch_size=wm_bs, seq_len=seq_len)
            wm_opt.zero_grad(set_to_none=False)
            w_loss, _, _ = world_model.compute_multistep_loss(
                states=seq_b["states"],
                actions=seq_b["actions"],
                next_states=seq_b["next_states"],
                contexts=seq_b["contexts"],
                valid_mask=seq_b["valid_mask"],
                decay_lambda=float(wm_cfg["decay_lambda"]),
                vel_loss_weight=float(wm_cfg["vel_loss_weight"]),
            )
            w_loss.backward()
            wm_opt.step()
            wm_loss_buf.copy_(w_loss.detach())

        for _ in range(2):
            imag_b = replay.sample_initial_states(batch_size=imag_bs)
            actor_opt.zero_grad(set_to_none=False)
            critic_opt.zero_grad(set_to_none=False)
            a_loss, c_loss, _ = compute_imagined_bptt_losses(
                world_model=world_model,
                actor=online_actor,
                critic=critic,
                init_state=imag_b["state"],
                goal=imag_b["goal"],
                context=imag_b["context"],
                init_prev_action=imag_b["prev_action"],
                cfg=bptt_cfg,
                pre_clip_norm_buffer=pre_clip_buf,
            )
            a_loss.backward()
            actor_opt.step()
            critic_opt.zero_grad(set_to_none=False)
            c_loss.backward()
            critic_opt.step()
            actor_ema.update_ema()
            actor_loss_buf.copy_(a_loss.detach())
            critic_loss_buf.copy_(c_loss.detach())

    def _save_ckpt_bundle(path: Path, include_replay_sample: bool = False) -> None:
        validate_output_write(path, mode=mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle: dict[str, Any] = {
            "method": "daowm",
            "variant": variant,
            "task": task,
            "seed": seed,
            "actor_dims": actor_dims,
            "critic_dims": critic_dims,
            "semi_implicit": semi_implicit,
            "use_grasp_gate": use_grasp_gate,
            "use_context": use_context,
            "use_heft_history": use_heft,
            "continuation_mode": cont_mode,
            "imagination_horizon": horizon,
            "actor_ema_state_dict": {
                k: v.detach().cpu() for k, v in actor_ema.ema.state_dict().items()
            },
            "actor_online_state_dict": {
                k: v.detach().cpu() for k, v in online_actor.state_dict().items()
            },
            "world_model_state_dict": {
                k: v.detach().cpu() for k, v in world_model.state_dict().items()
            },
            "critic_state_dict": {k: v.detach().cpu() for k, v in critic.state_dict().items()},
        }
        if include_replay_sample:
            sample_n = min(2048, num_envs * 8)
            init_sample = replay.sample_initial_states(batch_size=sample_n)
            bundle["pre_release_sample"] = {k: v.detach().cpu() for k, v in init_sample.items()}
        torch.save(bundle, path)

    history_path = run_dir / "metrics_history.jsonl"
    if history_path.exists():
        validate_output_write(history_path, mode=mode)
        history_path.unlink()

    best_ckpt_path = run_dir / "best_det_ckpt.pt"
    final_ckpt_path = run_dir / "final_ckpt.pt"
    is_diag_target = (
        task == "sphere_hoop"
        and seed == 42
        and variant in ("full", "ablation_no_grasp_gate", "ablation_no_structure")
    )
    mid_diag_iter = 1000 if total_iters >= 1000 else max(1, total_iters // 2)

    history_rows: list[dict[str, Any]] = []
    best_sr = -1.0
    best_err = float("inf")
    best_iter = 0

    def _eval_and_record(
        cur_iter: int, train_wall: float, window_ms: float, noisy_sr: float
    ) -> None:
        nonlocal best_sr, best_err, best_iter
        metrics = evaluate_episode_batch_metrics(
            task_cfg=task_cfg,
            condition="nominal",
            num_episodes=curve_eval_episodes,
            seed_base=CURVE_EVAL_SEED_BASE,
            batch_envs=curve_eval_env.num_envs,
            device=device_str,
            act_fn=lambda o, _t: actor_ema.act_eval(
                o["state"], o["goal"], o["context"], o["prev_action"]
            ),
            cached_env=curve_eval_env,
        )
        cur_det_sr = float(metrics["sr"])
        cur_det_err = float(metrics["err_cm_mean"])
        row = {
            "run_id": str(entry["run_id"]),
            "git_sha": git_sha,
            "gpu_name": gpu_name,
            "iter": cur_iter,
            "env_steps": int(total_env_steps),
            "train_wall_sec": round(float(train_wall), 4),
            "compile_wall_sec": compile_wall_sec,
            "ms_per_iter_window": round(float(window_ms), 4),
            "det_eval_sr": cur_det_sr,
            "det_feasible_sr": float(metrics["feasible_sr"]),
            "det_landing_err_cm": cur_det_err,
            "rolling_noisy_train_sr": round(float(noisy_sr), 6),
        }
        _append_history_row(history_path, row, mode=mode)
        history_rows.append(row)

        improved = (cur_det_sr > best_sr + 1e-9) or (
            abs(cur_det_sr - best_sr) <= 1e-9 and cur_det_err < best_err
        )
        if improved or not best_ckpt_path.exists():
            best_sr = cur_det_sr
            best_err = cur_det_err
            best_iter = cur_iter
            _save_ckpt_bundle(best_ckpt_path)

    # Checkpoint 0 evaluation prior to training loop.
    _eval_and_record(cur_iter=0, train_wall=0.0, window_ms=0.0, noisy_sr=0.0)

    obs = env.reset()
    thrower.resample()
    rolling_sr: deque[float] = deque(maxlen=5)
    window_latencies_ms: list[float] = []

    high_mult = float(opt_cfg.get("high_lr_multiplier", 1.35))
    trigger_sr = float(opt_cfg.get("decay_trigger_sr", 0.50))
    trigger_iter = int(opt_cfg.get("decay_trigger_iter", 650))
    decay_span = int(opt_cfg.get("decay_span_iters", 450))
    decay_start_iter: int | None = None

    warm_iters = min(40, max(1, total_iters // 4))
    use_cuda_graph = bool(use_cuda_graph_flag and dev.type == "cuda" and mode == "manuscript")
    graph_capture_iter = warm_iters + 5
    captured_graph: torch.cuda.CUDAGraph | None = None

    train_wall_sec = 0.0
    status = "COMPLETED"
    diverged_at_iter: int | None = None
    n_pure = max(1, int(0.88 * num_envs))

    for iteration in range(1, total_iters + 1):
        t_it0 = time.perf_counter()

        cur_sr = float(statistics.mean(rolling_sr)) if rolling_sr else 0.0
        if decay_start_iter is None and (cur_sr >= trigger_sr or iteration >= trigger_iter):
            decay_start_iter = iteration
        lr_mult = _compute_lr_multiplier(iteration, decay_start_iter, high_mult, decay_span)
        actor_opt.set_lr_multiplier(lr_mult)

        for _ in range(4):
            with torch.no_grad():
                expl_std = max(0.010, 0.035 * max(0.0, 1.0 - cur_sr))
                noise = expl_std * torch.randn((num_envs, env.ACTION_DIM), device=dev)
                noise[:, 7] *= 0.30
                pol_act = torch.clamp(
                    online_actor(obs["state"], obs["goal"], obs["context"], obs["prev_action"])
                    + noise,
                    -1.0,
                    1.0,
                )
                if n_pure < num_envs:
                    n_rem = num_envs - n_pure
                    n_whip = max(1, n_rem // 2)
                    whip_act = thrower.act(
                        obs["goal"], env.step_count, slice(n_pure, n_pure + n_whip)
                    )
                    wide_pol = torch.clamp(
                        pol_act[n_pure + n_whip :]
                        + 0.12 * torch.randn((n_rem - n_whip, env.ACTION_DIM), device=dev),
                        -1.0,
                        1.0,
                    )
                    act = torch.cat([pol_act[:n_pure], whip_act, wide_pol], dim=0)
                else:
                    act = pol_act

            next_obs, reward, done, info = env.step(act)
            replay.add(
                state=obs["state"],
                action=act,
                reward=reward,
                next_state=next_obs["state"],
                done=done,
                goal=obs["goal"],
                context=obs["context"],
                prev_action=obs["prev_action"],
            )
            total_env_steps += num_envs

            if torch.any(done):
                done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
                pure_done = done_ids[done_ids < n_pure]
                if pure_done.numel() > 0:
                    rolling_sr.append(
                        float(info["success"][pure_done].to(torch.float32).mean().item())
                    )
                next_obs = env.reset(done_ids)
                thrower.resample(done_ids)
            obs = next_obs

        if iteration <= warm_iters:
            for _ in range(wm_batches):
                seq_b = replay.sample_sequences(batch_size=wm_bs, seq_len=seq_len)
                wm_opt.zero_grad(set_to_none=False)
                w_loss, _, _ = world_model.compute_multistep_loss(
                    states=seq_b["states"],
                    actions=seq_b["actions"],
                    next_states=seq_b["next_states"],
                    contexts=seq_b["contexts"],
                    valid_mask=seq_b["valid_mask"],
                    decay_lambda=float(wm_cfg["decay_lambda"]),
                    vel_loss_weight=float(wm_cfg["vel_loss_weight"]),
                )
                w_loss.backward()
                wm_opt.step()
                wm_loss_buf.copy_(w_loss.detach())

            actor_opt.set_lr_multiplier(3.5)
            bc_bs = min(256, elite["state"].shape[0])
            for _ in range(4):
                e_idx = torch.randint(0, elite["state"].shape[0], (bc_bs,), device=dev)
                actor_opt.zero_grad(set_to_none=False)
                pred_a = online_actor(
                    elite["state"][e_idx],
                    elite["goal"][e_idx],
                    elite["context"][e_idx],
                    elite["prev_action"][e_idx],
                )
                bc_loss = torch.nn.functional.mse_loss(pred_a, elite["action"][e_idx])
                bc_loss.backward()
                actor_opt.step()
                actor_loss_buf.copy_(bc_loss.detach())

            if iteration == warm_iters:
                actor_ema.ema.load_state_dict(online_actor.state_dict())
                rolling_sr.clear()
            else:
                actor_ema.update_ema()
        elif use_cuda_graph and iteration == graph_capture_iter:
            wm_opt.zero_grad(set_to_none=True)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(dev)
            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream):
                for _ in range(3):
                    _learner_step()
            torch.cuda.current_stream().wait_stream(warmup_stream)
            torch.cuda.synchronize(dev)
            try:
                cand_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cand_graph, stream=warmup_stream):
                    _learner_step()
                torch.cuda.synchronize(dev)
                captured_graph = cand_graph
            except Exception:
                captured_graph = None
                use_cuda_graph = False
                torch.cuda.synchronize(dev)
                _learner_step()
        elif captured_graph is not None:
            captured_graph.replay()
        else:
            _learner_step()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_sec = time.perf_counter() - t_it0
        train_wall_sec += dt_sec
        window_latencies_ms.append(dt_sec * 1000.0)

        w_val = float(wm_loss_buf.item())
        a_val = float(actor_loss_buf.item())
        c_val = float(critic_loss_buf.item())
        if not (math.isfinite(w_val) and math.isfinite(a_val) and math.isfinite(c_val)) or (
            c_val > 1e6
        ):
            status = "DIVERGED"
            diverged_at_iter = iteration
            break

        if is_diag_target and iteration == mid_diag_iter:
            _save_ckpt_bundle(run_dir / "iter_1000.pt", include_replay_sample=True)

        if iteration % eval_every == 0:
            win_ms = float(statistics.median(window_latencies_ms)) if window_latencies_ms else 0.0
            window_latencies_ms.clear()
            noisy_now = float(statistics.mean(rolling_sr)) if rolling_sr else 0.0
            _eval_and_record(
                cur_iter=iteration,
                train_wall=train_wall_sec,
                window_ms=win_ms,
                noisy_sr=noisy_now,
            )

    if status == "DIVERGED":
        last_recorded_iter = int(history_rows[-1]["iter"])
        next_ckpt = ((last_recorded_iter // eval_every) + 1) * eval_every
        while next_ckpt <= total_iters:
            zero_row = {
                "run_id": str(entry["run_id"]),
                "git_sha": git_sha,
                "gpu_name": gpu_name,
                "iter": next_ckpt,
                "env_steps": int(total_env_steps),
                "train_wall_sec": round(float(train_wall_sec), 4),
                "compile_wall_sec": compile_wall_sec,
                "ms_per_iter_window": 0.0,
                "det_eval_sr": 0.0,
                "det_feasible_sr": 0.0,
                "det_landing_err_cm": 100.0,
                "rolling_noisy_train_sr": 0.0,
            }
            _append_history_row(history_path, zero_row, mode=mode)
            history_rows.append(zero_row)
            next_ckpt += eval_every
    else:
        _save_ckpt_bundle(final_ckpt_path, include_replay_sample=is_diag_target)

    expected_pts = (
        EVAL_POINTS_PER_RUN if mode == "manuscript" else ((total_iters // eval_every) + 1)
    )
    load_and_validate_metrics_history(
        history_path,
        expected_run_id=str(entry["run_id"]),
        expected_total_iters=total_iters,
        expected_points=expected_pts,
        forbid_5090=(mode == "manuscript"),
    )

    # Evaluate best_det_ckpt and final_ckpt across all 9 deterministic regimes.
    eval_actor = ResidualBallisticActor(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        action_dim=env.ACTION_DIM,
        hidden_dims=actor_dims,
        use_context=use_context,
        use_heft_history=use_heft,
    ).to(dev)
    eval_actor.eval()

    best_bundle = torch.load(best_ckpt_path, map_location=dev, weights_only=True)
    eval_actor.load_state_dict(best_bundle["actor_ema_state_dict"])
    final_bw = min(max(32, final_eval_episodes), max(64, num_envs), final_eval_episodes)
    final_eval_env = MJWarpBallisticEnv(
        env_config_from_dict(
            task_cfg, num_envs=final_bw, device=device_str, seed=FINAL_EVAL_SEED_BASE
        )
    )

    best_regimes: dict[str, Any] = {}
    for reg in EVAL_REGIMES:
        final_eval_env.cfg.perturbation_condition = reg
        best_regimes[reg] = evaluate_episode_batch_metrics(
            task_cfg=task_cfg,
            condition=reg,
            num_episodes=final_eval_episodes,
            seed_base=FINAL_EVAL_SEED_BASE,
            batch_envs=final_bw,
            device=device_str,
            act_fn=lambda o, _t: eval_actor(o["state"], o["goal"], o["context"], o["prev_action"]),
            cached_env=final_eval_env,
        )

    if seed == 42 and variant == "full":
        best_wm = DifferentiableWorldModel(
            state_dim=env.STATE_DIM,
            action_dim=env.ACTION_DIM,
            context_dim=env.cfg.context_dim,
            hidden_dim=int(wm_cfg["hidden_dim"]),
            num_blocks=int(wm_cfg["num_blocks"]),
            control_dt=env.cfg.control_dt,
            semi_implicit=semi_implicit,
            use_grasp_gate=use_grasp_gate,
            use_context=use_context,
            use_heft_history=use_heft,
        ).to(dev)
        best_wm.load_state_dict(best_bundle["world_model_state_dict"])
        best_wm.eval()
        _save_representative_rollout_npz(
            out_npz=run_dir / "representative_rollout.npz",
            task_cfg=task_cfg,
            actor=eval_actor,
            world_model=best_wm,
            device=device_str,
            gpu_name=gpu_name,
            git_sha=git_sha,
            mode=mode,
        )

    if status == "DIVERGED":
        final_regimes = _diverged_regime_dict(include_laas=False)
    elif best_iter == total_iters:
        final_regimes = {k: dict(v) for k, v in best_regimes.items()}
    else:
        final_bundle = torch.load(final_ckpt_path, map_location=dev, weights_only=True)
        eval_actor.load_state_dict(final_bundle["actor_ema_state_dict"])
        final_regimes = {}
        for reg in EVAL_REGIMES:
            final_eval_env.cfg.perturbation_condition = reg
            final_regimes[reg] = evaluate_episode_batch_metrics(
                task_cfg=task_cfg,
                condition=reg,
                num_episodes=final_eval_episodes,
                seed_base=FINAL_EVAL_SEED_BASE,
                batch_envs=final_bw,
                device=device_str,
                act_fn=lambda o, _t: eval_actor(
                    o["state"], o["goal"], o["context"], o["prev_action"]
                ),
                cached_env=final_eval_env,
            )

    inf_b64 = measure_policy_inference_ms(
        eval_actor, env.cfg.goal_dim, env.cfg.context_dim, dev, batch_size=64
    )
    inf_s1 = measure_policy_inference_ms(
        eval_actor, env.cfg.goal_dim, env.cfg.context_dim, dev, batch_size=1
    )
    it_85, gpuh_85 = interpolate_threshold_crossing(history_rows, threshold=0.85)

    return {
        "run_id": str(entry["run_id"]),
        "manifest_idx": int(entry["manifest_idx"]),
        "status": status,
        "diverged_at_iter": diverged_at_iter,
        "git_sha": git_sha,
        "gpu_name": gpu_name,
        "completed_iters": total_iters,
        "total_train_gpu_hours": round(float(train_wall_sec) / 3600.0, 6),
        "gpu_hours_to_85_det_sr": gpuh_85,
        "iters_to_85_det_sr": it_85,
        "inference_ms_batched64": inf_b64,
        "inference_ms_single1": inf_s1,
        "checkpoints": {
            "best_det_ckpt": {
                "selected_at_iter": best_iter,
                "regimes": best_regimes,
            },
            "final_ckpt": {
                "selected_at_iter": total_iters,
                "regimes": final_regimes,
            },
        },
    }


def _run_ppo_job(
    entry: dict[str, Any],
    run_dir: Path,
    mode: str,
    gpu_name: str,
    git_sha: str,
    num_envs: int,
    curve_eval_episodes: int,
    final_eval_episodes: int,
    device_str: str,
) -> dict[str, Any]:
    """Execute full `ppo_scratch` or `ppo_warmstart` job and 9-regime evaluation."""
    t_compile0 = time.perf_counter()
    task = str(entry["task"])
    seed = int(entry["seed"])
    total_iters = int(entry["total_iters"])
    eval_every = int(entry["eval_every"])
    overrides = dict(entry.get("config_overrides", {}))
    warmstart_bc = bool(overrides.get("warmstart_bc", entry["method"] == "ppo_warmstart"))
    freeze_iters_cfg = int(overrides.get("freeze_actor_iters", 40 if warmstart_bc else 0))

    seed_everything(seed, device=device_str)
    task_cfg = _load_yaml(f"configs/env/{task}.yaml")
    ppo_yaml = _load_yaml("configs/algo/ppo.yaml")
    pol_cfg = ppo_yaml["policy"]
    ppo_sub = ppo_yaml["ppo"]

    env = MJWarpBallisticEnv(
        env_config_from_dict(task_cfg, num_envs=num_envs, device=device_str, seed=seed)
    )
    curve_eval_env = MJWarpBallisticEnv(
        env_config_from_dict(
            task_cfg,
            num_envs=min(max(32, curve_eval_episodes), num_envs, curve_eval_episodes),
            device=device_str,
            seed=CURVE_EVAL_SEED_BASE,
            condition="nominal",
        )
    )
    dev = env.device
    actor_dims = tuple(int(x) for x in pol_cfg["actor_dims"])
    critic_dims = tuple(int(x) for x in pol_cfg["critic_dims"])

    policy = GaussianPPOActorCritic(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        action_dim=env.ACTION_DIM,
        actor_dims=actor_dims,
        critic_dims=critic_dims,
        init_log_std=float(pol_cfg.get("init_log_std", -0.5)),
        use_obs_norm=True,
    ).to(dev)

    warm_env_steps = 0
    freeze_iters = 0
    if warmstart_bc:
        # Exact 40-iteration scripted-elite BC checkpoint identical to DAO-WM actor warm-start.
        dao_opt_cfg = _load_yaml("configs/algo/dao_wm.yaml")["optim"]
        warm_actor = ResidualBallisticActor(
            state_dim=env.STATE_DIM,
            goal_dim=env.cfg.goal_dim,
            context_dim=env.cfg.context_dim,
            action_dim=env.ACTION_DIM,
            hidden_dims=actor_dims,
        ).to(dev)
        warm_opt = build_hybrid_optimizer(
            warm_actor,
            use_muon=True,
            muon_lr=float(dao_opt_cfg["muon_lr"]),
            muon_momentum=float(dao_opt_cfg["muon_momentum"]),
            newton_schulz_steps=int(dao_opt_cfg["newton_schulz_steps"]),
            adamw_lr=float(dao_opt_cfg["adamw_lr"]),
            weight_decay=float(dao_opt_cfg["weight_decay"]),
            device=dev,
        )
        warm_opt.set_lr_multiplier(3.5)
        thrower = ScriptedHeuristicThrower(task, num_envs=num_envs, device=dev)
        elite, warmup_traj = collect_warmup_and_elite_throw_batch(env, thrower)
        warm_env_steps = len(warmup_traj) * num_envs
        bc_iters = min(40, max(1, total_iters // 4))
        bc_bs = min(256, elite["state"].shape[0])
        for _ in range(bc_iters):
            for _ in range(4):
                e_idx = torch.randint(0, elite["state"].shape[0], (bc_bs,), device=dev)
                warm_opt.zero_grad(set_to_none=True)
                pred_a = warm_actor(
                    elite["state"][e_idx],
                    elite["goal"][e_idx],
                    elite["context"][e_idx],
                    elite["prev_action"][e_idx],
                )
                loss = torch.nn.functional.mse_loss(pred_a, elite["action"][e_idx])
                loss.backward()
                warm_opt.step()
        policy.load_warmstart_actor(warm_actor.state_dict())
        freeze_iters = min(freeze_iters_cfg, max(1, total_iters // 4))
    else:
        policy.apply_orthogonal_init()

    trainer = PPOTrainer(
        env=env,
        policy=policy,
        cfg=PPOConfig(
            horizon=int(ppo_sub["horizon"]),
            num_minibatches=int(ppo_sub["num_minibatches"]),
            update_epochs=int(ppo_sub["update_epochs"]),
            clip_eps=float(ppo_sub["clip_eps"]),
            discount_gamma=float(ppo_sub["discount_gamma"]),
            gae_lambda=float(ppo_sub["gae_lambda"]),
            vf_coef=float(ppo_sub["vf_coef"]),
            ent_coef=float(ppo_sub["ent_coef"]),
            max_grad_norm=float(ppo_sub["max_grad_norm"]),
            lr=float(ppo_sub["lr"]),
            target_kl=float(ppo_sub.get("target_kl", 0.01)),
            use_kl_adaptive_lr=True,
            freeze_actor_iters=freeze_iters,
            total_iterations=total_iters,
        ),
    )
    trainer.total_env_steps = warm_env_steps

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    compile_wall_sec = round(time.perf_counter() - t_compile0, 4)

    history_path = run_dir / "metrics_history.jsonl"
    if history_path.exists():
        validate_output_write(history_path, mode=mode)
        history_path.unlink()

    best_ckpt_path = run_dir / "best_det_ckpt.pt"
    final_ckpt_path = run_dir / "final_ckpt.pt"
    history_rows: list[dict[str, Any]] = []
    best_sr = -1.0
    best_err = float("inf")
    best_iter = 0

    def _save_ppo_ckpt(path: Path) -> None:
        validate_output_write(path, mode=mode)
        trainer.save_pt_checkpoint(path)

    def _eval_and_record(
        cur_iter: int, train_wall: float, window_ms: float, noisy_sr: float
    ) -> None:
        nonlocal best_sr, best_err, best_iter
        metrics = evaluate_episode_batch_metrics(
            task_cfg=task_cfg,
            condition="nominal",
            num_episodes=curve_eval_episodes,
            seed_base=CURVE_EVAL_SEED_BASE,
            batch_envs=curve_eval_env.num_envs,
            device=device_str,
            act_fn=lambda o, _t: trainer.policy.act_deterministic(
                o["state"], o["goal"], o["context"], o["prev_action"]
            ),
            cached_env=curve_eval_env,
        )
        cur_det_sr = float(metrics["sr"])
        cur_det_err = float(metrics["err_cm_mean"])
        row = {
            "run_id": str(entry["run_id"]),
            "git_sha": git_sha,
            "gpu_name": gpu_name,
            "iter": cur_iter,
            "env_steps": int(trainer.total_env_steps),
            "train_wall_sec": round(float(train_wall), 4),
            "compile_wall_sec": compile_wall_sec,
            "ms_per_iter_window": round(float(window_ms), 4),
            "det_eval_sr": cur_det_sr,
            "det_feasible_sr": float(metrics["feasible_sr"]),
            "det_landing_err_cm": cur_det_err,
            "rolling_noisy_train_sr": round(float(noisy_sr), 6),
        }
        _append_history_row(history_path, row, mode=mode)
        history_rows.append(row)

        improved = (cur_det_sr > best_sr + 1e-9) or (
            abs(cur_det_sr - best_sr) <= 1e-9 and cur_det_err < best_err
        )
        if improved or not best_ckpt_path.exists():
            best_sr = cur_det_sr
            best_err = cur_det_err
            best_iter = cur_iter
            _save_ppo_ckpt(best_ckpt_path)

    _eval_and_record(cur_iter=0, train_wall=0.0, window_ms=0.0, noisy_sr=0.0)

    train_wall_sec = 0.0
    window_latencies_ms: list[float] = []
    status = "COMPLETED"
    diverged_at_iter: int | None = None

    for iteration in range(1, total_iters + 1):
        t_it0 = time.perf_counter()
        stats = trainer.train_iteration()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_sec = time.perf_counter() - t_it0
        train_wall_sec += dt_sec
        window_latencies_ms.append(dt_sec * 1000.0)

        pg_val = float(stats["pg_loss"])
        vf_val = float(stats["vf_loss"])
        if not (math.isfinite(pg_val) and math.isfinite(vf_val)) or vf_val > 1e6:
            status = "DIVERGED"
            diverged_at_iter = iteration
            break

        if iteration % eval_every == 0:
            win_ms = float(statistics.median(window_latencies_ms)) if window_latencies_ms else 0.0
            window_latencies_ms.clear()
            _eval_and_record(
                cur_iter=iteration,
                train_wall=train_wall_sec,
                window_ms=win_ms,
                noisy_sr=float(stats["train_success_rate"]),
            )

    if status == "DIVERGED":
        last_recorded_iter = int(history_rows[-1]["iter"])
        next_ckpt = ((last_recorded_iter // eval_every) + 1) * eval_every
        while next_ckpt <= total_iters:
            zero_row = {
                "run_id": str(entry["run_id"]),
                "git_sha": git_sha,
                "gpu_name": gpu_name,
                "iter": next_ckpt,
                "env_steps": int(trainer.total_env_steps),
                "train_wall_sec": round(float(train_wall_sec), 4),
                "compile_wall_sec": compile_wall_sec,
                "ms_per_iter_window": 0.0,
                "det_eval_sr": 0.0,
                "det_feasible_sr": 0.0,
                "det_landing_err_cm": 100.0,
                "rolling_noisy_train_sr": 0.0,
            }
            _append_history_row(history_path, zero_row, mode=mode)
            history_rows.append(zero_row)
            next_ckpt += eval_every
    else:
        _save_ppo_ckpt(final_ckpt_path)

    expected_pts = (
        EVAL_POINTS_PER_RUN if mode == "manuscript" else ((total_iters // eval_every) + 1)
    )
    load_and_validate_metrics_history(
        history_path,
        expected_run_id=str(entry["run_id"]),
        expected_total_iters=total_iters,
        expected_points=expected_pts,
        forbid_5090=(mode == "manuscript"),
    )

    eval_policy = GaussianPPOActorCritic(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        action_dim=env.ACTION_DIM,
        actor_dims=actor_dims,
        critic_dims=critic_dims,
        use_obs_norm=True,
    ).to(dev)
    eval_policy.eval()

    best_bundle = torch.load(best_ckpt_path, map_location=dev, weights_only=True)
    eval_policy.load_state_dict(best_bundle["policy_state_dict"])
    eval_policy.use_actor_obs_norm = bool(best_bundle.get("use_actor_obs_norm", True))

    final_bw = min(max(32, final_eval_episodes), max(64, num_envs), final_eval_episodes)
    final_eval_env = MJWarpBallisticEnv(
        env_config_from_dict(
            task_cfg, num_envs=final_bw, device=device_str, seed=FINAL_EVAL_SEED_BASE
        )
    )
    best_regimes: dict[str, Any] = {}
    for reg in EVAL_REGIMES:
        final_eval_env.cfg.perturbation_condition = reg
        best_regimes[reg] = evaluate_episode_batch_metrics(
            task_cfg=task_cfg,
            condition=reg,
            num_episodes=final_eval_episodes,
            seed_base=FINAL_EVAL_SEED_BASE,
            batch_envs=final_bw,
            device=device_str,
            act_fn=lambda o, _t: eval_policy.act_deterministic(
                o["state"], o["goal"], o["context"], o["prev_action"]
            ),
            cached_env=final_eval_env,
        )

    if status == "DIVERGED":
        final_regimes = _diverged_regime_dict(include_laas=False)
    elif best_iter == total_iters:
        final_regimes = {k: dict(v) for k, v in best_regimes.items()}
    else:
        final_bundle = torch.load(final_ckpt_path, map_location=dev, weights_only=True)
        eval_policy.load_state_dict(final_bundle["policy_state_dict"])
        eval_policy.use_actor_obs_norm = bool(final_bundle.get("use_actor_obs_norm", True))
        final_regimes = {}
        for reg in EVAL_REGIMES:
            final_eval_env.cfg.perturbation_condition = reg
            final_regimes[reg] = evaluate_episode_batch_metrics(
                task_cfg=task_cfg,
                condition=reg,
                num_episodes=final_eval_episodes,
                seed_base=FINAL_EVAL_SEED_BASE,
                batch_envs=final_bw,
                device=device_str,
                act_fn=lambda o, _t: eval_policy.act_deterministic(
                    o["state"], o["goal"], o["context"], o["prev_action"]
                ),
                cached_env=final_eval_env,
            )

    inf_b64 = measure_policy_inference_ms(
        eval_policy.act_deterministic, env.cfg.goal_dim, env.cfg.context_dim, dev, batch_size=64
    )
    inf_s1 = measure_policy_inference_ms(
        eval_policy.act_deterministic, env.cfg.goal_dim, env.cfg.context_dim, dev, batch_size=1
    )
    it_85, gpuh_85 = interpolate_threshold_crossing(history_rows, threshold=0.85)

    return {
        "run_id": str(entry["run_id"]),
        "manifest_idx": int(entry["manifest_idx"]),
        "status": status,
        "diverged_at_iter": diverged_at_iter,
        "git_sha": git_sha,
        "gpu_name": gpu_name,
        "completed_iters": total_iters,
        "total_train_gpu_hours": round(float(train_wall_sec) / 3600.0, 6),
        "gpu_hours_to_85_det_sr": gpuh_85,
        "iters_to_85_det_sr": it_85,
        "inference_ms_batched64": inf_b64,
        "inference_ms_single1": inf_s1,
        "checkpoints": {
            "best_det_ckpt": {
                "selected_at_iter": best_iter,
                "regimes": best_regimes,
            },
            "final_ckpt": {
                "selected_at_iter": total_iters,
                "regimes": final_regimes,
            },
        },
    }


def _run_bc_job(
    entry: dict[str, Any],
    run_dir: Path,
    datasets_root: Path,
    mode: str,
    gpu_name: str,
    git_sha: str,
    num_envs: int,
    curve_eval_episodes: int,
    final_eval_episodes: int,
    device_str: str,
) -> dict[str, Any]:
    """Execute offline Residual-MLP `BC` / `AC-BC` job and 9-regime (+ LAAS) evaluation."""
    t_compile0 = time.perf_counter()
    task = str(entry["task"])
    seed = int(entry["seed"])
    total_iters = int(entry["total_iters"])
    eval_every = int(entry["eval_every"])
    overrides = dict(entry.get("config_overrides", {}))

    dataset_kind = str(overrides.get("dataset_kind", "scripted_elite"))
    chunk_horizon = int(overrides.get("chunk_horizon", 16))
    delay_steps = int(overrides.get("inference_delay_steps", 4))
    eval_laas = bool(overrides.get("eval_laas", entry["method"] == "acbc_oracle_delayed"))

    seed_everything(seed, device=device_str)
    task_cfg = _load_yaml(f"configs/env/{task}.yaml")

    ds_path = datasets_root / task / f"{dataset_kind}.pt"
    if not ds_path.exists():
        if dataset_kind == "scripted_elite":
            from scripts.phase3_build_bc_datasets import build_scripted_elite_dataset

            smoke_trajs = 128 if mode == "smoketest" else 32768
            build_scripted_elite_dataset(
                task=task,
                out_path=ds_path,
                num_trajs=smoke_trajs,
                num_envs=num_envs,
                device=device_str,
                mode=mode,
                gpu_name=gpu_name,
                seed=42,
            )
        else:
            raise FileNotFoundError(
                f"Required demonstration dataset {ds_path} not found. "
                "Run scripts/phase3_build_bc_datasets.py prior to oracle BC jobs."
            )

    dataset = torch.load(ds_path, map_location="cpu", weights_only=True)
    curve_eval_env = MJWarpBallisticEnv(
        env_config_from_dict(
            task_cfg,
            num_envs=min(max(32, curve_eval_episodes), num_envs, curve_eval_episodes),
            device=device_str,
            seed=CURVE_EVAL_SEED_BASE,
            condition="nominal",
        )
    )
    dev = curve_eval_env.device
    goal_dim = curve_eval_env.cfg.goal_dim
    ctx_dim = curve_eval_env.cfg.context_dim

    policy = ResidualMLPChunkPolicy(
        state_dim=29,
        goal_dim=goal_dim,
        context_dim=ctx_dim,
        action_dim=8,
        hidden_dim=512,
        num_blocks=4,
        chunk_horizon=chunk_horizon,
        inference_delay_steps=delay_steps,
    ).to(dev)
    bc_cfg = BCChunkConfig(
        chunk_horizon=chunk_horizon,
        inference_delay_steps=delay_steps,
        batch_size=256 if mode == "smoketest" else 1024,
        total_iters=total_iters,
    )
    trainer = BCChunkTrainer(policy=policy, dataset=dataset, cfg=bc_cfg, device=dev)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    compile_wall_sec = round(time.perf_counter() - t_compile0, 4)

    history_path = run_dir / "metrics_history.jsonl"
    if history_path.exists():
        validate_output_write(history_path, mode=mode)
        history_path.unlink()

    best_ckpt_path = run_dir / "best_det_ckpt.pt"
    final_ckpt_path = run_dir / "final_ckpt.pt"
    history_rows: list[dict[str, Any]] = []
    best_sr = -1.0
    best_err = float("inf")
    best_iter = 0

    def _save_bc_ckpt(path: Path) -> None:
        validate_output_write(path, mode=mode)
        trainer.save_checkpoint(path)

    def _eval_and_record(cur_iter: int, train_wall: float, window_ms: float) -> None:
        nonlocal best_sr, best_err, best_iter
        trainer.policy.eval()
        metrics = evaluate_episode_batch_metrics(
            task_cfg=task_cfg,
            condition="nominal",
            num_episodes=curve_eval_episodes,
            seed_base=CURVE_EVAL_SEED_BASE,
            batch_envs=curve_eval_env.num_envs,
            device=device_str,
            act_fn=lambda o, _t: trainer.policy.act_step(
                o["state"], o["goal"], o["context"], o["prev_action"], laas=False
            ),
            reset_policy_fn=lambda bw: trainer.policy.reset_chunk_buffer(bw, device=dev),
            cached_env=curve_eval_env,
        )
        cur_det_sr = float(metrics["sr"])
        cur_det_err = float(metrics["err_cm_mean"])
        row = {
            "run_id": str(entry["run_id"]),
            "git_sha": git_sha,
            "gpu_name": gpu_name,
            "iter": cur_iter,
            "env_steps": int(trainer.dataset_env_steps),
            "train_wall_sec": round(float(train_wall), 4),
            "compile_wall_sec": compile_wall_sec,
            "ms_per_iter_window": round(float(window_ms), 4),
            "det_eval_sr": cur_det_sr,
            "det_feasible_sr": float(metrics["feasible_sr"]),
            "det_landing_err_cm": cur_det_err,
            "rolling_noisy_train_sr": cur_det_sr,
        }
        _append_history_row(history_path, row, mode=mode)
        history_rows.append(row)

        improved = (cur_det_sr > best_sr + 1e-9) or (
            abs(cur_det_sr - best_sr) <= 1e-9 and cur_det_err < best_err
        )
        if improved or not best_ckpt_path.exists():
            best_sr = cur_det_sr
            best_err = cur_det_err
            best_iter = cur_iter
            _save_bc_ckpt(best_ckpt_path)

    _eval_and_record(cur_iter=0, train_wall=0.0, window_ms=0.0)

    train_wall_sec = 0.0
    window_latencies_ms: list[float] = []
    status = "COMPLETED"
    diverged_at_iter: int | None = None

    for iteration in range(1, total_iters + 1):
        t_it0 = time.perf_counter()
        step_stats = trainer.train_step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_sec = time.perf_counter() - t_it0
        train_wall_sec += dt_sec
        window_latencies_ms.append(dt_sec * 1000.0)

        if not math.isfinite(float(step_stats["bc_loss"])):
            status = "DIVERGED"
            diverged_at_iter = iteration
            break

        if iteration % eval_every == 0:
            win_ms = float(statistics.median(window_latencies_ms)) if window_latencies_ms else 0.0
            window_latencies_ms.clear()
            _eval_and_record(cur_iter=iteration, train_wall=train_wall_sec, window_ms=win_ms)

    if status == "DIVERGED":
        last_recorded_iter = int(history_rows[-1]["iter"])
        next_ckpt = ((last_recorded_iter // eval_every) + 1) * eval_every
        while next_ckpt <= total_iters:
            zero_row = {
                "run_id": str(entry["run_id"]),
                "git_sha": git_sha,
                "gpu_name": gpu_name,
                "iter": next_ckpt,
                "env_steps": int(trainer.dataset_env_steps),
                "train_wall_sec": round(float(train_wall_sec), 4),
                "compile_wall_sec": compile_wall_sec,
                "ms_per_iter_window": 0.0,
                "det_eval_sr": 0.0,
                "det_feasible_sr": 0.0,
                "det_landing_err_cm": 100.0,
                "rolling_noisy_train_sr": 0.0,
            }
            _append_history_row(history_path, zero_row, mode=mode)
            history_rows.append(zero_row)
            next_ckpt += eval_every
    else:
        _save_bc_ckpt(final_ckpt_path)

    expected_pts = (
        EVAL_POINTS_PER_RUN if mode == "manuscript" else ((total_iters // eval_every) + 1)
    )
    load_and_validate_metrics_history(
        history_path,
        expected_run_id=str(entry["run_id"]),
        expected_total_iters=total_iters,
        expected_points=expected_pts,
        forbid_5090=(mode == "manuscript"),
    )

    eval_pol = ResidualMLPChunkPolicy(
        state_dim=29,
        goal_dim=goal_dim,
        context_dim=ctx_dim,
        action_dim=8,
        hidden_dim=512,
        num_blocks=4,
        chunk_horizon=chunk_horizon,
        inference_delay_steps=delay_steps,
    ).to(dev)
    eval_pol.eval()

    final_bw = min(max(32, final_eval_episodes), max(64, num_envs), final_eval_episodes)
    final_eval_env = MJWarpBallisticEnv(
        env_config_from_dict(
            task_cfg, num_envs=final_bw, device=device_str, seed=FINAL_EVAL_SEED_BASE
        )
    )

    def _eval_nine_regimes(ckpt_file: Path) -> dict[str, Any]:
        bundle = torch.load(ckpt_file, map_location=dev, weights_only=True)
        eval_pol.load_state_dict(bundle["policy_state_dict"])
        regimes_out: dict[str, Any] = {}
        for reg in EVAL_REGIMES:
            final_eval_env.cfg.perturbation_condition = reg
            std_m = evaluate_episode_batch_metrics(
                task_cfg=task_cfg,
                condition=reg,
                num_episodes=final_eval_episodes,
                seed_base=FINAL_EVAL_SEED_BASE,
                batch_envs=final_bw,
                device=device_str,
                act_fn=lambda o, _t: eval_pol.act_step(
                    o["state"], o["goal"], o["context"], o["prev_action"], laas=False
                ),
                reset_policy_fn=lambda bw: eval_pol.reset_chunk_buffer(bw, device=dev),
                cached_env=final_eval_env,
            )
            if eval_laas:
                laas_m = evaluate_episode_batch_metrics(
                    task_cfg=task_cfg,
                    condition=reg,
                    num_episodes=final_eval_episodes,
                    seed_base=FINAL_EVAL_SEED_BASE,
                    batch_envs=final_bw,
                    device=device_str,
                    act_fn=lambda o, _t: eval_pol.act_step(
                        o["state"], o["goal"], o["context"], o["prev_action"], laas=True
                    ),
                    reset_policy_fn=lambda bw: eval_pol.reset_chunk_buffer(bw, device=dev),
                    cached_env=final_eval_env,
                )
                std_m["laas_sr"] = laas_m["sr"]
                std_m["laas_feasible_sr"] = laas_m["feasible_sr"]
            regimes_out[reg] = std_m
        return regimes_out

    best_regimes = _eval_nine_regimes(best_ckpt_path)
    if status == "DIVERGED":
        final_regimes = _diverged_regime_dict(include_laas=eval_laas)
    elif best_iter == total_iters:
        final_regimes = {k: dict(v) for k, v in best_regimes.items()}
    else:
        final_regimes = _eval_nine_regimes(final_ckpt_path)

    inf_b64 = measure_policy_inference_ms(
        eval_pol.forward_chunk, goal_dim, ctx_dim, dev, batch_size=64
    )
    inf_s1 = measure_policy_inference_ms(
        eval_pol.forward_chunk, goal_dim, ctx_dim, dev, batch_size=1
    )
    it_85, gpuh_85 = interpolate_threshold_crossing(history_rows, threshold=0.85)

    return {
        "run_id": str(entry["run_id"]),
        "manifest_idx": int(entry["manifest_idx"]),
        "status": status,
        "diverged_at_iter": diverged_at_iter,
        "git_sha": git_sha,
        "gpu_name": gpu_name,
        "completed_iters": total_iters,
        "total_train_gpu_hours": round(float(train_wall_sec) / 3600.0, 6),
        "gpu_hours_to_85_det_sr": gpuh_85,
        "iters_to_85_det_sr": it_85,
        "inference_ms_batched64": inf_b64,
        "inference_ms_single1": inf_s1,
        "checkpoints": {
            "best_det_ckpt": {
                "selected_at_iter": best_iter,
                "regimes": best_regimes,
            },
            "final_ckpt": {
                "selected_at_iter": total_iters,
                "regimes": final_regimes,
            },
        },
    }


def execute_manifest_entry(
    entry: dict[str, Any],
    mode: str,
    runs_root: Path,
    datasets_root: Path,
    expected_gpu: str | None = None,
    num_envs_override: int | None = None,
    curve_eval_episodes_override: int | None = None,
    final_eval_episodes_override: int | None = None,
    device_str: str = "cuda",
    use_cuda_graph: bool = True,
    cleanup_weights: bool = False,
) -> Path:
    """Execute one validated manifest job idempotently and atomically write `eval_summary.json`.

    Args:
        entry: Contract A job dictionary.
        mode: `'smoketest'` or `'manuscript'`.
        runs_root: Root directory under which `<run_id>/` is created.
        datasets_root: Root directory containing `<task>/{scripted_elite,oracle_expert}.pt`.
        expected_gpu: Required GPU model substring in `'manuscript'` mode.
        num_envs_override: Optional parallel simulation count override for smoke runs.
        curve_eval_episodes_override: Optional curve eval episode count override for smoke runs.
        final_eval_episodes_override: Optional final eval episode count override for smoke runs.
        device_str: Target PyTorch device string.
        use_cuda_graph: Enable CUDA graph learner capture in manuscript mode.
        cleanup_weights: Delete `.pt` checkpoint weights after writing `eval_summary.json`.

    Returns:
        Path to `runs_root / run_id / "eval_summary.json"`.
    """
    run_id = str(entry["run_id"])
    total_iters = int(entry["total_iters"])
    run_dir = (runs_root / run_id).resolve()
    summary_path = run_dir / "eval_summary.json"

    gpu_name = enforce_hardware_quarantine(
        mode=mode,
        output_paths=[run_dir],
        expected_gpu=expected_gpu,
    )

    # Idempotent full-completion check.
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            validate_eval_summary(
                existing,
                expected_run_id=run_id,
                expected_manifest_idx=int(entry["manifest_idx"]),
                expected_total_iters=total_iters,
                forbid_5090=(mode == "manuscript"),
            )
            if existing.get("status") in ("COMPLETED", "DIVERGED") and (
                int(existing.get("completed_iters", -1)) == total_iters
            ):
                print(f"[Idempotent Skip] {run_id} already finished ({existing['status']}).")
                return summary_path
        except Exception:
            pass

    if mode == "manuscript":
        num_envs = N_WORLDS
        curve_eps = CURVE_EVAL_EPISODES
        final_eps = FINAL_EVAL_EPISODES
    else:
        num_envs = int(num_envs_override) if num_envs_override is not None else 128
        curve_eps = (
            int(curve_eval_episodes_override) if curve_eval_episodes_override is not None else 32
        )
        final_eps = (
            int(final_eval_episodes_override) if final_eval_episodes_override is not None else 32
        )

    git_sha = get_git_sha()
    method = str(entry["method"])

    if method == "daowm":
        summary = _run_daowm_job(
            entry=entry,
            run_dir=run_dir,
            mode=mode,
            gpu_name=gpu_name,
            git_sha=git_sha,
            num_envs=num_envs,
            curve_eval_episodes=curve_eps,
            final_eval_episodes=final_eps,
            device_str=device_str,
            use_cuda_graph_flag=use_cuda_graph,
        )
    elif method in ("ppo_scratch", "ppo_warmstart"):
        summary = _run_ppo_job(
            entry=entry,
            run_dir=run_dir,
            mode=mode,
            gpu_name=gpu_name,
            git_sha=git_sha,
            num_envs=num_envs,
            curve_eval_episodes=curve_eps,
            final_eval_episodes=final_eps,
            device_str=device_str,
        )
    elif method in (
        "acbc_scripted_delayed",
        "bc_oracle_closedloop",
        "acbc_oracle_nodelay",
        "acbc_oracle_delayed",
    ):
        summary = _run_bc_job(
            entry=entry,
            run_dir=run_dir,
            datasets_root=datasets_root,
            mode=mode,
            gpu_name=gpu_name,
            git_sha=git_sha,
            num_envs=num_envs,
            curve_eval_episodes=curve_eps,
            final_eval_episodes=final_eps,
            device_str=device_str,
        )
    else:
        raise ValueError(f"Unsupported method {method!r} in manifest entry {run_id!r}.")

    validate_eval_summary(
        summary,
        expected_run_id=run_id,
        expected_manifest_idx=int(entry["manifest_idx"]),
        expected_total_iters=total_iters,
        require_laas=(method == "acbc_oracle_delayed"),
        forbid_5090=(mode == "manuscript"),
    )
    atomic_write_json(summary_path, summary, mode=mode)

    if cleanup_weights:
        for pt_file in run_dir.glob("*.pt"):
            pt_file.unlink(missing_ok=True)

    return summary_path


def main() -> None:
    """CLI entry point for SLURM array jobs and local pre-flight smoke verification."""
    parser = argparse.ArgumentParser(description="Execute one DAO-WM benchmark/ablation job.")
    parser.add_argument(
        "--mode", type=str, choices=("smoketest", "manuscript"), default="manuscript"
    )
    parser.add_argument("--manifest", type=str, default="configs/phase3_unity_manifest.jsonl")
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--expected-gpu", type=str, default=None)
    parser.add_argument("--runs-root", type=str, default=None)
    parser.add_argument("--datasets-root", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--total-iters", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--curve-eval-episodes", type=int, default=None)
    parser.add_argument("--final-eval-episodes", type=int, default=None)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--cleanup-weights", action="store_true")
    # Optional standalone smoke flags when running without a manifest line:
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--task", type=str, default="sphere_hoop")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "smoketest":
        smoke_base = get_smoke_root()
        runs_root = Path(args.runs_root).resolve() if args.runs_root else (smoke_base / "runs")
        datasets_root = (
            Path(args.datasets_root).resolve() if args.datasets_root else (smoke_base / "datasets")
        )
    else:
        runs_root = Path(args.runs_root).resolve() if args.runs_root else get_work_root("runs")
        datasets_root = (
            Path(args.datasets_root).resolve() if args.datasets_root else get_work_root("datasets")
        )

    # Enforce hardware quarantine upfront before loading any heavy assets.
    enforce_hardware_quarantine(
        mode=args.mode,
        output_paths=[runs_root],
        expected_gpu=args.expected_gpu,
    )

    if args.index is not None:
        entries = load_and_validate_manifest(
            args.manifest, require_full_270=(args.mode == "manuscript")
        )
        if not (0 <= args.index < len(entries)):
            raise IndexError(f"Manifest index {args.index} out of range [0, {len(entries) - 1}].")
        entry = dict(entries[args.index])
        if args.mode == "smoketest":
            if args.total_iters is not None:
                entry["total_iters"] = int(args.total_iters)
            if args.eval_every is not None:
                entry["eval_every"] = int(args.eval_every)
    elif args.method is not None and args.mode == "smoketest":
        tot = int(args.total_iters) if args.total_iters is not None else 100
        ev = int(args.eval_every) if args.eval_every is not None else 50
        var = str(args.variant or ("full" if args.method == "daowm" else args.method))
        suite = "ablation" if var.startswith("ablation_") else "main_benchmark"
        prefix = "abl" if suite == "ablation" else "main"
        tok = var if suite == "ablation" else args.method
        entry = {
            "manifest_idx": 0,
            "run_id": f"{prefix}__{tok}__{args.task}__s{args.seed}",
            "suite": suite,
            "method": args.method,
            "variant": var,
            "task": args.task,
            "seed": int(args.seed),
            "total_iters": tot,
            "eval_every": ev,
            "config_overrides": {},
        }
        if tot // ev + 1 == EVAL_POINTS_PER_RUN:
            validate_manifest_entry(entry)
    else:
        print("Error: --index (or --method in --mode smoketest) is required.", file=sys.stderr)
        sys.exit(2)

    out = execute_manifest_entry(
        entry=entry,
        mode=args.mode,
        runs_root=runs_root,
        datasets_root=datasets_root,
        expected_gpu=args.expected_gpu,
        num_envs_override=args.num_envs,
        curve_eval_episodes_override=args.curve_eval_episodes,
        final_eval_episodes_override=args.final_eval_episodes,
        device_str=args.device,
        use_cuda_graph=(not args.no_cuda_graph),
        cleanup_weights=args.cleanup_weights,
    )
    print(f"Completed job {entry['run_id']} -> {out}")


if __name__ == "__main__":
    main()
