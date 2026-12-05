"""Unified Hydra training entry point for DAO-WM, Model-Free PPO, and DynamicVLA."""

from __future__ import annotations

import statistics
import time
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import torch
import yaml
from safetensors.torch import save_file

from dao_wm.baselines.ppo_trainer import PPOConfig, PPOTrainer
from dao_wm.envs.mjwarp_env import MJWarpBallisticEnv, env_config_from_dict
from dao_wm.models.actor_critic import (
    GaussianPPOActorCritic,
    ImaginedValueCritic,
    PolicyWithEMA,
    ResidualBallisticActor,
)
from dao_wm.models.world_model import DifferentiableWorldModel
from dao_wm.optim.bptt import BPTTConfig, compute_imagined_bptt_losses
from dao_wm.optim.muon import build_hybrid_optimizer
from dao_wm.utils.logger import TrainingTelemetryLogger
from dao_wm.utils.replay_buffer import SequenceReplayBuffer
from dao_wm.utils.seeding import seed_everything


def _to_plain_data(obj: Any) -> Any:
    """Recursively convert nested Hydra config nodes into standard Python containers."""
    if isinstance(obj, Mapping):
        return {str(k): _to_plain_data(v) for k, v in obj.items()}
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return [_to_plain_data(v) for v in obj]
    return obj


def _compute_lr_multiplier(
    iteration: int,
    decay_start_iter: int | None,
    high_mult: float,
    span_iters: int,
    low_mult: float = 0.25,
) -> float:
    """Evaluate piecewise-linear learning rate multiplier from high_mult down to low_mult."""
    if decay_start_iter is None or iteration <= decay_start_iter:
        return float(high_mult)
    progress = min(1.0, float(iteration - decay_start_iter) / float(max(1, span_iters)))
    return float(high_mult + progress * (low_mult - high_mult))


def _build_environment(cfg_dict: dict[str, Any]) -> Any:
    """Instantiate either MuJoCo Warp or Isaac Lab batched environment."""
    sim_name = str(cfg_dict.get("simulator", "mjwarp"))
    cluster_cfg = cfg_dict["cluster"]
    env_cfg = env_config_from_dict(
        cfg_dict["env"],
        num_envs=int(cluster_cfg["num_envs"]),
        device=str(cluster_cfg["device"]),
        seed=int(cfg_dict["seed"]),
    )
    if sim_name == "isaac_lab":
        from dao_wm.envs.isaac_env import IsaacBallisticEnv

        return IsaacBallisticEnv(env_cfg, headless=bool(cfg_dict.get("headless", True)))
    return MJWarpBallisticEnv(env_cfg)


def _save_dao_wm_checkpoints(
    out_dir: Path,
    world_model: DifferentiableWorldModel,
    actor_ema: PolicyWithEMA,
    critic: ImaginedValueCritic,
    metadata: dict[str, Any],
) -> None:
    """Persist world model, EMA actor, online actor, critic, and YAML metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in actor_ema.ema.state_dict().items()},
        str(out_dir / "actor_ema.safetensors"),
    )
    save_file(
        {k: v.contiguous() for k, v in actor_ema.online.state_dict().items()},
        str(out_dir / "actor_online.safetensors"),
    )
    save_file(
        {k: v.contiguous() for k, v in world_model.state_dict().items()},
        str(out_dir / "world_model.safetensors"),
    )
    save_file(
        {k: v.contiguous() for k, v in critic.state_dict().items()},
        str(out_dir / "critic.safetensors"),
    )
    with (out_dir / "run_metadata.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(metadata, fh, sort_keys=False)


def _train_dao_wm(cfg_dict: dict[str, Any], env: Any, logger: TrainingTelemetryLogger) -> None:
    """Execute joint world-model learning and H-step imagined BPTT policy optimization."""
    algo_cfg = cfg_dict["algo"]
    wm_cfg = algo_cfg["world_model"]
    pol_cfg = algo_cfg["policy"]
    opt_cfg = algo_cfg["optim"]
    ctx_cfg = algo_cfg["context"]
    cluster_cfg = cfg_dict["cluster"]

    dev = env.device
    use_ctx = bool(ctx_cfg.get("use_context", True))
    use_heft = bool(ctx_cfg.get("use_heft_history", True))

    world_model = DifferentiableWorldModel(
        state_dim=env.STATE_DIM,
        action_dim=env.ACTION_DIM,
        context_dim=env.cfg.context_dim,
        hidden_dim=int(wm_cfg["hidden_dim"]),
        num_blocks=int(wm_cfg["num_blocks"]),
        control_dt=env.cfg.control_dt,
        semi_implicit=bool(wm_cfg.get("semi_implicit", True)),
        use_context=use_ctx,
        use_heft_history=use_heft,
    ).to(dev)

    online_actor = ResidualBallisticActor(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        action_dim=env.ACTION_DIM,
        hidden_dims=tuple(int(x) for x in pol_cfg["actor_dims"]),
        use_context=use_ctx,
        use_heft_history=use_heft,
    ).to(dev)
    actor_ema = PolicyWithEMA(online_actor, tau_ema=float(pol_cfg.get("ema_tau", 0.99))).to(dev)

    critic = ImaginedValueCritic(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        hidden_dims=tuple(int(x) for x in pol_cfg["critic_dims"]),
        use_context=use_ctx,
        use_heft_history=use_heft,
    ).to(dev)

    wm_opt = build_hybrid_optimizer(
        world_model,
        use_muon=bool(opt_cfg.get("use_muon", True)),
        muon_lr=float(opt_cfg["muon_lr"]),
        muon_momentum=float(opt_cfg["muon_momentum"]),
        newton_schulz_steps=int(opt_cfg["newton_schulz_steps"]),
        adamw_lr=float(opt_cfg["adamw_lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        device=dev,
    )
    actor_opt = build_hybrid_optimizer(
        online_actor,
        use_muon=bool(opt_cfg.get("use_muon", True)),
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

    replay = SequenceReplayBuffer(
        capacity_steps=int(cluster_cfg["replay_capacity_steps"]),
        num_envs=env.num_envs,
        state_dim=env.STATE_DIM,
        action_dim=env.ACTION_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        device=dev,
    )

    kappa_raw = opt_cfg.get("cotangent_clip_kappa", 3.0)
    kappa = float("inf") if str(kappa_raw).lower() in ("inf", "none") else float(kappa_raw)
    orient_w = (
        float(pol_cfg.get("orientation_loss_weight", 0.25)) if env.cfg.name == "disc_slot" else 0.0
    )
    bptt_cfg = BPTTConfig(
        horizon=int(pol_cfg["imagination_horizon"]),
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
    wm_bs = min(int(wm_cfg["batch_size"]), env.num_envs * 4)
    imag_bs = min(int(pol_cfg["imagination_batch_size"]), env.num_envs * 4)

    # Warm-up replay buffer with broad swing-and-release exploration across workspace
    # so world model observes contact release & aerial flight prior to BPTT optimization.
    obs = env.reset()
    total_env_steps = 0
    warmup_steps = max(seq_len + 4, env.cfg.episode_steps)
    amp_min = 0.76 if env.cfg.name == "disc_slot" else 0.55
    amp_span = 1.0 - amp_min
    whip_amp_env = amp_min + amp_span * torch.rand(env.num_envs, device=dev)
    yaw_env = (torch.rand(env.num_envs, device=dev) - 0.5) * 1.10
    rel_step_env = torch.randint(12, 17, (env.num_envs,), device=dev)

    def _exploratory_whip_action(cur_obs: dict[str, torch.Tensor]) -> torch.Tensor:
        g_xyz = cur_obs["goal"][:, :3]
        yaw_goal = torch.atan2(g_xyz[:, 1], g_xyz[:, 0])
        yaw = torch.clamp(0.65 * yaw_goal + 0.35 * yaw_env, -0.95, 0.95)
        amp = whip_amp_env
        sc = env.step_count
        a_out = torch.zeros((env.num_envs, env.ACTION_DIM), device=dev)
        a_out[:, 0] = yaw
        is_windup = sc < 6
        a5_whip = 0.72 if env.cfg.name == "disc_slot" else 0.94
        a_out[:, 1] = torch.where(is_windup, -0.68 * amp, 0.88 * amp)
        a_out[:, 3] = torch.where(is_windup, -0.52 * amp, 0.95 * amp)
        a_out[:, 5] = torch.where(is_windup, -0.55 * amp, a5_whip * amp)
        a_out[:, 7] = torch.where(sc >= rel_step_env, 0.92, -0.88)
        return torch.clamp(
            a_out + 0.08 * torch.randn((env.num_envs, env.ACTION_DIM), device=dev), -1.0, 1.0
        )

    ep_s_list: list[torch.Tensor] = []
    ep_g_list: list[torch.Tensor] = []
    ep_c_list: list[torch.Tensor] = []
    ep_pa_list: list[torch.Tensor] = []
    ep_a_list: list[torch.Tensor] = []
    last_info: dict[str, torch.Tensor] = {}

    for step_w in range(warmup_steps):
        with torch.no_grad():
            act = _exploratory_whip_action(obs)
        if step_w < 24:
            ep_s_list.append(obs["state"].clone())
            ep_g_list.append(obs["goal"].clone())
            ep_c_list.append(obs["context"].clone())
            ep_pa_list.append(obs["prev_action"].clone())
            ep_a_list.append(act.clone())
        next_obs, reward, done, last_info = env.step(act)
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
        total_env_steps += env.num_envs
        if torch.any(done):
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            next_obs = env.reset(done_ids)
            whip_amp_env[done_ids] = amp_min + amp_span * torch.rand(done_ids.numel(), device=dev)
            yaw_env[done_ids] = (torch.rand(done_ids.numel(), device=dev) - 0.5) * 1.10
            rel_step_env[done_ids] = torch.randint(12, 17, (done_ids.numel(),), device=dev)
        obs = next_obs

    k_elite = max(1, env.num_envs // 4)
    _, elite_envs = torch.topk(-last_info["landing_error_cm"], k=k_elite)
    elite_s = torch.stack(ep_s_list, dim=0)[:, elite_envs].reshape(-1, env.STATE_DIM)
    elite_g = torch.stack(ep_g_list, dim=0)[:, elite_envs].reshape(-1, env.cfg.goal_dim)
    elite_c = torch.stack(ep_c_list, dim=0)[:, elite_envs].reshape(-1, env.cfg.context_dim)
    elite_pa = torch.stack(ep_pa_list, dim=0)[:, elite_envs].reshape(-1, env.ACTION_DIM)
    elite_a = torch.stack(ep_a_list, dim=0)[:, elite_envs].reshape(-1, env.ACTION_DIM)

    loss_1_buf = torch.zeros((), device=dev)
    loss_8_buf = torch.zeros((), device=dev)
    pre_clip_buf = torch.zeros((), device=dev)

    def _learner_step() -> None:
        """Single learner update step suitable for eager execution or CUDAGraph capture."""
        for _ in range(wm_batches):
            seq_batch = replay.sample_sequences(batch_size=wm_bs, seq_len=seq_len)
            wm_opt.zero_grad(set_to_none=False)
            wm_loss, l1, lk = world_model.compute_multistep_loss(
                states=seq_batch["states"],
                actions=seq_batch["actions"],
                next_states=seq_batch["next_states"],
                contexts=seq_batch["contexts"],
                valid_mask=seq_batch["valid_mask"],
                decay_lambda=float(wm_cfg["decay_lambda"]),
                vel_loss_weight=float(wm_cfg["vel_loss_weight"]),
            )
            wm_loss.backward()
            wm_opt.step()
            loss_1_buf.copy_(l1)
            loss_8_buf.copy_(lk)

        for _ in range(2):
            imag_init = replay.sample_initial_states(batch_size=imag_bs)
            actor_opt.zero_grad(set_to_none=False)
            critic_opt.zero_grad(set_to_none=False)

            actor_loss, critic_loss, _ = compute_imagined_bptt_losses(
                world_model=world_model,
                actor=online_actor,
                critic=critic,
                init_state=imag_init["state"],
                goal=imag_init["goal"],
                context=imag_init["context"],
                init_prev_action=imag_init["prev_action"],
                cfg=bptt_cfg,
                pre_clip_norm_buffer=pre_clip_buf,
            )
            actor_loss.backward()
            actor_opt.step()

            # Clear actor-pass cotangents accumulated on critic weights before TD(lambda) update.
            critic_opt.zero_grad(set_to_none=False)
            critic_loss.backward()
            critic_opt.step()
            actor_ema.update_ema()

    use_cuda_graph = bool(
        dev.type == "cuda"
        and cluster_cfg.get("cuda_graph", False)
        and cfg_dict.get("cuda_graph", True)
    )
    captured_graph: torch.cuda.CUDAGraph | None = None

    max_iters = cfg_dict.get("max_iterations")
    max_iters_int = int(max_iters) if max_iters is not None else 4000
    max_gpu_hours = float(cfg_dict.get("max_gpu_hours", 1.5))
    num_gpus = int(cluster_cfg.get("num_gpus", 1))
    log_interval = int(cfg_dict.get("log_interval", 25))
    ckpt_interval = int(cfg_dict.get("checkpoint_interval", 200))
    out_dir = Path(str(cfg_dict["output_dir"]))

    high_mult = float(opt_cfg.get("high_lr_multiplier", 4.0))
    trigger_sr = float(opt_cfg.get("decay_trigger_sr", 0.75))
    trigger_iter = int(opt_cfg.get("decay_trigger_iter", 1400))
    decay_span = int(opt_cfg.get("decay_span_iters", 300))
    decay_start_iter: int | None = None

    rolling_sr: deque[float] = deque(maxlen=5)
    rolling_err: deque[float] = deque(maxlen=5)
    iter_latencies_ms: deque[float] = deque(maxlen=50)

    metadata = {
        "algo": str(algo_cfg.get("tag", algo_cfg["name"])),
        "algo_family": "dao_wm",
        "task": env.cfg.name,
        "simulator": str(cfg_dict.get("simulator", "mjwarp")),
        "seed": int(cfg_dict["seed"]),
        "env": _to_plain_data(cfg_dict["env"]),
        "algo_cfg": _to_plain_data(algo_cfg),
    }

    warm_iters = min(40, max(1, max_iters_int // 4))
    graph_capture_iter = warm_iters + 5

    best_sr = -1.0
    best_err = float("inf")
    saved_any_ckpt = False

    t_start_wall = time.perf_counter()
    for iteration in range(1, max_iters_int + 1):
        t_iter0 = time.perf_counter()

        cur_sr = float(statistics.mean(rolling_sr)) if rolling_sr else 0.0
        if decay_start_iter is None and (cur_sr >= trigger_sr or iteration >= trigger_iter):
            decay_start_iter = iteration
        lr_mult = _compute_lr_multiplier(iteration, decay_start_iter, high_mult, decay_span)
        actor_opt.set_lr_multiplier(lr_mult)

        # Collect 4 parallel environment steps per learner update; reserve top 88% envs for
        # pure policy rollouts (used for rolling_sr) and 12% for permanent replay coverage
        # so the world model never forgets out-of-tube dynamics after cur_sr rises.
        n_pure = max(1, int(0.88 * env.num_envs))
        for _ in range(4):
            with torch.no_grad():
                expl_std = max(0.010, 0.035 * max(0.0, 1.0 - cur_sr))
                noise = expl_std * torch.randn((env.num_envs, env.ACTION_DIM), device=dev)
                noise[:, 7] *= 0.30
                pol_act = torch.clamp(
                    online_actor(obs["state"], obs["goal"], obs["context"], obs["prev_action"])
                    + noise,
                    -1.0,
                    1.0,
                )
                if n_pure < env.num_envs:
                    n_rem = env.num_envs - n_pure
                    n_whip = max(1, n_rem // 2)
                    whip_act = _exploratory_whip_action(obs)[n_pure : n_pure + n_whip]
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
            total_env_steps += env.num_envs

            if torch.any(done):
                done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
                pure_done = done_ids[done_ids < n_pure]
                if pure_done.numel() > 0:
                    rolling_sr.append(
                        float(info["success"][pure_done].to(torch.float32).mean().item())
                    )
                    rolling_err.append(float(info["landing_error_cm"][pure_done].mean().item()))
                next_obs = env.reset(done_ids)
                whip_amp_env[done_ids] = amp_min + amp_span * torch.rand(
                    done_ids.numel(), device=dev
                )
                yaw_env[done_ids] = (torch.rand(done_ids.numel(), device=dev) - 0.5) * 1.10
                rel_step_env[done_ids] = torch.randint(12, 17, (done_ids.numel(),), device=dev)
            obs = next_obs

        if iteration <= warm_iters:
            # Fit world model on transitions and break rest-state symmetry on actor.
            for _ in range(wm_batches):
                seq_batch = replay.sample_sequences(batch_size=wm_bs, seq_len=seq_len)
                wm_opt.zero_grad(set_to_none=False)
                wm_loss, l1, lk = world_model.compute_multistep_loss(
                    states=seq_batch["states"],
                    actions=seq_batch["actions"],
                    next_states=seq_batch["next_states"],
                    contexts=seq_batch["contexts"],
                    valid_mask=seq_batch["valid_mask"],
                    decay_lambda=float(wm_cfg["decay_lambda"]),
                    vel_loss_weight=float(wm_cfg["vel_loss_weight"]),
                )
                wm_loss.backward()
                wm_opt.step()
                loss_1_buf.copy_(l1)
                loss_8_buf.copy_(lk)

            actor_opt.set_lr_multiplier(3.5)
            for _ in range(4):
                e_idx = torch.randint(
                    0, elite_s.shape[0], (min(256, elite_s.shape[0]),), device=dev
                )
                actor_opt.zero_grad(set_to_none=False)
                pred_a = online_actor(
                    elite_s[e_idx], elite_g[e_idx], elite_c[e_idx], elite_pa[e_idx]
                )
                bc_loss = torch.nn.functional.mse_loss(pred_a, elite_a[e_idx])
                bc_loss.backward()
                actor_opt.step()
            if iteration == warm_iters:
                actor_ema.ema.load_state_dict(online_actor.state_dict())
                rolling_sr.clear()
                rolling_err.clear()
            else:
                actor_ema.update_ema()
            del wm_loss, l1, lk, pred_a, bc_loss
        elif use_cuda_graph and iteration == graph_capture_iter:
            # Reset `.grad` buffers once so AccumulateGrad autograd sinks bind to `warmup_stream`
            # rather than the default legacy stream (prevents stream-capture mismatch on WDDM/CUDA).
            wm_opt.zero_grad(set_to_none=True)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream):
                for _ in range(3):
                    _learner_step()
            torch.cuda.current_stream().wait_stream(warmup_stream)
            torch.cuda.synchronize()
            try:
                candidate_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(candidate_graph, stream=warmup_stream):
                    _learner_step()
                torch.cuda.synchronize()
                captured_graph = candidate_graph
            except Exception:
                captured_graph = None
                use_cuda_graph = False
                torch.cuda.synchronize()
                _learner_step()
        elif captured_graph is not None:
            captured_graph.replay()
        else:
            _learner_step()

        if dev.type == "cuda":
            torch.cuda.synchronize()
        iter_ms = (time.perf_counter() - t_iter0) * 1000.0
        iter_latencies_ms.append(iter_ms)

        elapsed_sec = time.perf_counter() - t_start_wall
        elapsed_gpu_h = elapsed_sec * float(num_gpus) / 3600.0

        if iteration == 1 or iteration % log_interval == 0 or iteration == max_iters_int:
            mean_sr = float(statistics.mean(rolling_sr)) if rolling_sr else 0.0
            mean_err = float(statistics.mean(rolling_err)) if rolling_err else 100.0
            med_ms = float(statistics.median(iter_latencies_ms))
            logger.log_iteration(
                iteration=iteration,
                env_steps=total_env_steps,
                wall_time_sec=elapsed_sec,
                num_gpus=num_gpus,
                ms_per_iter=med_ms,
                train_success_rate=mean_sr,
                train_landing_err_cm=mean_err,
                wm_loss_1step=float(loss_1_buf.item()),
                wm_loss_8step=float(loss_8_buf.item()),
                grad_norm_pre_clip=float(pre_clip_buf.item()),
                flush=True,
            )

        if (
            iteration % log_interval == 0
            or iteration % ckpt_interval == 0
            or iteration == max_iters_int
        ):
            if iteration <= warm_iters + 35:
                _save_dao_wm_checkpoints(out_dir, world_model, actor_ema, critic, metadata)
                saved_any_ckpt = True
            elif rolling_sr:
                cur_mean_sr = float(statistics.mean(rolling_sr))
                cur_mean_err = float(statistics.mean(rolling_err))
                is_better = (
                    (cur_mean_sr > best_sr + 0.005)
                    or (cur_mean_sr >= best_sr - 0.015 and cur_mean_err < best_err)
                    or (best_sr < 0.10 and cur_mean_err < best_err - 2.0)
                )
                if not saved_any_ckpt or is_better:
                    best_sr = max(best_sr, cur_mean_sr)
                    best_err = min(best_err, cur_mean_err)
                    _save_dao_wm_checkpoints(out_dir, world_model, actor_ema, critic, metadata)
                    saved_any_ckpt = True

        if elapsed_gpu_h >= max_gpu_hours:
            cur_mean_sr = float(statistics.mean(rolling_sr)) if rolling_sr else 0.0
            cur_mean_err = float(statistics.mean(rolling_err)) if rolling_err else 100.0
            if not saved_any_ckpt or cur_mean_sr >= best_sr - 0.01:
                _save_dao_wm_checkpoints(out_dir, world_model, actor_ema, critic, metadata)
            logger.flush()
            break


def _train_ppo(cfg_dict: dict[str, Any], env: Any, logger: TrainingTelemetryLogger) -> None:
    """Execute compute-matched Clipped PPO baseline training loop."""
    algo_cfg = cfg_dict["algo"]
    pol_cfg = algo_cfg["policy"]
    ppo_sub = algo_cfg["ppo"]
    cluster_cfg = cfg_dict["cluster"]

    max_iters = cfg_dict.get("max_iterations")
    max_iters_int = int(max_iters) if max_iters is not None else 4000
    max_gpu_hours = float(cfg_dict.get("max_gpu_hours", 1.5))
    num_gpus = int(cluster_cfg.get("num_gpus", 1))
    log_interval = int(cfg_dict.get("log_interval", 25))
    ckpt_interval = int(cfg_dict.get("checkpoint_interval", 200))
    out_dir = Path(str(cfg_dict["output_dir"]))

    policy = GaussianPPOActorCritic(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        action_dim=env.ACTION_DIM,
        actor_dims=tuple(int(x) for x in pol_cfg["actor_dims"]),
        critic_dims=tuple(int(x) for x in pol_cfg["critic_dims"]),
        init_log_std=float(pol_cfg.get("init_log_std", -0.5)),
    )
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
            total_iterations=max_iters_int,
        ),
    )

    metadata = {
        "algo": "ppo",
        "algo_family": "ppo",
        "task": env.cfg.name,
        "simulator": str(cfg_dict.get("simulator", "mjwarp")),
        "seed": int(cfg_dict["seed"]),
        "env": _to_plain_data(cfg_dict["env"]),
        "algo_cfg": _to_plain_data(algo_cfg),
    }

    iter_latencies_ms: deque[float] = deque(maxlen=50)
    t_start_wall = time.perf_counter()

    for iteration in range(1, max_iters_int + 1):
        t0 = time.perf_counter()
        stats = trainer.train_iteration()
        if env.device.type == "cuda":
            torch.cuda.synchronize()
        iter_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        elapsed_sec = time.perf_counter() - t_start_wall
        elapsed_gpu_h = elapsed_sec * float(num_gpus) / 3600.0

        if iteration == 1 or iteration % log_interval == 0 or iteration == max_iters_int:
            logger.log_iteration(
                iteration=iteration,
                env_steps=int(stats["env_steps"]),
                wall_time_sec=elapsed_sec,
                num_gpus=num_gpus,
                ms_per_iter=float(statistics.median(iter_latencies_ms)),
                train_success_rate=stats["train_success_rate"],
                train_landing_err_cm=stats["train_landing_err_cm"],
                grad_norm_pre_clip=stats["grad_norm_pre_clip"],
                flush=True,
            )

        if iteration % ckpt_interval == 0 or iteration == max_iters_int:
            trainer.save_checkpoint(out_dir)
            with (out_dir / "run_metadata.yaml").open("w", encoding="utf-8") as fh:
                yaml.safe_dump(metadata, fh, sort_keys=False)

        if elapsed_gpu_h >= max_gpu_hours:
            trainer.save_checkpoint(out_dir)
            with (out_dir / "run_metadata.yaml").open("w", encoding="utf-8") as fh:
                yaml.safe_dump(metadata, fh, sort_keys=False)
            logger.flush()
            break


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: Any) -> None:
    """Hydra entry point dispatching DAO-WM, PPO, or DynamicVLA training runs."""
    cfg_dict = _to_plain_data(cfg)
    seed = int(cfg_dict["seed"])
    seed_everything(seed, device=str(cfg_dict["cluster"]["device"]))

    env = _build_environment(cfg_dict)
    algo_name = str(cfg_dict["algo"]["name"])
    algo_tag = str(cfg_dict["algo"].get("tag", algo_name))

    logger = TrainingTelemetryLogger(
        raw_log_dir=str(cfg_dict["raw_log_dir"]),
        algo=algo_tag,
        task=env.cfg.name,
        seed=seed,
        simulator=str(cfg_dict.get("simulator", "mjwarp")),
    )

    if algo_name == "dao_wm":
        _train_dao_wm(cfg_dict, env, logger)
    elif algo_name == "ppo":
        _train_ppo(cfg_dict, env, logger)
    elif algo_name == "dynamic_vla":
        from dao_wm.baselines.vla_chunk_trainer import train_dynamic_vla_pipeline

        train_dynamic_vla_pipeline(cfg_dict, env, logger)
    else:
        raise ValueError(f"Unsupported algorithm name: {algo_name}")


if __name__ == "__main__":
    main()
