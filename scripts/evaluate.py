"""Checkpoint evaluation script exporting episode Parquet tables and trajectory NPZ archives."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from safetensors.torch import load_file
from torch import Tensor

from dao_wm.envs.fr3_kinodynamics import action_to_targets, compute_pd_torques
from dao_wm.envs.mjwarp_env import MJWarpBallisticEnv, env_config_from_dict
from dao_wm.models.actor_critic import GaussianPPOActorCritic, ResidualBallisticActor
from dao_wm.models.world_model import DifferentiableWorldModel
from dao_wm.utils.logger import EvaluationParquetWriter, save_trajectory_archive
from dao_wm.utils.seeding import seed_everything

PERTURBATION_CONDITIONS: tuple[str, ...] = (
    "nominal",
    "mass_plus_30",
    "mass_minus_30",
    "drag_plus_30",
    "ood_combined",
)


def _parse_cli_args(argv: list[str]) -> dict[str, Any]:
    """Parse both standard `--flag val` and Hydra-style `key=val` arguments."""
    parser = argparse.ArgumentParser(description="Evaluate trained ballistic checkpoints.")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--perturbation-suite", type=str, default="false")
    parser.add_argument("--raw-out", type=str, default=None)
    parser.add_argument("--traj-out", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-envs", type=int, default=64)

    kv_overrides: dict[str, str] = {}
    filtered: list[str] = []
    for token in argv:
        if "=" in token and not token.startswith("--"):
            k, v = token.split("=", 1)
            kv_overrides[k.strip()] = v.strip()
        else:
            filtered.append(token)

    ns = parser.parse_args(filtered)
    ckpt_dir = kv_overrides.get("checkpoint_dir", ns.checkpoint_dir)
    if not ckpt_dir:
        raise ValueError("checkpoint_dir must be provided.")

    eval_eps = int(kv_overrides.get("eval_episodes", ns.eval_episodes))
    pert_str = str(kv_overrides.get("perturbation_suite", ns.perturbation_suite)).lower()
    pert_bool = pert_str in ("true", "1", "yes")
    raw_out = kv_overrides.get("raw_out", ns.raw_out)
    traj_out = kv_overrides.get("traj_out", ns.traj_out)
    device = kv_overrides.get("device", ns.device)
    batch_envs = int(kv_overrides.get("batch_envs", ns.batch_envs))

    if raw_out is None:
        raw_out = str(Path(ckpt_dir) / "eval_metrics.parquet")

    return {
        "checkpoint_dir": Path(ckpt_dir),
        "eval_episodes": eval_eps,
        "perturbation_suite": pert_bool,
        "raw_out": Path(raw_out),
        "traj_out": Path(traj_out) if traj_out else None,
        "device": device,
        "batch_envs": batch_envs,
    }


def _load_models(
    ckpt_dir: Path, metadata: dict[str, Any], device: torch.device
) -> tuple[str, Any, DifferentiableWorldModel | None]:
    """Reconstruct policy and optional world model from checkpoint directory."""
    algo_family = str(metadata.get("algo_family", metadata.get("algo", "dao_wm")))
    env_meta = metadata["env"]
    algo_cfg = metadata["algo_cfg"]
    goal_dim = int(env_meta.get("goal_dim", 3))
    ctx_dim = int(env_meta.get("context_dim", 3))

    if algo_family == "dao_wm":
        pol_cfg = algo_cfg["policy"]
        wm_cfg = algo_cfg["world_model"]
        ctx_cfg = algo_cfg.get("context", {})
        use_ctx = bool(ctx_cfg.get("use_context", True))
        use_heft = bool(ctx_cfg.get("use_heft_history", True))

        actor = ResidualBallisticActor(
            state_dim=29,
            goal_dim=goal_dim,
            context_dim=ctx_dim,
            action_dim=8,
            hidden_dims=tuple(int(x) for x in pol_cfg["actor_dims"]),
            use_context=use_ctx,
            use_heft_history=use_heft,
        ).to(device)
        actor.load_state_dict(
            load_file(str(ckpt_dir / "actor_ema.safetensors"), device=str(device))
        )
        actor.eval()

        wm = DifferentiableWorldModel(
            state_dim=29,
            action_dim=8,
            context_dim=ctx_dim,
            hidden_dim=int(wm_cfg["hidden_dim"]),
            num_blocks=int(wm_cfg["num_blocks"]),
            semi_implicit=bool(wm_cfg.get("semi_implicit", True)),
            use_context=use_ctx,
            use_heft_history=use_heft,
        ).to(device)
        wm_path = ckpt_dir / "world_model.safetensors"
        if wm_path.exists():
            wm.load_state_dict(load_file(str(wm_path), device=str(device)))
        wm.eval()
        return algo_family, actor, wm

    if algo_family == "ppo":
        pol_cfg = algo_cfg["policy"]
        policy = GaussianPPOActorCritic(
            state_dim=29,
            goal_dim=goal_dim,
            context_dim=ctx_dim,
            action_dim=8,
            actor_dims=tuple(int(x) for x in pol_cfg["actor_dims"]),
            critic_dims=tuple(int(x) for x in pol_cfg["critic_dims"]),
        ).to(device)
        policy.load_state_dict(
            load_file(str(ckpt_dir / "ppo_policy.safetensors"), device=str(device))
        )
        policy.eval()
        return algo_family, policy, None

    from dao_wm.baselines.vla_chunk_trainer import load_vla_chunk_policy

    chunk_policy = load_vla_chunk_policy(ckpt_dir, metadata, device)
    return "dynamic_vla", chunk_policy, None


def _record_dense_trajectories(
    env: MJWarpBallisticEnv,
    algo_family: str,
    policy: Any,
    wm: DifferentiableWorldModel | None,
    traj_out: Path,
    imagination_horizon: int = 32,
) -> None:
    """Roll out 20 representative episodes and compute open-loop imagined arcs & sensitivities."""
    num_rep = min(20, env.num_envs)
    ep_steps = env.cfg.episode_steps
    obs = env.reset()
    init_state = obs["state"][:num_rep].detach().clone()
    init_goal = obs["goal"][:num_rep].detach().clone()
    init_ctx = obs["context"][:num_rep].detach().clone()

    q_list: list[np.ndarray] = []
    dq_list: list[np.ndarray] = []
    tau_list: list[np.ndarray] = []
    pos_true_list: list[np.ndarray] = []
    exec_actions: list[Tensor] = []

    for _ in range(ep_steps):
        s = obs["state"]
        with torch.no_grad():
            if algo_family == "dao_wm":
                act = policy(s, obs["goal"], obs["context"], obs["prev_action"])
            elif algo_family == "ppo":
                act = policy.act_deterministic(s, obs["goal"], obs["context"], obs["prev_action"])
            else:
                act = policy.act_step(s, obs["goal"], obs["context"], obs["prev_action"])

            q_des, _ = action_to_targets(act[:num_rep], zeta_max=env.cfg.residual_scale_rad)
            tau = compute_pd_torques(q_des, s[:num_rep, 0:7], s[:num_rep, 7:14])

        q_list.append(s[:num_rep, 0:7].detach().cpu().numpy())
        dq_list.append(s[:num_rep, 7:14].detach().cpu().numpy())
        tau_list.append(tau.detach().cpu().numpy())
        pos_true_list.append(s[:num_rep, 16:19].detach().cpu().numpy())
        exec_actions.append(act[:num_rep].detach().clone())

        obs, _, _, _ = env.step(act)

    q_traj = np.stack(q_list, axis=1)
    dq_traj = np.stack(dq_list, axis=1)
    tau_traj = np.stack(tau_list, axis=1)
    obj_pos_true = np.stack(pos_true_list, axis=1)

    h_im = min(imagination_horizon, ep_steps)
    h_arc = ep_steps
    act_seq = torch.stack(exec_actions[:h_im], dim=1)

    if wm is not None:
        with torch.no_grad():
            s_im = init_state.clone()
            pa_im = torch.zeros((num_rep, 8), device=init_state.device, dtype=init_state.dtype)
            pa_im[:, 7] = -1.0
            im_pts: list[Tensor] = []
            for _ in range(h_arc):
                if algo_family == "dao_wm":
                    a_im = policy(s_im, init_goal, init_ctx, pa_im)
                elif algo_family == "ppo":
                    a_im = policy.act_deterministic(s_im, init_goal, init_ctx, pa_im)
                else:
                    a_im = policy.act_step(s_im, init_goal, init_ctx, pa_im)
                s_im = wm(s_im, a_im, init_ctx)
                pa_im = a_im
                im_pts.append(s_im[:, 16:19])
            obj_pos_imagined = torch.stack(im_pts, dim=1).detach().cpu().numpy()

        act_var = act_seq.detach().clone().requires_grad_(True)
        ctx_seq = init_ctx.unsqueeze(1).expand(num_rep, h_im, init_ctx.shape[-1])
        pred_seq = wm.rollout_open_loop(init_state, act_var, ctx_seq)

        # Differentiate downward crossing position wrt arm joint actions a_{t, 0:7}.
        plane_d = torch.abs(pred_seq[:, :, 18] - init_goal[:, 2:3])
        r_xy = torch.sqrt(pred_seq[:, :, 16] ** 2 + pred_seq[:, :, 17] ** 2 + 1e-6)
        fg = torch.sigmoid(8.0 * (r_xy - 0.72))
        attn = torch.softmax(-25.0 * plane_d + 5.0 * torch.log(fg + 1e-3), dim=1)
        p_land = torch.sum(attn.unsqueeze(-1) * pred_seq[:, :, 16:19], dim=1)
        scalar_obj = torch.linalg.vector_norm(p_land - init_goal[:, :3], dim=-1).sum()
        scalar_obj.backward()
        assert act_var.grad is not None
        grad_sens = torch.abs(act_var.grad[:, :, :7]).detach().cpu().numpy()
    else:
        obj_pos_imagined = obj_pos_true[:, :h_arc, :]
        grad_sens = np.zeros((num_rep, h_im, 7), dtype=np.float32)

    if num_rep < 20:
        reps = (20 + num_rep - 1) // num_rep
        q_traj = np.tile(q_traj, (reps, 1, 1))[:20]
        dq_traj = np.tile(dq_traj, (reps, 1, 1))[:20]
        tau_traj = np.tile(tau_traj, (reps, 1, 1))[:20]
        obj_pos_true = np.tile(obj_pos_true, (reps, 1, 1))[:20]
        obj_pos_imagined = np.tile(obj_pos_imagined, (reps, 1, 1))[:20]
        grad_sens = np.tile(grad_sens, (reps, 1, 1))[:20]
        targ_np = np.tile(init_goal[:, :3].cpu().numpy(), (reps, 1))[:20]
    else:
        targ_np = init_goal[:, :3].cpu().numpy()

    save_trajectory_archive(
        out_path=traj_out,
        q_traj=q_traj,
        dq_traj=dq_traj,
        tau_traj=tau_traj,
        obj_pos_true=obj_pos_true,
        obj_pos_imagined=obj_pos_imagined,
        grad_sensitivity=grad_sens,
        target_xyz=targ_np,
    )


def main() -> None:
    """Run deterministic nominal and optional OOD perturbation evaluations."""
    args = _parse_cli_args(sys.argv[1:])
    ckpt_dir: Path = args["checkpoint_dir"]
    with (ckpt_dir / "run_metadata.yaml").open("r", encoding="utf-8") as fh:
        metadata = yaml.safe_load(fh)

    req_dev = str(args["device"])
    dev = torch.device(req_dev if (req_dev == "cpu" or torch.cuda.is_available()) else "cpu")
    seed = int(metadata["seed"])
    seed_everything(seed + 10000, device=dev)

    algo_label = str(metadata["algo"])
    task_name = str(metadata["task"])
    algo_family, policy, wm = _load_models(ckpt_dir, metadata, dev)

    conditions = PERTURBATION_CONDITIONS if args["perturbation_suite"] else ("nominal",)
    eval_episodes = int(args["eval_episodes"])
    batch_envs = min(int(args["batch_envs"]), max(20, eval_episodes))

    writer = EvaluationParquetWriter(args["raw_out"])

    for cond_idx, condition in enumerate(conditions):
        env_cfg = env_config_from_dict(
            metadata["env"],
            num_envs=batch_envs,
            device=str(dev),
            seed=seed + 500 * (cond_idx + 1),
            condition=condition,
        )
        env = MJWarpBallisticEnv(env_cfg)

        if condition == "nominal":
            import shutil

            seed_traj_path = args["traj_out"] or (
                args["raw_out"].parent / f"trajectories_{algo_label}_{task_name}_seed{seed}.npz"
            )
            _record_dense_trajectories(env, algo_family, policy, wm, seed_traj_path)
            if args["traj_out"] is None and seed == 42:
                canon_path = args["raw_out"].parent / f"trajectories_{algo_label}_{task_name}.npz"
                shutil.copyfile(seed_traj_path, canon_path)

        collected = 0
        while collected < eval_episodes:
            obs = env.reset()
            if hasattr(policy, "reset_chunk_buffer"):
                policy.reset_chunk_buffer(batch_envs)

            latencies_ms: list[float] = []
            info: dict[str, Tensor] = {}
            for _ in range(env.cfg.episode_steps):
                t0 = time.perf_counter()
                with torch.no_grad():
                    if algo_family == "dao_wm":
                        act = policy(obs["state"], obs["goal"], obs["context"], obs["prev_action"])
                    elif algo_family == "ppo":
                        act = policy.act_deterministic(
                            obs["state"], obs["goal"], obs["context"], obs["prev_action"]
                        )
                    else:
                        act = policy.act_step(
                            obs["state"], obs["goal"], obs["context"], obs["prev_action"]
                        )
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, _, _, info = env.step(act)

            take = min(batch_envs, eval_episodes - collected)
            mean_lat = float(np.mean(latencies_ms))
            ep_ids = np.arange(collected, collected + take, dtype=np.int32)

            writer.add_episodes(
                algo=algo_label,
                task=task_name,
                seed=seed,
                condition=condition,
                episode_ids=ep_ids,
                obj_mass_kg=info["obj_mass_kg"][:take].cpu().numpy(),
                obj_drag_coeff=info["obj_drag_coeff"][:take].cpu().numpy(),
                target_xyz=info["target_xyz"][:take].cpu().numpy(),
                crossing_xyz=info["crossing_xyz"][:take].cpu().numpy(),
                landing_error_cm=info["landing_error_cm"][:take].cpu().numpy(),
                pitch_err_deg=info["pitch_err_deg"][:take].cpu().numpy(),
                release_speed_ms=info["release_speed_ms"][:take].cpu().numpy(),
                peak_torque_ratio=info["peak_torque_ratio"][:take].cpu().numpy(),
                inference_latency_ms=np.full(take, mean_lat, dtype=np.float32),
                success=info["success"][:take].cpu().numpy(),
            )
            collected += take

    writer.write()


if __name__ == "__main__":
    main()
