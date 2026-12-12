"""Build deterministic ScriptedElite and OracleExpert 60-step demonstration datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor

from dao_wm.envs.mjwarp_env import MJWarpBallisticEnv, env_config_from_dict
from dao_wm.envs.scripted_thrower import ScriptedHeuristicThrower
from dao_wm.models.actor_critic import ResidualBallisticActor
from dao_wm.utils.contracts import (
    N_WORLDS,
    TASKS,
    enforce_hardware_quarantine,
    get_git_sha,
    get_repo_root,
    get_smoke_root,
    get_work_root,
    validate_output_write,
)
from dao_wm.utils.seeding import seed_everything


def _load_env_yaml(task: str) -> dict[str, Any]:
    """Load task YAML dictionary from `configs/env/<task>.yaml`."""
    path = get_repo_root() / "configs" / "env" / f"{task}.yaml"
    with path.open("r", encoding="utf-8") as fh:
        return dict(yaml.safe_load(fh))


@torch.no_grad()
def build_scripted_elite_dataset(
    task: str,
    out_path: Path,
    num_trajs: int = 32768,
    num_envs: int = N_WORLDS,
    device: str = "cuda",
    mode: str = "manuscript",
    gpu_name: str = "CPU",
    seed: int = 42,
) -> Path:
    """Roll out `4 * num_trajs` heuristic throws and retain the top 25% lowest-error trajectories.

    Args:
        task: Task name (`'sphere_hoop'`, `'disc_slot'`, or `'box_bin'`).
        out_path: Destination `.pt` dataset file path.
        num_trajs: Number of elite trajectories to retain (default 32,768).
        num_envs: Parallel simulation batch width (default 4,096).
        device: Target PyTorch device string.
        mode: Execution mode (`'smoketest'` or `'manuscript'`).
        gpu_name: Active GPU identifier recorded in dataset provenance.
        seed: Deterministic base RNG seed.

    Returns:
        Resolved path to the saved dataset `.pt` file.
    """
    validate_output_write(out_path, mode=mode)
    seed_everything(seed, device=device)

    raw_cfg = _load_env_yaml(task)
    batch_worlds = min(num_envs, max(16, 4 * num_trajs))
    env = MJWarpBallisticEnv(
        env_config_from_dict(raw_cfg, num_envs=batch_worlds, device=device, seed=seed)
    )
    thrower = ScriptedHeuristicThrower(task, num_envs=batch_worlds, device=env.device)

    total_candidates = 4 * num_trajs
    num_rounds = (total_candidates + batch_worlds - 1) // batch_worlds

    all_states: list[Tensor] = []
    all_actions: list[Tensor] = []
    all_prev_actions: list[Tensor] = []
    all_goals: list[Tensor] = []
    all_contexts: list[Tensor] = []
    all_errors: list[Tensor] = []

    collected_candidates = 0
    for _ in range(num_rounds):
        obs = env.reset()
        thrower.resample()
        init_goal = obs["goal"].detach().cpu()
        init_ctx = obs["context"].detach().cpu()

        ep_s: list[Tensor] = []
        ep_a: list[Tensor] = []
        ep_pa: list[Tensor] = []
        info: dict[str, Tensor] = {}

        for _ in range(env.cfg.episode_steps):
            ep_s.append(obs["state"].detach().cpu())
            ep_pa.append(obs["prev_action"].detach().cpu())
            act = thrower.act(obs["goal"], env.step_count)
            ep_a.append(act.detach().cpu())
            obs, _, _, info = env.step(act)

        take = min(batch_worlds, total_candidates - collected_candidates)
        all_states.append(torch.stack(ep_s, dim=1)[:take])
        all_actions.append(torch.stack(ep_a, dim=1)[:take])
        all_prev_actions.append(torch.stack(ep_pa, dim=1)[:take])
        all_goals.append(init_goal[:take])
        all_contexts.append(init_ctx[:take])
        all_errors.append(info["landing_error_cm"][:take].detach().cpu())
        collected_candidates += take

    cat_errors = torch.cat(all_errors, dim=0)
    _, top_idx = torch.topk(-cat_errors, k=num_trajs)

    payload = {
        "kind": "scripted_elite",
        "task": task,
        "git_sha": get_git_sha(),
        "gpu_name": gpu_name,
        "source_env_steps": int(total_candidates * env.cfg.episode_steps),
        "states": torch.cat(all_states, dim=0)[top_idx].contiguous(),
        "actions": torch.cat(all_actions, dim=0)[top_idx].contiguous(),
        "prev_actions": torch.cat(all_prev_actions, dim=0)[top_idx].contiguous(),
        "goals": torch.cat(all_goals, dim=0)[top_idx].contiguous(),
        "contexts": torch.cat(all_contexts, dim=0)[top_idx].contiguous(),
        "landing_error_cm": cat_errors[top_idx].contiguous(),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    return out_path


@torch.no_grad()
def build_oracle_expert_dataset(
    task: str,
    oracle_ckpt_path: Path,
    out_path: Path,
    num_trajs: int = 32768,
    num_envs: int = N_WORLDS,
    device: str = "cuda",
    mode: str = "manuscript",
    gpu_name: str = "CPU",
    seed: int = 42,
) -> Path:
    """Roll out converged `daowm` (`seed=42`, `best_det_ckpt.pt`) for 32,768 expert throws.

    Args:
        task: Task name (`'sphere_hoop'`, `'disc_slot'`, or `'box_bin'`).
        oracle_ckpt_path: Path to `runs/main__daowm__<task>__s42/best_det_ckpt.pt`.
        out_path: Destination `.pt` dataset file path.
        num_trajs: Number of expert trajectories to retain (default 32,768).
        num_envs: Parallel simulation batch width (default 4,096).
        device: Target PyTorch device string.
        mode: Execution mode (`'smoketest'` or `'manuscript'`).
        gpu_name: Active GPU identifier recorded in dataset provenance.
        seed: Deterministic base RNG seed.

    Returns:
        Resolved path to the saved dataset `.pt` file.
    """
    validate_output_write(out_path, mode=mode)
    if not oracle_ckpt_path.exists():
        raise FileNotFoundError(f"Oracle checkpoint not found: {oracle_ckpt_path}")

    seed_everything(seed + 700, device=device)
    raw_cfg = _load_env_yaml(task)
    batch_worlds = min(num_envs, max(16, num_trajs))
    env = MJWarpBallisticEnv(
        env_config_from_dict(raw_cfg, num_envs=batch_worlds, device=device, seed=seed + 700)
    )
    dev = env.device

    ckpt_bundle = torch.load(oracle_ckpt_path, map_location=dev, weights_only=True)
    actor_dims = tuple(int(x) for x in ckpt_bundle.get("actor_dims", (1024, 512, 256)))
    actor = ResidualBallisticActor(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        action_dim=env.ACTION_DIM,
        hidden_dims=actor_dims,
    ).to(dev)
    state_dict = ckpt_bundle.get("actor_ema_state_dict", ckpt_bundle.get("actor_state_dict"))
    if state_dict is None:
        raise KeyError(f"No actor state dict found in {oracle_ckpt_path}.")
    actor.load_state_dict(state_dict)
    actor.eval()

    succ_states: list[Tensor] = []
    succ_actions: list[Tensor] = []
    succ_prevs: list[Tensor] = []
    succ_goals: list[Tensor] = []
    succ_ctxs: list[Tensor] = []

    fallback_states: list[Tensor] = []
    fallback_actions: list[Tensor] = []
    fallback_prevs: list[Tensor] = []
    fallback_goals: list[Tensor] = []
    fallback_ctxs: list[Tensor] = []
    fallback_errs: list[Tensor] = []

    collected_succ = 0
    total_rolled = 0
    max_attempts = max(num_trajs * 20, batch_worlds * 4)

    while collected_succ < num_trajs and total_rolled < max_attempts:
        obs = env.reset(deterministic_eval=True)
        init_goal = obs["goal"].detach().cpu()
        init_ctx = obs["context"].detach().cpu()

        ep_s: list[Tensor] = []
        ep_a: list[Tensor] = []
        ep_pa: list[Tensor] = []
        info: dict[str, Tensor] = {}

        for _ in range(env.cfg.episode_steps):
            ep_s.append(obs["state"].detach().cpu())
            ep_pa.append(obs["prev_action"].detach().cpu())
            act = actor(obs["state"], obs["goal"], obs["context"], obs["prev_action"])
            ep_a.append(act.detach().cpu())
            obs, _, _, info = env.step(act)

        s_stack = torch.stack(ep_s, dim=1)
        a_stack = torch.stack(ep_a, dim=1)
        pa_stack = torch.stack(ep_pa, dim=1)
        succ_mask = info["success"].detach().cpu()
        err_vec = info["landing_error_cm"].detach().cpu()
        total_rolled += batch_worlds

        if torch.any(succ_mask):
            s_idx = torch.nonzero(succ_mask, as_tuple=False).squeeze(-1)
            need = num_trajs - collected_succ
            sel = s_idx[:need]
            succ_states.append(s_stack[sel])
            succ_actions.append(a_stack[sel])
            succ_prevs.append(pa_stack[sel])
            succ_goals.append(init_goal[sel])
            succ_ctxs.append(init_ctx[sel])
            collected_succ += int(sel.numel())

        if collected_succ < num_trajs and len(fallback_errs) * batch_worlds < num_trajs * 4:
            not_succ = torch.nonzero(~succ_mask, as_tuple=False).squeeze(-1)
            if not_succ.numel() > 0:
                fallback_states.append(s_stack[not_succ])
                fallback_actions.append(a_stack[not_succ])
                fallback_prevs.append(pa_stack[not_succ])
                fallback_goals.append(init_goal[not_succ])
                fallback_ctxs.append(init_ctx[not_succ])
                fallback_errs.append(err_vec[not_succ])

    if collected_succ < num_trajs:
        if mode == "manuscript" and collected_succ == 0:
            raise RuntimeError(
                f"Oracle checkpoint {oracle_ckpt_path} produced 0 successful throws on {task}."
            )
        rem = num_trajs - collected_succ
        fb_err_cat = torch.cat(fallback_errs, dim=0)
        _, best_fb = torch.topk(-fb_err_cat, k=min(rem, int(fb_err_cat.numel())))
        succ_states.append(torch.cat(fallback_states, dim=0)[best_fb])
        succ_actions.append(torch.cat(fallback_actions, dim=0)[best_fb])
        succ_prevs.append(torch.cat(fallback_prevs, dim=0)[best_fb])
        succ_goals.append(torch.cat(fallback_goals, dim=0)[best_fb])
        succ_ctxs.append(torch.cat(fallback_ctxs, dim=0)[best_fb])

    payload = {
        "kind": "oracle_expert",
        "task": task,
        "git_sha": get_git_sha(),
        "gpu_name": gpu_name,
        "oracle_checkpoint": str(oracle_ckpt_path),
        "successful_fraction": float(collected_succ) / float(max(1, num_trajs)),
        "source_env_steps": int(num_trajs * env.cfg.episode_steps),
        "states": torch.cat(succ_states, dim=0)[:num_trajs].contiguous(),
        "actions": torch.cat(succ_actions, dim=0)[:num_trajs].contiguous(),
        "prev_actions": torch.cat(succ_prevs, dim=0)[:num_trajs].contiguous(),
        "goals": torch.cat(succ_goals, dim=0)[:num_trajs].contiguous(),
        "contexts": torch.cat(succ_ctxs, dim=0)[:num_trajs].contiguous(),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    return out_path


def main() -> None:
    """CLI entry point building ScriptedElite and OracleExpert demonstration datasets."""
    parser = argparse.ArgumentParser(
        description="Build ScriptedElite and OracleExpert BC demonstration datasets."
    )
    parser.add_argument(
        "--mode", type=str, choices=("smoketest", "manuscript"), default="manuscript"
    )
    parser.add_argument("--kind", type=str, choices=("all", "scripted", "oracle"), default="all")
    parser.add_argument("--tasks", type=str, nargs="*", default=TASKS)
    parser.add_argument("--runs-root", type=str, default=None)
    parser.add_argument("--datasets-root", type=str, default=None)
    parser.add_argument("--num-trajs", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--expected-gpu", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode == "smoketest":
        smoke_base = get_smoke_root()
        runs_root = Path(args.runs_root).resolve() if args.runs_root else (smoke_base / "runs")
        datasets_root = (
            Path(args.datasets_root).resolve() if args.datasets_root else (smoke_base / "datasets")
        )
        num_trajs = int(args.num_trajs) if args.num_trajs is not None else 128
        num_envs = int(args.num_envs) if args.num_envs is not None else 64
    else:
        runs_root = Path(args.runs_root).resolve() if args.runs_root else get_work_root("runs")
        datasets_root = (
            Path(args.datasets_root).resolve() if args.datasets_root else get_work_root("datasets")
        )
        num_trajs = int(args.num_trajs) if args.num_trajs is not None else 32768
        num_envs = int(args.num_envs) if args.num_envs is not None else N_WORLDS

    gpu_name = enforce_hardware_quarantine(
        mode=args.mode,
        output_paths=[datasets_root],
        expected_gpu=args.expected_gpu,
    )

    for task in args.tasks:
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}.")

        scripted_out = datasets_root / task / "scripted_elite.pt"
        if args.kind in ("all", "scripted") and (args.force or not scripted_out.exists()):
            build_scripted_elite_dataset(
                task=task,
                out_path=scripted_out,
                num_trajs=num_trajs,
                num_envs=num_envs,
                device=args.device,
                mode=args.mode,
                gpu_name=gpu_name,
            )

        oracle_out = datasets_root / task / "oracle_expert.pt"
        if args.kind in ("all", "oracle") and (args.force or not oracle_out.exists()):
            oracle_ckpt = runs_root / f"main__daowm__{task}__s42" / "best_det_ckpt.pt"
            build_oracle_expert_dataset(
                task=task,
                oracle_ckpt_path=oracle_ckpt,
                out_path=oracle_out,
                num_trajs=num_trajs,
                num_envs=num_envs,
                device=args.device,
                mode=args.mode,
                gpu_name=gpu_name,
            )


if __name__ == "__main__":
    main()
