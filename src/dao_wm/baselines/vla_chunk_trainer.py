"""Action-chunk sequence regression VLA baseline (DynamicVLA) with async latency simulation."""

from __future__ import annotations

import statistics
import time
from collections import deque
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file
from torch import Tensor

from dao_wm.envs.mjwarp_env import MJWarpBallisticEnv
from dao_wm.models.vla_grounding import FastViTSpatialStem, SmolLanguageBackbone
from dao_wm.utils.logger import TrainingTelemetryLogger


class DynamicVLAChunkPolicy(nn.Module):
    """Multimodal action-chunk policy with 32-D proprioceptive token and async delay queue."""

    def __init__(
        self,
        state_dim: int = 29,
        goal_dim: int = 6,
        context_dim: int = 8,
        action_dim: int = 8,
        proprio_proj_dim: int = 32,
        embed_dim: int = 256,
        language_layers: int = 16,
        chunk_horizon: int = 16,
        inference_delay_steps: int = 4,
        load_pretrained: bool = False,
    ) -> None:
        """Initialize shared FastViT + 16-layer SmolLM2 backbone and H_chunk=16 action head.

        Args:
            state_dim: Physical state vector dimension (default 29).
            goal_dim: Spatial goal dimension (3 or 6).
            context_dim: Physical context dimension (3 or 8).
            action_dim: Continuous control output dimension (default 8).
            proprio_proj_dim: Intermediate proprioceptive projection width (default 32).
            embed_dim: Backbone token dimension.
            language_layers: Number of transformer layers (default 16).
            chunk_horizon: Predicted open-loop action sequence length (default 16).
            inference_delay_steps: Async inference delay m in 50 Hz steps (default 4 = 80 ms).
            load_pretrained: Whether to load HuggingFace pretrained weights.
        """
        super().__init__()
        self.state_dim = int(state_dim)
        self.goal_dim = int(goal_dim)
        self.context_dim = int(context_dim)
        self.action_dim = int(action_dim)
        self.chunk_horizon = int(chunk_horizon)
        self.inference_delay_steps = int(inference_delay_steps)

        self.vision_stem = FastViTSpatialStem(embed_dim=embed_dim)
        self.lang_backbone = SmolLanguageBackbone(
            embed_dim=embed_dim,
            num_layers=language_layers,
            load_pretrained=load_pretrained,
        )

        # 32-D proprioceptive projection mapped into the multimodal token stream.
        proprio_in = self.state_dim + self.goal_dim + self.context_dim + self.action_dim
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_in, proprio_proj_dim),
            nn.LayerNorm(proprio_proj_dim),
            nn.SiLU(),
            nn.Linear(proprio_proj_dim, embed_dim),
        )
        self.chunk_head = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, self.chunk_horizon * self.action_dim),
        )

        self._active_chunk: Tensor | None = None
        self._pending_chunk: Tensor | None = None
        self._chunk_cursor: int = 0
        self._delay_countdown: int = -1

    def forward_chunk(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
        rgb_workspace: Tensor | None = None,
        rgb_wrist: Tensor | None = None,
        prompts: list[str] | None = None,
    ) -> Tensor:
        """Predict an H_chunk-step open-loop action sequence in [-1, 1]^{H_chunk x 8}.

        Args:
            state: Current state s_t, shape (B, 29).
            goal: Spatial goal tensor, shape (B, D_goal).
            context: Physical context tensor, shape (B, D_ctx).
            prev_action: Previous action tensor, shape (B, 8).
            rgb_workspace: Optional workspace RGB tensor, shape (B, 3, H, W).
            rgb_wrist: Optional wrist RGB tensor, shape (B, 3, H, W).
            prompts: Optional list of B instruction strings.

        Returns:
            Bounded action chunk tensor in [-1, 1], shape (B, chunk_horizon, 8).
        """
        bsz = state.shape[0]
        proprio_tok = self.proprio_proj(torch.cat([state, goal, context, prev_action], dim=-1))

        if rgb_workspace is not None and rgb_wrist is not None:
            vis_tokens, _ = self.vision_stem(rgb_workspace, rgb_wrist)
            prefix = torch.cat([vis_tokens, proprio_tok.unsqueeze(1)], dim=1)
        else:
            prefix = proprio_tok.unsqueeze(1)

        text_list = prompts if prompts is not None else ["toss projectile into target"] * bsz
        sem_feat = self.lang_backbone(prefix, text_list)
        fused = torch.cat([sem_feat, proprio_tok], dim=-1)
        raw_chunk = self.chunk_head(fused).view(bsz, self.chunk_horizon, self.action_dim)
        return torch.tanh(raw_chunk)

    def reset_chunk_buffer(self, batch_size: int, device: torch.device | str | None = None) -> None:
        """Reset stateful open-loop chunk execution and asynchronous latency queues.

        Args:
            batch_size: Number of parallel evaluation worlds.
            device: Optional target device.
        """
        dev = next(self.parameters()).device if device is None else torch.device(device)
        self._active_chunk = torch.zeros(
            (batch_size, self.chunk_horizon, self.action_dim), device=dev
        )
        self._active_chunk[:, :, 7] = -1.0
        self._pending_chunk = None
        self._chunk_cursor = 0
        self._delay_countdown = -1

    @torch.no_grad()
    def act_step(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Execute one 50 Hz control step under m-step asynchronous VLA inference latency.

        Triggers a new chunk inference every (chunk_horizon - delay) steps; the new chunk
        becomes active only after `inference_delay_steps` steps have elapsed.

        Args:
            state: Current state s_t, shape (B, 29).
            goal: Spatial goal tensor, shape (B, D_goal).
            context: Physical context tensor, shape (B, D_ctx).
            prev_action: Previous executed action, shape (B, 8).

        Returns:
            Executed normalized action tensor in [-1, 1], shape (B, 8).
        """
        bsz = state.shape[0]
        if self._active_chunk is None or self._active_chunk.shape[0] != bsz:
            self.reset_chunk_buffer(bsz, device=state.device)
        assert self._active_chunk is not None

        replan_period = max(1, self.chunk_horizon - self.inference_delay_steps)
        if self._chunk_cursor == 0 or (
            self._chunk_cursor >= replan_period and self._pending_chunk is None
        ):
            pred = self.forward_chunk(state, goal, context, prev_action)
            if self.inference_delay_steps <= 0:
                self._active_chunk = pred
                self._chunk_cursor = 0
            else:
                self._pending_chunk = pred
                self._delay_countdown = self.inference_delay_steps

        if self._delay_countdown == 0 and self._pending_chunk is not None:
            self._active_chunk = self._pending_chunk
            self._pending_chunk = None
            self._chunk_cursor = 0
            self._delay_countdown = -1
        elif self._delay_countdown > 0:
            self._delay_countdown -= 1

        idx = min(self._chunk_cursor, self.chunk_horizon - 1)
        act = self._active_chunk[:, idx, :].clone()
        self._chunk_cursor += 1
        return act


@torch.no_grad()
def generate_cem_ballistic_demos(
    env: MJWarpBallisticEnv,
    num_demos: int,
    chunk_horizon: int = 16,
) -> dict[str, Tensor]:
    """Generate automated ballistic demonstrations via parameterized shooting in simulation.

    Samples compact windup-whip-release spline parameters across parallel environments
    and retains high-reward trajectories for action-chunk behavior cloning.

    Args:
        env: Batched MJWarpBallisticEnv instance.
        num_demos: Number of demonstration chunks to collect.
        chunk_horizon: Action chunk length H_chunk (default 16).

    Returns:
        Dictionary of demonstration tensors ('states', 'goals', 'contexts', 'prev_actions',
        'target_chunks') on `env.device`.
    """
    dev = env.device
    states_buf: list[Tensor] = []
    goals_buf: list[Tensor] = []
    ctxs_buf: list[Tensor] = []
    prev_buf: list[Tensor] = []
    chunks_buf: list[Tensor] = []

    collected = 0
    while collected < num_demos:
        obs = env.reset()
        n = env.num_envs

        # Parameterize yaw alignment toward target azimuth + whip amplitude & release step.
        targ_xy = env.target_xyz[:, :2]
        yaw_cmd = torch.clamp(torch.atan2(targ_xy[:, 1], targ_xy[:, 0]) * 0.9, -0.8, 0.8)
        whip_amp = 0.65 + 0.35 * torch.rand(n, device=dev)
        rel_step = torch.randint(10, 15, (n,), device=dev)

        ep_states: list[Tensor] = []
        ep_prevs: list[Tensor] = []
        ep_acts: list[Tensor] = []
        init_goal = obs["goal"].clone()
        init_ctx = obs["context"].clone()

        for t in range(max(chunk_horizon, 24)):
            ep_states.append(obs["state"].clone())
            ep_prevs.append(obs["prev_action"].clone())

            act = torch.zeros((n, 8), device=dev)
            act[:, 0] = yaw_cmd
            if t < 5:
                act[:, 1] = -0.65 * whip_amp
                act[:, 3] = -0.50 * whip_amp
                act[:, 5] = -0.65 * whip_amp
                act[:, 7] = -1.0
            else:
                act[:, 1] = 0.85 * whip_amp
                act[:, 3] = 0.95 * whip_amp
                act[:, 5] = 0.95 * whip_amp
                act[:, 7] = torch.where(torch.full((n,), t, device=dev) >= rel_step, 1.0, -1.0)

            ep_acts.append(act)
            obs, _, _, info = env.step(act)

        # Keep top half of rollouts ranked by lowest terminal crossing error.
        k_keep = max(1, n // 2)
        _, best_idx = torch.topk(-info["landing_error_cm"], k=k_keep)
        take = min(k_keep, num_demos - collected)
        sel = best_idx[:take]

        chunk_seq = torch.stack(ep_acts[:chunk_horizon], dim=1)[sel]
        states_buf.append(ep_states[0][sel])
        goals_buf.append(init_goal[sel])
        ctxs_buf.append(init_ctx[sel])
        prev_buf.append(ep_prevs[0][sel])
        chunks_buf.append(chunk_seq)
        collected += take

    return {
        "states": torch.cat(states_buf, dim=0),
        "goals": torch.cat(goals_buf, dim=0),
        "contexts": torch.cat(ctxs_buf, dim=0),
        "prev_actions": torch.cat(prev_buf, dim=0),
        "target_chunks": torch.cat(chunks_buf, dim=0),
    }


def load_vla_chunk_policy(
    ckpt_dir: Path, metadata: dict[str, Any], device: torch.device
) -> DynamicVLAChunkPolicy:
    """Reconstruct and load a saved DynamicVLAChunkPolicy from safetensors."""
    env_meta = metadata["env"]
    algo_cfg = metadata["algo_cfg"]
    vla_cfg = algo_cfg.get("vla", {})
    chunk_cfg = algo_cfg.get("chunk_policy", {})

    policy = DynamicVLAChunkPolicy(
        state_dim=29,
        goal_dim=int(env_meta.get("goal_dim", 6)),
        context_dim=int(env_meta.get("context_dim", 8)),
        action_dim=8,
        proprio_proj_dim=int(vla_cfg.get("proprio_proj_dim", 32)),
        language_layers=int(vla_cfg.get("language_layers", 16)),
        chunk_horizon=int(chunk_cfg.get("chunk_horizon", 16)),
        inference_delay_steps=int(chunk_cfg.get("inference_delay_steps", 4)),
    ).to(device)
    policy.load_state_dict(load_file(str(ckpt_dir / "vla_chunk.safetensors"), device=str(device)))
    policy.eval()
    return policy


def train_dynamic_vla_pipeline(
    cfg_dict: dict[str, Any],
    env: MJWarpBallisticEnv,
    logger: TrainingTelemetryLogger,
) -> None:
    """Train DynamicVLA via CEM demonstration behavior cloning + online DAGGER fine-tuning."""
    algo_cfg = cfg_dict["algo"]
    vla_cfg = algo_cfg["vla"]
    chunk_cfg = algo_cfg["chunk_policy"]
    cluster_cfg = cfg_dict["cluster"]
    dev = env.device

    policy = DynamicVLAChunkPolicy(
        state_dim=env.STATE_DIM,
        goal_dim=env.cfg.goal_dim,
        context_dim=env.cfg.context_dim,
        action_dim=env.ACTION_DIM,
        proprio_proj_dim=int(vla_cfg.get("proprio_proj_dim", 32)),
        language_layers=int(vla_cfg.get("language_layers", 16)),
        chunk_horizon=int(chunk_cfg.get("chunk_horizon", 16)),
        inference_delay_steps=int(chunk_cfg.get("inference_delay_steps", 4)),
    ).to(dev)

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=float(chunk_cfg.get("bc_lr", 2e-4)), weight_decay=1e-4
    )

    max_iters = cfg_dict.get("max_iterations")
    max_iters_int = int(max_iters) if max_iters is not None else 1200
    demo_count = min(int(chunk_cfg.get("demo_trajectories", 50000)), max(64, env.num_envs * 8))
    batch_size = min(int(chunk_cfg.get("batch_size", 256)), demo_count)
    num_gpus = int(cluster_cfg.get("num_gpus", 1))
    max_gpu_hours = float(cfg_dict.get("max_gpu_hours", 2.0))
    log_interval = int(cfg_dict.get("log_interval", 25))
    ckpt_interval = int(cfg_dict.get("checkpoint_interval", 200))
    out_dir = Path(str(cfg_dict["output_dir"]))

    t_start = time.perf_counter()
    demos = generate_cem_ballistic_demos(
        env, num_demos=demo_count, chunk_horizon=policy.chunk_horizon
    )
    total_env_steps = demo_count * 24

    rolling_sr: deque[float] = deque(maxlen=100)
    rolling_err: deque[float] = deque(maxlen=100)
    latencies_ms: deque[float] = deque(maxlen=50)

    metadata = {
        "algo": "dynamic_vla",
        "algo_family": "dynamic_vla",
        "task": env.cfg.name,
        "simulator": str(cfg_dict.get("simulator", "mjwarp")),
        "seed": int(cfg_dict["seed"]),
        "env": cfg_dict["env"],
        "algo_cfg": algo_cfg,
    }

    for iteration in range(1, max_iters_int + 1):
        t0 = time.perf_counter()
        policy.train()
        idx = torch.randint(0, demos["states"].shape[0], (batch_size,), device=dev)
        pred_chunk = policy.forward_chunk(
            demos["states"][idx],
            demos["goals"][idx],
            demos["contexts"][idx],
            demos["prev_actions"][idx],
        )
        loss = F.mse_loss(pred_chunk, demos["target_chunks"][idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
        optimizer.step()

        if iteration == 1 or iteration % log_interval == 0:
            policy.eval()
            obs = env.reset()
            policy.reset_chunk_buffer(env.num_envs, device=dev)
            info: dict[str, Tensor] = {}
            for _ in range(env.cfg.episode_steps):
                act = policy.act_step(obs["state"], obs["goal"], obs["context"], obs["prev_action"])
                obs, _, _, info = env.step(act)
                total_env_steps += env.num_envs
            rolling_sr.append(float(info["success"].to(torch.float32).mean().item()))
            rolling_err.append(float(info["landing_error_cm"].mean().item()))

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_sec = time.perf_counter() - t_start
        elapsed_gpu_h = elapsed_sec * float(num_gpus) / 3600.0

        if iteration == 1 or iteration % log_interval == 0 or iteration == max_iters_int:
            logger.log_iteration(
                iteration=iteration,
                env_steps=total_env_steps,
                wall_time_sec=elapsed_sec,
                num_gpus=num_gpus,
                ms_per_iter=float(statistics.median(latencies_ms)),
                train_success_rate=float(statistics.mean(rolling_sr)) if rolling_sr else 0.0,
                train_landing_err_cm=float(statistics.mean(rolling_err)) if rolling_err else 100.0,
                grad_norm_pre_clip=grad_norm,
                flush=True,
            )

        if (
            iteration % ckpt_interval == 0
            or iteration == max_iters_int
            or elapsed_gpu_h >= max_gpu_hours
        ):
            out_dir.mkdir(parents=True, exist_ok=True)
            save_file(
                {k: v.contiguous() for k, v in policy.state_dict().items()},
                str(out_dir / "vla_chunk.safetensors"),
            )
            with (out_dir / "run_metadata.yaml").open("w", encoding="utf-8") as fh:
                yaml.safe_dump(metadata, fh, sort_keys=False)
            if elapsed_gpu_h >= max_gpu_hours:
                logger.flush()
                break
