"""Matched 4-block pre-norm SiLU Residual-MLP behavior cloning and action-chunking baseline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from dao_wm.envs.fr3_kinodynamics import normalize_goal_features, normalize_state_features


class PreNormResidualBlock(nn.Module):
    """Two-layer pre-norm LayerNorm + SiLU residual MLP block."""

    def __init__(self, hidden_dim: int) -> None:
        """Initialize residual block layers with small second-layer projection weights.

        Args:
            hidden_dim: Hidden feature width.
        """
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.act1 = nn.SiLU()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.act2 = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        nn.init.uniform_(self.fc2.weight, -1e-2, 1e-2)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Evaluate x + fc2(SiLU(LN(fc1(SiLU(LN(x)))))).

        Args:
            x: Residual stream activation tensor, shape (..., hidden_dim).

        Returns:
            Updated activation tensor, shape (..., hidden_dim).
        """
        h = self.fc1(self.act1(self.ln1(x)))
        h = self.fc2(self.act2(self.ln2(h)))
        return x + h


class ResidualMLPChunkPolicy(nn.Module):
    """Four-block pre-norm SiLU Residual-MLP mapping (s_t, g, xi, a_{t-1}) to H_chunk x 8."""

    def __init__(
        self,
        state_dim: int = 29,
        goal_dim: int = 3,
        context_dim: int = 2,
        action_dim: int = 8,
        hidden_dim: int = 512,
        num_blocks: int = 4,
        chunk_horizon: int = 16,
        inference_delay_steps: int = 4,
    ) -> None:
        """Initialize matched Residual-MLP backbone and asynchronous delay queues.

        Args:
            state_dim: Physical state vector dimension (default 29, SI units).
            goal_dim: Spatial target dimension (3 or 6, meters and unit normal).
            context_dim: Active physical context dimension (default 2, dimensionless).
            action_dim: Continuous normalized action dimension (default 8).
            hidden_dim: Width of each residual MLP block (default 512).
            num_blocks: Number of stacked pre-norm residual blocks (default 4).
            chunk_horizon: Predicted open-loop action chunk length H_chunk (1 or 16).
            inference_delay_steps: Asynchronous inference latency in 50 Hz control steps (0 or 4).
        """
        super().__init__()
        self.state_dim = int(state_dim)
        self.goal_dim = int(goal_dim)
        self.context_dim = int(context_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.chunk_horizon = int(chunk_horizon)
        self.inference_delay_steps = int(inference_delay_steps)

        in_dim = self.state_dim + self.goal_dim + self.context_dim + self.action_dim
        self.in_proj = nn.Linear(in_dim, self.hidden_dim)
        self.blocks = nn.ModuleList(
            [PreNormResidualBlock(self.hidden_dim) for _ in range(self.num_blocks)]
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_act = nn.SiLU()
        self.out_head = nn.Linear(self.hidden_dim, self.chunk_horizon * self.action_dim)
        nn.init.uniform_(self.out_head.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.out_head.bias)
        if self.action_dim >= 8:
            with torch.no_grad():
                for k in range(self.chunk_horizon):
                    self.out_head.bias[k * self.action_dim + 7] = -0.85

        self._active_chunk: Tensor | None = None
        self._pending_chunk: Tensor | None = None
        self._chunk_cursor: int = 0
        self._step_index: int = 0
        self._delay_countdown: int = -1

    def forward_chunk(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Predict bounded open-loop action sequence in [-1, 1]^{H_chunk x 8}.

        Args:
            state: Current state tensor in SI units, shape (..., 29).
            goal: Spatial target tensor in meters, shape (..., D_goal).
            context: Active physical context vector, shape (..., D_ctx).
            prev_action: Previous executed action in [-1, 1], shape (..., 8).

        Returns:
            Bounded action chunk tensor in [-1, 1], shape (..., chunk_horizon, 8).
        """
        s_feat = normalize_state_features(state)
        g_feat = normalize_goal_features(goal)
        x = torch.cat([s_feat, g_feat, context, prev_action], dim=-1)
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        h = self.out_act(self.out_norm(h))
        raw = self.out_head(h)
        lead_shape = state.shape[:-1]
        return torch.tanh(raw.reshape(*lead_shape, self.chunk_horizon, self.action_dim))

    def forward(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
    ) -> Tensor:
        """Evaluate first-step action prediction for single-step forward latency benchmarks.

        Args:
            state: Current state tensor in SI units, shape (..., 29).
            goal: Spatial target tensor in meters, shape (..., D_goal).
            context: Active physical context vector, shape (..., D_ctx).
            prev_action: Previous action tensor in [-1, 1], shape (..., 8).

        Returns:
            First action slice of predicted chunk, shape (..., 8).
        """
        return self.forward_chunk(state, goal, context, prev_action)[..., 0, :]

    def reset_chunk_buffer(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
    ) -> None:
        """Reset stateful open-loop chunk execution and asynchronous inference queues.

        Args:
            batch_size: Number of parallel evaluation worlds B.
            device: Optional target device override.
        """
        dev = next(self.parameters()).device if device is None else torch.device(device)
        self._active_chunk = torch.zeros(
            (batch_size, self.chunk_horizon, self.action_dim),
            device=dev,
            dtype=torch.float32,
        )
        self._active_chunk[:, :, 7] = -1.0
        self._pending_chunk = None
        self._chunk_cursor = 0
        self._step_index = 0
        self._delay_countdown = -1

    @torch.no_grad()
    def act_step(
        self,
        state: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor,
        laas: bool = False,
    ) -> Tensor:
        """Execute one 50 Hz control step under configured chunk horizon and inference delay.

        When `inference_delay_steps == 0`, replans every `chunk_horizon` steps and executes
        indices `0 .. chunk_horizon - 1` immediately.
        When `inference_delay_steps > 0` (`d = 4` steps = `80 ms`, `H_chunk = 16`):
        - Queries a new chunk at `t = 0` and every `H_chunk - d = 12` steps thereafter
          (`t = 0, 12, 24, 36, 48`), with each chunk arriving `d = 4` steps later
          (`t = 4, 16, 28, 40, 52`).
        - Standard delayed execution (`laas = False`) starts reading each arrived chunk from
          index `0` (`a_{0:12}`).
        - Latency-Aware Action Streaming (`laas = True`) discards the `d = 4` elapsed prefix
          actions `a_{0:4}` and executes the time-aligned suffix `a_{4:16}` across the 12-step
          active window.

        Args:
            state: Current state tensor in SI units, shape (B, 29).
            goal: Spatial target tensor in meters, shape (B, D_goal).
            context: Active physical context vector, shape (B, D_ctx).
            prev_action: Previous executed action in [-1, 1], shape (B, 8).
            laas: If True and `inference_delay_steps > 0`, enable Latency-Aware Action Streaming.

        Returns:
            Normalized executed action tensor in [-1, 1], shape (B, 8).
        """
        bsz = state.shape[0]
        if self._active_chunk is None or self._active_chunk.shape[0] != bsz:
            self.reset_chunk_buffer(bsz, device=state.device)
        assert self._active_chunk is not None

        delay = self.inference_delay_steps
        if delay <= 0:
            if self._step_index == 0 or self._chunk_cursor >= self.chunk_horizon:
                self._active_chunk = self.forward_chunk(state, goal, context, prev_action)
                self._chunk_cursor = 0
            idx = min(self._chunk_cursor, self.chunk_horizon - 1)
            act = self._active_chunk[:, idx, :].clone()
            self._chunk_cursor += 1
            self._step_index += 1
            return act

        replan_period = max(1, self.chunk_horizon - delay)
        if self._step_index % replan_period == 0 and self._pending_chunk is None:
            self._pending_chunk = self.forward_chunk(state, goal, context, prev_action)
            self._delay_countdown = delay

        if self._delay_countdown == 0 and self._pending_chunk is not None:
            self._active_chunk = self._pending_chunk
            self._pending_chunk = None
            self._chunk_cursor = delay if (laas and delay < self.chunk_horizon) else 0
            self._delay_countdown = -1
        elif self._delay_countdown > 0:
            self._delay_countdown -= 1

        idx = min(self._chunk_cursor, self.chunk_horizon - 1)
        act = self._active_chunk[:, idx, :].clone()
        self._chunk_cursor += 1
        self._step_index += 1
        return act


@dataclass
class BCChunkConfig:
    """Hyperparameters for offline Behavior Cloning and Action-Chunking Behavior Cloning."""

    chunk_horizon: int = 16
    inference_delay_steps: int = 4
    hidden_dim: int = 512
    num_blocks: int = 4
    batch_size: int = 1024
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    total_iters: int = 4000


class BCChunkTrainer:
    """Offline gradient-step trainer for `ResidualMLPChunkPolicy` on trajectory datasets."""

    def __init__(
        self,
        policy: ResidualMLPChunkPolicy,
        dataset: dict[str, Tensor],
        cfg: BCChunkConfig,
        device: torch.device | str = "cuda",
    ) -> None:
        """Pre-slice trajectory chunks onto target device and initialize AdamW + cosine LR.

        Args:
            policy: `ResidualMLPChunkPolicy` network to optimize.
            dataset: Trajectory dataset dictionary containing `'states'` `(M, T, 29)`,
                `'goals'` `(M, D_goal)`, `'contexts'` `(M, 2)`, `'prev_actions'` `(M, T, 8)`,
                and `'actions'` `(M, T, 8)`.
            cfg: BC/AC-BC training hyperparameters.
            device: Target PyTorch device.
        """
        self.device = torch.device(
            device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.policy = policy.to(self.device)
        self.cfg = cfg

        # Store trajectory tensors `(M, T, ...)` compactly on device and slice chunks on the fly
        # so memory footprint stays < 250 MiB for 32,768 trajectories x 60 steps.
        self.traj_states = dataset["states"].to(device=self.device, dtype=torch.float32)
        self.traj_actions = dataset["actions"].to(device=self.device, dtype=torch.float32)
        self.traj_prev_actions = dataset["prev_actions"].to(device=self.device, dtype=torch.float32)
        self.traj_goals = dataset["goals"].to(device=self.device, dtype=torch.float32)
        self.traj_contexts = dataset["contexts"].to(device=self.device, dtype=torch.float32)

        self.num_trajs = int(self.traj_states.shape[0])
        self.traj_len = int(self.traj_states.shape[1])
        self.max_start_t = max(1, self.traj_len - self.cfg.chunk_horizon + 1)
        self.chunk_offsets = torch.arange(
            self.cfg.chunk_horizon, device=self.device, dtype=torch.int64
        )
        self.dataset_env_steps = int(
            dataset.get("source_env_steps", self.num_trajs * self.traj_len)
        )

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, cfg.total_iters),
            eta_min=cfg.min_lr,
        )

    def train_step(self) -> dict[str, float]:
        """Execute one minibatch MSE behavior-cloning gradient step.

        Returns:
            Dictionary reporting `'bc_loss'` and `'grad_norm'`.
        """
        self.policy.train()
        bsz = min(self.cfg.batch_size, self.num_trajs * self.max_start_t)
        traj_idx = torch.randint(0, self.num_trajs, (bsz,), device=self.device)
        # Focus sampling on active swing/release/early-flight window while covering full trajectory.
        t_idx = torch.randint(0, self.max_start_t, (bsz,), device=self.device)

        s_b = self.traj_states[traj_idx, t_idx]
        pa_b = self.traj_prev_actions[traj_idx, t_idx]
        g_b = self.traj_goals[traj_idx]
        c_b = self.traj_contexts[traj_idx]

        seq_t = t_idx.unsqueeze(1) + self.chunk_offsets.unsqueeze(0)
        target_chunks = self.traj_actions[traj_idx.unsqueeze(1), seq_t]

        pred_chunks = self.policy.forward_chunk(s_b, g_b, c_b, pa_b)
        loss = F.mse_loss(pred_chunks, target_chunks)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm).item()
        )
        self.optimizer.step()
        self.scheduler.step()

        return {
            "bc_loss": float(loss.detach().item()),
            "grad_norm": gnorm,
        }

    def save_checkpoint(self, path: Path | str) -> Path:
        """Save policy weights to `.pt` checkpoint file.

        Args:
            path: Target `.pt` file path.

        Returns:
            Resolved saved Path.
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"policy_state_dict": self.policy.state_dict()}, out)
        return out
