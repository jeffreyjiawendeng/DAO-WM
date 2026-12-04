"""Compute-matched Clipped Proximal Policy Optimization baseline trainer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import Tensor

from dao_wm.envs.mjwarp_env import MJWarpBallisticEnv
from dao_wm.models.actor_critic import GaussianPPOActorCritic


@dataclass
class PPOConfig:
    """Hyperparameters for compute-matched model-free PPO baseline."""

    horizon: int = 32
    num_minibatches: int = 4
    update_epochs: int = 5
    clip_eps: float = 0.2
    discount_gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    ent_coef: float = 0.002
    max_grad_norm: float = 1.0
    lr: float = 3e-4
    total_iterations: int = 2000


class PPOTrainer:
    """On-policy GAE + Clipped PPO trainer operating directly on MJWarpBallisticEnv."""

    def __init__(
        self,
        env: MJWarpBallisticEnv,
        policy: GaussianPPOActorCritic,
        cfg: PPOConfig,
    ) -> None:
        """Allocate rollout buffers and configure cosine-annealed AdamW optimizer.

        Args:
            env: Batched ballistic manipulation environment.
            policy: GaussianPPOActorCritic network on `env.device`.
            cfg: PPO hyperparameter configuration.
        """
        self.env = env
        self.device = env.device
        self.policy = policy.to(self.device)
        self.cfg = cfg

        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=cfg.lr, eps=1e-5)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, cfg.total_iterations), eta_min=cfg.lr * 0.1
        )

        h = cfg.horizon
        n = env.num_envs
        self.obs_states = torch.zeros((h, n, env.STATE_DIM), device=self.device)
        self.obs_goals = torch.zeros((h, n, env.cfg.goal_dim), device=self.device)
        self.obs_contexts = torch.zeros((h, n, env.cfg.context_dim), device=self.device)
        self.obs_prev_acts = torch.zeros((h, n, env.ACTION_DIM), device=self.device)
        self.raw_actions = torch.zeros((h, n, env.ACTION_DIM), device=self.device)
        self.log_probs = torch.zeros((h, n), device=self.device)
        self.rewards = torch.zeros((h, n), device=self.device)
        self.dones = torch.zeros((h, n), device=self.device)
        self.values = torch.zeros((h, n), device=self.device)

        self.cur_obs = self.env.reset()
        self.total_env_steps: int = 0

    def train_iteration(self) -> dict[str, float]:
        """Collect one H-step on-policy rollout across N worlds and run PPO epochs.

        Returns:
            Dictionary containing rolling episode success rate, landing error (cm),
            pre-clip policy gradient norm, and total environment transitions.
        """
        ep_successes: list[Tensor] = []
        ep_errors_cm: list[Tensor] = []

        self.policy.eval()
        for t in range(self.cfg.horizon):
            state = self.cur_obs["state"]
            goal = self.cur_obs["goal"]
            ctx = self.cur_obs["context"]
            prev_act = self.cur_obs["prev_action"]

            with torch.no_grad():
                dist, val = self.policy.get_dist_and_value(state, goal, ctx, prev_act)
                sampled_act = dist.sample()
                logp = dist.log_prob(sampled_act).sum(dim=-1)
                exec_act = torch.clamp(sampled_act, -1.0, 1.0)

            next_obs, reward, done, info = self.env.step(exec_act)
            self.total_env_steps += self.env.num_envs

            self.obs_states[t].copy_(state)
            self.obs_goals[t].copy_(goal)
            self.obs_contexts[t].copy_(ctx)
            self.obs_prev_acts[t].copy_(prev_act)
            self.raw_actions[t].copy_(sampled_act)
            self.log_probs[t].copy_(logp)
            self.rewards[t].copy_(reward)
            self.dones[t].copy_(done.to(torch.float32))
            self.values[t].copy_(val)

            if torch.any(done):
                done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
                ep_successes.append(info["success"][done_ids].to(torch.float32))
                ep_errors_cm.append(info["landing_error_cm"][done_ids])
                next_obs = self.env.reset(done_ids)

            self.cur_obs = next_obs

        with torch.no_grad():
            _, next_value = self.policy.get_dist_and_value(
                self.cur_obs["state"],
                self.cur_obs["goal"],
                self.cur_obs["context"],
                self.cur_obs["prev_action"],
            )
            advantages, returns = self._compute_gae(next_value)

        grad_norm = self._ppo_update(advantages, returns)
        self.scheduler.step()

        if ep_successes:
            sr = float(torch.cat(ep_successes).mean().item())
            err_cm = float(torch.cat(ep_errors_cm).mean().item())
        else:
            sr = 0.0
            err_cm = 100.0

        return {
            "env_steps": float(self.total_env_steps),
            "train_success_rate": sr,
            "train_landing_err_cm": err_cm,
            "grad_norm_pre_clip": grad_norm,
        }

    def _compute_gae(self, last_value: Tensor) -> tuple[Tensor, Tensor]:
        """Compute Generalized Advantage Estimation (GAE-lambda) over the collected horizon.

        Args:
            last_value: Bootstrap critic value at step H, shape (N,).

        Returns:
            Tuple of (advantages, returns), each of shape (H, N).
        """
        advantages = torch.zeros_like(self.rewards)
        last_gae = torch.zeros_like(last_value)
        gamma = self.cfg.discount_gamma
        lam = self.cfg.gae_lambda

        for t in range(self.cfg.horizon - 1, -1, -1):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = last_value if t == self.cfg.horizon - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            last_gae = delta + gamma * lam * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + self.values
        return advantages, returns

    def _ppo_update(self, advantages: Tensor, returns: Tensor) -> float:
        """Perform K epochs of shuffled minibatch clipped surrogate optimization.

        Args:
            advantages: Unnormalized advantage estimates, shape (H, N).
            returns: GAE value targets, shape (H, N).

        Returns:
            Mean pre-clip global gradient norm across minibatch updates.
        """
        self.policy.train()
        total_batch = self.cfg.horizon * self.env.num_envs
        mb_size = max(1, total_batch // self.cfg.num_minibatches)

        b_states = self.obs_states.reshape(total_batch, -1)
        b_goals = self.obs_goals.reshape(total_batch, -1)
        b_ctxs = self.obs_contexts.reshape(total_batch, -1)
        b_prev_acts = self.obs_prev_acts.reshape(total_batch, -1)
        b_acts = self.raw_actions.reshape(total_batch, -1)
        b_logp = self.log_probs.reshape(total_batch)
        b_adv = advantages.reshape(total_batch)
        b_ret = returns.reshape(total_batch)

        grad_norms: list[float] = []
        for _ in range(self.cfg.update_epochs):
            perm = torch.randperm(total_batch, device=self.device)
            for start in range(0, total_batch, mb_size):
                idx = perm[start : start + mb_size]
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                dist, new_val = self.policy.get_dist_and_value(
                    b_states[idx], b_goals[idx], b_ctxs[idx], b_prev_acts[idx]
                )
                new_logp = dist.log_prob(b_acts[idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(new_logp - b_logp[idx])
                surr1 = ratio * mb_adv
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv
                )
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = F.mse_loss(new_val, b_ret[idx])

                loss = pg_loss + self.cfg.vf_coef * vf_loss - self.cfg.ent_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                grad_norms.append(float(gnorm.item()))
                self.optimizer.step()

        return float(sum(grad_norms) / max(1, len(grad_norms)))

    def save_checkpoint(self, out_dir: str | Path) -> Path:
        """Save PPO policy weights in safetensors format.

        Args:
            out_dir: Checkpoint output directory.

        Returns:
            Path to the written `.safetensors` file.
        """
        ckpt_dir = Path(out_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / "ppo_policy.safetensors"
        state_tensors = {k: v.contiguous() for k, v in self.policy.state_dict().items()}
        save_file(state_tensors, str(path))
        return path

    def load_checkpoint(self, ckpt_path: str | Path) -> None:
        """Load PPO policy weights from a safetensors checkpoint file.

        Args:
            ckpt_path: Path to `ppo_policy.safetensors` or its parent directory.
        """
        p = Path(ckpt_path)
        if p.is_dir():
            p = p / "ppo_policy.safetensors"
        tensors = load_file(str(p), device=str(self.device))
        self.policy.load_state_dict(tensors)
