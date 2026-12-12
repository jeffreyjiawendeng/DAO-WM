"""Compute-matched Clipped Proximal Policy Optimization baseline trainer."""

from __future__ import annotations

from collections import deque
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
    """Hyperparameters for compute-matched PPO baselines (`ppo_scratch` and `ppo_warmstart`)."""

    horizon: int = 32
    num_minibatches: int = 4
    update_epochs: int = 5
    clip_eps: float = 0.2
    discount_gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    max_grad_norm: float = 1.0
    lr: float = 3e-4
    min_lr: float = 1e-5
    max_lr: float = 1e-3
    target_kl: float = 0.01
    use_kl_adaptive_lr: bool = True
    freeze_actor_iters: int = 0
    total_iterations: int = 12000


class PPOTrainer:
    """On-policy GAE + Clipped PPO trainer with empirical obs norm and KL-adaptive learning rate."""

    def __init__(
        self,
        env: MJWarpBallisticEnv,
        policy: GaussianPPOActorCritic,
        cfg: PPOConfig,
    ) -> None:
        """Allocate rollout buffers and configure AdamW optimizer.

        Args:
            env: Batched ballistic manipulation environment.
            policy: `GaussianPPOActorCritic` network on `env.device`.
            cfg: PPO hyperparameter configuration.
        """
        self.env = env
        self.device = env.device
        self.policy = policy.to(self.device)
        self.cfg = cfg
        self.current_lr: float = float(cfg.lr)
        self.iteration_count: int = 0

        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=self.current_lr, eps=1e-5)
        self.scheduler = (
            None
            if cfg.use_kl_adaptive_lr
            else torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, cfg.total_iterations), eta_min=cfg.lr * 0.1
            )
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
        self.rolling_sr: deque[float] = deque(maxlen=20)
        self.rolling_err: deque[float] = deque(maxlen=20)

    def _set_optimizer_lr(self, new_lr: float) -> None:
        """Update learning rate across all parameter groups."""
        self.current_lr = float(max(self.cfg.min_lr, min(self.cfg.max_lr, new_lr)))
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.current_lr

    def train_iteration(self) -> dict[str, float]:
        """Collect one H-step on-policy rollout across N worlds and run PPO epochs.

        During `1 .. freeze_actor_iters` (used by `ppo_warmstart`), actor weights remain frozen
        while only the value critic V and running empirical observation normalizer update.

        Returns:
            Dictionary reporting `env_steps`, `train_success_rate`, `train_landing_err_cm`,
            `grad_norm_pre_clip`, `pg_loss`, `vf_loss`, `approx_kl`, and `lr`.
        """
        self.iteration_count += 1
        ep_successes: list[Tensor] = []
        ep_errors_cm: list[Tensor] = []

        self.policy.eval()
        for t in range(self.cfg.horizon):
            state = self.cur_obs["state"]
            goal = self.cur_obs["goal"]
            ctx = self.cur_obs["context"]
            prev_act = self.cur_obs["prev_action"]

            self.policy.update_obs_norm(state, goal, ctx, prev_act)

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
            next_value = self.policy.forward_value(
                self.cur_obs["state"],
                self.cur_obs["goal"],
                self.cur_obs["context"],
                self.cur_obs["prev_action"],
            )
            advantages, returns = self._compute_gae(next_value)

        actor_frozen = self.iteration_count <= self.cfg.freeze_actor_iters
        update_stats = self._ppo_update(advantages, returns, actor_frozen=actor_frozen)

        if actor_frozen and self.iteration_count == self.cfg.freeze_actor_iters:
            self.policy.enable_actor_obs_norm_preserving_outputs()

        if self.scheduler is not None and not actor_frozen:
            self.scheduler.step()

        if ep_successes:
            batch_sr = float(torch.cat(ep_successes).mean().item())
            batch_err = float(torch.cat(ep_errors_cm).mean().item())
            self.rolling_sr.append(batch_sr)
            self.rolling_err.append(batch_err)

        sr = float(sum(self.rolling_sr) / len(self.rolling_sr)) if self.rolling_sr else 0.0
        err_cm = float(sum(self.rolling_err) / len(self.rolling_err)) if self.rolling_err else 100.0

        return {
            "env_steps": float(self.total_env_steps),
            "train_success_rate": sr,
            "train_landing_err_cm": err_cm,
            "grad_norm_pre_clip": update_stats["grad_norm"],
            "pg_loss": update_stats["pg_loss"],
            "vf_loss": update_stats["vf_loss"],
            "approx_kl": update_stats["approx_kl"],
            "lr": self.current_lr,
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

    def _ppo_update(
        self,
        advantages: Tensor,
        returns: Tensor,
        actor_frozen: bool = False,
    ) -> dict[str, float]:
        """Perform K epochs of shuffled minibatch clipped surrogate optimization.

        Args:
            advantages: Unnormalized advantage estimates, shape (H, N).
            returns: GAE value targets, shape (H, N).
            actor_frozen: If True, freeze actor weights and update strictly the value critic.

        Returns:
            Dictionary containing `grad_norm`, `pg_loss`, `vf_loss`, and `approx_kl`.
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
        pg_losses: list[float] = []
        vf_losses: list[float] = []
        kls: list[float] = []

        for _ in range(self.cfg.update_epochs):
            perm = torch.randperm(total_batch, device=self.device)
            for start in range(0, total_batch, mb_size):
                idx = perm[start : start + mb_size]
                if actor_frozen:
                    new_val = self.policy.forward_value(
                        b_states[idx], b_goals[idx], b_ctxs[idx], b_prev_acts[idx]
                    )
                    vf_loss = F.mse_loss(new_val, b_ret[idx])
                    loss = self.cfg.vf_coef * vf_loss
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gnorm = nn.utils.clip_grad_norm_(
                        self.policy.critic_net.parameters(), self.cfg.max_grad_norm
                    )
                    self.optimizer.step()
                    grad_norms.append(float(gnorm.item()))
                    pg_losses.append(0.0)
                    vf_losses.append(float(vf_loss.detach().item()))
                    kls.append(0.0)
                else:
                    mb_adv = b_adv[idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    dist, new_val = self.policy.get_dist_and_value(
                        b_states[idx], b_goals[idx], b_ctxs[idx], b_prev_acts[idx]
                    )
                    new_logp = dist.log_prob(b_acts[idx]).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()

                    log_ratio = new_logp - b_logp[idx]
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        approx_kl = float(torch.mean((ratio - 1.0) - log_ratio).item())

                    if self.cfg.use_kl_adaptive_lr and self.cfg.target_kl > 0.0:
                        if approx_kl > 2.0 * self.cfg.target_kl:
                            self._set_optimizer_lr(self.current_lr / 1.5)
                        elif approx_kl < 0.5 * self.cfg.target_kl:
                            self._set_optimizer_lr(self.current_lr * 1.5)

                    surr1 = ratio * mb_adv
                    surr2 = (
                        torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)
                        * mb_adv
                    )
                    pg_loss = -torch.min(surr1, surr2).mean()
                    vf_loss = F.mse_loss(new_val, b_ret[idx])

                    loss = pg_loss + self.cfg.vf_coef * vf_loss - self.cfg.ent_coef * entropy
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gnorm = nn.utils.clip_grad_norm_(
                        self.policy.parameters(), self.cfg.max_grad_norm
                    )
                    self.optimizer.step()

                    grad_norms.append(float(gnorm.item()))
                    pg_losses.append(float(pg_loss.detach().item()))
                    vf_losses.append(float(vf_loss.detach().item()))
                    kls.append(approx_kl)

        n_mb = max(1, len(grad_norms))
        return {
            "grad_norm": float(sum(grad_norms) / n_mb),
            "pg_loss": float(sum(pg_losses) / n_mb),
            "vf_loss": float(sum(vf_losses) / n_mb),
            "approx_kl": float(sum(kls) / n_mb),
        }

    def save_pt_checkpoint(self, path: str | Path) -> Path:
        """Save full PPO policy and normalizer state dict to `.pt` format.

        Args:
            path: Destination `.pt` file path.

        Returns:
            Resolved saved Path.
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "use_actor_obs_norm": self.policy.use_actor_obs_norm,
                "current_lr": self.current_lr,
            },
            out,
        )
        return out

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
