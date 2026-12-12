"""Pre-allocated GPU ring buffer for multi-step world-model windows and imagination starts."""

from __future__ import annotations

import torch
from torch import Tensor


class SequenceReplayBuffer:
    """Static-shape device ring buffer storing parallel environment trajectories.

    Designed for zero dynamic allocation during sampling so multi-step window gathers
    and initial-state gathers remain compatible with CUDA graph capture.
    """

    def __init__(
        self,
        capacity_steps: int,
        num_envs: int,
        state_dim: int = 29,
        action_dim: int = 8,
        goal_dim: int = 3,
        context_dim: int = 2,
        device: torch.device | str = "cpu",
    ) -> None:
        """Allocate persistent ring buffer tensors on the target device.

        Args:
            capacity_steps: Temporal ring length T_cap per parallel environment.
            num_envs: Number of parallel simulation worlds N.
            state_dim: Dimensionality of physical state s_t (default 29).
            action_dim: Dimensionality of normalized action a_t (default 8).
            goal_dim: Dimensionality of spatial goal g_target (3 or 6).
            context_dim: Dimensionality of physical context vector xi (3 or 8).
            device: Target PyTorch device ("cpu" or "cuda").
        """
        self.capacity_steps = int(capacity_steps)
        self.num_envs = int(num_envs)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.goal_dim = int(goal_dim)
        self.context_dim = int(context_dim)
        self.device = torch.device(
            device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu"
        )

        shape_tn = (self.capacity_steps, self.num_envs)
        self.states = torch.zeros(
            (*shape_tn, self.state_dim), device=self.device, dtype=torch.float32
        )
        self.next_states = torch.zeros(
            (*shape_tn, self.state_dim), device=self.device, dtype=torch.float32
        )
        self.actions = torch.zeros(
            (*shape_tn, self.action_dim), device=self.device, dtype=torch.float32
        )
        self.prev_actions = torch.zeros(
            (*shape_tn, self.action_dim), device=self.device, dtype=torch.float32
        )
        self.goals = torch.zeros(
            (*shape_tn, self.goal_dim), device=self.device, dtype=torch.float32
        )
        self.contexts = torch.zeros(
            (*shape_tn, self.context_dim), device=self.device, dtype=torch.float32
        )
        self.rewards = torch.zeros(shape_tn, device=self.device, dtype=torch.float32)
        self.dones = torch.zeros(shape_tn, device=self.device, dtype=torch.float32)

        # Dedicated ring storing pre-release grasped states so imagined rollouts start pre-throw.
        self.grasped_cap: int = min(64, self.capacity_steps)
        shape_gn = (self.grasped_cap, self.num_envs)
        self.grasped_states = torch.zeros(
            (*shape_gn, self.state_dim), device=self.device, dtype=torch.float32
        )
        self.grasped_goals = torch.zeros(
            (*shape_gn, self.goal_dim), device=self.device, dtype=torch.float32
        )
        self.grasped_contexts = torch.zeros(
            (*shape_gn, self.context_dim), device=self.device, dtype=torch.float32
        )
        self.grasped_prev_actions = torch.zeros(
            (*shape_gn, self.action_dim), device=self.device, dtype=torch.float32
        )
        self.grasped_ptr: int = 0
        self.grasped_size: int = 0
        self.valid_grasped_tensor = torch.zeros(1, device=self.device, dtype=torch.int64)

        # Dedicated ring storing t=0 episode reset states for full-throw imagination rollouts.
        self.start_cap: int = min(32, self.capacity_steps)
        shape_sn = (self.start_cap, self.num_envs)
        self.start_states = torch.zeros(
            (*shape_sn, self.state_dim), device=self.device, dtype=torch.float32
        )
        self.start_goals = torch.zeros(
            (*shape_sn, self.goal_dim), device=self.device, dtype=torch.float32
        )
        self.start_contexts = torch.zeros(
            (*shape_sn, self.context_dim), device=self.device, dtype=torch.float32
        )
        self.start_prev_actions = torch.zeros(
            (*shape_sn, self.action_dim), device=self.device, dtype=torch.float32
        )
        self.start_ptr: int = 0
        self.start_size: int = 0
        self.valid_start_tensor = torch.zeros(1, device=self.device, dtype=torch.int64)

        self.write_ptr: int = 0
        self.size: int = 0
        self.write_ptr_tensor = torch.zeros(1, device=self.device, dtype=torch.int64)
        self.valid_steps_tensor = torch.zeros(1, device=self.device, dtype=torch.int64)

    @torch.no_grad()
    def add(
        self,
        state: Tensor,
        action: Tensor,
        reward: Tensor,
        next_state: Tensor,
        done: Tensor,
        goal: Tensor,
        context: Tensor,
        prev_action: Tensor | None = None,
    ) -> None:
        """Insert one batched transition slice across all N parallel environments.

        Args:
            state: Current state s_t, shape (N, D_state).
            action: Executed normalized action a_t, shape (N, D_act).
            reward: Step scalar reward r_t, shape (N,).
            next_state: Resulting state s_{t+1}, shape (N, D_state).
            done: Boolean or float episode termination flag, shape (N,).
            goal: Episode spatial target g_target, shape (N, D_goal).
            context: Episode physical context vector xi, shape (N, D_ctx).
            prev_action: Previous action a_{t-1}, shape (N, D_act). Defaults to zeros.
        """
        idx = self.write_ptr
        self.states[idx].copy_(state)
        self.actions[idx].copy_(action)
        self.rewards[idx].copy_(reward)
        self.next_states[idx].copy_(next_state)
        self.dones[idx].copy_(done.to(torch.float32))
        self.goals[idx].copy_(goal)
        self.contexts[idx].copy_(context)
        if prev_action is not None:
            self.prev_actions[idx].copy_(prev_action)
        else:
            self.prev_actions[idx].zero_()

        self.write_ptr = (self.write_ptr + 1) % self.capacity_steps
        self.size = min(self.size + 1, self.capacity_steps)
        self.write_ptr_tensor.fill_(self.write_ptr)
        self.valid_steps_tensor.fill_(self.size)

        # Update pre-release ring buffer for worlds where projectile is still held by gripper.
        is_grasped = (state[:, 14] < 0.073) & (state[:, 18] > 0.25)
        if self.grasped_size == 0 or bool(torch.any(is_grasped).item()):
            g_idx = self.grasped_ptr
            if self.grasped_size == 0:
                self.grasped_states[g_idx].copy_(state)
                self.grasped_goals[g_idx].copy_(goal)
                self.grasped_contexts[g_idx].copy_(context)
                if prev_action is not None:
                    self.grasped_prev_actions[g_idx].copy_(prev_action)
                else:
                    self.grasped_prev_actions[g_idx].zero_()
            else:
                prev_g = (g_idx - 1) % self.grasped_cap
                mask_s = is_grasped.unsqueeze(-1)
                self.grasped_states[g_idx].copy_(
                    torch.where(mask_s, state, self.grasped_states[prev_g])
                )
                self.grasped_goals[g_idx].copy_(
                    torch.where(mask_s, goal, self.grasped_goals[prev_g])
                )
                self.grasped_contexts[g_idx].copy_(
                    torch.where(mask_s, context, self.grasped_contexts[prev_g])
                )
                pa = prev_action if prev_action is not None else torch.zeros_like(action)
                self.grasped_prev_actions[g_idx].copy_(
                    torch.where(mask_s, pa, self.grasped_prev_actions[prev_g])
                )
            self.grasped_ptr = (self.grasped_ptr + 1) % self.grasped_cap
            self.grasped_size = min(self.grasped_size + 1, self.grasped_cap)
            self.valid_grasped_tensor.fill_(self.grasped_size)

        # Capture rest-velocity t=0 episode start states for end-to-end throw optimization.
        is_ep_start = is_grasped & (torch.sum(torch.abs(state[:, 7:14]), dim=-1) < 1e-4)
        if self.start_size == 0 or bool(torch.any(is_ep_start).item()):
            s_idx = self.start_ptr
            pa_s = prev_action if prev_action is not None else torch.zeros_like(action)
            if self.start_size == 0:
                self.start_states[s_idx].copy_(state)
                self.start_goals[s_idx].copy_(goal)
                self.start_contexts[s_idx].copy_(context)
                self.start_prev_actions[s_idx].copy_(pa_s)
            else:
                prev_s = (s_idx - 1) % self.start_cap
                mask_st = is_ep_start.unsqueeze(-1)
                self.start_states[s_idx].copy_(
                    torch.where(mask_st, state, self.start_states[prev_s])
                )
                self.start_goals[s_idx].copy_(torch.where(mask_st, goal, self.start_goals[prev_s]))
                self.start_contexts[s_idx].copy_(
                    torch.where(mask_st, context, self.start_contexts[prev_s])
                )
                self.start_prev_actions[s_idx].copy_(
                    torch.where(mask_st, pa_s, self.start_prev_actions[prev_s])
                )
            self.start_ptr = (self.start_ptr + 1) % self.start_cap
            self.start_size = min(self.start_size + 1, self.start_cap)
            self.valid_start_tensor.fill_(self.start_size)

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int = 8,
    ) -> dict[str, Tensor]:
        """Sample contiguous K-step transition windows with static episode-boundary masks.

        Args:
            batch_size: Number of sequences B to sample.
            seq_len: Autoregressive rollout window length K (default 8).

        Returns:
            Dictionary of fixed-shape device tensors:
                states: Initial window states, shape (B, K, D_state).
                next_states: Target next states, shape (B, K, D_state).
                actions: Window actions, shape (B, K, D_act).
                contexts: Window physical contexts, shape (B, K, D_ctx).
                valid_mask: Float mask in {0.0, 1.0} zeroing post-reset steps, shape (B, K).
        """
        valid_len = torch.clamp(self.valid_steps_tensor, min=seq_len + 1)
        is_full = self.valid_steps_tensor >= self.capacity_steps

        # Sample offsets prior to write_ptr so windows never cross the ring write seam.
        max_back = torch.where(
            is_full,
            torch.full_like(valid_len, self.capacity_steps - seq_len),
            torch.clamp(valid_len - seq_len, min=1),
        )
        rand_u = torch.rand((batch_size,), device=self.device)
        back_offset = (rand_u * max_back.to(torch.float32)).to(torch.int64) + seq_len
        t_start = (self.write_ptr_tensor - back_offset) % self.capacity_steps

        steps_offset = torch.arange(seq_len, device=self.device, dtype=torch.int64)
        t_idx = (t_start.unsqueeze(1) + steps_offset.unsqueeze(0)) % self.capacity_steps
        env_idx = torch.randint(
            0, self.num_envs, (batch_size, 1), device=self.device, dtype=torch.int64
        ).expand(batch_size, seq_len)

        seq_states = self.states[t_idx, env_idx]
        seq_next_states = self.next_states[t_idx, env_idx]
        seq_actions = self.actions[t_idx, env_idx]
        seq_contexts = self.contexts[t_idx, env_idx]
        seq_dones = self.dones[t_idx, env_idx]

        # Step k is valid iff no prior step j < k in the window terminated the episode.
        prior_dones = torch.cat(
            [torch.zeros((batch_size, 1), device=self.device), seq_dones[:, :-1]], dim=1
        )
        valid_mask = torch.cumprod(1.0 - prior_dones, dim=1)

        return {
            "states": seq_states,
            "next_states": seq_next_states,
            "actions": seq_actions,
            "contexts": seq_contexts,
            "valid_mask": valid_mask,
        }

    def sample_initial_states(self, batch_size: int) -> dict[str, Tensor]:
        """Sample pre-release grasped starting states for H-step imagined BPTT rollouts.

        Args:
            batch_size: Number of imagination trajectories B_imag.

        Returns:
            Dictionary with keys 'state' (B, D_state), 'goal' (B, D_goal),
            'context' (B, D_ctx), and 'prev_action' (B, D_act).
        """
        b_start = (7 * batch_size) // 8
        b_grasp = batch_size - b_start

        valid_s = torch.clamp(self.valid_start_tensor, min=1)
        ts_idx = (torch.rand((b_start,), device=self.device) * valid_s.to(torch.float32)).to(
            torch.int64
        ) % self.start_cap
        es_idx = torch.randint(0, self.num_envs, (b_start,), device=self.device, dtype=torch.int64)

        valid_g = torch.clamp(self.valid_grasped_tensor, min=1)
        tg_idx = (torch.rand((b_grasp,), device=self.device) * valid_g.to(torch.float32)).to(
            torch.int64
        ) % self.grasped_cap
        eg_idx = torch.randint(0, self.num_envs, (b_grasp,), device=self.device, dtype=torch.int64)

        return {
            "state": torch.cat(
                [self.start_states[ts_idx, es_idx], self.grasped_states[tg_idx, eg_idx]], dim=0
            ),
            "goal": torch.cat(
                [self.start_goals[ts_idx, es_idx], self.grasped_goals[tg_idx, eg_idx]], dim=0
            ),
            "context": torch.cat(
                [self.start_contexts[ts_idx, es_idx], self.grasped_contexts[tg_idx, eg_idx]], dim=0
            ),
            "prev_action": torch.cat(
                [
                    self.start_prev_actions[ts_idx, es_idx],
                    self.grasped_prev_actions[tg_idx, eg_idx],
                ],
                dim=0,
            ),
        }
