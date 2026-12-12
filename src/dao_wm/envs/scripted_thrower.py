"""Parameterized windup-whip-release heuristic thrower and elite demonstration collector."""

from __future__ import annotations

import torch
from torch import Tensor

from dao_wm.envs.mjwarp_env import MJWarpBallisticEnv


class ScriptedHeuristicThrower:
    """Per-world stochastic windup-whip-release heuristic controller for FR3 ballistic tasks."""

    def __init__(
        self,
        task_name: str,
        num_envs: int,
        device: torch.device,
        yaw_spread_rad: float = 0.45,
        action_noise_std: float = 0.06,
    ) -> None:
        """Allocate per-world swing amplitude, azimuth offset, and release-step parameters.

        Args:
            task_name: Canonical task identifier (`'sphere_hoop'`, `'disc_slot'`, `'box_bin'`).
            num_envs: Number of parallel simulation worlds N.
            device: Target PyTorch device.
            yaw_spread_rad: Random azimuth exploration range in radians.
            action_noise_std: Per-step Gaussian action jitter standard deviation.
        """
        self.task_name = str(task_name)
        self.num_envs = int(num_envs)
        self.device = device
        self.yaw_spread_rad = float(yaw_spread_rad)
        self.action_noise_std = float(action_noise_std)

        self.amp_min = 0.76 if self.task_name == "disc_slot" else 0.55
        self.amp_span = 1.0 - self.amp_min
        self.a5_whip = 0.72 if self.task_name == "disc_slot" else 0.94

        self.whip_amp = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.yaw_offset = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.rel_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self.resample()

    @torch.no_grad()
    def resample(self, env_ids: Tensor | None = None) -> None:
        """Sample fresh swing amplitude, azimuth offset, and release timing for worlds.

        Args:
            env_ids: Optional 1D int64 tensor of world indices to resample, shape (M,).
        """
        if env_ids is None:
            m = self.num_envs
            self.whip_amp = self.amp_min + self.amp_span * torch.rand(m, device=self.device)
            self.yaw_offset = (torch.rand(m, device=self.device) - 0.5) * self.yaw_spread_rad
            self.rel_step = torch.randint(13, 18, (m,), device=self.device, dtype=torch.int32)
        else:
            m = int(env_ids.numel())
            if m == 0:
                return
            self.whip_amp[env_ids] = self.amp_min + self.amp_span * torch.rand(
                m, device=self.device
            )
            self.yaw_offset[env_ids] = (
                torch.rand(m, device=self.device) - 0.5
            ) * self.yaw_spread_rad
            self.rel_step[env_ids] = torch.randint(
                13, 18, (m,), device=self.device, dtype=torch.int32
            )

    @torch.no_grad()
    def act(
        self,
        goal: Tensor,
        step_count: Tensor,
        env_slice: slice | None = None,
    ) -> Tensor:
        """Compute normalized heuristic throw actions in [-1, 1]^8 for the current control step.

        Args:
            goal: Spatial target coordinates in meters, shape (N, D_goal).
            step_count: Per-world integer episode step index, shape (N,).
            env_slice: Optional slice selecting a subset of worlds.

        Returns:
            Normalized action tensor in [-1, 1], shape (M, 8).
        """
        g_sub = goal if env_slice is None else goal[env_slice]
        sc_sub = step_count if env_slice is None else step_count[env_slice]
        amp = self.whip_amp if env_slice is None else self.whip_amp[env_slice]
        y_off = self.yaw_offset if env_slice is None else self.yaw_offset[env_slice]
        r_st = self.rel_step if env_slice is None else self.rel_step[env_slice]

        m = g_sub.shape[0]
        yaw_goal = torch.atan2(g_sub[:, 1], g_sub[:, 0])
        yaw = torch.clamp(0.85 * yaw_goal + y_off, -0.95, 0.95)

        a_out = torch.zeros((m, 8), device=self.device, dtype=torch.float32)
        a_out[:, 0] = yaw
        is_windup = sc_sub < 6
        a_out[:, 1] = torch.where(is_windup, -0.68 * amp, 0.88 * amp)
        a_out[:, 3] = torch.where(is_windup, -0.52 * amp, 0.95 * amp)
        a_out[:, 5] = torch.where(is_windup, -0.55 * amp, self.a5_whip * amp)
        a_out[:, 7] = torch.where(sc_sub >= r_st, 0.92, -0.88)

        if self.action_noise_std > 0.0:
            noise = self.action_noise_std * torch.randn((m, 8), device=self.device)
            noise[:, 7] *= 0.25
            a_out = torch.clamp(a_out + noise, -1.0, 1.0)
        return a_out


@torch.no_grad()
def collect_warmup_and_elite_throw_batch(
    env: MJWarpBallisticEnv,
    thrower: ScriptedHeuristicThrower,
    elite_fraction: float = 0.25,
    record_steps: int = 24,
) -> tuple[dict[str, Tensor], list[dict[str, Tensor]]]:
    """Execute one full 60-step heuristic episode across `env.num_envs` and extract top-25% elites.

    Args:
        env: Active `MJWarpBallisticEnv` instance.
        thrower: `ScriptedHeuristicThrower` controller matched to `env`.
        elite_fraction: Top fraction of trajectories ranked by lowest landing error (default 0.25).
        record_steps: Number of active pre-flight/release steps retained for BC warm-start.

    Returns:
        Tuple of:
            elite_dict: Flattened elite transitions (`'state'`, `'goal'`, `'context'`,
                `'prev_action'`, `'action'`) across `k_elite * record_steps` steps.
            trajectory_steps: List of 60 per-step transition dicts for replay buffer insertion.
    """
    obs = env.reset()
    thrower.resample()

    ep_s: list[Tensor] = []
    ep_g: list[Tensor] = []
    ep_c: list[Tensor] = []
    ep_pa: list[Tensor] = []
    ep_a: list[Tensor] = []
    traj_records: list[dict[str, Tensor]] = []
    last_info: dict[str, Tensor] = {}

    for step_i in range(env.cfg.episode_steps):
        act = thrower.act(obs["goal"], env.step_count)
        if step_i < record_steps:
            ep_s.append(obs["state"].clone())
            ep_g.append(obs["goal"].clone())
            ep_c.append(obs["context"].clone())
            ep_pa.append(obs["prev_action"].clone())
            ep_a.append(act.clone())

        next_obs, reward, done, last_info = env.step(act)
        traj_records.append(
            {
                "state": obs["state"].clone(),
                "action": act.clone(),
                "reward": reward.clone(),
                "next_state": next_obs["state"].clone(),
                "done": done.clone(),
                "goal": obs["goal"].clone(),
                "context": obs["context"].clone(),
                "prev_action": obs["prev_action"].clone(),
            }
        )
        obs = next_obs

    k_elite = max(1, int(round(env.num_envs * elite_fraction)))
    _, elite_envs = torch.topk(-last_info["landing_error_cm"], k=k_elite)

    elite_dict = {
        "state": torch.stack(ep_s, dim=0)[:, elite_envs].reshape(-1, env.STATE_DIM),
        "goal": torch.stack(ep_g, dim=0)[:, elite_envs].reshape(-1, env.cfg.goal_dim),
        "context": torch.stack(ep_c, dim=0)[:, elite_envs].reshape(-1, env.cfg.context_dim),
        "prev_action": torch.stack(ep_pa, dim=0)[:, elite_envs].reshape(-1, env.ACTION_DIM),
        "action": torch.stack(ep_a, dim=0)[:, elite_envs].reshape(-1, env.ACTION_DIM),
    }
    return elite_dict, traj_records
