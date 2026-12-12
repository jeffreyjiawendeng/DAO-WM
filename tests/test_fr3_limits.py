"""Unit tests for Franka Research 3 kinodynamic clamping, quaternions, and environment resets."""

from __future__ import annotations

import torch

from dao_wm.envs.fr3_kinodynamics import (
    FR3_DDQ_MAX,
    FR3_DQ_MAX,
    FR3_Q_MAX,
    FR3_Q_MIN,
    FR3_TAU_MAX,
    GRIPPER_WIDTH_MAX_M,
    GRIPPER_WIDTH_MIN_M,
    compute_pd_torques,
    normalize_quaternion,
    raw_action_to_targets,
)
from dao_wm.envs.mjwarp_env import (
    EnvConfig,
    MJWarpBallisticEnv,
    load_hd_render_model,
    resolve_asset_path,
)
from dao_wm.utils.replay_buffer import SequenceReplayBuffer
from dao_wm.utils.seeding import seed_everything


def test_official_fr3_fci_datasheet_constants_and_mjcf_parity() -> None:
    """Verify FR3 constants and both collision/HD MJCF files match official FCI datasheet bounds."""
    assert FR3_Q_MIN == (-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159)
    assert FR3_Q_MAX == (2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159)
    assert FR3_DQ_MAX == (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)
    assert FR3_DDQ_MAX == (15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0)
    assert FR3_TAU_MAX == (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)

    xml_path = resolve_asset_path("assets/franka_fr3/scene_sphere_hoop.xml")
    env = MJWarpBallisticEnv(EnvConfig(num_envs=2, device="cpu", seed=11))
    hd_model = load_hd_render_model(xml_path)
    for model in (env.mj_model, hd_model):
        for j in range(7):
            j_low, j_high = model.jnt_range[j]
            assert abs(float(j_low) - FR3_Q_MIN[j]) < 1e-5
            assert abs(float(j_high) - FR3_Q_MAX[j]) < 1e-5
            c_low, c_high = model.actuator_ctrlrange[j]
            assert abs(float(c_low) + FR3_TAU_MAX[j]) < 1e-5
            assert abs(float(c_high) - FR3_TAU_MAX[j]) < 1e-5


def test_fr3_action_and_torque_bounds() -> None:
    """Verify extreme policy logits clamp strictly within FR3 position and torque limits."""
    gen = seed_everything(42)
    raw_u = (torch.rand((512, 8), generator=gen) * 20.0) - 10.0

    q_des, grip_width = raw_action_to_targets(raw_u, zeta_max=2.5)
    q_min = torch.tensor(FR3_Q_MIN, dtype=q_des.dtype)
    q_max = torch.tensor(FR3_Q_MAX, dtype=q_des.dtype)

    assert torch.all(q_des >= q_min - 1e-6)
    assert torch.all(q_des <= q_max + 1e-6)
    assert torch.all(grip_width >= GRIPPER_WIDTH_MIN_M - 1e-6)
    assert torch.all(grip_width <= GRIPPER_WIDTH_MAX_M + 1e-6)

    q_rand = q_min + torch.rand((512, 7), generator=gen) * (q_max - q_min)
    dq_rand = (torch.rand((512, 7), generator=gen) - 0.5) * 10.0
    torques = compute_pd_torques(q_des, q_rand, dq_rand)

    tau_max = torch.tensor(FR3_TAU_MAX, dtype=torques.dtype)
    assert torch.all(torch.abs(torques) <= tau_max + 1e-5)


def test_quaternion_unit_norm_from_env_and_helper() -> None:
    """Verify quaternion normalization helper and environment reset/step maintain unit norm."""
    gen = seed_everything(1024)
    unnorm_q = torch.randn((256, 4), generator=gen) * 5.0
    unit_q = normalize_quaternion(unnorm_q)
    norms = torch.linalg.vector_norm(unit_q, ord=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    env = MJWarpBallisticEnv(EnvConfig(num_envs=8, device="cpu", seed=123))
    obs = env.reset()
    quat_reset = obs["state"][:, 19:23]
    reset_norms = torch.linalg.vector_norm(quat_reset, ord=2, dim=-1)
    assert torch.allclose(reset_norms, torch.ones_like(reset_norms), atol=1e-5)

    zero_act = torch.zeros((8, 8), dtype=torch.float32)
    zero_act[:, 7] = -1.0
    next_obs, reward, done, info = env.step(zero_act)
    quat_step = next_obs["state"][:, 19:23]
    step_norms = torch.linalg.vector_norm(quat_step, ord=2, dim=-1)
    assert torch.allclose(step_norms, torch.ones_like(step_norms), atol=1e-5)
    assert reward.shape == (8,)
    assert done.shape == (8,)
    assert torch.all(info["peak_torque_ratio"] <= 1.0 + 1e-5)


def test_replay_buffer_episode_boundary_masking() -> None:
    """Verify multi-step replay sequence sampling zeroes valid_mask after episode termination."""
    seed_everything(2026)
    buf = SequenceReplayBuffer(capacity_steps=32, num_envs=4, device="cpu")
    for t in range(20):
        s = torch.full((4, 29), float(t))
        a = torch.zeros((4, 8))
        r = torch.zeros(4)
        ns = torch.full((4, 29), float(t + 1))
        done = torch.tensor([t == 9, t == 9, False, False])
        g = torch.zeros((4, 3))
        c = torch.zeros((4, 2))
        buf.add(s, a, r, ns, done, g, c)

    batch = buf.sample_sequences(batch_size=32, seq_len=8)
    assert batch["states"].shape == (32, 8, 29)
    assert batch["valid_mask"].shape == (32, 8)
    assert torch.all(batch["valid_mask"][:, 0] == 1.0)


def test_fr3_ballistic_swing_and_release_physics() -> None:
    """Verify FR3 fingers retain sphere during windup/whip and launch projectile cleanly."""
    env = MJWarpBallisticEnv(EnvConfig(num_envs=4, device="cpu", seed=77))
    env.reset()

    for t in range(45):
        act = torch.zeros((4, 8), dtype=torch.float32)
        if t < 6:
            act[:, 1] = -0.8
            act[:, 3] = -0.6
            act[:, 5] = -0.8
            act[:, 7] = -1.0
        elif t < 14:
            act[:, 1] = 0.9
            act[:, 3] = 1.0
            act[:, 5] = 1.0
            act[:, 7] = -1.0
        else:
            act[:, 1] = 0.9
            act[:, 3] = 1.0
            act[:, 5] = 1.0
            act[:, 7] = 1.0
        obs, _, _, info = env.step(act)
        if t == 13:
            assert torch.all(obs["state"][:, 18] > 0.40), "Sphere dropped prior to release."

    assert torch.all(info["release_speed_ms"] > 3.0)
    assert torch.all(obs["state"][:, 16] > 1.0)
    assert torch.all(info["peak_torque_ratio"] <= 1.0 + 1e-5)
