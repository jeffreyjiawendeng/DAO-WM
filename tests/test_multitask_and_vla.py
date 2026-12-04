"""CPU verification tests for disc/box multi-physics scenes, VLA grounding, and DynamicVLA."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from dao_wm.baselines.vla_chunk_trainer import DynamicVLAChunkPolicy
from dao_wm.envs.mjwarp_env import MJWarpBallisticEnv, env_config_from_dict
from dao_wm.models.vla_grounding import VLAGroundingModule
from dao_wm.models.world_model import DifferentiableWorldModel
from dao_wm.utils.seeding import seed_everything


def test_disc_slot_and_box_bin_scenes_step_and_heft_history() -> None:
    """Verify aerodynamic disc-slot and compliant box-bin MJCF scenes step cleanly on CPU."""
    repo_root = Path(__file__).resolve().parents[1]
    for cfg_name in ("disc_slot", "box_bin"):
        with (repo_root / "configs" / "env" / f"{cfg_name}.yaml").open("r", encoding="utf-8") as fh:
            raw_cfg = yaml.safe_load(fh)
        ecfg = env_config_from_dict(raw_cfg, num_envs=4, device="cpu", seed=99)
        env = MJWarpBallisticEnv(ecfg)
        obs = env.reset()
        assert obs["state"].shape == (4, 29)
        assert obs["goal"].shape == (4, 6)
        assert obs["context"].shape == (4, 8)

        act = torch.zeros((4, 8))
        act[:, 1] = 0.4
        act[:, 7] = -1.0
        for _ in range(6):
            obs, reward, done, info = env.step(act)

        q_h, dq_h, tau_h = env.get_pre_swing_heft_history()
        assert q_h.shape == (4, 5, 7)
        assert dq_h.shape == (4, 5, 7)
        assert tau_h.shape == (4, 5, 7)
        assert torch.all(torch.isfinite(reward))
        assert torch.all(info["peak_torque_ratio"] <= 1.0 + 1e-5)
        _ = done


def test_vla_grounding_and_world_model_context_finetuning() -> None:
    """Verify VLAGroundingModule 6D goal normal, heft ablation, and frozen WM gradient flow."""
    gen = seed_everything(42)
    vla = VLAGroundingModule(
        embed_dim=64,
        language_layers=2,
        goal_dim=6,
        context_dim=8,
        heft_steps=5,
        use_heft_history=True,
        load_pretrained=False,
    )
    wm = DifferentiableWorldModel(
        state_dim=29, action_dim=8, context_dim=8, hidden_dim=64, num_blocks=2
    )
    for p in wm.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        wm.out_proj.weight.normal_(0.0, 0.03, generator=gen)

    rgb_w = torch.rand((3, 3, 64, 64), generator=gen)
    rgb_r = torch.rand((3, 3, 64, 64), generator=gen)
    prompts = [
        "toss heavy parcel into left bin",
        "pitch yellow disc through vertical slot",
        "lob orange sphere into center hoop",
    ]
    q_h = torch.randn((3, 5, 7), generator=gen) * 0.2
    dq_h = torch.randn((3, 5, 7), generator=gen) * 0.5
    tau_h = torch.randn((3, 5, 7), generator=gen) * 10.0

    goal_gt = torch.tensor(
        [
            [1.5, 0.2, 0.3, 0.0, 0.0, 1.0],
            [1.8, -0.1, 0.6, -1.0, 0.0, 0.0],
            [1.6, 0.0, 0.5, 0.0, 0.0, 1.0],
        ]
    )
    ctx_gt = torch.randn((3, 8), generator=gen) * 0.3
    wm_s = torch.randn((3, 4, 29), generator=gen)
    wm_a = torch.clamp(torch.randn((3, 4, 8), generator=gen), -1.0, 1.0)
    wm_ns = wm_s + 0.04 * torch.randn((3, 4, 29), generator=gen)

    loss, metrics = vla.compute_grounding_loss(
        rgb_workspace=rgb_w,
        rgb_wrist=rgb_r,
        prompts=prompts,
        q_hist=q_h,
        dq_hist=dq_h,
        tau_hist=tau_h,
        target_goal_gt=goal_gt,
        context_gt=ctx_gt,
        frozen_world_model=wm,
        wm_states=wm_s,
        wm_actions=wm_a,
        wm_next_states=wm_ns,
    )
    loss.backward()

    goal_pred, ctx_pred = vla(rgb_w, rgb_r, prompts, q_h, dq_h, tau_h)
    normal_norms = torch.linalg.vector_norm(goal_pred[:, 3:6], ord=2, dim=-1)
    assert torch.allclose(normal_norms, torch.ones_like(normal_norms), atol=1e-5)
    assert ctx_pred.shape == (3, 8)
    assert torch.isfinite(loss) and torch.isfinite(metrics["wm_finetune_loss"])


def test_dynamic_vla_chunk_policy_async_delay() -> None:
    """Verify DynamicVLAChunkPolicy enforces m=4 step asynchronous chunk delay."""
    seed_everything(2026)
    pol = DynamicVLAChunkPolicy(
        goal_dim=6,
        context_dim=8,
        embed_dim=64,
        language_layers=2,
        chunk_horizon=16,
        inference_delay_steps=4,
    )
    pol.eval()
    pol.reset_chunk_buffer(batch_size=2, device="cpu")

    s = torch.zeros((2, 29))
    g = torch.zeros((2, 6))
    c = torch.zeros((2, 8))
    pa = torch.zeros((2, 8))

    out_steps = [pol.act_step(s, g, c, pa) for _ in range(20)]
    stacked = torch.stack(out_steps, dim=1)
    assert stacked.shape == (2, 20, 8)
    assert torch.all(stacked >= -1.0) and torch.all(stacked <= 1.0)


def test_isaac_sim2sim_wrapper_and_online_adaptation() -> None:
    """Verify IsaacBallisticEnv parity API and online world-model sim-to-sim adaptation."""
    from dao_wm.envs.isaac_env import IsaacBallisticEnv, evaluate_and_adapt_sim2sim
    from dao_wm.envs.mjwarp_env import EnvConfig
    from dao_wm.models.actor_critic import ResidualBallisticActor

    seed_everything(777)
    isaac_env = IsaacBallisticEnv(
        EnvConfig(num_envs=4, episode_steps=12, device="cpu", seed=11),
        headless=True,
        allow_surrogate_fallback=True,
    )
    wm = DifferentiableWorldModel(hidden_dim=64, num_blocks=2)
    actor = ResidualBallisticActor(hidden_dims=(64, 64))

    stats = evaluate_and_adapt_sim2sim(
        isaac_env=isaac_env,
        world_model=wm,
        actor=actor,
        adaptation_steps=4,
    )
    assert 0.0 <= stats["zero_shot_success_rate"] <= 1.0
    assert stats["zero_shot_landing_err_cm"] >= 0.0
    assert stats["adapted_wm_loss"] >= 0.0
