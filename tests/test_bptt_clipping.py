"""Unit tests for batch-median cotangent norm clipping under 10^4x contact-release spikes."""

from __future__ import annotations

import torch

from dao_wm.baselines.ppo_trainer import PPOConfig, PPOTrainer
from dao_wm.envs.mjwarp_env import EnvConfig, MJWarpBallisticEnv
from dao_wm.models.actor_critic import (
    GaussianPPOActorCritic,
    ImaginedValueCritic,
    ResidualBallisticActor,
)
from dao_wm.models.world_model import DifferentiableWorldModel
from dao_wm.optim.bptt import (
    BPTTConfig,
    clip_cotangent_to_batch_median,
    compute_imagined_bptt_losses,
    with_cotangent_clip,
)
from dao_wm.utils.seeding import seed_everything


class _StiffSpikeTransition(torch.autograd.Function):
    """Synthetic transition injecting a 10^4x Jacobian spike on sample 0 at step t=15."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        state: torch.Tensor,
        action: torch.Tensor,
        is_spike_step: bool,
    ) -> torch.Tensor:
        ctx.is_spike_step = is_spike_step
        return 0.98 * state + torch.nn.functional.pad(
            action, (0, state.shape[-1] - action.shape[-1])
        )

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        grad_state = 0.98 * grad_out.clone()
        grad_act = grad_out[:, :8].clone()
        if ctx.is_spike_step:
            grad_state[0] = grad_state[0] * 1e4
            grad_act[0] = grad_act[0] * 1e4
        return grad_state, grad_act, None


def test_bptt_spike_at_step_15_clipped_to_batch_median() -> None:
    """Inject 10^4x Jacobian spike at t=15 across B=64 rollouts and verify bounded gradients."""
    gen = seed_everything(2026)
    batch_size = 64
    horizon = 32
    kappa = 3.0

    s_cur = torch.randn((batch_size, 29), generator=gen)
    actions = [
        (torch.randn((batch_size, 8), generator=gen) * 0.2).requires_grad_(True)
        for _ in range(horizon)
    ]

    for t in range(horizon):
        act_c = with_cotangent_clip(actions[t], kappa=kappa)
        s_next = _StiffSpikeTransition.apply(s_cur, act_c, t == 15)
        s_cur = with_cotangent_clip(s_next, kappa=kappa)

    loss = torch.sum(s_cur * s_cur)
    loss.backward()

    for t in range(16):
        g = actions[t].grad
        assert g is not None
        assert torch.all(torch.isfinite(g)), f"Non-finite action gradient at step t={t}"
        sample_norms = torch.linalg.vector_norm(g, ord=2, dim=-1)
        med = torch.median(sample_norms)
        # Every sample norm (including sample 0) must stay bounded near kappa * batch_median.
        assert float(sample_norms.max().item()) <= float((kappa * med).item()) * 1.05 + 1e-6


def test_direct_clip_cotangent_sanitizes_inf_and_nan() -> None:
    """Verify clip_cotangent_to_batch_median removes NaN/Inf outliers without corrupting batch."""
    gen = seed_everything(99)
    raw_grad = torch.randn((64, 8), generator=gen)
    clean_norms = torch.linalg.vector_norm(raw_grad[2:], ord=2, dim=-1)
    expected_med = float(torch.median(clean_norms).item())

    raw_grad[0, 0] = float("nan")
    raw_grad[1, :] = 1e6

    clipped = clip_cotangent_to_batch_median(raw_grad, kappa=3.0)
    assert torch.all(torch.isfinite(clipped))
    max_norm = float(torch.linalg.vector_norm(clipped, ord=2, dim=-1).max().item())
    assert max_norm <= 3.0 * expected_med * 1.15 + 1e-5


def test_end_to_end_imagined_bptt_and_ppo_cpu_step() -> None:
    """Verify imagined BPTT losses and PPO trainer execute cleanly on CPU."""
    gen = seed_everything(123)
    wm = DifferentiableWorldModel(hidden_dim=128, num_blocks=2)
    actor = ResidualBallisticActor(hidden_dims=(128, 64))
    critic = ImaginedValueCritic(hidden_dims=(64, 32))

    s0 = torch.randn((16, 29), generator=gen)
    s0[:, 19:23] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    goal = torch.randn((16, 3), generator=gen)
    ctx = torch.randn((16, 2), generator=gen)
    prev_a = torch.zeros((16, 8))
    norm_buf = torch.zeros(())

    actor_loss, critic_loss, metrics = compute_imagined_bptt_losses(
        world_model=wm,
        actor=actor,
        critic=critic,
        init_state=s0,
        goal=goal,
        context=ctx,
        init_prev_action=prev_a,
        cfg=BPTTConfig(horizon=8, cotangent_clip_kappa=3.0),
        pre_clip_norm_buffer=norm_buf,
    )
    actor_loss.backward()
    critic.zero_grad(set_to_none=True)
    critic_loss.backward()

    assert torch.isfinite(actor_loss) and torch.isfinite(critic_loss)
    assert torch.isfinite(metrics["imagined_err_cm"])

    env = MJWarpBallisticEnv(EnvConfig(num_envs=4, episode_steps=16, device="cpu", seed=7))
    ppo_policy = GaussianPPOActorCritic(actor_dims=(64, 64), critic_dims=(64, 32))
    trainer = PPOTrainer(
        env=env,
        policy=ppo_policy,
        cfg=PPOConfig(horizon=8, num_minibatches=2, update_epochs=2, total_iterations=10),
    )
    stats = trainer.train_iteration()
    assert stats["env_steps"] == 32.0
    assert stats["grad_norm_pre_clip"] >= 0.0


def test_learner_step_zero_host_tensor_allocations_after_warmup(monkeypatch: object) -> None:
    """Verify WM + BPTT + Muon + EMA learner step makes zero torch.tensor/as_tensor host copies."""
    from dao_wm.models.actor_critic import PolicyWithEMA
    from dao_wm.optim.muon import build_hybrid_optimizer
    from dao_wm.utils.replay_buffer import SequenceReplayBuffer

    seed_everything(314)
    wm = DifferentiableWorldModel(context_dim=8, hidden_dim=128, num_blocks=2)
    online_actor = ResidualBallisticActor(goal_dim=6, context_dim=8, hidden_dims=(128, 64))
    actor_ema = PolicyWithEMA(online_actor, tau_ema=0.975)
    critic = ImaginedValueCritic(goal_dim=6, context_dim=8, hidden_dims=(64, 32))

    wm_opt = build_hybrid_optimizer(wm, use_muon=True, muon_lr=3e-4, adamw_lr=3e-4)
    actor_opt = build_hybrid_optimizer(online_actor, use_muon=True, muon_lr=3e-4, adamw_lr=3e-4)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)

    replay = SequenceReplayBuffer(capacity_steps=24, num_envs=4, goal_dim=6, context_dim=8)
    for t in range(16):
        s = torch.randn((4, 29)) * 0.05
        if t == 0:
            s[:, 7:14] = 0.0
        s[:, 14] = 0.062
        s[:, 18] = 0.48
        s[:, 19:23] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        replay.add(
            state=s,
            action=torch.zeros((4, 8)),
            reward=torch.zeros(4),
            next_state=s.clone(),
            done=torch.zeros(4, dtype=torch.bool),
            goal=torch.randn((4, 6)),
            context=torch.randn((4, 8)),
            prev_action=torch.zeros((4, 8)),
        )

    bptt_cfg = BPTTConfig(horizon=8, orientation_loss_weight=0.45)
    pre_clip_buf = torch.zeros(())

    def _step_fn() -> None:
        seq = replay.sample_sequences(batch_size=8, seq_len=6)
        wm_opt.zero_grad(set_to_none=False)
        wm_loss, _, _ = wm.compute_multistep_loss(
            states=seq["states"],
            actions=seq["actions"],
            next_states=seq["next_states"],
            contexts=seq["contexts"],
            valid_mask=seq["valid_mask"],
        )
        wm_loss.backward()
        wm_opt.step()

        init_b = replay.sample_initial_states(batch_size=8)
        actor_opt.zero_grad(set_to_none=False)
        critic_opt.zero_grad(set_to_none=False)
        a_loss, c_loss, _ = compute_imagined_bptt_losses(
            world_model=wm,
            actor=online_actor,
            critic=critic,
            init_state=init_b["state"],
            goal=init_b["goal"],
            context=init_b["context"],
            init_prev_action=init_b["prev_action"],
            cfg=bptt_cfg,
            pre_clip_norm_buffer=pre_clip_buf,
        )
        a_loss.backward()
        actor_opt.step()
        critic_opt.zero_grad(set_to_none=False)
        c_loss.backward()
        critic_opt.step()
        actor_ema.update_ema()

    # Run 2 warmup iterations to populate optimizer states and device constant caches.
    _step_fn()
    _step_fn()

    def _forbid_host_copy(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("Forbidden host-to-device tensor copy during CUDA graph capture!")

    mp = monkeypatch  # type: ignore[assignment]
    mp.setattr(torch, "tensor", _forbid_host_copy)  # type: ignore[attr-defined]
    mp.setattr(torch, "as_tensor", _forbid_host_copy)  # type: ignore[attr-defined]

    # Third call simulates CUDA graph capture: must perform zero host tensor constructions.
    _step_fn()

    # Verify all continuation modes ('learned_free_flight', 'analytic_ode', 'none') avoid copies.
    mp.undo()  # type: ignore[attr-defined]
    for cont_mode in ("analytic_ode", "none"):
        bptt_alt = BPTTConfig(horizon=8, continuation_mode=cont_mode, orientation_loss_weight=0.45)

        def _alt_step(cfg_now: BPTTConfig = bptt_alt) -> None:
            ib_alt = replay.sample_initial_states(batch_size=8)
            actor_opt.zero_grad(set_to_none=False)
            al, _, _ = compute_imagined_bptt_losses(
                world_model=wm,
                actor=online_actor,
                critic=critic,
                init_state=ib_alt["state"],
                goal=ib_alt["goal"],
                context=ib_alt["context"],
                init_prev_action=ib_alt["prev_action"],
                cfg=cfg_now,
                pre_clip_norm_buffer=pre_clip_buf,
            )
            al.backward()
            actor_opt.step()

        _alt_step()
        mp.setattr(torch, "tensor", _forbid_host_copy)  # type: ignore[attr-defined]
        mp.setattr(torch, "as_tensor", _forbid_host_copy)  # type: ignore[attr-defined]
        _alt_step()
        mp.undo()  # type: ignore[attr-defined]

    # Also verify goal_dim=3, use_muon=False, semi_implicit=False, and context-masked branches.
    wm2 = DifferentiableWorldModel(
        context_dim=3, hidden_dim=64, num_blocks=2, semi_implicit=False, use_context=False
    )
    act2 = ResidualBallisticActor(
        goal_dim=3, context_dim=3, hidden_dims=(64, 64), use_context=False, use_heft_history=False
    )
    crit2 = ImaginedValueCritic(goal_dim=3, context_dim=3, hidden_dims=(64, 32), use_context=False)
    opt_w2 = build_hybrid_optimizer(wm2, use_muon=False)
    opt_a2 = build_hybrid_optimizer(act2, use_muon=False)
    rep2 = SequenceReplayBuffer(capacity_steps=16, num_envs=4, goal_dim=3, context_dim=3)
    s2 = torch.zeros((4, 29))
    s2[:, 14] = 0.066
    s2[:, 18] = 0.48
    s2[:, 19] = 1.0
    for _ in range(10):
        rep2.add(
            s2,
            torch.zeros((4, 8)),
            torch.zeros(4),
            s2.clone(),
            torch.zeros(4),
            torch.ones((4, 3)),
            torch.zeros((4, 3)),
        )

    def _step_fn2() -> None:
        sq = rep2.sample_sequences(4, 4)
        opt_w2.zero_grad(set_to_none=False)
        l_w, _, _ = wm2.compute_multistep_loss(
            sq["states"], sq["actions"], sq["next_states"], sq["contexts"], sq["valid_mask"]
        )
        l_w.backward()
        opt_w2.step()
        ib = rep2.sample_initial_states(4)
        opt_a2.zero_grad(set_to_none=False)
        la, _, _ = compute_imagined_bptt_losses(
            wm2,
            act2,
            crit2,
            ib["state"],
            ib["goal"],
            ib["context"],
            ib["prev_action"],
            BPTTConfig(horizon=6, cotangent_clip_kappa=float("inf")),
        )
        la.backward()
        opt_a2.step()

    _step_fn2()
    _step_fn2()
    mp.setattr(torch, "tensor", _forbid_host_copy)  # type: ignore[attr-defined]
    mp.setattr(torch, "as_tensor", _forbid_host_copy)  # type: ignore[attr-defined]
    _step_fn2()
