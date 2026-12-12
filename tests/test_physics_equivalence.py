"""Equivalence principle free-fall, aerodynamic mass scaling, 9-regime, and quarantine tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from dao_wm.envs.mjwarp_env import HAS_MJWARP, MJWarpBallisticEnv, env_config_from_dict
from dao_wm.utils.contracts import (
    EVAL_REGIMES,
    HARDWARE_QUARANTINE_MSG,
    enforce_hardware_quarantine,
    get_repo_root,
    validate_output_write,
)


def _load_task_dict(task_name: str) -> dict[str, object]:
    """Load YAML environment config dictionary for `task_name`."""
    cfg_path = get_repo_root() / "configs" / "env" / f"{task_name}.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        return dict(yaml.safe_load(fh))


@pytest.mark.parametrize("task_name", ["sphere_hoop", "disc_slot", "box_bin"])
def test_vacuum_free_fall_equivalence_and_aerodynamic_mass_scaling_cpu(task_name: str) -> None:
    """Verify heavy (+50% m0) and light (-50% m0) projectiles obey Galileo and aero scaling."""
    raw_cfg = _load_task_dict(task_name)
    ecfg = env_config_from_dict(raw_cfg, num_envs=2, device="cpu", seed=42)
    env = MJWarpBallisticEnv(ecfg)
    m0 = ecfg.nominal_mass_kg
    cd0 = ecfg.nominal_drag_coeff

    init_pos = torch.tensor([[0.8, 0.4, 3.5], [0.8, -0.4, 3.5]], dtype=torch.float32)
    init_vel = torch.tensor([[4.0, 0.0, 3.0], [4.0, 0.0, 3.0]], dtype=torch.float32)
    masses = torch.tensor([1.5 * m0, 0.5 * m0], dtype=torch.float32)

    # 1. Vacuum (C_d = 0): 3D displacement after 0.8 s (40 control steps) must match < 1e-5 m.
    zero_drag = torch.zeros(2, dtype=torch.float32)
    env.set_free_flight_state(init_pos, init_vel, mass_kg=masses, drag_coeff=zero_drag)
    hold_act = torch.zeros((2, 8), dtype=torch.float32)
    hold_act[:, 7] = 1.0

    obs = env.get_obs_dict()
    for _ in range(40):
        obs, _, _, _ = env.step(hold_act)

    disp_heavy = obs["state"][0, 16:19] - init_pos[0]
    disp_light = obs["state"][1, 16:19] - init_pos[1]
    pos_diff_m = float(torch.linalg.vector_norm(disp_heavy - disp_light, ord=2).item())
    assert pos_diff_m < 1e-5, f"Vacuum free-fall position mismatch on {task_name}: {pos_diff_m} m"

    # 2. Aerodynamic medium (C_d > 0): lighter projectile must lose strictly more speed.
    nom_drag = torch.full((2,), cd0, dtype=torch.float32)
    env.set_free_flight_state(init_pos, init_vel, mass_kg=masses, drag_coeff=nom_drag)
    for _ in range(40):
        obs, _, _, _ = env.step(hold_act)

    init_speed = float(torch.linalg.vector_norm(init_vel[0], ord=2).item())
    speed_heavy = float(torch.linalg.vector_norm(obs["state"][0, 23:26], ord=2).item())
    speed_light = float(torch.linalg.vector_norm(obs["state"][1, 23:26], ord=2).item())
    loss_heavy = init_speed - speed_heavy
    loss_light = init_speed - speed_light
    assert loss_light > loss_heavy + 1e-3, (
        f"Expected lighter projectile to lose more speed on {task_name}: "
        f"loss_light={loss_light:.5f}, loss_heavy={loss_heavy:.5f}"
    )


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_MJWARP), reason="Requires CUDA mjwarp")
def test_vacuum_and_aerodynamic_equivalence_mjwarp_gpu() -> None:
    """Verify GPU mujoco_warp backend matches vacuum free-fall < 1e-5 m and aero mass scaling."""
    raw_cfg = _load_task_dict("sphere_hoop")
    ecfg = env_config_from_dict(raw_cfg, num_envs=4, device="cuda", seed=1024)
    env = MJWarpBallisticEnv(ecfg)
    assert env.use_mjwarp

    m0 = ecfg.nominal_mass_kg
    cd0 = ecfg.nominal_drag_coeff
    init_pos = torch.tensor(
        [[0.8, 0.6, 3.5], [0.8, 0.2, 3.5], [0.8, -0.2, 3.5], [0.8, -0.6, 3.5]],
        device="cuda",
        dtype=torch.float32,
    )
    init_vel = torch.tensor([[4.0, 0.0, 3.0]] * 4, device="cuda", dtype=torch.float32)
    masses = torch.tensor([1.5 * m0, 0.5 * m0, 1.5 * m0, 0.5 * m0], device="cuda")
    drags = torch.tensor([0.0, 0.0, cd0, cd0], device="cuda")

    env.set_free_flight_state(init_pos, init_vel, mass_kg=masses, drag_coeff=drags)
    hold_act = torch.zeros((4, 8), device="cuda", dtype=torch.float32)
    hold_act[:, 7] = 1.0
    obs = env.get_obs_dict()
    for _ in range(40):
        obs, _, _, _ = env.step(hold_act)

    disp_vac_heavy = obs["state"][0, 16:19] - init_pos[0]
    disp_vac_light = obs["state"][1, 16:19] - init_pos[1]
    vac_err = float(torch.linalg.vector_norm(disp_vac_heavy - disp_vac_light, ord=2).item())
    assert vac_err < 1e-5, f"mjwarp vacuum position discrepancy: {vac_err} m"

    v0 = float(torch.linalg.vector_norm(init_vel[0], ord=2).item())
    spd_air_heavy = float(torch.linalg.vector_norm(obs["state"][2, 23:26], ord=2).item())
    spd_air_light = float(torch.linalg.vector_norm(obs["state"][3, 23:26], ord=2).item())
    assert (v0 - spd_air_light) > (v0 - spd_air_heavy) + 1e-3


def test_nine_evaluation_regimes_2d_context_and_batch_invariant_seeding() -> None:
    """Verify all 9 deterministic regimes, 2-D active context xi, and episode-seed invariance."""
    raw_cfg = _load_task_dict("sphere_hoop")
    m0 = 0.15
    cd0 = 0.47
    ep_seeds = torch.arange(20000, 20008, dtype=torch.int64)

    for reg in EVAL_REGIMES:
        ecfg = env_config_from_dict(raw_cfg, num_envs=8, device="cpu", seed=42, condition=reg)
        env = MJWarpBallisticEnv(ecfg)
        obs = env.reset(episode_seeds=ep_seeds, deterministic_eval=True)
        ctx = obs["context"]
        assert ctx.shape == (8, 2)
        assert torch.all(env.release_delay_substeps == 0)

        expected_m_tilde = (env.obj_mass_kg - m0) / m0
        expected_cd_tilde = (env.obj_drag_coeff - cd0) / cd0
        assert torch.allclose(ctx[:, 0], expected_m_tilde, atol=1e-5)
        assert torch.allclose(ctx[:, 1], expected_cd_tilde, atol=1e-5)

        if reg == "ood_mass_plus50":
            assert torch.allclose(ctx[:, 0], torch.full((8,), 0.50), atol=1e-5)
            assert torch.allclose(ctx[:, 1], torch.zeros(8), atol=1e-5)
        elif reg == "ood_mass_minus50":
            assert torch.allclose(ctx[:, 0], torch.full((8,), -0.50), atol=1e-5)
        elif reg == "ood_drag_plus50":
            assert torch.allclose(ctx[:, 0], torch.zeros(8), atol=1e-5)
            assert torch.allclose(ctx[:, 1], torch.full((8,), 0.50), atol=1e-5)

    # Batch-size invariance: episode 20005 in batch of 8 must match episode 20005 in batch of 2.
    env8 = MJWarpBallisticEnv(env_config_from_dict(raw_cfg, num_envs=8, device="cpu", seed=1))
    obs8 = env8.reset(episode_seeds=torch.arange(20000, 20008), deterministic_eval=True)
    env2 = MJWarpBallisticEnv(env_config_from_dict(raw_cfg, num_envs=2, device="cpu", seed=999))
    obs2 = env2.reset(episode_seeds=torch.tensor([20005, 20006]), deterministic_eval=True)
    assert torch.allclose(obs8["state"][5], obs2["state"][0], atol=1e-6)
    assert torch.allclose(obs8["goal"][5], obs2["goal"][0], atol=1e-6)
    assert torch.allclose(obs8["context"][5], obs2["context"][0], atol=1e-6)


def test_hardware_quarantine_blocks_5090_manuscript_and_repo_writes(tmp_path: Path) -> None:
    """Verify RTX 5090 raises exact RuntimeError on manuscript mode or writes to runs/results."""
    gpu_5090 = "NVIDIA GeForce RTX 5090 Laptop GPU"
    repo = get_repo_root()

    with pytest.raises(RuntimeError, match=HARDWARE_QUARANTINE_MSG):
        enforce_hardware_quarantine(mode="manuscript", gpu_name_override=gpu_5090)

    for forbidden in (
        Path("runs/main__daowm__sphere_hoop__s42/eval_summary.json"),
        Path("results/phase3_verified_summary.json"),
        repo / "runs" / "test.json",
        repo / "results" / "tables" / "tab1.tex",
    ):
        with pytest.raises(RuntimeError, match=HARDWARE_QUARANTINE_MSG):
            validate_output_write(forbidden, mode="smoketest", gpu_name_override=gpu_5090)

    # Writing to external temporary directory in smoketest mode is permitted.
    allowed_tmp = tmp_path / "smoke_check.json"
    resolved = validate_output_write(allowed_tmp, mode="smoketest", gpu_name_override=gpu_5090)
    assert resolved == allowed_tmp.resolve()
