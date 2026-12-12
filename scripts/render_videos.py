"""Offscreen 1080p 60 FPS rollout renderer with imagined trajectory arc overlays."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from dao_wm.envs.mjwarp_env import (
    MJWarpBallisticEnv,
    env_config_from_dict,
    load_hd_render_model,
)
from dao_wm.models.actor_critic import GaussianPPOActorCritic, ResidualBallisticActor
from dao_wm.models.world_model import DifferentiableWorldModel
from dao_wm.utils.seeding import seed_everything


def _project_world_to_pixel(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    cam_name: str,
    points_xyz: np.ndarray,
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    """Project 3D world-frame coordinates onto 2D camera image pixel coordinates."""
    cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0:
        return []
    cam_pos = mj_data.cam_xpos[cam_id]
    cam_mat = mj_data.cam_xmat[cam_id].reshape(3, 3)
    fovy_rad = math.radians(float(mj_model.cam_fovy[cam_id]))
    focal_px = 0.5 * float(height) / math.tan(0.5 * fovy_rad)

    pixels: list[tuple[int, int]] = []
    for pt in points_xyz:
        rel = cam_mat.T @ (pt - cam_pos)
        # In MuJoCo camera coordinates, optical axis points along -Z.
        depth = -float(rel[2])
        if depth <= 0.08:
            continue
        u = int(round(0.5 * width + focal_px * (float(rel[0]) / depth)))
        v = int(round(0.5 * height - focal_px * (float(rel[1]) / depth)))
        if 0 <= u < width and 0 <= v < height:
            pixels.append((u, v))
    return pixels


def _draw_circle_overlay(
    frame: np.ndarray,
    pixels: list[tuple[int, int]],
    rgb: tuple[int, int, int],
    radius: int = 5,
    alpha: float = 0.65,
) -> np.ndarray:
    """Blend anti-aliased colored markers onto an RGB uint8 video frame."""
    out = frame.copy()
    h, w, _ = out.shape
    color = np.array(rgb, dtype=np.float32)
    for cx, cy in pixels:
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
        patch = out[y0:y1, x0:x1].astype(np.float32)
        patch[mask] = (1.0 - alpha) * patch[mask] + alpha * color
        out[y0:y1, x0:x1] = patch.astype(np.uint8)
    return out


def _load_checkpoint_bundle(
    ckpt_dir: Path,
) -> tuple[str, dict[str, Any], Any, DifferentiableWorldModel | None]:
    """Load policy and optional world model on CPU for deterministic offscreen rendering."""
    pt_cand = ckpt_dir if ckpt_dir.is_file() else (ckpt_dir / "best_det_ckpt.pt")
    if pt_cand.exists():
        bundle = torch.load(pt_cand, map_location="cpu", weights_only=True)
        task_name = str(bundle.get("task", "sphere_hoop"))
        repo_root = Path(__file__).resolve().parents[1]
        env_yaml = repo_root / "configs" / "env" / f"{task_name}.yaml"
        env_meta = dict(yaml.safe_load(env_yaml.read_text(encoding="utf-8")))
        goal_dim = int(env_meta.get("goal_dim", 3))
        ctx_dim = int(env_meta.get("context_dim", 2))
        method = str(bundle.get("method", "daowm"))
        meta_out: dict[str, Any] = {"task": task_name, "env": env_meta, "algo": method}

        if "actor_ema_state_dict" in bundle:
            actor_dims = tuple(int(x) for x in bundle.get("actor_dims", (1024, 512, 256)))
            use_ctx = bool(bundle.get("use_context", True))
            use_heft = bool(bundle.get("use_heft_history", True))
            actor = ResidualBallisticActor(
                state_dim=29,
                goal_dim=goal_dim,
                context_dim=ctx_dim,
                action_dim=8,
                hidden_dims=actor_dims,
                use_context=use_ctx,
                use_heft_history=use_heft,
            )
            actor.load_state_dict(bundle["actor_ema_state_dict"])
            actor.eval()

            wm = DifferentiableWorldModel(
                state_dim=29,
                action_dim=8,
                context_dim=ctx_dim,
                hidden_dim=1024,
                num_blocks=3,
                semi_implicit=bool(bundle.get("semi_implicit", True)),
                use_grasp_gate=bool(bundle.get("use_grasp_gate", True)),
                use_context=use_ctx,
                use_heft_history=use_heft,
            )
            if "world_model_state_dict" in bundle:
                wm.load_state_dict(bundle["world_model_state_dict"])
            wm.eval()
            return "dao_wm", meta_out, actor, wm

        ppo_pol = GaussianPPOActorCritic(
            state_dim=29,
            goal_dim=goal_dim,
            context_dim=ctx_dim,
            action_dim=8,
            actor_dims=(1024, 512, 256),
            critic_dims=(1024, 512, 256),
            use_obs_norm=True,
        )
        ppo_pol.load_state_dict(bundle["policy_state_dict"])
        ppo_pol.use_actor_obs_norm = bool(bundle.get("use_actor_obs_norm", True))
        ppo_pol.eval()
        return "ppo", meta_out, ppo_pol, None

    with (ckpt_dir / "run_metadata.yaml").open("r", encoding="utf-8") as fh:
        meta = yaml.safe_load(fh)

    algo_family = str(meta.get("algo_family", meta.get("algo", "dao_wm")))
    goal_dim = int(meta["env"].get("goal_dim", 3))
    ctx_dim = int(meta["env"].get("context_dim", 3))
    algo_cfg = meta["algo_cfg"]

    if algo_family == "dao_wm":
        pol_cfg = algo_cfg["policy"]
        wm_cfg = algo_cfg["world_model"]
        ctx_cfg = algo_cfg.get("context", {})
        use_ctx = bool(ctx_cfg.get("use_context", True))
        use_heft = bool(ctx_cfg.get("use_heft_history", True))
        actor = ResidualBallisticActor(
            state_dim=29,
            goal_dim=goal_dim,
            context_dim=ctx_dim,
            action_dim=8,
            hidden_dims=tuple(int(x) for x in pol_cfg["actor_dims"]),
            use_context=use_ctx,
            use_heft_history=use_heft,
        )
        actor.load_state_dict(load_file(str(ckpt_dir / "actor_ema.safetensors"), device="cpu"))
        actor.eval()

        wm = DifferentiableWorldModel(
            state_dim=29,
            action_dim=8,
            context_dim=ctx_dim,
            hidden_dim=int(wm_cfg["hidden_dim"]),
            num_blocks=int(wm_cfg["num_blocks"]),
            semi_implicit=bool(wm_cfg.get("semi_implicit", True)),
            use_context=use_ctx,
            use_heft_history=use_heft,
        )
        wm_path = ckpt_dir / "world_model.safetensors"
        if wm_path.exists():
            wm.load_state_dict(load_file(str(wm_path), device="cpu"))
        wm.eval()
        return algo_family, meta, actor, wm

    pol_cfg = algo_cfg["policy"]
    ppo_pol = GaussianPPOActorCritic(
        state_dim=29,
        goal_dim=goal_dim,
        context_dim=ctx_dim,
        action_dim=8,
        actor_dims=tuple(int(x) for x in pol_cfg["actor_dims"]),
        critic_dims=tuple(int(x) for x in pol_cfg["critic_dims"]),
    )
    ppo_pol.load_state_dict(load_file(str(ckpt_dir / "ppo_policy.safetensors"), device="cpu"))
    ppo_pol.eval()
    return "ppo", meta, ppo_pol, None


def _sync_hd_data(
    src_data: mujoco.MjData, hd_model: mujoco.MjModel, hd_data: mujoco.MjData
) -> None:
    """Copy joint state and mocap target pose into the high-poly visual MjData."""
    hd_data.qpos[:] = src_data.qpos
    hd_data.qvel[:] = src_data.qvel
    if hd_model.nmocap > 0:
        hd_data.mocap_pos[:] = src_data.mocap_pos
        hd_data.mocap_quat[:] = src_data.mocap_quat
    mujoco.mj_forward(hd_model, hd_data)


def _rollout_planned_arc(
    policy: Any,
    wm: DifferentiableWorldModel,
    obs: dict[str, torch.Tensor],
    task_name: str,
    horizon_wm: int = 32,
    extra_ballistic_steps: int = 28,
) -> np.ndarray:
    """Roll out H=32 learned world model followed by post-release ballistic continuation."""
    with torch.no_grad():
        s_im = obs["state"].clone()
        pa_im = obs["prev_action"].clone()
        pts: list[np.ndarray] = []
        vel_im = np.zeros(3, dtype=np.float32)
        for _ in range(horizon_wm):
            a_im = policy(s_im, obs["goal"], obs["context"], pa_im)
            s_next = wm(s_im, a_im, obs["context"])
            p_cur = s_next[0, 16:19].numpy().copy()
            vel_im = s_next[0, 23:26].numpy().copy()
            pts.append(p_cur)
            s_im = s_next
            pa_im = a_im
            if len(pts) > 16 and p_cur[2] < 0.04:
                return np.stack(pts, axis=0)

        p_b = pts[-1].copy()
        v_b = vel_im.copy()
        dt = 0.02
        drag_k = 0.12 if task_name == "disc_slot" else 0.04
        for _ in range(extra_ballistic_steps):
            if p_b[2] < 0.04:
                break
            spd = float(np.linalg.norm(v_b))
            acc = np.array([0.0, 0.0, -9.81], dtype=np.float32) - drag_k * spd * v_b
            if task_name == "disc_slot":
                v_h2 = float(v_b[0] ** 2 + v_b[1] ** 2)
                acc[2] += 0.58 * v_h2
            v_b = v_b + dt * acc
            p_b = p_b + dt * v_b
            pts.append(p_b.copy())
        return np.stack(pts, axis=0)


def render_policy_rollout_mp4(
    ckpt_dir: Path,
    out_mp4: Path,
    episodes: int = 6,
    width: int = 1920,
    height: int = 1080,
    camera: str = "third_person",
    overlay_imagined: bool = True,
    include_wrist_pip: bool = False,
    pre_hold_sec: float = 1.0,
    post_hold_sec: float = 0.6,
) -> Path:
    """Render 60 FPS H.264 MP4 rollout across multiple target sites in one continuous shot."""
    seed_everything(42)
    algo_family, meta, policy, wm = _load_checkpoint_bundle(ckpt_dir)
    env_cfg = env_config_from_dict(meta["env"], num_envs=1, device="cpu", seed=2026)
    env = MJWarpBallisticEnv(env_cfg)
    hd_model = load_hd_render_model(env.xml_path)
    hd_data = mujoco.MjData(hd_model)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    pip_w, pip_h = width // 4, height // 4
    pre_frames = max(0, int(round(pre_hold_sec * 60.0)))
    post_frames = max(0, int(round(post_hold_sec * 60.0)))

    with (
        imageio.get_writer(
            str(out_mp4), fps=60, codec="libx264", quality=8, macro_block_size=8
        ) as writer,
        mujoco.Renderer(hd_model, height=height, width=width) as main_renderer,
        mujoco.Renderer(hd_model, height=pip_h, width=pip_w) as pip_renderer,
    ):
        for _ in range(episodes):
            obs = env.reset()
            trail_xyz: list[np.ndarray] = []

            # Roll out closed-loop imagined arc from t=0 if world model is present.
            imag_xyz = np.zeros((0, 3), dtype=np.float32)
            t_name_ep = str(meta.get("task", "sphere_hoop"))
            if overlay_imagined and wm is not None and algo_family == "dao_wm":
                imag_xyz = _rollout_planned_arc(policy, wm, obs, t_name_ep)

            # 1. Pre-throw still buffer: show relocated target & fade in planned trajectory arc.
            _sync_hd_data(env.cpu_datas[0], hd_model, hd_data)
            main_renderer.update_scene(hd_data, camera=camera)
            still_base = main_renderer.render().copy()
            imag_px0 = (
                _project_world_to_pixel(hd_model, hd_data, camera, imag_xyz, width, height)
                if len(imag_xyz) > 0
                else []
            )
            for pf in range(pre_frames):
                hold_f = still_base.copy()
                if len(imag_px0) > 0 and pf >= pre_frames // 3:
                    fade = min(1.0, float(pf - pre_frames // 3) / max(1.0, pre_frames * 0.4))
                    hold_f = _draw_circle_overlay(
                        hold_f, imag_px0, (86, 180, 233), radius=5, alpha=0.52 * fade
                    )
                if include_wrist_pip:
                    pip_renderer.update_scene(hd_data, camera="wrist_cam")
                    hold_f[24 : 24 + pip_h, width - pip_w - 24 : width - 24] = pip_renderer.render()
                writer.append_data(hold_f)

            # 2. Active throw rollout paced to true 1.0x real-time (50 Hz physics -> 60 FPS video).
            last_frame = still_base
            release_xyz: np.ndarray | None = None
            for step_i in range(env.cfg.episode_steps):
                with torch.no_grad():
                    if algo_family == "dao_wm":
                        act = policy(obs["state"], obs["goal"], obs["context"], obs["prev_action"])
                    else:
                        act = policy.act_deterministic(
                            obs["state"], obs["goal"], obs["context"], obs["prev_action"]
                        )
                was_released = bool(env.is_released[0].item())
                obs, _, _, _ = env.step(act)
                cur_p = obs["state"][0, 16:19].numpy().copy()
                if not was_released and bool(env.is_released[0].item()):
                    release_xyz = cur_p.copy()
                if step_i <= 16 or cur_p[2] >= 0.035:
                    trail_xyz.append(cur_p)

                _sync_hd_data(env.cpu_datas[0], hd_model, hd_data)
                main_renderer.update_scene(hd_data, camera=camera)
                frame = main_renderer.render().copy()

                if len(imag_xyz) > 0:
                    imag_px = _project_world_to_pixel(
                        hd_model, hd_data, camera, imag_xyz, width, height
                    )
                    frame = _draw_circle_overlay(
                        frame, imag_px, (86, 180, 233), radius=5, alpha=0.45
                    )

                if len(trail_xyz) > 1:
                    trail_px = _project_world_to_pixel(
                        hd_model, hd_data, camera, np.stack(trail_xyz, axis=0), width, height
                    )
                    frame = _draw_circle_overlay(
                        frame, trail_px, (20, 215, 145), radius=5, alpha=0.80
                    )

                if release_xyz is not None:
                    rel_px = _project_world_to_pixel(
                        hd_model, hd_data, camera, release_xyz[None, :], width, height
                    )
                    frame = _draw_circle_overlay(
                        frame, rel_px, (255, 196, 37), radius=8, alpha=0.92
                    )

                if include_wrist_pip:
                    pip_renderer.update_scene(hd_data, camera="wrist_cam")
                    pip_img = pip_renderer.render()
                    frame[24 : 24 + pip_h, width - pip_w - 24 : width - 24] = pip_img

                writer.append_data(frame)
                if step_i % 5 == 4:
                    writer.append_data(frame)
                last_frame = frame

            # 3. Post-landing settle hold before switching target to next 3D coordinate.
            for _ in range(post_frames):
                writer.append_data(last_frame)

    return out_mp4


def render_split_screen_comparison_mp4(
    ppo_ckpt: Path,
    dao_ckpt: Path,
    out_mp4: Path,
    episodes: int = 6,
    width: int = 1920,
    height: int = 1080,
    pre_hold_sec: float = 1.0,
    post_hold_sec: float = 0.6,
) -> Path:
    """Render synchronized side-by-side split-screen comparison (Left: PPO, Right: DAO-WM)."""
    _, ppo_meta, ppo_pol, _ = _load_checkpoint_bundle(ppo_ckpt)
    _, dao_meta, dao_pol, dao_wm = _load_checkpoint_bundle(dao_ckpt)

    env_ppo = MJWarpBallisticEnv(
        env_config_from_dict(ppo_meta["env"], num_envs=1, device="cpu", seed=314)
    )
    env_dao = MJWarpBallisticEnv(
        env_config_from_dict(dao_meta["env"], num_envs=1, device="cpu", seed=314)
    )
    hd_mod_l = load_hd_render_model(env_ppo.xml_path)
    hd_dat_l = mujoco.MjData(hd_mod_l)
    hd_mod_r = load_hd_render_model(env_dao.xml_path)
    hd_dat_r = mujoco.MjData(hd_mod_r)

    split_cam = (
        "split_wide"
        if mujoco.mj_name2id(hd_mod_r, mujoco.mjtObj.mjOBJ_CAMERA, "split_wide") >= 0
        else "third_person"
    )
    half_w = width // 2
    pre_frames = max(0, int(round(pre_hold_sec * 60.0)))
    post_frames = max(0, int(round(post_hold_sec * 60.0)))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with (
        imageio.get_writer(
            str(out_mp4), fps=60, codec="libx264", quality=8, macro_block_size=8
        ) as writer,
        mujoco.Renderer(hd_mod_l, height=height, width=half_w) as ren_l,
        mujoco.Renderer(hd_mod_r, height=height, width=half_w) as ren_r,
    ):
        for _ in range(episodes):
            obs_l = env_ppo.reset()
            obs_r = env_dao.reset()
            trail_l: list[np.ndarray] = []
            trail_r: list[np.ndarray] = []

            _sync_hd_data(env_ppo.cpu_datas[0], hd_mod_l, hd_dat_l)
            _sync_hd_data(env_dao.cpu_datas[0], hd_mod_r, hd_dat_r)
            ren_l.update_scene(hd_dat_l, camera=split_cam)
            ren_r.update_scene(hd_dat_r, camera=split_cam)
            still_comb = np.concatenate([ren_l.render(), ren_r.render()], axis=1)
            still_comb[:, half_w - 2 : half_w + 2] = 240
            for _ in range(pre_frames):
                writer.append_data(still_comb)

            last_comb = still_comb
            for step_i in range(env_dao.cfg.episode_steps):
                with torch.no_grad():
                    act_l = ppo_pol.act_deterministic(
                        obs_l["state"], obs_l["goal"], obs_l["context"], obs_l["prev_action"]
                    )
                    act_r = dao_pol(
                        obs_r["state"], obs_r["goal"], obs_r["context"], obs_r["prev_action"]
                    )
                obs_l, _, _, _ = env_ppo.step(act_l)
                obs_r, _, _, _ = env_dao.step(act_r)

                pl = obs_l["state"][0, 16:19].numpy().copy()
                pr = obs_r["state"][0, 16:19].numpy().copy()
                if step_i <= 16 or pl[2] >= 0.035:
                    trail_l.append(pl)
                if step_i <= 16 or pr[2] >= 0.035:
                    trail_r.append(pr)

                _sync_hd_data(env_ppo.cpu_datas[0], hd_mod_l, hd_dat_l)
                _sync_hd_data(env_dao.cpu_datas[0], hd_mod_r, hd_dat_r)
                ren_l.update_scene(hd_dat_l, camera=split_cam)
                ren_r.update_scene(hd_dat_r, camera=split_cam)
                left_f = ren_l.render().copy()
                right_f = ren_r.render().copy()
                if len(trail_l) > 1:
                    px_l = _project_world_to_pixel(
                        hd_mod_l,
                        hd_dat_l,
                        split_cam,
                        np.stack(trail_l, axis=0),
                        half_w,
                        height,
                    )
                    left_f = _draw_circle_overlay(
                        left_f, px_l, (230, 120, 40), radius=4, alpha=0.75
                    )
                if len(trail_r) > 1:
                    px_r = _project_world_to_pixel(
                        hd_mod_r,
                        hd_dat_r,
                        split_cam,
                        np.stack(trail_r, axis=0),
                        half_w,
                        height,
                    )
                    right_f = _draw_circle_overlay(
                        right_f, px_r, (20, 215, 145), radius=4, alpha=0.80
                    )

                combined = np.concatenate([left_f, right_f], axis=1)
                combined[:, half_w - 2 : half_w + 2] = 240
                _ = dao_wm
                writer.append_data(combined)
                if step_i % 5 == 4:
                    writer.append_data(combined)
                last_comb = combined

            for _ in range(post_frames):
                writer.append_data(last_comb)
    return out_mp4


def render_multitask_filmstrip_figure(
    ckpt_dirs: list[Path],
    out_paths: list[Path],
    width: int = 1280,
    height: int = 720,
) -> list[Path]:
    """Render a 3-row x 4-phase HD keyframe filmstrip (PDF/PNG) for the IEEE paper teaser."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid_ckpts = [
        p
        for p in ckpt_dirs
        if p.exists()
        and (p.is_file() or (p / "run_metadata.yaml").exists() or (p / "best_det_ckpt.pt").exists())
    ]
    if not valid_ckpts:
        return []

    task_labels = {
        "sphere_hoop": "Sphere-Hoop",
        "disc_slot": "Disc-Slot",
        "box_bin": "Box-Bin",
    }
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 7.5,
        }
    )
    phase_titles = (
        "(a) Pre-Throw Plan",
        "(b) Whip & Release",
        "(c) Aerial Flight",
        "(d) Target Entry",
    )
    nrows = len(valid_ckpts)
    fig, axes = plt.subplots(nrows, 4, figsize=(7.16, 1.38 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_i, ckpt in enumerate(valid_ckpts):
        seed_everything(42)
        algo_family, meta, policy, wm = _load_checkpoint_bundle(ckpt)
        t_name = str(meta.get("task", "sphere_hoop"))
        env = MJWarpBallisticEnv(
            env_config_from_dict(meta["env"], num_envs=1, device="cpu", seed=42)
        )
        hd_model = load_hd_render_model(env.xml_path)
        hd_data = mujoco.MjData(hd_model)
        obs = env.reset()

        imag_xyz = np.zeros((0, 3), dtype=np.float32)
        if wm is not None and algo_family == "dao_wm":
            imag_xyz = _rollout_planned_arc(policy, wm, obs, t_name)

        targ_xyz = obs["goal"][0, :3].numpy().copy()
        all_frames: list[np.ndarray] = []
        obj_positions: list[np.ndarray] = [obs["state"][0, 16:19].numpy().copy()]
        rel_step: int | None = None
        trail_xyz: list[np.ndarray] = []

        with mujoco.Renderer(hd_model, height=height, width=width) as ren:
            _sync_hd_data(env.cpu_datas[0], hd_model, hd_data)
            ren.update_scene(hd_data, camera="third_person")
            f0 = ren.render().copy()
            if len(imag_xyz) > 0:
                px0 = _project_world_to_pixel(
                    hd_model, hd_data, "third_person", imag_xyz, width, height
                )
                f0 = _draw_circle_overlay(f0, px0, (86, 180, 233), radius=4, alpha=0.55)
            all_frames.append(f0)

            for step_i in range(1, env.cfg.episode_steps):
                with torch.no_grad():
                    act = (
                        policy(obs["state"], obs["goal"], obs["context"], obs["prev_action"])
                        if algo_family == "dao_wm"
                        else policy.act_deterministic(
                            obs["state"], obs["goal"], obs["context"], obs["prev_action"]
                        )
                    )
                was_rel = bool(env.is_released[0].item())
                obs, _, _, _ = env.step(act)
                cur_p = obs["state"][0, 16:19].numpy().copy()
                if rel_step is None and not was_rel and bool(env.is_released[0].item()):
                    rel_step = step_i
                obj_positions.append(cur_p)
                if step_i <= 16 or cur_p[2] >= 0.035:
                    trail_xyz.append(cur_p)

                _sync_hd_data(env.cpu_datas[0], hd_model, hd_data)
                ren.update_scene(hd_data, camera="third_person")
                fr = ren.render().copy()
                if len(imag_xyz) > 0:
                    px_im = _project_world_to_pixel(
                        hd_model, hd_data, "third_person", imag_xyz, width, height
                    )
                    fr = _draw_circle_overlay(fr, px_im, (86, 180, 233), radius=4, alpha=0.42)
                if len(trail_xyz) > 1:
                    px_tr = _project_world_to_pixel(
                        hd_model,
                        hd_data,
                        "third_person",
                        np.stack(trail_xyz, axis=0),
                        width,
                        height,
                    )
                    fr = _draw_circle_overlay(fr, px_tr, (20, 215, 145), radius=4, alpha=0.85)
                if rel_step is not None and rel_step < len(obj_positions):
                    px_rel = _project_world_to_pixel(
                        hd_model,
                        hd_data,
                        "third_person",
                        obj_positions[rel_step][None, :],
                        width,
                        height,
                    )
                    fr = _draw_circle_overlay(fr, px_rel, (255, 196, 37), radius=7, alpha=0.92)
                all_frames.append(fr)

        pos_arr = np.stack(obj_positions, axis=0)
        r_step = rel_step if rel_step is not None else 16
        search_start = min(len(pos_arr) - 1, max(r_step + 4, 20))
        dists = np.linalg.norm(pos_arr[search_start:] - targ_xyz[None, :], axis=-1)
        entry_step = search_start + int(np.argmin(dists))
        mid_step = max(r_step + 2, (r_step + entry_step) // 2)
        capture_steps = (0, r_step, mid_step, entry_step)
        snaps = {st_k: all_frames[min(st_k, len(all_frames) - 1)] for st_k in capture_steps}

        for col_j, st_k in enumerate(capture_steps):
            ax = axes[row_i, col_j]
            img = snaps[st_k]
            # Subtle studio center-crop to zoom slightly onto robot + target for print legibility.
            ch0, ch1 = int(0.10 * height), int(0.92 * height)
            cw0, cw1 = int(0.06 * width), int(0.88 * width)
            ax.imshow(img[ch0:ch1, cw0:cw1])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if row_i == 0:
                ax.set_title(phase_titles[col_j], fontsize=7.5, fontweight="bold", pad=3)
            if col_j == 0:
                ax.set_ylabel(
                    task_labels.get(t_name, t_name),
                    fontsize=7.5,
                    fontweight="bold",
                    labelpad=4,
                )

    fig.subplots_adjust(wspace=0.03, hspace=0.05)
    written: list[Path] = []
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        dpi = 450 if p.suffix == ".pdf" else 300
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02, dpi=dpi)
        written.append(p)
    plt.close(fig)
    return written


def main() -> None:
    """CLI entry point for rendering single-policy, split-screen, or paper filmstrip visuals."""
    parser = argparse.ArgumentParser(description="Render 1080p 60 FPS ballistic rollout MP4s.")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--ppo-checkpoint-dir", type=str, default=None)
    parser.add_argument("--filmstrip-ckpts", type=str, nargs="*", default=None)
    parser.add_argument("--filmstrip-out", type=str, nargs="*", default=None)
    parser.add_argument("--out-dir", type=str, default="media")
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt = Path(args.checkpoint_dir)
    _, meta, _, _ = _load_checkpoint_bundle(ckpt)
    task_name = str(meta.get("task", "sphere_hoop"))
    render_policy_rollout_mp4(
        ckpt_dir=ckpt,
        out_mp4=out_dir / f"fr3_{task_name}_dao_wm.mp4",
        episodes=args.episodes,
        width=args.width,
        height=args.height,
        overlay_imagined=True,
    )
    if args.ppo_checkpoint_dir:
        render_split_screen_comparison_mp4(
            ppo_ckpt=Path(args.ppo_checkpoint_dir),
            dao_ckpt=ckpt,
            out_mp4=out_dir / "vid1_hero_comparison.mp4",
            episodes=args.episodes,
            width=args.width,
            height=args.height,
        )
    if args.filmstrip_ckpts and args.filmstrip_out:
        render_multitask_filmstrip_figure(
            ckpt_dirs=[Path(p) for p in args.filmstrip_ckpts],
            out_paths=[Path(p) for p in args.filmstrip_out],
        )


if __name__ == "__main__":
    main()
