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

from dao_wm.envs.mjwarp_env import MJWarpBallisticEnv, env_config_from_dict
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


def render_policy_rollout_mp4(
    ckpt_dir: Path,
    out_mp4: Path,
    episodes: int = 5,
    width: int = 1920,
    height: int = 1080,
    camera: str = "third_person",
    overlay_imagined: bool = True,
    include_wrist_pip: bool = True,
) -> Path:
    """Render 60 FPS H.264 MP4 video of policy rollouts with trajectory ribbon and wrist PIP."""
    seed_everything(42)
    algo_family, meta, policy, wm = _load_checkpoint_bundle(ckpt_dir)
    env_cfg = env_config_from_dict(meta["env"], num_envs=1, device="cpu", seed=2026)
    env = MJWarpBallisticEnv(env_cfg)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    pip_w, pip_h = width // 4, height // 4

    with (
        imageio.get_writer(str(out_mp4), fps=60, codec="libx264", quality=8) as writer,
        mujoco.Renderer(env.mj_model, height=height, width=width) as main_renderer,
        mujoco.Renderer(env.mj_model, height=pip_h, width=pip_w) as pip_renderer,
    ):
        for _ in range(episodes):
            obs = env.reset()
            trail_xyz: list[np.ndarray] = []

            # Roll out open-loop imagined arc from t=0 if world model is present.
            imag_xyz = np.zeros((0, 3), dtype=np.float32)
            if overlay_imagined and wm is not None and algo_family == "dao_wm":
                with torch.no_grad():
                    s_im = obs["state"].clone()
                    pa_im = obs["prev_action"].clone()
                    pts = []
                    for _ in range(32):
                        a_im = policy(s_im, obs["goal"], obs["context"], pa_im)
                        s_im = wm(s_im, a_im, obs["context"])
                        pa_im = a_im
                        pts.append(s_im[0, 16:19].numpy())
                    imag_xyz = np.stack(pts, axis=0)

            for _ in range(env.cfg.episode_steps):
                with torch.no_grad():
                    if algo_family == "dao_wm":
                        act = policy(obs["state"], obs["goal"], obs["context"], obs["prev_action"])
                    else:
                        act = policy.act_deterministic(
                            obs["state"], obs["goal"], obs["context"], obs["prev_action"]
                        )
                obs, _, _, _ = env.step(act)
                trail_xyz.append(obs["state"][0, 16:19].numpy().copy())

                d = env.cpu_datas[0]
                main_renderer.update_scene(d, camera=camera)
                frame = main_renderer.render().copy()

                if len(trail_xyz) > 1:
                    trail_px = _project_world_to_pixel(
                        env.mj_model, d, camera, np.stack(trail_xyz, axis=0), width, height
                    )
                    frame = _draw_circle_overlay(
                        frame, trail_px, (20, 210, 145), radius=4, alpha=0.7
                    )

                if len(imag_xyz) > 0:
                    imag_px = _project_world_to_pixel(
                        env.mj_model, d, camera, imag_xyz, width, height
                    )
                    frame = _draw_circle_overlay(
                        frame, imag_px, (86, 180, 233), radius=5, alpha=0.5
                    )

                if include_wrist_pip:
                    pip_renderer.update_scene(d, camera="wrist_cam")
                    pip_img = pip_renderer.render()
                    frame[24 : 24 + pip_h, width - pip_w - 24 : width - 24] = pip_img

                writer.append_data(frame)

    return out_mp4


def render_split_screen_comparison_mp4(
    ppo_ckpt: Path,
    dao_ckpt: Path,
    out_mp4: Path,
    episodes: int = 5,
    width: int = 1920,
    height: int = 1080,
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

    half_w = width // 2
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with (
        imageio.get_writer(str(out_mp4), fps=60, codec="libx264", quality=8) as writer,
        mujoco.Renderer(env_ppo.mj_model, height=height, width=half_w) as ren_l,
        mujoco.Renderer(env_dao.mj_model, height=height, width=half_w) as ren_r,
    ):
        for _ in range(episodes):
            obs_l = env_ppo.reset()
            obs_r = env_dao.reset()
            for _ in range(env_dao.cfg.episode_steps):
                with torch.no_grad():
                    act_l = ppo_pol.act_deterministic(
                        obs_l["state"], obs_l["goal"], obs_l["context"], obs_l["prev_action"]
                    )
                    act_r = dao_pol(
                        obs_r["state"], obs_r["goal"], obs_r["context"], obs_r["prev_action"]
                    )
                obs_l, _, _, _ = env_ppo.step(act_l)
                obs_r, _, _, _ = env_dao.step(act_r)

                ren_l.update_scene(env_ppo.cpu_datas[0], camera="third_person")
                ren_r.update_scene(env_dao.cpu_datas[0], camera="third_person")
                left_f = ren_l.render()
                right_f = ren_r.render()
                combined = np.concatenate([left_f, right_f], axis=1)
                combined[:, half_w - 2 : half_w + 2] = 240
                _ = dao_wm
                writer.append_data(combined)
    return out_mp4


def main() -> None:
    """CLI entry point for rendering single-policy or split-screen rollout videos."""
    parser = argparse.ArgumentParser(description="Render 1080p 60 FPS ballistic rollout MP4s.")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--ppo-checkpoint-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="media")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt = Path(args.checkpoint_dir)
    with (ckpt / "run_metadata.yaml").open("r", encoding="utf-8") as fh:
        meta = yaml.safe_load(fh)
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


if __name__ == "__main__":
    main()
