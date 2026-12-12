"""Batched MuJoCo Warp and CPU MuJoCo ballistic manipulation environments."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from torch import Tensor

from dao_wm.envs.fr3_kinodynamics import (
    CONTROL_DT_SEC,
    FR3_DQ_MAX,
    FR3_KD,
    FR3_KP,
    FR3_Q_HOME,
    FR3_TAU_MAX,
    PHYSICS_SUBSTEPS,
    action_to_targets,
    compute_pd_torques,
    normalize_quaternion,
)

try:
    import mujoco_warp as mjwarp  # type: ignore[import-not-found]
    import warp as wp  # type: ignore[import-not-found]

    HAS_MJWARP = True
except ImportError:
    mjwarp = None
    wp = None
    HAS_MJWARP = False


@dataclass
class EnvConfig:
    """Configuration container for FR3 ballistic manipulation tasks."""

    name: str = "sphere_hoop"
    scene_xml: str = "assets/franka_fr3/scene_sphere_hoop.xml"
    num_envs: int = 64
    device: str = "cpu"
    control_dt: float = CONTROL_DT_SEC
    substeps: int = PHYSICS_SUBSTEPS
    episode_steps: int = 60
    goal_dim: int = 3
    context_dim: int = 2
    residual_scale_rad: float = 1.25
    nominal_mass_kg: float = 0.15
    mass_range_kg: tuple[float, float] = (0.10, 0.20)
    nominal_drag_coeff: float = 0.47
    drag_scale_range: tuple[float, float] = (0.85, 1.15)
    projectile_radius_m: float = 0.035
    hoop_radius_m: float = 0.20
    slot_height_m: float = 0.10
    slot_width_m: float = 0.40
    max_roll_deg: float = 12.0
    bin_size_m: tuple[float, float, float] = (0.30, 0.30, 0.15)
    rho_range_m: tuple[float, float] = (1.20, 2.20)
    azimuth_range_rad: tuple[float, float] = (-0.52, 0.52)
    z_range_m: tuple[float, float] = (0.30, 0.80)
    release_jitter_substeps: tuple[int, int] = (0, 2)
    perturbation_condition: str = "nominal"
    seed: int = 42


def env_config_from_dict(
    env_cfg: Any,
    num_envs: int = 64,
    device: str = "cpu",
    seed: int = 42,
    condition: str = "nominal",
) -> EnvConfig:
    """Construct an EnvConfig from a nested dictionary or Hydra config node.

    Args:
        env_cfg: Mapping or attribute container holding task parameters.
        num_envs: Number of parallel simulation worlds.
        device: Target PyTorch device string ("cpu" or "cuda").
        seed: Base deterministic integer seed.
        condition: Physical evaluation condition ("nominal", "mass_plus_30",
            "mass_minus_30", "drag_plus_30", or "ood_combined").

    Returns:
        Populated EnvConfig dataclass instance.
    """

    def _get(obj: Any, key: str, default: Any) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    proj = _get(env_cfg, "projectile", {})
    targ = _get(env_cfg, "target", {})

    mass_rng = tuple(float(x) for x in _get(proj, "mass_range_kg", (0.10, 0.20)))
    drag_rng = tuple(float(x) for x in _get(proj, "drag_scale_range", (0.85, 1.15)))
    rho_rng = tuple(float(x) for x in _get(targ, "rho_range_m", (1.20, 2.20)))
    az_rng = tuple(float(x) for x in _get(targ, "azimuth_range_rad", (-0.52, 0.52)))
    z_rng = tuple(float(x) for x in _get(targ, "z_range_m", (0.30, 0.80)))
    jitter_rng = tuple(int(x) for x in _get(proj, "release_jitter_substeps", (0, 2)))
    bin_sz = tuple(float(x) for x in _get(targ, "bin_size_m", (0.30, 0.30, 0.15)))

    return EnvConfig(
        name=str(_get(env_cfg, "name", "sphere_hoop")),
        scene_xml=str(_get(env_cfg, "scene_xml", "assets/franka_fr3/scene_sphere_hoop.xml")),
        num_envs=int(num_envs),
        device=str(device),
        control_dt=float(_get(env_cfg, "control_dt", CONTROL_DT_SEC)),
        substeps=int(_get(env_cfg, "substeps", PHYSICS_SUBSTEPS)),
        episode_steps=int(_get(env_cfg, "episode_steps", 60)),
        goal_dim=int(_get(env_cfg, "goal_dim", 3)),
        context_dim=int(_get(env_cfg, "context_dim", 2)),
        residual_scale_rad=float(_get(env_cfg, "residual_scale_rad", 1.25)),
        nominal_mass_kg=float(_get(proj, "nominal_mass_kg", 0.15)),
        mass_range_kg=(mass_rng[0], mass_rng[1]),
        nominal_drag_coeff=float(_get(proj, "nominal_drag_coeff", 0.47)),
        drag_scale_range=(drag_rng[0], drag_rng[1]),
        projectile_radius_m=float(_get(proj, "radius_m", 0.035)),
        hoop_radius_m=float(_get(targ, "hoop_radius_m", 0.20)),
        slot_height_m=float(_get(targ, "slot_height_m", 0.10)),
        slot_width_m=float(_get(targ, "slot_width_m", 0.40)),
        max_roll_deg=float(_get(targ, "max_roll_deg", 12.0)),
        bin_size_m=(bin_sz[0], bin_sz[1], bin_sz[2]),
        rho_range_m=(rho_rng[0], rho_rng[1]),
        azimuth_range_rad=(az_rng[0], az_rng[1]),
        z_range_m=(z_rng[0], z_rng[1]),
        release_jitter_substeps=(jitter_rng[0], jitter_rng[1]),
        perturbation_condition=str(condition),
        seed=int(seed),
    )


def resolve_asset_path(relative_or_abs_path: str) -> Path:
    """Resolve an MJCF asset path dynamically against environment or repository root.

    Args:
        relative_or_abs_path: Relative asset path or absolute filesystem path.

    Returns:
        Resolved absolute Path to the MJCF file.
    """
    candidate = Path(relative_or_abs_path)
    if candidate.is_absolute():
        return candidate

    env_root = os.environ.get("DAO_WM_ROOT")
    if env_root:
        env_candidate = Path(env_root) / candidate
        if env_candidate.exists():
            return env_candidate.resolve()

    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate.resolve()

    repo_root = Path(__file__).resolve().parents[3]
    return (repo_root / candidate).resolve()


def load_hd_render_model(xml_path: Path) -> mujoco.MjModel:
    """Compile scene MJCF with high-poly `fr3_visual_hd.xml` meshes in-memory for HD rendering.

    Keeps batched `mjwarp` physics free of visual-mesh convex-hull overhead during training
    while providing 240k-triangle Franka Research 3 industrial visuals for offscreen videos.

    Args:
        xml_path: Path to the task scene MJCF file.

    Returns:
        Compiled MjModel with identical `nq`/`nv`/`nmocap` layout and high-poly visual meshes.
    """
    hd_inc = xml_path.parent / "fr3_visual_hd.xml"
    if not hd_inc.exists():
        return mujoco.MjModel.from_xml_path(str(xml_path))
    raw_xml = xml_path.read_text(encoding="utf-8").replace(
        'file="fr3.xml"', 'file="fr3_visual_hd.xml"'
    )
    assets: dict[str, bytes] = {}
    for asset_file in xml_path.parent.rglob("*"):
        if asset_file.is_file() and asset_file != xml_path:
            rel_key = asset_file.relative_to(xml_path.parent).as_posix()
            assets[rel_key] = asset_file.read_bytes()
    return mujoco.MjModel.from_xml_string(raw_xml, assets=assets)


class MJWarpBallisticEnv:
    """Batched FR3 ballistic manipulation environment backed by MuJoCo Warp or CPU MuJoCo.

    Exposes zero-copy GPU tensors when running on CUDA with mujoco_warp installed,
    and falls back transparently to vectorized CPU MuJoCo instances with identical
    29-D state tensors and 8-D action semantics when running on CPU.
    """

    STATE_DIM: int = 29
    ACTION_DIM: int = 8

    def __init__(self, cfg: EnvConfig) -> None:
        """Initialize batched simulation worlds, kinodynamic buffers, and RNG state.

        Args:
            cfg: Validated environment configuration dataclass.
        """
        self.cfg = cfg
        self.num_envs = cfg.num_envs
        self.device = torch.device(
            cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.use_mjwarp = bool(HAS_MJWARP and self.device.type == "cuda")

        xml_path = resolve_asset_path(cfg.scene_xml)
        if not xml_path.exists():
            raise FileNotFoundError(f"MJCF scene file not found: {xml_path}")
        self.xml_path = xml_path

        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mj_model.opt.timestep = cfg.control_dt / float(cfg.substeps)
        # Disable unscaled MJCF passive drag so explicit C_d and (m_0 / m) wrenches govern flight.
        self.mj_model.opt.density = 0.0
        self.mj_model.opt.viscosity = 0.0
        self._hd_render_model: mujoco.MjModel | None = None

        self._resolve_model_indices()
        self._init_rng(cfg.seed)
        self._allocate_buffers()
        self._init_sim_backend()
        self.reset()

    def _resolve_model_indices(self) -> None:
        """Look up joint, body, site, and mocap addresses in the compiled MjModel."""
        self.arm_qpos_idx = np.array(
            [
                self.mj_model.jnt_qposadr[
                    mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"fr3_joint{i}")
                ]
                for i in range(1, 8)
            ],
            dtype=np.int64,
        )
        self.arm_qvel_idx = np.array(
            [
                self.mj_model.jnt_dofadr[
                    mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"fr3_joint{i}")
                ]
                for i in range(1, 8)
            ],
            dtype=np.int64,
        )
        f1_jnt = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "fr3_finger_joint1")
        f2_jnt = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "fr3_finger_joint2")
        self.finger_qpos_idx = np.array(
            [self.mj_model.jnt_qposadr[f1_jnt], self.mj_model.jnt_qposadr[f2_jnt]],
            dtype=np.int64,
        )
        self.finger_qvel_idx = np.array(
            [self.mj_model.jnt_dofadr[f1_jnt], self.mj_model.jnt_dofadr[f2_jnt]],
            dtype=np.int64,
        )

        proj_jnt = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "projectile_joint")
        self.proj_qpos_adr = int(self.mj_model.jnt_qposadr[proj_jnt])
        self.proj_qvel_adr = int(self.mj_model.jnt_dofadr[proj_jnt])
        self.proj_body_id = int(
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "projectile")
        )
        self.payload_core_body_id = int(
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "payload_core")
        )
        self.grasp_site_id = int(
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")
        )

        target_body_name = {
            "sphere_hoop": "target_hoop",
            "disc_slot": "target_slot",
            "box_bin": "target_bin",
        }.get(self.cfg.name, "target_hoop")
        target_body_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_BODY, target_body_name
        )
        self.target_mocap_id = (
            int(self.mj_model.body_mocapid[target_body_id]) if target_body_id >= 0 else 0
        )

        # Compute nominal home grasp site Cartesian position using a scratch MjData.
        scratch_data = mujoco.MjData(self.mj_model)
        scratch_data.qpos[self.arm_qpos_idx] = np.array(FR3_Q_HOME, dtype=np.float64)
        mujoco.mj_forward(self.mj_model, scratch_data)
        self.home_grasp_pos = scratch_data.site_xpos[self.grasp_site_id].copy()

    def _init_rng(self, seed: int) -> None:
        """Initialize deterministic PyTorch and NumPy random number generators."""
        self.rng_cpu = torch.Generator(device="cpu")
        self.rng_cpu.manual_seed(seed)
        self.np_rng = np.random.default_rng(seed)

    def _allocate_buffers(self) -> None:
        """Pre-allocate persistent per-world episode tracking tensors."""
        n = self.num_envs
        dev = self.device

        self.step_count = torch.zeros(n, device=dev, dtype=torch.int32)
        self.release_delay_substeps = torch.zeros(n, device=dev, dtype=torch.int32)
        self.grip_cmd_history = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.is_released = torch.zeros(n, device=dev, dtype=torch.bool)
        self.has_crossed = torch.zeros(n, device=dev, dtype=torch.bool)

        self.obj_mass_kg = torch.full((n,), self.cfg.nominal_mass_kg, device=dev)
        self.obj_drag_coeff = torch.full((n,), self.cfg.nominal_drag_coeff, device=dev)
        self.target_xyz = torch.zeros((n, 3), device=dev, dtype=torch.float32)
        self.target_quat = torch.zeros((n, 4), device=dev, dtype=torch.float32)
        self.target_quat[:, 0] = 1.0
        self.target_normal = torch.zeros((n, 3), device=dev, dtype=torch.float32)
        self.crossing_xyz = torch.zeros((n, 3), device=dev, dtype=torch.float32)
        self.pitch_err_deg = torch.zeros(n, device=dev, dtype=torch.float32)
        self.release_speed_ms = torch.zeros(n, device=dev, dtype=torch.float32)
        self.peak_torque_ratio = torch.zeros(n, device=dev, dtype=torch.float32)
        self.peak_qdot_ratio = torch.zeros(n, device=dev, dtype=torch.float32)
        self.release_step = torch.full((n,), -1, device=dev, dtype=torch.int32)
        self.prev_obj_pos = torch.zeros((n, 3), device=dev, dtype=torch.float32)
        self.prev_action = torch.zeros((n, self.ACTION_DIM), device=dev, dtype=torch.float32)

        self.heft_q_hist = torch.zeros((n, 5, 7), device=dev, dtype=torch.float32)
        self.heft_dq_hist = torch.zeros((n, 5, 7), device=dev, dtype=torch.float32)
        self.heft_tau_hist = torch.zeros((n, 5, 7), device=dev, dtype=torch.float32)

        self.kp_tensor = torch.tensor(FR3_KP, device=dev, dtype=torch.float32)
        self.kd_tensor = torch.tensor(FR3_KD, device=dev, dtype=torch.float32)
        self.tau_max_tensor = torch.tensor(FR3_TAU_MAX, device=dev, dtype=torch.float32)
        self.dq_max_tensor = torch.tensor(FR3_DQ_MAX, device=dev, dtype=torch.float32)

    def _init_sim_backend(self) -> None:
        """Initialize either GPU mujoco_warp arrays or CPU MjData instances."""
        if self.use_mjwarp:
            wp.init()
            self.mj_model.opt.iterations = 12
            self.mjw_model = mjwarp.put_model(self.mj_model)
            self.mjw_data = mjwarp.make_data(
                self.mj_model, nworld=self.num_envs, nconmax=64, njmax=256
            )
            self.cpu_datas: list[mujoco.MjData] = []
        else:
            self.mjw_model = None
            self.mjw_data = None
            self.cpu_datas = [mujoco.MjData(self.mj_model) for _ in range(self.num_envs)]

    @staticmethod
    def _stateless_episode_uniforms(episode_seeds: Tensor, num_channels: int = 13) -> Tensor:
        """Generate stateless deterministic U[0, 1) draws per integer episode seed via SplitMix64.

        Args:
            episode_seeds: 1D integer seed tensor, shape (M,).
            num_channels: Number of independent uniform random numbers per episode.

        Returns:
            Float32 CPU tensor of uniform random draws in [0, 1), shape (M, num_channels).
        """
        seeds_u64 = np.asarray(episode_seeds.detach().cpu().numpy(), dtype=np.uint64)[:, None]
        chan_u64 = np.arange(1, num_channels + 1, dtype=np.uint64)[None, :]
        z = seeds_u64 + np.uint64(0x9E3779B97F4A7C15) * chan_u64
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        u = ((z >> np.uint64(40)).astype(np.float64) / float(1 << 24)).astype(np.float32)
        return torch.from_numpy(u)

    def _sample_episode_parameters(
        self,
        env_ids: Tensor,
        episode_seeds: Tensor | None = None,
        deterministic_eval: bool = False,
    ) -> Tensor:
        """Sample target coordinates, projectile mass/drag, and release jitter for worlds.

        Args:
            env_ids: 1D int64 tensor of world indices to randomize, shape (M,).
            episode_seeds: Optional 1D int64 episode IDs (e.g. 10000..10255 or 20000..20999)
                for batch-size-invariant deterministic evaluation.
            deterministic_eval: If True, force release-delay jitter to 0 substeps.

        Returns:
            Joint initialization noise tensor on CPU in radians, shape (M, 7).
        """
        m = int(env_ids.numel())
        if m == 0:
            return torch.zeros((0, 7), dtype=torch.float32)

        if episode_seeds is not None:
            u_all = self._stateless_episode_uniforms(episode_seeds, num_channels=13)
            u_rho = u_all[:, 0]
            u_az = u_all[:, 1]
            u_z = u_all[:, 2]
            u_mass = u_all[:, 3]
            u_drag = u_all[:, 4]
            u_comb = u_all[:, 5]
            q_noise = (u_all[:, 6:13] - 0.5) * 0.006
        else:
            u_rho = torch.rand(m, generator=self.rng_cpu)
            u_az = torch.rand(m, generator=self.rng_cpu)
            u_z = torch.rand(m, generator=self.rng_cpu)
            u_mass = torch.rand(m, generator=self.rng_cpu)
            u_drag = torch.rand(m, generator=self.rng_cpu)
            u_comb = None
            q_noise = None

        rho = self.cfg.rho_range_m[0] + u_rho * (self.cfg.rho_range_m[1] - self.cfg.rho_range_m[0])
        azimuth = self.cfg.azimuth_range_rad[0] + u_az * (
            self.cfg.azimuth_range_rad[1] - self.cfg.azimuth_range_rad[0]
        )
        z_targ = self.cfg.z_range_m[0] + u_z * (self.cfg.z_range_m[1] - self.cfg.z_range_m[0])

        targ_xyz = torch.stack(
            [rho * torch.cos(azimuth), rho * torch.sin(azimuth), z_targ], dim=-1
        ).to(self.device)

        if self.cfg.name == "disc_slot":
            targ_norm = torch.stack(
                [-torch.cos(azimuth), -torch.sin(azimuth), torch.zeros_like(azimuth)], dim=-1
            ).to(self.device)
        else:
            targ_norm = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(m, 3).clone()

        cond = self.cfg.perturbation_condition
        m0 = self.cfg.nominal_mass_kg
        cd0 = self.cfg.nominal_drag_coeff
        base_mass = self.cfg.mass_range_kg[0] + u_mass * (
            self.cfg.mass_range_kg[1] - self.cfg.mass_range_kg[0]
        )
        base_drag = cd0 * (
            self.cfg.drag_scale_range[0]
            + u_drag * (self.cfg.drag_scale_range[1] - self.cfg.drag_scale_range[0])
        )
        nom_mass = torch.full((m,), m0, dtype=torch.float32)
        nom_drag = torch.full((m,), cd0, dtype=torch.float32)

        if cond in ("mass_plus30", "mass_plus_30"):
            mass_vals = torch.full((m,), m0 * 1.30)
            drag_vals = nom_drag
        elif cond in ("mass_minus30", "mass_minus_30"):
            mass_vals = torch.full((m,), m0 * 0.70)
            drag_vals = nom_drag
        elif cond in ("drag_plus30", "drag_plus_30"):
            mass_vals = nom_mass
            drag_vals = torch.full((m,), cd0 * 1.30)
        elif cond in ("combined_30", "ood_combined"):
            comb_u = u_comb if u_comb is not None else torch.rand(m, generator=self.rng_cpu)
            sign = torch.where(comb_u > 0.5, 1.30, 0.70)
            mass_vals = m0 * sign
            drag_vals = torch.full((m,), cd0 * 1.30)
        elif cond == "ood_mass_plus50":
            mass_vals = torch.full((m,), m0 * 1.50)
            drag_vals = nom_drag
        elif cond == "ood_mass_minus50":
            mass_vals = torch.full((m,), m0 * 0.50)
            drag_vals = nom_drag
        elif cond == "ood_drag_plus50":
            mass_vals = nom_mass
            drag_vals = torch.full((m,), cd0 * 1.50)
        elif cond == "ood_combined_50":
            comb_u = u_comb if u_comb is not None else torch.rand(m, generator=self.rng_cpu)
            sign = torch.where(comb_u > 0.5, 1.50, 0.50)
            mass_vals = m0 * sign
            drag_vals = torch.full((m,), cd0 * 1.50)
        else:
            mass_vals = base_mass
            drag_vals = base_drag

        drag_vals = torch.clamp(drag_vals, min=0.10 * cd0)

        if deterministic_eval or episode_seeds is not None:
            jitter = torch.zeros((m,), device=self.device, dtype=torch.int32)
        else:
            low_j, high_j = self.cfg.release_jitter_substeps
            jitter = torch.randint(
                low=low_j, high=high_j + 1, size=(m,), generator=self.rng_cpu, dtype=torch.int32
            ).to(self.device)

        if q_noise is None:
            q_noise = (torch.rand((m, 7), generator=self.rng_cpu) - 0.5) * 0.006

        targ_quat = torch.stack(
            [
                torch.cos(0.5 * azimuth),
                torch.zeros_like(azimuth),
                torch.zeros_like(azimuth),
                torch.sin(0.5 * azimuth),
            ],
            dim=-1,
        ).to(self.device)

        self.target_xyz[env_ids] = targ_xyz
        self.target_quat[env_ids] = targ_quat
        self.target_normal[env_ids] = targ_norm
        self.obj_mass_kg[env_ids] = mass_vals.to(self.device)
        self.obj_drag_coeff[env_ids] = drag_vals.to(self.device)
        self.release_delay_substeps[env_ids] = jitter
        return q_noise

    def reset(
        self,
        env_ids: Tensor | None = None,
        episode_seeds: Tensor | None = None,
        deterministic_eval: bool = False,
    ) -> dict[str, Tensor]:
        """Reset specified parallel environments (or all worlds if env_ids is None).

        Args:
            env_ids: Optional 1D int64 tensor of world indices to reset.
            episode_seeds: Optional 1D int64 episode seed tensor for deterministic evaluation.
            deterministic_eval: If True, zero release-delay jitter across reset worlds.

        Returns:
            Observation dictionary containing:
                state: Joint and object physical state, shape (N, 29).
                goal: Target pose specification, shape (N, goal_dim).
                context: Physical context vector, shape (N, context_dim).
                prev_action: Initial previous action, shape (N, 8).
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int64)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.int64)

        m = int(env_ids.numel())
        if m == 0:
            return self.get_obs_dict()

        q_noise = self._sample_episode_parameters(
            env_ids,
            episode_seeds=episode_seeds,
            deterministic_eval=deterministic_eval,
        )

        self.step_count[env_ids] = 0
        self.grip_cmd_history[env_ids] = 0.0
        self.is_released[env_ids] = False
        self.has_crossed[env_ids] = False
        self.pitch_err_deg[env_ids] = 0.0
        self.release_speed_ms[env_ids] = 0.0
        self.peak_torque_ratio[env_ids] = 0.0
        self.peak_qdot_ratio[env_ids] = 0.0
        self.release_step[env_ids] = -1
        self.prev_action[env_ids] = 0.0
        self.prev_action[env_ids, 7] = -1.0
        self.heft_q_hist[env_ids] = 0.0
        self.heft_dq_hist[env_ids] = 0.0
        self.heft_tau_hist[env_ids] = 0.0

        q_init_np = np.array(FR3_Q_HOME, dtype=np.float64)[None, :] + q_noise.numpy()
        grip_half_m = {
            "disc_slot": 0.026,
            "box_bin": 0.028,
        }.get(self.cfg.name, self.cfg.projectile_radius_m)
        finger_init = min(0.036, max(0.012, grip_half_m * 0.92))

        if self.use_mjwarp:
            qpos_t = wp.to_torch(self.mjw_data.qpos)
            qvel_t = wp.to_torch(self.mjw_data.qvel)
            xfrc_t = wp.to_torch(self.mjw_data.xfrc_applied)
            mocap_pos_t = wp.to_torch(self.mjw_data.mocap_pos)

            qpos_t[env_ids] = 0.0
            q_init_dev = torch.as_tensor(q_init_np, device=self.device, dtype=qpos_t.dtype)
            arm_idx_dev = torch.as_tensor(self.arm_qpos_idx, device=self.device)
            qpos_t[env_ids.unsqueeze(-1), arm_idx_dev.unsqueeze(0)] = q_init_dev
            qpos_t[env_ids, self.finger_qpos_idx[0]] = finger_init
            qpos_t[env_ids, self.finger_qpos_idx[1]] = finger_init

            grasp_pos_dev = torch.as_tensor(
                self.home_grasp_pos, device=self.device, dtype=qpos_t.dtype
            )
            p_adr = self.proj_qpos_adr
            qpos_t[env_ids, p_adr : p_adr + 3] = grasp_pos_dev
            qpos_t[env_ids, p_adr + 3 : p_adr + 7] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0], device=self.device, dtype=qpos_t.dtype
            )
            qvel_t[env_ids] = 0.0
            xfrc_t[env_ids] = 0.0
            if mocap_pos_t.shape[1] > self.target_mocap_id:
                mocap_pos_t[env_ids, self.target_mocap_id] = self.target_xyz[env_ids].to(
                    mocap_pos_t.dtype
                )
                mocap_quat_t = wp.to_torch(self.mjw_data.mocap_quat)
                mocap_quat_t[env_ids, self.target_mocap_id] = self.target_quat[env_ids].to(
                    mocap_quat_t.dtype
                )
            mjwarp.forward(self.mjw_model, self.mjw_data)
        else:
            env_ids_cpu = env_ids.cpu().numpy()
            targ_cpu = self.target_xyz[env_ids].cpu().numpy()
            tquat_cpu = self.target_quat[env_ids].cpu().numpy()
            for k, wid in enumerate(env_ids_cpu):
                d = self.cpu_datas[int(wid)]
                mujoco.mj_resetData(self.mj_model, d)
                d.qpos[self.arm_qpos_idx] = q_init_np[k]
                d.qpos[self.finger_qpos_idx] = finger_init
                mujoco.mj_forward(self.mj_model, d)
                grasp_pos = d.site_xpos[self.grasp_site_id].copy()
                p_adr = self.proj_qpos_adr
                d.qpos[p_adr : p_adr + 3] = grasp_pos
                d.qpos[p_adr + 3 : p_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
                d.qvel[:] = 0.0
                d.xfrc_applied[:] = 0.0
                if self.mj_model.nmocap > self.target_mocap_id:
                    d.mocap_pos[self.target_mocap_id] = targ_cpu[k]
                    d.mocap_quat[self.target_mocap_id] = tquat_cpu[k]
                mujoco.mj_forward(self.mj_model, d)

        state = self._extract_state()
        self.prev_obj_pos[env_ids] = state[env_ids, 16:19]
        self.crossing_xyz[env_ids] = state[env_ids, 16:19]
        return self.get_obs_dict(state=state)

    def set_free_flight_state(
        self,
        pos_m: Tensor,
        lin_vel_ms: Tensor,
        mass_kg: Tensor,
        drag_coeff: Tensor,
        quat_wxyz: Tensor | None = None,
        ang_vel_rads: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Initialize all parallel worlds directly into detached post-release free flight.

        Places the FR3 arm in home posture away from the projectile trajectory, marks all
        worlds as released (`is_released = True`), and assigns exact initial projectile
        Cartesian pose, velocity, mass, and drag coefficient.

        Args:
            pos_m: Projectile 3D Cartesian positions in meters, shape (N, 3).
            lin_vel_ms: Projectile 3D linear velocities in m/s, shape (N, 3).
            mass_kg: Projectile masses in kg, shape (N,).
            drag_coeff: Projectile aerodynamic drag coefficients, shape (N,).
            quat_wxyz: Optional unit orientation quaternions (w, x, y, z), shape (N, 4).
            ang_vel_rads: Optional angular velocities in rad/s, shape (N, 3).

        Returns:
            Canonical observation dictionary at `t = 0`.
        """
        self.reset(deterministic_eval=True)
        n = self.num_envs
        dev = self.device
        pos_dev = pos_m.to(device=dev, dtype=torch.float32)
        vel_dev = lin_vel_ms.to(device=dev, dtype=torch.float32)
        quat_dev = (
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
            .unsqueeze(0)
            .expand(n, 4)
            .clone()
            if quat_wxyz is None
            else normalize_quaternion(quat_wxyz.to(device=dev, dtype=torch.float32))
        )
        ang_dev = (
            torch.zeros((n, 3), device=dev, dtype=torch.float32)
            if ang_vel_rads is None
            else ang_vel_rads.to(device=dev, dtype=torch.float32)
        )

        self.obj_mass_kg.copy_(mass_kg.to(device=dev, dtype=torch.float32))
        self.obj_drag_coeff.copy_(drag_coeff.to(device=dev, dtype=torch.float32))
        self.is_released.fill_(True)
        self.release_step.fill_(0)
        self.release_speed_ms.copy_(torch.linalg.vector_norm(vel_dev, ord=2, dim=-1))

        # Place mocap target far outside projectile arc so target collisions cannot interfere.
        far_target = torch.tensor([0.0, -4.0, 3.0], device=dev, dtype=torch.float32).expand(n, 3)
        self.target_xyz.copy_(far_target)

        p_adr = self.proj_qpos_adr
        v_adr = self.proj_qvel_adr
        if self.use_mjwarp:
            qpos_t = wp.to_torch(self.mjw_data.qpos)
            qvel_t = wp.to_torch(self.mjw_data.qvel)
            xfrc_t = wp.to_torch(self.mjw_data.xfrc_applied)
            mocap_pos_t = wp.to_torch(self.mjw_data.mocap_pos)
            qpos_t[:, p_adr : p_adr + 3] = pos_dev.to(qpos_t.dtype)
            qpos_t[:, p_adr + 3 : p_adr + 7] = quat_dev.to(qpos_t.dtype)
            qvel_t[:] = 0.0
            qvel_t[:, v_adr : v_adr + 3] = vel_dev.to(qvel_t.dtype)
            qvel_t[:, v_adr + 3 : v_adr + 6] = ang_dev.to(qvel_t.dtype)
            xfrc_t[:] = 0.0
            if mocap_pos_t.shape[1] > self.target_mocap_id:
                mocap_pos_t[:, self.target_mocap_id] = far_target.to(mocap_pos_t.dtype)
            mjwarp.forward(self.mjw_model, self.mjw_data)
        else:
            pos_np = pos_dev.cpu().numpy()
            vel_np = vel_dev.cpu().numpy()
            quat_np = quat_dev.cpu().numpy()
            ang_np = ang_dev.cpu().numpy()
            far_np = far_target.cpu().numpy()
            for i, d in enumerate(self.cpu_datas):
                d.qpos[p_adr : p_adr + 3] = pos_np[i]
                d.qpos[p_adr + 3 : p_adr + 7] = quat_np[i]
                d.qvel[:] = 0.0
                d.qvel[v_adr : v_adr + 3] = vel_np[i]
                d.qvel[v_adr + 3 : v_adr + 6] = ang_np[i]
                d.xfrc_applied[:] = 0.0
                if self.mj_model.nmocap > self.target_mocap_id:
                    d.mocap_pos[self.target_mocap_id] = far_np[i]
                mujoco.mj_forward(self.mj_model, d)

        state = self._extract_state()
        self.prev_obj_pos.copy_(state[:, 16:19])
        self.crossing_xyz.copy_(state[:, 16:19])
        return self.get_obs_dict(state=state)

    def _extract_state(self) -> Tensor:
        """Read current simulator buffers into canonical 29-D state tensor.

        Returns:
            State tensor of shape (N, 29):
                [0:7]   arm joint positions (rad)
                [7:14]  arm joint velocities (rad/s)
                [14:16] gripper total width (m) and opening rate (m/s)
                [16:19] projectile base-frame Cartesian position (m)
                [19:23] projectile unit quaternion (w, x, y, z)
                [23:26] projectile linear velocity (m/s)
                [26:29] projectile angular velocity (rad/s)
        """
        if self.use_mjwarp:
            qpos = wp.to_torch(self.mjw_data.qpos).to(torch.float32)
            qvel = wp.to_torch(self.mjw_data.qvel).to(torch.float32)
            q = qpos[:, self.arm_qpos_idx]
            dq = qvel[:, self.arm_qvel_idx]
            g_pos = (qpos[:, self.finger_qpos_idx[0]] + qpos[:, self.finger_qpos_idx[1]]).unsqueeze(
                -1
            )
            g_vel = (qvel[:, self.finger_qvel_idx[0]] + qvel[:, self.finger_qvel_idx[1]]).unsqueeze(
                -1
            )
            p_adr = self.proj_qpos_adr
            v_adr = self.proj_qvel_adr
            obj_pos = qpos[:, p_adr : p_adr + 3]
            obj_quat = normalize_quaternion(qpos[:, p_adr + 3 : p_adr + 7])
            obj_lin_vel = qvel[:, v_adr : v_adr + 3]
            obj_ang_vel = qvel[:, v_adr + 3 : v_adr + 6]
        else:
            buf = np.empty((self.num_envs, self.STATE_DIM), dtype=np.float32)
            p_adr = self.proj_qpos_adr
            v_adr = self.proj_qvel_adr
            for i, d in enumerate(self.cpu_datas):
                buf[i, 0:7] = d.qpos[self.arm_qpos_idx]
                buf[i, 7:14] = d.qvel[self.arm_qvel_idx]
                buf[i, 14] = d.qpos[self.finger_qpos_idx[0]] + d.qpos[self.finger_qpos_idx[1]]
                buf[i, 15] = d.qvel[self.finger_qvel_idx[0]] + d.qvel[self.finger_qvel_idx[1]]
                buf[i, 16:19] = d.qpos[p_adr : p_adr + 3]
                buf[i, 19:23] = d.qpos[p_adr + 3 : p_adr + 7]
                buf[i, 23:26] = d.qvel[v_adr : v_adr + 3]
                buf[i, 26:29] = d.qvel[v_adr + 3 : v_adr + 6]
            state_t = torch.from_numpy(buf).to(self.device)
            state_t = torch.nan_to_num(state_t, nan=0.0, posinf=25.0, neginf=-25.0)
            state_t[:, 19:23] = normalize_quaternion(state_t[:, 19:23])
            return state_t

        raw_cat = torch.cat(
            [q, dq, g_pos, g_vel, obj_pos, obj_quat, obj_lin_vel, obj_ang_vel], dim=-1
        )
        clean_cat = torch.nan_to_num(raw_cat, nan=0.0, posinf=25.0, neginf=-25.0)
        clean_cat[:, 19:23] = normalize_quaternion(clean_cat[:, 19:23])
        return clean_cat

    def get_goal_tensor(self) -> Tensor:
        """Return per-world goal specification matching configured goal_dim.

        Returns:
            Goal tensor of shape (N, 3) in xyz mode or (N, 6) in xyz+normal mode, in meters.
        """
        if self.cfg.goal_dim == 6:
            return torch.cat([self.target_xyz, self.target_normal], dim=-1)
        return self.target_xyz.clone()

    def get_context_tensor(self, blinded: bool = False) -> Tensor:
        """Return active 2-D physical context vector xi = [m_tilde, c_d_tilde] per world.

        Args:
            blinded: If True, replace ground-truth physical parameters with nominal prior [0, 0].

        Returns:
            Context tensor of shape (N, context_dim), dimensionless normalized units.
        """
        if blinded:
            mass_norm = torch.zeros(self.num_envs, device=self.device)
            drag_norm = torch.zeros(self.num_envs, device=self.device)
        else:
            mass_norm = (self.obj_mass_kg - self.cfg.nominal_mass_kg) / max(
                self.cfg.nominal_mass_kg, 1e-4
            )
            drag_norm = (self.obj_drag_coeff - self.cfg.nominal_drag_coeff) / max(
                self.cfg.nominal_drag_coeff, 1e-4
            )
        active_ctx = torch.stack([mass_norm, drag_norm], dim=-1)
        if self.cfg.context_dim <= 2:
            return active_ctx[:, : self.cfg.context_dim]

        size_norm = torch.full(
            (self.num_envs,),
            (self.cfg.projectile_radius_m - 0.05) / 0.05,
            device=self.device,
        )
        base_ctx = torch.stack([mass_norm, size_norm, drag_norm], dim=-1)
        if self.cfg.context_dim <= 3:
            return base_ctx[:, : self.cfg.context_dim]

        task_onehot = torch.zeros((self.num_envs, 3), device=self.device)
        idx = {"sphere_hoop": 0, "disc_slot": 1, "box_bin": 2}.get(self.cfg.name, 0)
        task_onehot[:, idx] = 1.0
        extra = torch.zeros((self.num_envs, self.cfg.context_dim - 6), device=self.device)
        return torch.cat([base_ctx, task_onehot, extra], dim=-1)

    def get_obs_dict(self, state: Tensor | None = None) -> dict[str, Tensor]:
        """Assemble current observation dictionary for policies and trainers.

        Args:
            state: Optional pre-extracted state tensor of shape (N, 29).

        Returns:
            Dictionary with keys 'state', 'goal', 'context', and 'prev_action'.
        """
        s = self._extract_state() if state is None else state
        return {
            "state": s,
            "goal": self.get_goal_tensor(),
            "context": self.get_context_tensor(),
            "prev_action": self.prev_action.clone(),
        }

    def get_pre_swing_heft_history(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return 5-step (100 ms) proprioceptive lift micro-history for physical context estimation.

        Returns:
            Tuple of (q_hist, dq_hist, tau_hist), each of shape (N, 5, 7) in SI units.
        """
        return (
            self.heft_q_hist.clone(),
            self.heft_dq_hist.clone(),
            self.heft_tau_hist.clone(),
        )

    def step(self, action: Tensor) -> tuple[dict[str, Tensor], Tensor, Tensor, dict[str, Tensor]]:
        """Advance all parallel environments by one 50 Hz control step (4 physics substeps).

        Args:
            action: Normalized policy commands in [-1, 1]^8, shape (N, 8).

        Returns:
            Tuple of (obs_dict, reward, done, info_dict):
                obs_dict: Next state/goal/context dictionary.
                reward: Dense scalar reward per world, shape (N,).
                done: Boolean episode termination mask, shape (N,).
                info_dict: Telemetry tensors (landing_error_cm, success, peak_torque_ratio, etc.).
        """
        act = torch.clamp(action.to(device=self.device, dtype=torch.float32), -1.0, 1.0)
        q_des, grip_width = action_to_targets(act, zeta_max=self.cfg.residual_scale_rad)
        in_heft_window = self.step_count < 3
        desired_finger = torch.where(
            in_heft_window,
            torch.zeros_like(grip_width.squeeze(-1)),
            0.5 * grip_width.squeeze(-1),
        )

        step_peak_tau_ratio = torch.zeros(self.num_envs, device=self.device)
        step_peak_qdot_ratio = torch.zeros(self.num_envs, device=self.device)
        last_tau = torch.zeros((self.num_envs, 7), device=self.device)
        env_arange = torch.arange(self.num_envs, device=self.device)
        shoulder_pos = torch.tensor([0.0, 0.0, 0.333], device=self.device, dtype=torch.float32)

        for _ in range(self.cfg.substeps):
            # Shift 4-substep finger command delay line and index by per-world jitter (0..2).
            self.grip_cmd_history = torch.roll(self.grip_cmd_history, shifts=1, dims=1)
            self.grip_cmd_history[:, 0] = desired_finger
            delay_idx = torch.clamp(self.release_delay_substeps.to(torch.int64), 0, 3)
            finger_cmd = self.grip_cmd_history[env_arange, delay_idx]

            cur_state = self._extract_state()
            q_cur = cur_state[:, 0:7]
            dq_cur = cur_state[:, 7:14]
            tau = compute_pd_torques(q_des, q_cur, dq_cur, kp=self.kp_tensor, kd=self.kd_tensor)
            last_tau = tau
            tau_ratio = torch.amax(torch.abs(tau) / self.tau_max_tensor, dim=-1)
            qdot_ratio = torch.amax(torch.abs(dq_cur) / self.dq_max_tensor, dim=-1)
            step_peak_tau_ratio = torch.maximum(step_peak_tau_ratio, tau_ratio)
            step_peak_qdot_ratio = torch.maximum(step_peak_qdot_ratio, qdot_ratio)

            beyond_reach = (
                torch.linalg.vector_norm(cur_state[:, 16:19] - shoulder_pos, ord=2, dim=-1) > 1.05
            )
            effective_open = ((~in_heft_window) & (finger_cmd >= 0.033)) | beyond_reach
            newly_released = (~self.is_released) & effective_open
            if torch.any(newly_released):
                rel_spd = torch.linalg.vector_norm(cur_state[:, 23:26], ord=2, dim=-1)
                self.release_speed_ms = torch.where(newly_released, rel_spd, self.release_speed_ms)
                self.release_step = torch.where(newly_released, self.step_count, self.release_step)
                self.is_released = self.is_released | newly_released

            self._step_physics_substep(tau, finger_cmd, self.is_released)

        next_state = self._extract_state()
        end_qdot_ratio = torch.amax(torch.abs(next_state[:, 7:14]) / self.dq_max_tensor, dim=-1)
        step_peak_qdot_ratio = torch.maximum(step_peak_qdot_ratio, end_qdot_ratio)
        step_idx = int(self.step_count[0].item())
        if step_idx < 5:
            self.heft_q_hist[:, step_idx] = next_state[:, 0:7]
            self.heft_dq_hist[:, step_idx] = next_state[:, 7:14]
            self.heft_tau_hist[:, step_idx] = last_tau

        self.peak_torque_ratio = torch.maximum(self.peak_torque_ratio, step_peak_tau_ratio)
        self.peak_qdot_ratio = torch.maximum(self.peak_qdot_ratio, step_peak_qdot_ratio)
        self._update_crossing_metrics(next_state)

        self.step_count += 1
        done = self.step_count >= self.cfg.episode_steps

        reward, success, landing_err_cm = self._compute_reward_and_success(next_state, act, done)
        feasible_success = success & (self.peak_qdot_ratio <= 1.0)
        self.prev_obj_pos = next_state[:, 16:19].clone()
        self.prev_action = act.clone()

        info = {
            "landing_error_cm": landing_err_cm,
            "crossing_xyz": self.crossing_xyz.clone(),
            "target_xyz": self.target_xyz.clone(),
            "pitch_err_deg": self.pitch_err_deg.clone(),
            "release_speed_ms": self.release_speed_ms.clone(),
            "release_step": self.release_step.clone(),
            "peak_torque_ratio": self.peak_torque_ratio.clone(),
            "peak_qdot_ratio": self.peak_qdot_ratio.clone(),
            "obj_mass_kg": self.obj_mass_kg.clone(),
            "obj_drag_coeff": self.obj_drag_coeff.clone(),
            "success": success,
            "feasible_success": feasible_success,
        }
        return self.get_obs_dict(state=next_state), reward, done, info

    def _step_physics_substep(self, tau: Tensor, finger_cmd: Tensor, is_released: Tensor) -> None:
        """Apply joint torques and Equivalence-Principle projectile wrenches for 1 physics substep.

        While grasped (`is_released == False`), applies vertical payload weight offset
        `F_mass = -g * (m - m_0) * e_z` so FR3 joints experience true static and swing inertia.
        Once released (`is_released == True`), sets `F_mass = 0` so vacuum free fall obeys
        Galileo's equivalence principle (`a = -g * e_z` for all masses) and scales aerodynamic
        drag and lift wrenches by `m_0 / m = 1 / (1 + m_tilde)` so simulated aerodynamic
        deceleration `F_aero_sim / m_0` equals true physical `F_aero / m`.

        Args:
            tau: Clamped joint actuator torques in N*m, shape (N, 7).
            finger_cmd: Per-finger slide target in [0.0, 0.04] m, shape (N,).
            is_released: Latched boolean mask indicating projectile release, shape (N,).
        """
        rel_mask = is_released.unsqueeze(-1)
        rel_f = rel_mask.to(torch.float32)

        drag_ratio = torch.clamp(
            self.obj_drag_coeff / max(self.cfg.nominal_drag_coeff, 1e-6),
            min=0.0,
            max=3.0,
        ).unsqueeze(-1)
        inv_mass_ratio = (
            self.cfg.nominal_mass_kg / torch.clamp(self.obj_mass_kg, min=1e-4)
        ).unsqueeze(-1)
        aero_scale = torch.where(rel_mask, inv_mass_ratio, torch.ones_like(inv_mass_ratio))
        drag_gain = 0.0041 * drag_ratio * aero_scale

        delta_m = (self.obj_mass_kg - self.cfg.nominal_mass_kg).unsqueeze(-1)
        f_grav_z = torch.where(rel_mask, torch.zeros_like(delta_m), -9.81 * delta_m)

        if self.use_mjwarp:
            ctrl_t = wp.to_torch(self.mjw_data.ctrl)
            ctrl_t[:, 0:7] = tau.to(ctrl_t.dtype)
            ctrl_t[:, 7] = finger_cmd.to(ctrl_t.dtype)
            ctrl_t[:, 8] = finger_cmd.to(ctrl_t.dtype)

            qvel_t = wp.to_torch(self.mjw_data.qvel).to(torch.float32)
            xfrc_t = wp.to_torch(self.mjw_data.xfrc_applied)
            v_adr = self.proj_qvel_adr
            v_obj_t = torch.nan_to_num(
                qvel_t[:, v_adr : v_adr + 3], nan=0.0, posinf=20.0, neginf=-20.0
            )
            spd_t = torch.clamp(
                torch.linalg.vector_norm(v_obj_t, ord=2, dim=-1, keepdim=True), max=20.0
            )
            f_drag_t = -drag_gain * spd_t * v_obj_t
            f_grav_delta = torch.cat(
                [torch.zeros_like(f_grav_z), torch.zeros_like(f_grav_z), f_grav_z], dim=-1
            )
            if self.cfg.name == "disc_slot":
                p_adr = self.proj_qpos_adr
                qpos_f = wp.to_torch(self.mjw_data.qpos).to(torch.float32)
                rq = normalize_quaternion(qpos_f[:, p_adr + 3 : p_adr + 7])
                qw, qx, qy, qz = rq[:, 0], rq[:, 1], rq[:, 2], rq[:, 3]
                nx = 2.0 * (qx * qz + qw * qy)
                ny = 2.0 * (qy * qz - qw * qx)
                nz_val = 1.0 - 2.0 * (qx * qx + qy * qy)
                nz_sgn = torch.where(nz_val >= 0.0, 1.0, -1.0)
                v_h_raw = v_obj_t[:, 0:1] ** 2 + v_obj_t[:, 1:2] ** 2
                v_horiz_sq = torch.clamp(v_h_raw, max=25.0)
                v_tot_sq = torch.clamp(spd_t * spd_t, min=1e-6)
                lift_coeff = (
                    rel_f * (0.088 * drag_ratio * aero_scale) * torch.abs(nz_val).unsqueeze(-1)
                ) * (v_horiz_sq / v_tot_sq)
                f_lift_vec = lift_coeff * torch.cat(
                    [
                        -v_obj_t[:, 0:1] * v_obj_t[:, 2:3],
                        -v_obj_t[:, 1:2] * v_obj_t[:, 2:3],
                        v_h_raw,
                    ],
                    dim=-1,
                )
                xfrc_t[:, self.proj_body_id, 0:3] = (f_drag_t + f_grav_delta + f_lift_vec).to(
                    xfrc_t.dtype
                )

                rot_drag = torch.clamp(drag_ratio, 0.0, 2.0) * aero_scale
                air_gate = rel_f * rot_drag * torch.clamp((spd_t * spd_t) / 9.0, 0.0, 1.0)
                tau_dihedral = 0.24 * torch.stack([ny * nz_sgn, -nx * nz_sgn], dim=-1)
                w_xy = torch.clamp(
                    torch.nan_to_num(
                        qvel_t[:, v_adr + 3 : v_adr + 5], nan=0.0, posinf=15.0, neginf=-15.0
                    ),
                    -15.0,
                    15.0,
                )
                xfrc_t[:, self.proj_body_id, 3:5] = (
                    air_gate * tau_dihedral - (0.005 * rot_drag + 0.013 * air_gate) * w_xy
                ).to(xfrc_t.dtype)
            else:
                xfrc_t[:, self.proj_body_id, 0:3] = (f_drag_t + f_grav_delta).to(xfrc_t.dtype)
                xfrc_t[:, self.proj_body_id, 3:6] = 0.0
            mjwarp.step(self.mjw_model, self.mjw_data)
        else:
            tau_np = tau.detach().cpu().numpy()
            f_np = finger_cmd.detach().cpu().numpy()
            drag_gain_np = drag_gain.squeeze(-1).detach().cpu().numpy()
            f_grav_z_np = f_grav_z.squeeze(-1).detach().cpu().numpy()
            drag_ratio_np = drag_ratio.squeeze(-1).detach().cpu().numpy()
            aero_scale_np = aero_scale.squeeze(-1).detach().cpu().numpy()
            is_rel_np = is_released.detach().cpu().numpy()
            p_adr = self.proj_qpos_adr
            v_adr = self.proj_qvel_adr

            for i, d in enumerate(self.cpu_datas):
                d.ctrl[0:7] = tau_np[i]
                d.ctrl[7] = f_np[i]
                d.ctrl[8] = f_np[i]

                v_obj = d.qvel[v_adr : v_adr + 3]
                if not np.all(np.isfinite(v_obj)):
                    mujoco.mj_resetData(self.mj_model, d)
                    v_obj = d.qvel[v_adr : v_adr + 3]
                spd = min(float(np.linalg.norm(v_obj)), 20.0)
                f_ext = -float(drag_gain_np[i]) * spd * v_obj
                f_ext[2] += float(f_grav_z_np[i])
                if self.cfg.name == "disc_slot":
                    w_xy_np = d.qvel[v_adr + 3 : v_adr + 5]
                    rq_np = d.qpos[p_adr + 3 : p_adr + 7]
                    rq_norm = float(np.linalg.norm(rq_np))
                    if np.all(np.isfinite(w_xy_np)) and rq_norm > 1e-6:
                        qw, qx, qy, qz = rq_np / rq_norm
                        nx = 2.0 * (qx * qz + qw * qy)
                        ny = 2.0 * (qy * qz - qw * qx)
                        nz_val = 1.0 - 2.0 * (qx * qx + qy * qy)
                        nz_sgn = 1.0 if nz_val >= 0.0 else -1.0
                        open_s = 1.0 if is_rel_np[i] else 0.0
                        v_h_raw_s = float(v_obj[0] * v_obj[0] + v_obj[1] * v_obj[1])
                        v_h_sq = min(v_h_raw_s, 25.0)
                        v_tot_sq_s = max(spd * spd, 1e-6)
                        dr_s = float(drag_ratio_np[i])
                        as_s = float(aero_scale_np[i])
                        lift_c_s = (
                            open_s * (0.088 * dr_s * as_s) * abs(nz_val) * (v_h_sq / v_tot_sq_s)
                        )
                        f_ext[0] += lift_c_s * (-float(v_obj[0]) * float(v_obj[2]))
                        f_ext[1] += lift_c_s * (-float(v_obj[1]) * float(v_obj[2]))
                        f_ext[2] += lift_c_s * v_h_raw_s
                        rot_d = min(max(dr_s, 0.0), 2.0) * as_s
                        air_g = open_s * rot_d * min((spd * spd) / 9.0, 1.0)
                        tau_dih = np.array([0.24 * ny * nz_sgn, -0.24 * nx * nz_sgn])
                        w_clamped = np.clip(w_xy_np, -15.0, 15.0)
                        d.xfrc_applied[self.proj_body_id, 3:5] = (
                            air_g * tau_dih - (0.005 * rot_d + 0.013 * air_g) * w_clamped
                        )
                else:
                    d.xfrc_applied[self.proj_body_id, 3:6] = 0.0
                d.xfrc_applied[self.proj_body_id, 0:3] = f_ext

                mujoco.mj_step(self.mj_model, d)

    def _update_crossing_metrics(self, next_state: Tensor) -> None:
        """Interpolate exact target-plane crossing coordinates and orientation angles.

        Args:
            next_state: Newly stepped physical state tensor, shape (N, 29).
        """
        cur_pos = next_state[:, 16:19]
        cur_quat = next_state[:, 19:23]
        prev_pos = self.prev_obj_pos

        if self.cfg.name == "disc_slot":
            # Detect radial plane crossing outward toward slot center.
            prev_d = torch.sum((prev_pos - self.target_xyz) * self.target_normal, dim=-1)
            cur_d = torch.sum((cur_pos - self.target_xyz) * self.target_normal, dim=-1)
            crossed_now = (~self.has_crossed) & (prev_d > 0.0) & (cur_d <= 0.0)
            denom = torch.clamp(prev_d - cur_d, min=1e-6)
            alpha = torch.clamp(prev_d / denom, 0.0, 1.0).unsqueeze(-1)
        elif self.cfg.name == "box_bin":
            # Track instantaneous position for resting bin evaluation.
            crossed_now = torch.ones_like(self.has_crossed)
            alpha = torch.ones((self.num_envs, 1), device=self.device)
        else:
            # Detect downward crossing of target horizontal plane z = z_hoop.
            z_targ = self.target_xyz[:, 2]
            prev_dz = prev_pos[:, 2] - z_targ
            cur_dz = cur_pos[:, 2] - z_targ
            crossed_now = (~self.has_crossed) & self.is_released & (prev_dz >= 0.0) & (cur_dz < 0.0)
            denom = torch.clamp(prev_dz - cur_dz, min=1e-6)
            alpha = torch.clamp(prev_dz / denom, 0.0, 1.0).unsqueeze(-1)

        interp_pos = prev_pos + alpha * (cur_pos - prev_pos)
        self.crossing_xyz = torch.where(crossed_now.unsqueeze(-1), interp_pos, self.crossing_xyz)

        # Compute body local z-axis alignment with world vertical e_z = (0, 0, 1) from quaternion.
        qx, qy = cur_quat[:, 1], cur_quat[:, 2]
        nz_world = 1.0 - 2.0 * (qx * qx + qy * qy)
        tilt_deg = torch.rad2deg(torch.acos(torch.clamp(torch.abs(nz_world), 0.0, 1.0)))
        self.pitch_err_deg = torch.where(crossed_now, tilt_deg, self.pitch_err_deg)

        if self.cfg.name != "box_bin":
            self.has_crossed = self.has_crossed | crossed_now
            # For episodes that have not crossed yet, keep closest approach updated as fallback.
            cur_dist = torch.linalg.vector_norm(cur_pos - self.target_xyz, ord=2, dim=-1)
            best_dist = torch.linalg.vector_norm(self.crossing_xyz - self.target_xyz, ord=2, dim=-1)
            closer = (~self.has_crossed) & (cur_dist < best_dist)
            self.crossing_xyz = torch.where(closer.unsqueeze(-1), cur_pos, self.crossing_xyz)

    def _compute_reward_and_success(
        self, state: Tensor, action: Tensor, done: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate step dense reward, binary task success, and landing error in centimeters.

        Args:
            state: Current state tensor, shape (N, 29).
            action: Executed action tensor, shape (N, 8).
            done: Episode completion mask, shape (N,).

        Returns:
            Tuple of (reward, success, landing_error_cm), each of shape (N,).
        """
        obj_pos = state[:, 16:19]
        dq = state[:, 7:14]
        dq_max = self.dq_max_tensor

        dist_to_target = torch.linalg.vector_norm(obj_pos - self.target_xyz, ord=2, dim=-1)
        target_loss = torch.nn.functional.huber_loss(
            obj_pos, self.target_xyz, reduction="none", delta=0.05
        ).sum(dim=-1)

        vel_excess = torch.relu(torch.abs(dq) - 0.92 * dq_max)
        reg_loss = 0.15 * torch.sum(vel_excess * vel_excess, dim=-1) + 0.005 * torch.sum(
            (action - self.prev_action) ** 2, dim=-1
        )

        landing_err_m = torch.linalg.vector_norm(self.crossing_xyz - self.target_xyz, ord=2, dim=-1)
        landing_err_cm = landing_err_m * 100.0

        if self.cfg.name == "disc_slot":
            rel = self.crossing_xyz - self.target_xyz
            horiz_err = torch.sqrt(rel[:, 0] ** 2 + rel[:, 1] ** 2)
            vert_err = torch.abs(rel[:, 2])
            success = (
                self.has_crossed
                & (horiz_err <= 0.5 * self.cfg.slot_width_m)
                & (vert_err <= 0.5 * self.cfg.slot_height_m)
                & (self.pitch_err_deg <= self.cfg.max_roll_deg)
            )
        elif self.cfg.name == "box_bin":
            rel = torch.abs(obj_pos - self.target_xyz)
            spd = torch.linalg.vector_norm(state[:, 23:26], ord=2, dim=-1)
            bx, by, bz = self.cfg.bin_size_m
            in_bin = (rel[:, 0] <= 0.5 * bx) & (rel[:, 1] <= 0.5 * by) & (rel[:, 2] <= bz)
            success = in_bin & (
                torch.where(done, spd <= 0.35, torch.ones_like(done, dtype=torch.bool))
            )
        else:
            clear_radius = max(0.05, self.cfg.hoop_radius_m - self.cfg.projectile_radius_m)
            xy_err = torch.linalg.vector_norm(
                self.crossing_xyz[:, :2] - self.target_xyz[:, :2], ord=2, dim=-1
            )
            success = self.has_crossed & (xy_err <= clear_radius)

        in_target_step = dist_to_target <= self.cfg.hoop_radius_m
        reward = -(target_loss + reg_loss) + 5.0 * in_target_step.to(torch.float32)
        return reward, success, landing_err_cm

    def render_rgb(
        self,
        env_id: int = 0,
        camera_name: str = "third_person",
        width: int = 1920,
        height: int = 1080,
    ) -> np.ndarray:
        """Render an offscreen RGB frame for visualization or VLA camera input.

        Args:
            env_id: Index of the world to render.
            camera_name: Named camera defined in the MJCF scene.
            width: Output frame width in pixels.
            height: Output frame height in pixels.

        Returns:
            Uint8 RGB image array of shape (height, width, 3).
        """
        vis_model = self.mj_model
        if width >= 480:
            if self._hd_render_model is None:
                self._hd_render_model = load_hd_render_model(self.xml_path)
            vis_model = self._hd_render_model

        render_data = mujoco.MjData(vis_model)
        if self.use_mjwarp:
            qpos_np = wp.to_torch(self.mjw_data.qpos)[env_id].detach().cpu().numpy()
            qvel_np = wp.to_torch(self.mjw_data.qvel)[env_id].detach().cpu().numpy()
            render_data.qpos[:] = qpos_np
            render_data.qvel[:] = qvel_np
            if vis_model.nmocap > self.target_mocap_id:
                render_data.mocap_pos[self.target_mocap_id] = (
                    self.target_xyz[env_id].detach().cpu().numpy()
                )
                render_data.mocap_quat[self.target_mocap_id] = (
                    self.target_quat[env_id].detach().cpu().numpy()
                )
        else:
            src = self.cpu_datas[env_id]
            render_data.qpos[:] = src.qpos
            render_data.qvel[:] = src.qvel
            if vis_model.nmocap > self.target_mocap_id:
                render_data.mocap_pos[:] = src.mocap_pos
                render_data.mocap_quat[:] = src.mocap_quat
        mujoco.mj_forward(vis_model, render_data)

        with mujoco.Renderer(vis_model, height=height, width=width) as renderer:
            renderer.update_scene(render_data, camera=camera_name)
            return renderer.render().copy()
