"""Franka Research 3 kinodynamic limits, PD torque control, and action scaling."""

from __future__ import annotations

import torch
from torch import Tensor

CONTROL_DT_SEC: float = 0.02
SIM_DT_SEC: float = 0.005
PHYSICS_SUBSTEPS: int = 4

GRIPPER_WIDTH_MIN_M: float = 0.0
GRIPPER_WIDTH_MAX_M: float = 0.08

# Official Franka Research 3 (FCI) joint position lower bounds in radians, shape (7,).
FR3_Q_MIN: tuple[float, ...] = (
    -2.7437,
    -1.7837,
    -2.9007,
    -3.0421,
    -2.8065,
    0.5445,
    -3.0159,
)

# Official Franka Research 3 (FCI) joint position upper bounds in radians, shape (7,).
FR3_Q_MAX: tuple[float, ...] = (
    2.7437,
    1.7837,
    2.9007,
    -0.1518,
    2.8065,
    4.5169,
    3.0159,
)

# Official Franka Research 3 (FCI) maximum joint angular speeds in rad/s, shape (7,).
FR3_DQ_MAX: tuple[float, ...] = (
    2.62,
    2.62,
    2.62,
    2.62,
    5.26,
    4.18,
    5.26,
)

# Maximum joint angular accelerations in rad/s^2, shape (7,).
FR3_DDQ_MAX: tuple[float, ...] = (
    15.0,
    7.5,
    10.0,
    12.5,
    15.0,
    20.0,
    20.0,
)

# Maximum joint actuator torques in N*m, shape (7,).
FR3_TAU_MAX: tuple[float, ...] = (
    87.0,
    87.0,
    87.0,
    87.0,
    12.0,
    12.0,
    12.0,
)

# Nominal ready-to-throw posture in radians, shape (7,).
FR3_Q_HOME: tuple[float, ...] = (
    0.0,
    -0.785,
    0.0,
    -2.356,
    0.0,
    1.571,
    0.785,
)

# Joint proportional stiffness gains in N*m/rad, shape (7,).
FR3_KP: tuple[float, ...] = (
    450.0,
    450.0,
    450.0,
    450.0,
    180.0,
    150.0,
    100.0,
)

# Joint derivative damping gains in N*m*s/rad (~0.75 critical damping for FR3 link inertias).
FR3_KD: tuple[float, ...] = (
    22.0,
    22.0,
    20.0,
    20.0,
    7.0,
    5.5,
    4.5,
)


def get_fr3_bounds(
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Return FR3 kinodynamic limit tensors on the requested device and dtype.

    Args:
        device: Target PyTorch device.
        dtype: Floating-point precision for returned tensors.

    Returns:
        Dictionary mapping limit names to 1D tensors of shape (7,) in SI units.
    """
    return {
        "q_min": torch.tensor(FR3_Q_MIN, device=device, dtype=dtype),
        "q_max": torch.tensor(FR3_Q_MAX, device=device, dtype=dtype),
        "dq_max": torch.tensor(FR3_DQ_MAX, device=device, dtype=dtype),
        "ddq_max": torch.tensor(FR3_DDQ_MAX, device=device, dtype=dtype),
        "tau_max": torch.tensor(FR3_TAU_MAX, device=device, dtype=dtype),
        "q_home": torch.tensor(FR3_Q_HOME, device=device, dtype=dtype),
        "kp": torch.tensor(FR3_KP, device=device, dtype=dtype),
        "kd": torch.tensor(FR3_KD, device=device, dtype=dtype),
    }


def squash_raw_action(raw_u: Tensor) -> Tensor:
    """Squash unconstrained policy logits into normalized actions in [-1, 1].

    Args:
        raw_u: Unbounded policy pre-activations, shape (..., 8), dimensionless.

    Returns:
        Normalized action tensor in [-1, 1], shape (..., 8), dimensionless.
    """
    return torch.tanh(raw_u)


def action_to_targets(
    action: Tensor,
    zeta_max: float = 1.25,
) -> tuple[Tensor, Tensor]:
    """Map normalized actions in [-1, 1]^8 to clamped joint targets and gripper aperture.

    Args:
        action: Normalized action commands in [-1, 1], shape (..., 8), dimensionless.
        zeta_max: Maximum residual joint excursion from home posture in radians.

    Returns:
        Tuple of:
            q_des: Clamped desired joint positions in radians, shape (..., 7).
            gripper_width: Clamped total finger aperture in meters, shape (..., 1).
    """
    act_clamped = torch.clamp(action, -1.0, 1.0)
    q_home = torch.as_tensor(FR3_Q_HOME, device=action.device, dtype=action.dtype)
    q_min = torch.as_tensor(FR3_Q_MIN, device=action.device, dtype=action.dtype)
    q_max = torch.as_tensor(FR3_Q_MAX, device=action.device, dtype=action.dtype)

    q_unclamped = q_home + zeta_max * act_clamped[..., :7]
    q_des = torch.clamp(q_unclamped, min=q_min, max=q_max)

    grip_norm = 0.5 * (act_clamped[..., 7:8] + 1.0)
    gripper_width = GRIPPER_WIDTH_MIN_M + grip_norm * (GRIPPER_WIDTH_MAX_M - GRIPPER_WIDTH_MIN_M)
    gripper_width = torch.clamp(
        gripper_width,
        min=GRIPPER_WIDTH_MIN_M,
        max=GRIPPER_WIDTH_MAX_M,
    )
    return q_des, gripper_width


def raw_action_to_targets(
    raw_u: Tensor,
    zeta_max: float = 1.25,
) -> tuple[Tensor, Tensor]:
    """Differentiably map unbounded policy outputs u in R^8 to hardware-clamped targets.

    Implements q_des = clip(q_home + zeta_max * tanh(u[0:7]), q_min, q_max) and
    maps tanh(u[7]) linearly onto [0.0, 0.08] m gripper aperture.

    Args:
        raw_u: Unbounded policy outputs, shape (..., 8), dimensionless.
        zeta_max: Maximum residual joint excursion from home posture in radians.

    Returns:
        Tuple of:
            q_des: Clamped desired joint positions in radians, shape (..., 7).
            gripper_width: Clamped total finger aperture in meters, shape (..., 1).
    """
    return action_to_targets(torch.tanh(raw_u), zeta_max=zeta_max)


def compute_pd_torques(
    q_des: Tensor,
    q: Tensor,
    dq: Tensor,
    kp: Tensor | None = None,
    kd: Tensor | None = None,
) -> Tensor:
    """Compute torque-clamped joint-space PD control commands.

    Evaluates tau = clip(K_p * (q_des - q) - K_d * dq, -tau_max, tau_max).

    Args:
        q_des: Desired joint positions in radians, shape (..., 7).
        q: Measured joint positions in radians, shape (..., 7).
        dq: Measured joint angular velocities in rad/s, shape (..., 7).
        kp: Optional proportional gains in N*m/rad, shape (7,) or broadcastable.
        kd: Optional derivative gains in N*m*s/rad, shape (7,) or broadcastable.

    Returns:
        Clamped joint actuator torques in N*m, shape (..., 7).
    """
    kp_t = (
        torch.as_tensor(FR3_KP, device=q.device, dtype=q.dtype)
        if kp is None
        else kp.to(device=q.device, dtype=q.dtype)
    )
    kd_t = (
        torch.as_tensor(FR3_KD, device=q.device, dtype=q.dtype)
        if kd is None
        else kd.to(device=q.device, dtype=q.dtype)
    )
    tau_max = torch.as_tensor(FR3_TAU_MAX, device=q.device, dtype=q.dtype)

    tau_raw = kp_t * (q_des - q) - kd_t * dq
    return torch.clamp(tau_raw, min=-tau_max, max=tau_max)


def normalize_quaternion(quat: Tensor, eps: float = 1e-8) -> Tensor:
    """Normalize (w, x, y, z) quaternions to unit Euclidean norm with positive scalar hemisphere.

    Args:
        quat: Unnormalized quaternion tensor (w, x, y, z), shape (..., 4), dimensionless.
        eps: Numerical floor added inside norm denominator.

    Returns:
        Unit quaternion tensor of shape (..., 4) with ||q||_2 = 1.
    """
    norm = torch.linalg.vector_norm(quat, ord=2, dim=-1, keepdim=True)
    safe_quat = torch.where(
        norm > eps,
        quat / torch.clamp(norm, min=eps),
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=quat.device, dtype=quat.dtype),
    )
    sign = torch.where(safe_quat[..., :1] < 0.0, -1.0, 1.0)
    return safe_quat * sign


# Canonical physical offset and inverse-scale constants normalizing 29-D state features to O(1).
STATE_NORM_OFFSET: tuple[float, ...] = (
    0.0,
    -0.785,
    0.0,
    -2.356,
    0.0,
    1.571,
    0.785,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.068,
    0.0,
    0.80,
    0.0,
    0.50,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)

STATE_NORM_SCALE: tuple[float, ...] = (
    0.8,
    0.8,
    0.8,
    0.8,
    0.8,
    0.8,
    0.8,
    0.4,
    0.4,
    0.4,
    0.4,
    0.4,
    0.4,
    0.4,
    50.0,
    2.5,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    0.20,
    0.20,
    0.20,
    0.05,
    0.05,
    0.05,
)


_DEVICE_CONST_CACHE: dict[tuple[str, torch.device, torch.dtype], Tensor] = {}


def get_cached_constant(
    key: str,
    values: tuple[float, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Return a cached device-resident constant tensor without host-to-device copies on replay.

    Populates the `(key, device, dtype)` entry on first eager/warmup call so subsequent calls
    inside `torch.cuda.CUDAGraph` capture perform zero CPU-to-CUDA memory transfers.

    Args:
        key: Unique constant identifier string.
        values: Immutable tuple of float values.
        device: Target PyTorch device.
        dtype: Target floating-point dtype.

    Returns:
        Cached 1-D constant tensor on `(device, dtype)`.
    """
    cache_key = (key, device, dtype)
    cached = _DEVICE_CONST_CACHE.get(cache_key)
    if cached is None:
        cached = torch.tensor(values, device=device, dtype=dtype)
        _DEVICE_CONST_CACHE[cache_key] = cached
    return cached


def normalize_state_features(state: Tensor) -> Tensor:
    """Affinely scale 29-D SI state vectors to O(1) network inputs without losing smoothness.

    Args:
        state: Physical state tensor in SI units, shape (..., 29).

    Returns:
        Scaled dimensionless feature tensor, shape (..., 29).
    """
    if state.shape[-1] != 29:
        return state
    offset = get_cached_constant("state_norm_offset", STATE_NORM_OFFSET, state.device, state.dtype)
    scale = get_cached_constant("state_norm_scale", STATE_NORM_SCALE, state.device, state.dtype)
    return (state - offset) * scale


def normalize_goal_features(goal: Tensor) -> Tensor:
    """Center spatial target coordinates around workspace midpoint while preserving normals.

    Args:
        goal: Target specification tensor in meters (and unit normal if 6D), shape (..., D_goal).

    Returns:
        Centered goal feature tensor, shape (..., D_goal).
    """
    if goal.shape[-1] < 3:
        return goal
    center = get_cached_constant("goal_norm_center", (1.65, 0.0, 0.55), goal.device, goal.dtype)
    xyz_scaled = (goal[..., :3] - center) * 1.5
    if goal.shape[-1] == 3:
        return xyz_scaled
    return torch.cat([xyz_scaled, goal[..., 3:]], dim=-1)


def apply_context_ablation_mask(
    context: Tensor,
    use_context: bool = True,
    use_heft_history: bool = True,
) -> Tensor:
    """Apply physical context or proprioceptive heft-history ablation masks.

    When `use_context` is False, masks the entire context vector to zero. When `use_heft_history`
    is False, masks channel 0 (normalized mass delta) to zero to model visual mass ambiguity.

    Args:
        context: Physical context tensor, shape (..., D_ctx).
        use_context: Whether context conditioning is enabled.
        use_heft_history: Whether proprioceptive lift mass disambiguation is enabled.

    Returns:
        Masked context tensor matching `context` shape and dtype.
    """
    if not use_context:
        return torch.zeros_like(context)
    if not use_heft_history and context.shape[-1] >= 1:
        return torch.cat([torch.zeros_like(context[..., :1]), context[..., 1:]], dim=-1)
    return context
