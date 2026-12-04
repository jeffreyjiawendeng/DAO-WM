"""Structured Parquet and NPZ raw data writers decoupling compute from plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TRAIN_SCHEMA = pa.schema(
    [
        ("algo", pa.string()),
        ("task", pa.string()),
        ("simulator", pa.string()),
        ("seed", pa.int32()),
        ("iteration", pa.int32()),
        ("env_steps", pa.int64()),
        ("wall_time_sec", pa.float64()),
        ("gpu_hours", pa.float64()),
        ("ms_per_iter", pa.float32()),
        ("train_success_rate", pa.float32()),
        ("train_landing_err_cm", pa.float32()),
        ("wm_loss_1step", pa.float32()),
        ("wm_loss_8step", pa.float32()),
        ("grad_norm_pre_clip", pa.float32()),
    ]
)

EVAL_SCHEMA = pa.schema(
    [
        ("algo", pa.string()),
        ("task", pa.string()),
        ("seed", pa.int32()),
        ("condition", pa.string()),
        ("episode_id", pa.int32()),
        ("obj_mass_kg", pa.float32()),
        ("obj_drag_coeff", pa.float32()),
        ("target_xyz", pa.list_(pa.float32(), 3)),
        ("crossing_xyz", pa.list_(pa.float32(), 3)),
        ("landing_error_cm", pa.float32()),
        ("pitch_err_deg", pa.float32()),
        ("release_speed_ms", pa.float32()),
        ("peak_torque_ratio", pa.float32()),
        ("inference_latency_ms", pa.float32()),
        ("success", pa.bool_()),
    ]
)


class TrainingTelemetryLogger:
    """Incremental Parquet writer for training curves and throughput metrics."""

    def __init__(
        self,
        raw_log_dir: str | Path,
        algo: str,
        task: str,
        seed: int,
        simulator: str = "mjwarp",
    ) -> None:
        """Initialize telemetry buffer and output Parquet file path.

        Args:
            raw_log_dir: Output directory for raw `.parquet` telemetry files.
            algo: Algorithm identifier string.
            task: Task identifier string.
            seed: Integer RNG seed.
            simulator: Physics backend identifier ("mjwarp" or "isaac_lab").
        """
        self.raw_log_dir = Path(raw_log_dir)
        self.raw_log_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.raw_log_dir / f"train_{algo}_{task}_seed{seed}.parquet"
        self.algo = str(algo)
        self.task = str(task)
        self.seed = int(seed)
        self.simulator = str(simulator)
        self._rows: list[dict[str, Any]] = []

    def log_iteration(
        self,
        iteration: int,
        env_steps: int,
        wall_time_sec: float,
        num_gpus: int,
        ms_per_iter: float,
        train_success_rate: float,
        train_landing_err_cm: float,
        wm_loss_1step: float = float("nan"),
        wm_loss_8step: float = float("nan"),
        grad_norm_pre_clip: float = float("nan"),
        flush: bool = True,
    ) -> None:
        """Record a training telemetry row and optionally flush to Parquet on disk.

        Args:
            iteration: Training update index.
            env_steps: Cumulative environment steps executed.
            wall_time_sec: Elapsed training wall-clock time in seconds.
            num_gpus: Number of active GPUs used by this run.
            ms_per_iter: Median iteration wall-clock latency in milliseconds.
            train_success_rate: Rolling binary success rate in [0.0, 1.0].
            train_landing_err_cm: Rolling mean Euclidean crossing error in centimeters.
            wm_loss_1step: One-step world-model MSE (NaN for model-free methods).
            wm_loss_8step: Eight-step autoregressive world-model MSE.
            grad_norm_pre_clip: Median action cotangent norm prior to clipping.
            flush: Whether to atomically rewrite the Parquet file immediately.
        """
        gpu_hours = float(wall_time_sec) * float(max(num_gpus, 1)) / 3600.0
        self._rows.append(
            {
                "algo": self.algo,
                "task": self.task,
                "simulator": self.simulator,
                "seed": np.int32(self.seed),
                "iteration": np.int32(iteration),
                "env_steps": np.int64(env_steps),
                "wall_time_sec": float(wall_time_sec),
                "gpu_hours": float(gpu_hours),
                "ms_per_iter": np.float32(ms_per_iter),
                "train_success_rate": np.float32(train_success_rate),
                "train_landing_err_cm": np.float32(train_landing_err_cm),
                "wm_loss_1step": np.float32(wm_loss_1step),
                "wm_loss_8step": np.float32(wm_loss_8step),
                "grad_norm_pre_clip": np.float32(grad_norm_pre_clip),
            }
        )
        if flush:
            self.flush()

    def flush(self) -> Path:
        """Write accumulated telemetry rows to the canonical Parquet schema.

        Returns:
            Path to the written Parquet file.
        """
        table = pa.Table.from_pylist(self._rows, schema=TRAIN_SCHEMA)
        tmp_path = self.file_path.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp_path, compression="snappy")
        tmp_path.replace(self.file_path)
        return self.file_path


class EvaluationParquetWriter:
    """Episode-level evaluation Parquet writer supporting nominal and OOD conditions."""

    def __init__(self, out_path: str | Path) -> None:
        """Initialize an episode evaluation buffer targeting `out_path`.

        Args:
            out_path: Target `.parquet` file path.
        """
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._rows: list[dict[str, Any]] = []

    def add_episodes(
        self,
        algo: str,
        task: str,
        seed: int,
        condition: str,
        episode_ids: np.ndarray,
        obj_mass_kg: np.ndarray,
        obj_drag_coeff: np.ndarray,
        target_xyz: np.ndarray,
        crossing_xyz: np.ndarray,
        landing_error_cm: np.ndarray,
        pitch_err_deg: np.ndarray,
        release_speed_ms: np.ndarray,
        peak_torque_ratio: np.ndarray,
        inference_latency_ms: np.ndarray,
        success: np.ndarray,
    ) -> None:
        """Append a batch of evaluated episode records.

        Args:
            algo: Algorithm identifier string.
            task: Task identifier string.
            seed: Integer RNG seed.
            condition: Evaluation regime label.
            episode_ids: Trial indices, shape (M,).
            obj_mass_kg: Ground-truth projectile masses in kg, shape (M,).
            obj_drag_coeff: Ground-truth drag coefficients, shape (M,).
            target_xyz: Target Cartesian coordinates in meters, shape (M, 3).
            crossing_xyz: Crossing/rest Cartesian coordinates in meters, shape (M, 3).
            landing_error_cm: Euclidean landing errors in cm, shape (M,).
            pitch_err_deg: Planar tilt errors at crossing in degrees, shape (M,).
            release_speed_ms: Linear release speeds in m/s, shape (M,).
            peak_torque_ratio: Peak normalized joint torque ratios, shape (M,).
            inference_latency_ms: Per-step policy forward latencies in ms, shape (M,).
            success: Binary task success flags, shape (M,).
        """
        count = int(len(episode_ids))
        for i in range(count):
            t_xyz = [float(x) for x in np.asarray(target_xyz[i], dtype=np.float32).tolist()]
            c_xyz = [float(x) for x in np.asarray(crossing_xyz[i], dtype=np.float32).tolist()]
            self._rows.append(
                {
                    "algo": str(algo),
                    "task": str(task),
                    "seed": np.int32(seed),
                    "condition": str(condition),
                    "episode_id": np.int32(episode_ids[i]),
                    "obj_mass_kg": np.float32(obj_mass_kg[i]),
                    "obj_drag_coeff": np.float32(obj_drag_coeff[i]),
                    "target_xyz": t_xyz,
                    "crossing_xyz": c_xyz,
                    "landing_error_cm": np.float32(landing_error_cm[i]),
                    "pitch_err_deg": np.float32(pitch_err_deg[i]),
                    "release_speed_ms": np.float32(release_speed_ms[i]),
                    "peak_torque_ratio": np.float32(peak_torque_ratio[i]),
                    "inference_latency_ms": np.float32(inference_latency_ms[i]),
                    "success": bool(success[i]),
                }
            )

    def write(self) -> Path:
        """Serialize all accumulated evaluation episodes to Parquet.

        Returns:
            Path to the written Parquet file.
        """
        table = pa.Table.from_pylist(self._rows, schema=EVAL_SCHEMA)
        pq.write_table(table, self.out_path, compression="snappy")
        return self.out_path


def save_trajectory_archive(
    out_path: str | Path,
    q_traj: np.ndarray,
    dq_traj: np.ndarray,
    tau_traj: np.ndarray,
    obj_pos_true: np.ndarray,
    obj_pos_imagined: np.ndarray,
    grad_sensitivity: np.ndarray,
    target_xyz: np.ndarray | None = None,
) -> Path:
    """Write dense 20-episode trajectory rollout archive in compressed NPZ format.

    Args:
        out_path: Target `.npz` file path.
        q_traj: Arm joint angles in radians, shape (E, T, 7).
        dq_traj: Arm joint velocities in rad/s, shape (E, T, 7).
        tau_traj: Executed joint torques in N*m, shape (E, T, 7).
        obj_pos_true: Ground-truth object 3D positions in meters, shape (E, T, 3).
        obj_pos_imagined: Open-loop world-model predicted positions in m, shape (E, H, 3).
        grad_sensitivity: Action gradient norms across swing steps, shape (E, H, 7).
        target_xyz: Optional target 3D centers in meters, shape (E, 3).

    Returns:
        Path to the saved `.npz` archive.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "q_traj": np.asarray(q_traj, dtype=np.float32),
        "dq_traj": np.asarray(dq_traj, dtype=np.float32),
        "tau_traj": np.asarray(tau_traj, dtype=np.float32),
        "obj_pos_true": np.asarray(obj_pos_true, dtype=np.float32),
        "obj_pos_imagined": np.asarray(obj_pos_imagined, dtype=np.float32),
        "grad_sensitivity": np.asarray(grad_sensitivity, dtype=np.float32),
    }
    if target_xyz is not None:
        payload["target_xyz"] = np.asarray(target_xyz, dtype=np.float32)
    np.savez_compressed(path, **payload)
    return path
