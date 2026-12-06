"""End-to-end verification of Parquet/NPZ schemas, plot generation, and LaTeX tables."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from dao_wm.utils.logger import (
    EvaluationParquetWriter,
    TrainingTelemetryLogger,
    save_trajectory_archive,
)


def test_mock_raw_data_plot_and_table_regeneration(tmp_path: Path) -> None:
    """Generate canonical Parquet and NPZ artifacts and verify plots and LaTeX tables."""
    raw_dir = tmp_path / "raw_data"
    fig_ieee_dir = tmp_path / "figures_ieee"
    fig_wide_dir = tmp_path / "figures_wide"
    tab_dir = tmp_path / "tables"

    rng = np.random.default_rng(42)
    for algo, base_sr, base_err in (("dao_wm", 0.92, 2.7), ("ppo", 0.38, 19.4)):
        for seed in (42, 1024):
            tlog = TrainingTelemetryLogger(raw_dir, algo=algo, task="sphere_hoop", seed=seed)
            for it in (1, 25, 50):
                frac = it / 50.0
                tlog.log_iteration(
                    iteration=it,
                    env_steps=it * 4096,
                    wall_time_sec=it * 12.0,
                    num_gpus=1,
                    ms_per_iter=95.0 if algo == "dao_wm" else 140.0,
                    train_success_rate=float(base_sr * frac),
                    train_landing_err_cm=float(30.0 - (30.0 - base_err) * frac),
                    wm_loss_1step=0.004 if algo == "dao_wm" else float("nan"),
                    wm_loss_8step=0.018 if algo == "dao_wm" else float("nan"),
                    grad_norm_pre_clip=1.2,
                    flush=(it == 50),
                )

            ewriter = EvaluationParquetWriter(
                raw_dir / f"eval_{algo}_sphere_hoop_seed{seed}.parquet"
            )
            for cond in ("nominal", "mass_plus_30"):
                m = 24
                targ = rng.uniform([1.3, -0.3, 0.4], [2.0, 0.3, 0.7], size=(m, 3)).astype(
                    np.float32
                )
                noise_m = (base_err / 100.0) * rng.normal(size=(m, 3)).astype(np.float32)
                cross = targ + noise_m
                err_cm = np.linalg.norm(cross - targ, axis=-1) * 100.0
                succ = err_cm < 16.5
                ewriter.add_episodes(
                    algo=algo,
                    task="sphere_hoop",
                    seed=seed,
                    condition=cond,
                    episode_ids=np.arange(m, dtype=np.int32),
                    obj_mass_kg=np.full(m, 0.15, dtype=np.float32),
                    obj_drag_coeff=np.full(m, 0.47, dtype=np.float32),
                    target_xyz=targ,
                    crossing_xyz=cross,
                    landing_error_cm=err_cm.astype(np.float32),
                    pitch_err_deg=np.abs(rng.normal(2.0, 1.0, size=m)).astype(np.float32),
                    release_speed_ms=np.full(m, 3.8, dtype=np.float32),
                    peak_torque_ratio=np.full(m, 0.82, dtype=np.float32),
                    inference_latency_ms=np.full(m, 0.45, dtype=np.float32),
                    success=succ,
                )
            ewriter.write()

    t_steps = np.linspace(0.0, 0.6, 60, dtype=np.float32)
    arc = np.stack(
        [0.35 + 2.2 * t_steps, np.zeros_like(t_steps), 0.50 + 2.0 * t_steps - 4.9 * t_steps**2],
        axis=-1,
    )
    save_trajectory_archive(
        out_path=raw_dir / "trajectories_dao_wm_sphere_hoop.npz",
        q_traj=rng.normal(0.0, 0.4, size=(20, 60, 7)),
        dq_traj=rng.uniform(-1.5, 1.5, size=(20, 60, 7)),
        tau_traj=rng.uniform(-20.0, 20.0, size=(20, 60, 7)),
        obj_pos_true=np.broadcast_to(arc[None, :, :], (20, 60, 3)).copy(),
        obj_pos_imagined=np.broadcast_to(arc[None, :32, :], (20, 32, 3)).copy(),
        grad_sensitivity=np.abs(rng.normal(0.5, 0.2, size=(20, 32, 7))),
        target_xyz=np.broadcast_to(arc[-1][None, :], (20, 3)).copy(),
    )

    repo_root = Path(__file__).resolve().parents[1]
    py = sys.executable

    subprocess.run(
        [
            py,
            str(repo_root / "scripts" / "generate_plots.py"),
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(fig_ieee_dir),
            "--style",
            "ieee_paper",
        ],
        check=True,
    )
    # Verify widescreen 16x9 CLI style preset.
    subprocess.run(
        [
            py,
            str(repo_root / "scripts" / "generate_plots.py"),
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(fig_wide_dir),
            "--style",
            "slide_16x9",
        ],
        check=True,
    )
    subprocess.run(
        [
            py,
            str(repo_root / "scripts" / "generate_tables.py"),
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(tab_dir),
        ],
        check=True,
    )

    expected_stems = (
        "fig1_architecture_rollout_overlay",
        "fig2_convergence_efficiency",
        "fig3_landing_bullseye_kde",
        "fig4_ood_generalization_violin",
        "fig5_kinodynamic_phase_portrait",
        "fig6_ablation_pareto",
    )
    for stem in expected_stems:
        pdf_file = fig_ieee_dir / f"{stem}.pdf"
        png_file = fig_wide_dir / f"{stem}.png"
        assert pdf_file.exists() and pdf_file.stat().st_size > 500
        assert png_file.exists() and png_file.stat().st_size > 500

    for tex_name in (
        "tab1_main_benchmark.tex",
        "tab2_ood_perturbation.tex",
        "tab3_ablations_and_timing.tex",
        "tab4_comprehensive_eval.tex",
        "tab5_accuracy_matrix.tex",
    ):
        tex_file = tab_dir / tex_name
        assert tex_file.exists() and tex_file.stat().st_size > 100
        content = tex_file.read_text(encoding="utf-8")
        assert "\\toprule" in content and "\\bottomrule" in content


def test_cli_train_and_evaluate_smoke_cpu(tmp_path: Path) -> None:
    """Run 2-iteration CPU smoke check of scripts/train.py followed by scripts/evaluate.py."""
    repo_root = Path(__file__).resolve().parents[1]
    py = sys.executable
    ckpt_dir = tmp_path / "ckpt_dao"
    raw_dir = tmp_path / "raw"
    eval_out = raw_dir / "eval_dao_wm_sphere_hoop_seed42.parquet"

    subprocess.run(
        [
            py,
            str(repo_root / "scripts" / "train.py"),
            "algo=dao_wm",
            "env=sphere_hoop",
            "cluster.device=cpu",
            "cluster.num_envs=4",
            "cluster.replay_capacity_steps=32",
            "algo.world_model.hidden_dim=64",
            "algo.world_model.num_blocks=2",
            "algo.world_model.batch_size=8",
            "algo.world_model.batches_per_iter=1",
            "algo.policy.actor_dims=[64,64]",
            "algo.policy.critic_dims=[64,32]",
            "algo.policy.imagination_horizon=6",
            "algo.policy.imagination_batch_size=8",
            "max_iterations=2",
            f"output_dir={ckpt_dir.as_posix()}",
            f"raw_log_dir={raw_dir.as_posix()}",
        ],
        cwd=str(repo_root),
        check=True,
    )
    assert (ckpt_dir / "actor_ema.safetensors").exists()
    assert (raw_dir / "train_dao_wm_sphere_hoop_seed42.parquet").exists()

    subprocess.run(
        [
            py,
            str(repo_root / "scripts" / "evaluate.py"),
            f"checkpoint_dir={ckpt_dir.as_posix()}",
            "eval_episodes=4",
            "batch_envs=4",
            "device=cpu",
            "perturbation_suite=false",
            f"raw_out={eval_out.as_posix()}",
        ],
        cwd=str(repo_root),
        check=True,
    )
    assert eval_out.exists() and eval_out.stat().st_size > 200
    assert (raw_dir / "trajectories_dao_wm_sphere_hoop.npz").exists()
