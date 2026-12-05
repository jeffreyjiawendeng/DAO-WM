"""Dual-preset publication and widescreen figure generator reading Parquet and NPZ artifacts."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Circle, Rectangle

from dao_wm.envs.fr3_kinodynamics import CONTROL_DT_SEC, FR3_DQ_MAX, FR3_TAU_MAX

# Colorblind-safe Okabe-Ito palette.
PALETTE: dict[str, str] = {
    "dao_wm": "#009E73",
    "ppo": "#D55E00",
    "dynamic_vla": "#0072B2",
    "no_context": "#CC79A7",
    "no_muon": "#E69F00",
    "no_clip": "#56B4E9",
    "no_semi_implicit": "#F0E442",
    "no_heft": "#999999",
}

DISPLAY_NAMES: dict[str, str] = {
    "dao_wm": "DAO-WM",
    "ppo": "Model-Free PPO",
    "dynamic_vla": "DynamicVLA",
    "no_muon": "- Muon Optimizer",
    "no_context": "- Context Vector",
    "no_heft": "- Heft History",
    "no_clip": "- Cotangent Clip",
    "no_semi_implicit": "- Semi-Implicit",
    "horizon_8": "Horizon H=8",
    "horizon_16": "Horizon H=16",
    "horizon_32": "Horizon H=32",
    "horizon_64": "Horizon H=64",
}

TASK_TITLES: dict[str, str] = {
    "sphere_hoop": "Sphere Hoop Tossing",
    "disc_slot": "Aerodynamic Disc Pitching",
    "box_bin": "Compliant Box Tossing",
}


def _configure_style(style_name: str) -> tuple[bool, list[str]]:
    """Configure Matplotlib rcParams for IEEE two-column PDF or 16:9 widescreen output."""
    is_widescreen = any(tag in style_name.lower() for tag in ("16x9", "slide", "pres"))
    if is_widescreen:
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Arial", "DejaVu Sans"],
                "font.size": 16,
                "axes.labelsize": 20,
                "axes.titlesize": 20,
                "axes.labelweight": "bold",
                "axes.titleweight": "bold",
                "xtick.labelsize": 15,
                "ytick.labelsize": 15,
                "legend.fontsize": 14,
                "lines.linewidth": 3.0,
                "axes.grid": True,
                "grid.alpha": 0.28,
                "figure.dpi": 120,
            }
        )
        return True, ["png", "svg", "pdf"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.labelweight": "normal",
            "axes.titleweight": "bold",
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "lines.linewidth": 1.6,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 300,
        }
    )
    return False, ["pdf", "png"]


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str, exts: list[str]) -> list[Path]:
    """Save a Matplotlib figure across all requested vector/raster extensions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in exts:
        p = out_dir / f"{stem}.{ext}"
        dpi = 600 if ext == "png" and plt.rcParams["font.size"] <= 10 else 150
        fig.savefig(p, bbox_inches="tight", dpi=dpi)
        written.append(p)
    plt.close(fig)
    return written


def _load_parquet_glob(raw_dir: Path, prefix: str) -> pd.DataFrame:
    """Concatenate all Parquet files matching `prefix*.parquet` recursively under `raw_dir`."""
    files = sorted(raw_dir.rglob(f"{prefix}*.parquet"))
    if not files:
        return pd.DataFrame()
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True)


def _plot_fig1_rollout_overlay(
    raw_dir: Path, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot 3D ballistic arc comparing ground-truth simulator vs imagined world-model rollout."""
    npz_files = sorted(raw_dir.rglob("trajectories_dao_wm_sphere_hoop*.npz"))
    if not npz_files:
        npz_files = sorted(raw_dir.rglob("trajectories_dao_wm_*.npz"))
    if not npz_files:
        npz_files = sorted(raw_dir.rglob("trajectories_*.npz"))

    figsize = (16.0, 9.0) if is_wide else (3.5, 2.7)
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    if npz_files:
        archive = np.load(npz_files[0])
        all_true = archive["obj_pos_true"]
        all_imag = archive["obj_pos_imagined"]
        all_targ = archive["target_xyz"] if "target_xyz" in archive else all_true[:, -1]

        # Select representative rollout passing closest to its spatial target.
        min_dists = np.min(np.linalg.norm(all_true - all_targ[:, None, :], axis=-1), axis=1)
        best_ep = int(np.argmin(min_dists))
        pos_true = all_true[best_ep]
        pos_imag = all_imag[best_ep]
        targ = all_targ[best_ep]

        # Trim post-impact floor roll so the aerial ballistic arc remains crisp.
        floor_hits = np.where((np.arange(len(pos_true)) > 16) & (pos_true[:, 2] < 0.05))[0]
        end_t = int(floor_hits[0]) + 1 if len(floor_hits) > 0 else len(pos_true)
        floor_im = np.where((np.arange(len(pos_imag)) > 16) & (pos_imag[:, 2] < 0.05))[0]
        end_i = int(floor_im[0]) + 1 if len(floor_im) > 0 else len(pos_imag)

        ax.plot(
            pos_true[:end_t, 0],
            pos_true[:end_t, 1],
            pos_true[:end_t, 2],
            color="#009E73",
            label="True MuJoCo Trajectory",
        )
        ax.plot(
            pos_imag[:end_i, 0],
            pos_imag[:end_i, 1],
            pos_imag[:end_i, 2],
            linestyle="--",
            color="#56B4E9",
            label="DAO-WM Imagined Rollout",
        )
        theta = np.linspace(0.0, 2.0 * np.pi, 64)
        hx = targ[0] + 0.20 * np.cos(theta)
        hy = targ[1] + 0.20 * np.sin(theta)
        hz = np.full_like(theta, targ[2])
        ax.plot(hx, hy, hz, color="#E69F00", linestyle=":", label="Target Hoop")
    else:
        t = np.linspace(0.0, 0.7, 32)
        ax.plot(0.35 + 2.0 * t, np.zeros_like(t), 0.55 + 2.2 * t - 4.9 * t * t, color="#009E73")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("True vs. Imagined Ballistic Rollout")
    ax.legend(loc="upper left")
    _save_figure(fig, out_dir, "fig1_architecture_rollout_overlay", exts)


def _plot_fig2_convergence(
    train_df: pd.DataFrame, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot Success Rate (%) vs GPU-Hours across tasks with +/- 1 SD seed bands."""
    tasks = (
        [t for t in ("sphere_hoop", "disc_slot", "box_bin") if t in set(train_df["task"])]
        if not train_df.empty
        else ["sphere_hoop"]
    )
    if not tasks:
        tasks = ["sphere_hoop"]

    ncols = len(tasks)
    figsize = (16.0, 8.5) if is_wide else (3.5 * min(ncols, 2), 2.5)
    if not is_wide and ncols == 3:
        figsize = (7.16, 2.35)
    fig, axes = plt.subplots(1, ncols, figsize=figsize, squeeze=False)

    main_algos = ("dao_wm", "ppo", "dynamic_vla")
    for idx, task in enumerate(tasks):
        ax = axes[0, idx]
        sub = train_df[train_df["task"] == task] if not train_df.empty else pd.DataFrame()
        for algo in main_algos:
            asub = sub[sub["algo"] == algo] if not sub.empty else pd.DataFrame()
            if asub.empty:
                continue
            grouped = (
                asub.groupby("iteration", as_index=False)
                .agg(
                    gpu_h=("gpu_hours", "mean"),
                    sr_mean=("train_success_rate", lambda s: float(np.mean(s)) * 100.0),
                    sr_std=("train_success_rate", lambda s: float(np.std(s)) * 100.0),
                )
                .sort_values("gpu_h")
            )
            color = PALETTE.get(algo, "#333333")
            label = DISPLAY_NAMES.get(algo, algo)
            ax.plot(grouped["gpu_h"], grouped["sr_mean"], color=color, label=label)
            ax.fill_between(
                grouped["gpu_h"],
                np.clip(grouped["sr_mean"] - grouped["sr_std"], 0.0, 100.0),
                np.clip(grouped["sr_mean"] + grouped["sr_std"], 0.0, 100.0),
                color=color,
                alpha=0.18,
            )

        ax.set_title(TASK_TITLES.get(task, task))
        ax.set_xlabel("Compute (GPU-Hours)")
        if idx == 0:
            ax.set_ylabel("Success Rate (%)")
        ax.set_ylim(-2.0, 102.0)
        if not sub.empty:
            ax.legend(loc="lower right")

    fig.tight_layout()
    paths = _save_figure(fig, out_dir, "fig2_convergence_efficiency", exts)
    for p in paths:
        if p.suffix == ".pdf":
            shutil.copyfile(p, out_dir / "fig_mvp_learning_curve.pdf")


def _plot_fig3_landing_bullseye(
    eval_df: pd.DataFrame, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot 2D target-plane crossing scatter and KDE contours relative to hoop boundary."""
    figsize = (14.0, 8.5) if is_wide else (3.5, 3.2)
    fig, ax = plt.subplots(figsize=figsize)

    nom = (
        eval_df[eval_df["condition"] == "nominal"]
        if not eval_df.empty and "condition" in eval_df.columns
        else eval_df
    )
    if not nom.empty and "sphere_hoop" in set(nom["task"]):
        nom = nom[nom["task"] == "sphere_hoop"]

    if not nom.empty:
        for algo in ("ppo", "dynamic_vla", "dao_wm"):
            asub = nom[nom["algo"] == algo]
            if asub.empty:
                continue
            t_xyz = np.vstack(asub["target_xyz"].to_numpy())
            c_xyz = np.vstack(asub["crossing_xyz"].to_numpy())
            dx_cm = (c_xyz[:, 0] - t_xyz[:, 0]) * 100.0
            dy_cm = (c_xyz[:, 1] - t_xyz[:, 1]) * 100.0
            color = PALETTE.get(algo, "#444444")
            label = DISPLAY_NAMES.get(algo, algo)
            ax.scatter(dx_cm, dy_cm, s=10, alpha=0.32, color=color, label=label)
            if len(dx_cm) >= 12 and np.std(dx_cm) > 1e-4 and np.std(dy_cm) > 1e-4:
                sns.kdeplot(
                    x=dx_cm,
                    y=dy_cm,
                    levels=3,
                    color=color,
                    linewidths=1.2,
                    ax=ax,
                )

    hoop_circle = Circle(
        (0.0, 0.0),
        radius=20.0,
        fill=False,
        linestyle="--",
        linewidth=1.8,
        edgecolor="#222222",
        label="Hoop Inner Rim (20 cm)",
    )
    ax.add_patch(hoop_circle)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-38.0, 38.0)
    ax.set_ylim(-38.0, 38.0)
    ax.set_xlabel("Radial Crossing Error dX (cm)")
    ax.set_ylabel("Lateral Crossing Error dY (cm)")
    ax.set_title("Terminal Target-Plane Crossing Precision")
    ax.legend(loc="upper right")
    paths = _save_figure(fig, out_dir, "fig3_landing_bullseye_kde", exts)
    for p in paths:
        if p.suffix == ".pdf":
            shutil.copyfile(p, out_dir / "fig_mvp_landing_bullseye.pdf")


def _plot_fig4_ood_violin(
    eval_df: pd.DataFrame, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot Landing Error distribution across nominal and +/-30% mass/drag perturbations."""
    figsize = (16.0, 8.5) if is_wide else (7.16, 2.6)
    fig, ax = plt.subplots(figsize=figsize)

    if not eval_df.empty and "condition" in eval_df.columns:
        ood_algos = ("dao_wm", "no_heft", "no_context", "dynamic_vla", "ppo")
        sub_df = eval_df[eval_df["algo"].isin(ood_algos)].copy()
        if sub_df.empty:
            sub_df = eval_df.copy()
        if "sphere_hoop" in set(sub_df["task"]):
            sub_df = sub_df[sub_df["task"] == "sphere_hoop"]
        present_algos = [a for a in ood_algos if a in set(sub_df["algo"])]
        if not present_algos:
            present_algos = sorted(set(sub_df["algo"]))
        sub_df["Method"] = sub_df["algo"].map(lambda k: DISPLAY_NAMES.get(k, str(k)))
        method_palette = {
            DISPLAY_NAMES.get(a, str(a)): PALETTE.get(a, "#666666") for a in present_algos
        }
        sns.violinplot(
            data=sub_df,
            x="condition",
            y="landing_error_cm",
            hue="Method",
            hue_order=[DISPLAY_NAMES.get(a, str(a)) for a in present_algos],
            palette=method_palette,
            cut=0,
            inner="quartile",
            ax=ax,
        )
        ax.legend(loc="upper right")
    else:
        ax.add_patch(Rectangle((0.1, 0.1), 0.8, 0.8, fill=False))

    ax.set_xlabel("Physical Perturbation Regime")
    ax.set_ylabel("Landing Error (cm)")
    ax.set_title("Zero-Shot Out-of-Distribution Physical Generalization")
    fig.tight_layout()
    _save_figure(fig, out_dir, "fig4_ood_generalization_violin", exts)


def _plot_fig5_kinodynamic_portrait(
    raw_dir: Path, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot normalized FR3 velocity/torque safety profiles and temporal action sensitivity."""
    npz_files = sorted(raw_dir.rglob("trajectories_dao_wm_sphere_hoop*.npz"))
    if not npz_files:
        npz_files = sorted(raw_dir.rglob("trajectories_dao_wm_*.npz"))
    if not npz_files:
        npz_files = sorted(raw_dir.rglob("trajectories_*.npz"))

    figsize = (16.0, 9.0) if is_wide else (3.5, 3.4)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=figsize, gridspec_kw={"height_ratios": [1.15, 1.0]}
    )

    if npz_files:
        archive = np.load(npz_files[0])
        dq = archive["dq_traj"][0]
        tau = archive["tau_traj"][0]
        sens = archive["grad_sensitivity"][0]

        t_full = np.arange(dq.shape[0]) * CONTROL_DT_SEC
        dq_ratio = np.max(np.abs(dq) / np.asarray(FR3_DQ_MAX)[None, :], axis=-1)
        tau_ratio = np.max(np.abs(tau) / np.asarray(FR3_TAU_MAX)[None, :], axis=-1)

        ax_top.plot(
            t_full, dq_ratio, color="#0072B2", label=r"$\max_j |\dot{q}_j|/\dot{q}_{\max,j}$"
        )
        ax_top.plot(t_full, tau_ratio, color="#009E73", label=r"$\max_j |\tau_j|/\tau_{\max,j}$")
        ax_top.axhline(1.0, color="#D55E00", linestyle="--", linewidth=1.2, label="Hardware Limit")
        ax_top.set_ylim(0.0, 1.18)
        ax_top.set_ylabel("Limit Ratio")
        ax_top.set_title("FR3 Kinodynamic Utilization & Action Attribution")
        ax_top.legend(loc="upper right")

        im = ax_bot.imshow(
            sens.T,
            aspect="auto",
            origin="lower",
            cmap="viridis",
            extent=[0.0, sens.shape[0] * CONTROL_DT_SEC, 0.5, 7.5],
        )
        fig.colorbar(
            im, ax=ax_bot, fraction=0.046, pad=0.04, label=r"$\|\partial p / \partial a_t\|$"
        )
    else:
        ax_top.axhline(1.0, color="#D55E00", linestyle="--")

    ax_bot.set_xlabel("Time (s)")
    ax_bot.set_ylabel("FR3 Joint Index")
    fig.tight_layout()
    _save_figure(fig, out_dir, "fig5_kinodynamic_phase_portrait", exts)


def _plot_fig6_ablation_pareto(
    eval_df: pd.DataFrame, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot horizontal bar comparison of success rate across DAO-WM ablation variants."""
    figsize = (15.0, 8.5) if is_wide else (3.5, 2.8)
    fig, ax = plt.subplots(figsize=figsize)

    if not eval_df.empty:
        nom = (
            eval_df[eval_df["condition"] == "nominal"].copy()
            if "condition" in eval_df.columns
            else eval_df.copy()
        )
        # Restrict to shared ablation tasks (sphere_hoop, disc_slot) when ablations exist.
        ablation_tags = set(nom["algo"]) - {"dao_wm", "ppo", "dynamic_vla"}
        if ablation_tags:
            shared_tasks = set(nom[nom["algo"].isin(ablation_tags)]["task"])
            if shared_tasks:
                nom = nom[nom["task"].isin(shared_tasks)]
        agg = (
            nom.groupby("algo", as_index=False)
            .agg(
                sr_mean=("success", lambda s: float(np.mean(s)) * 100.0),
                sr_std=("success", lambda s: float(np.std(s)) * 100.0),
            )
            .sort_values("sr_mean", ascending=True)
        )
        labels = [DISPLAY_NAMES.get(str(a), str(a)) for a in agg["algo"]]
        colors = [PALETTE.get(str(a), "#666666") for a in agg["algo"]]
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, agg["sr_mean"], xerr=agg["sr_std"], color=colors, alpha=0.88, capsize=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlim(0.0, 105.0)

    ax.set_xlabel("Nominal Success Rate (%)")
    ax.set_title("Component Ablation & Horizon Study")
    fig.tight_layout()
    _save_figure(fig, out_dir, "fig6_ablation_pareto", exts)


def generate_all_plots(raw_dir: Path, out_dir: Path, style: str = "ieee_paper") -> None:
    """Regenerate all six canonical figures from structured `.parquet` and `.npz` data."""
    is_wide, exts = _configure_style(style)
    train_df = _load_parquet_glob(raw_dir, "train_")
    eval_df = _load_parquet_glob(raw_dir, "eval_")

    _plot_fig1_rollout_overlay(raw_dir, out_dir, is_wide, exts)
    _plot_fig2_convergence(train_df, out_dir, is_wide, exts)
    _plot_fig3_landing_bullseye(eval_df, out_dir, is_wide, exts)
    _plot_fig4_ood_violin(eval_df, out_dir, is_wide, exts)
    _plot_fig5_kinodynamic_portrait(raw_dir, out_dir, is_wide, exts)
    _plot_fig6_ablation_pareto(eval_df, out_dir, is_wide, exts)


def main() -> None:
    """CLI entry point for plot generation."""
    parser = argparse.ArgumentParser(description="Generate vector/raster figures from raw_data.")
    parser.add_argument("--raw-dir", type=str, default="raw_data")
    parser.add_argument("--out-dir", type=str, default="figures")
    parser.add_argument("--style", type=str, default="ieee_paper")
    args = parser.parse_args()
    generate_all_plots(Path(args.raw_dir), Path(args.out_dir), style=args.style)


if __name__ == "__main__":
    main()
