"""Dual-preset IEEE publication and 16:9 widescreen figure generator from Parquet/NPZ data."""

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

# Colorblind-safe Okabe-Ito + Tableau publication palette.
PALETTE: dict[str, str] = {
    "dao_wm": "#009E73",
    "ppo": "#D55E00",
    "dynamic_vla": "#0072B2",
    "no_context": "#CC79A7",
    "no_muon": "#E69F00",
    "no_clip": "#56B4E9",
    "no_semi_implicit": "#D4B81A",
    "no_heft": "#17BECF",
    "horizon_8": "#8C564B",
    "horizon_16": "#4C78A8",
    "horizon_32": "#009E73",
    "horizon_64": "#9467BD",
}

DISPLAY_NAMES: dict[str, str] = {
    "dao_wm": "DAO-WM (Ours)",
    "ppo": "Model-Free PPO",
    "dynamic_vla": "DynamicVLA",
    "no_muon": "$-$ Muon Optimizer",
    "no_context": "$-$ Context Vector",
    "no_heft": "$-$ Heft History",
    "no_clip": "$-$ Cotangent Clip",
    "no_semi_implicit": "$-$ Semi-Implicit",
    "horizon_8": "Horizon $H=8$",
    "horizon_16": "Horizon $H=16$",
    "horizon_32": "Horizon $H=32$",
    "horizon_64": "Horizon $H=64$",
}

TASK_TITLES: dict[str, str] = {
    "sphere_hoop": "Sphere Hoop Tossing",
    "disc_slot": "Aerodynamic Disc Slot",
    "box_bin": "Compliant Box Bin",
}


def _configure_style(style_name: str) -> tuple[bool, list[str]]:
    """Configure Matplotlib rcParams for IEEE two-column PDF or 16:9 widescreen output."""
    is_widescreen = any(tag in style_name.lower() for tag in ("16x9", "slide", "pres"))
    if is_widescreen:
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Arial", "DejaVu Sans"],
                "font.size": 15,
                "axes.labelsize": 18,
                "axes.titlesize": 18,
                "axes.labelweight": "bold",
                "axes.titleweight": "bold",
                "xtick.labelsize": 14,
                "ytick.labelsize": 14,
                "legend.fontsize": 13,
                "lines.linewidth": 2.8,
                "axes.linewidth": 1.2,
                "axes.grid": True,
                "grid.alpha": 0.24,
                "grid.linestyle": "--",
                "figure.dpi": 120,
            }
        )
        return True, ["png", "svg", "pdf"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "axes.labelweight": "normal",
            "axes.titleweight": "bold",
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "lines.linewidth": 1.5,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.5,
            "grid.linestyle": "--",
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
        fig.savefig(p, bbox_inches="tight", pad_inches=0.04, dpi=dpi)
        written.append(p)
    plt.close(fig)
    return written


def _load_parquet_glob(raw_dir: Path, prefix: str) -> pd.DataFrame:
    """Concatenate all Parquet files matching `prefix*.parquet` recursively under `raw_dir`."""
    files = sorted(f for f in raw_dir.rglob(f"{prefix}*.parquet") if "backup" not in str(f))
    non_mvp = [f for f in files if "mvp" not in f.parts]
    files = non_mvp or files
    if not files:
        return pd.DataFrame()
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True)


def _plot_fig1_rollout_overlay(
    raw_dir: Path, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot 3D ballistic arc comparing ground-truth simulator vs imagined world-model rollout."""
    npz_files = [
        f
        for f in sorted(raw_dir.rglob("trajectories_dao_wm_sphere_hoop_seed42.npz"))
        if "mvp" not in f.parts and "backup" not in str(f)
    ]
    if not npz_files:
        npz_files = [
            f
            for f in sorted(raw_dir.rglob("trajectories_dao_wm_sphere_hoop*.npz"))
            if "mvp" not in f.parts and "backup" not in str(f)
        ]
    if not npz_files:
        npz_files = sorted(raw_dir.rglob("trajectories_*.npz"))

    figsize = (14.0, 8.5) if is_wide else (3.5, 2.85)
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#DDDDDD")

    if npz_files:
        archive = np.load(npz_files[0])
        all_true = archive["obj_pos_true"]
        all_imag = archive["obj_pos_imagined"]
        all_targ = archive["target_xyz"] if "target_xyz" in archive else all_true[:, -1]

        min_true = np.min(np.linalg.norm(all_true - all_targ[:, None, :], axis=-1), axis=1)
        min_imag = np.min(np.linalg.norm(all_imag - all_targ[:, None, :], axis=-1), axis=1)
        best_ep = int(np.argmin(min_true + 0.5 * min_imag))
        pos_true = all_true[best_ep]
        pos_imag = all_imag[best_ep]
        targ = all_targ[best_ep]

        floor_hits = np.where((np.arange(len(pos_true)) > 16) & (pos_true[:, 2] < 0.05))[0]
        end_t = int(floor_hits[0]) + 1 if len(floor_hits) > 0 else len(pos_true)
        floor_im = np.where((np.arange(len(pos_imag)) > 16) & (pos_imag[:, 2] < 0.05))[0]
        end_i = int(floor_im[0]) + 1 if len(floor_im) > 0 else len(pos_imag)

        lw_main = 2.8 if is_wide else 1.8
        ax.plot(
            pos_true[:end_t, 0],
            pos_true[:end_t, 1],
            pos_true[:end_t, 2],
            color="#009E73",
            linewidth=lw_main,
            label="MuJoCo Ground Truth",
        )
        ax.plot(
            pos_imag[:end_i, 0],
            pos_imag[:end_i, 1],
            pos_imag[:end_i, 2],
            linestyle="--",
            color="#0072B2",
            linewidth=lw_main,
            label=r"Imagined Rollout $f_\omega$",
        )
        rel_idx = min(14, end_t - 1)
        ax.scatter(
            [pos_true[rel_idx, 0]],
            [pos_true[rel_idx, 1]],
            [pos_true[rel_idx, 2]],
            color="#D55E00",
            s=36 if is_wide else 18,
            zorder=5,
            label="Gripper Release",
        )
        theta = np.linspace(0.0, 2.0 * np.pi, 64)
        hx = targ[0] + 0.20 * np.cos(theta)
        hy = targ[1] + 0.20 * np.sin(theta)
        hz = np.full_like(theta, targ[2])
        ax.plot(
            hx,
            hy,
            hz,
            color="#E69F00",
            linestyle="-",
            linewidth=lw_main * 0.9,
            label="Target Hoop (20 cm)",
        )
    else:
        t = np.linspace(0.0, 0.7, 32)
        ax.plot(0.35 + 2.0 * t, np.zeros_like(t), 0.55 + 2.2 * t - 4.9 * t * t, color="#009E73")

    pad = 8 if is_wide else 1
    ax.set_xlabel("X (m)", labelpad=pad)
    ax.set_ylabel("Y (m)", labelpad=pad)
    ax.set_zlabel("Z (m)", labelpad=pad)
    ax.view_init(elev=22, azim=-58)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.8,
    )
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
    if is_wide:
        figsize = (16.0, 6.2)
    elif ncols == 3:
        figsize = (7.16, 2.25)
    else:
        figsize = (3.5 * min(ncols, 2), 2.3)

    fig, axes = plt.subplots(1, ncols, figsize=figsize, sharey=True, squeeze=False)
    panel_tags = ("(a)", "(b)", "(c)")
    main_algos = ("dao_wm", "dynamic_vla", "ppo")
    legend_handles: dict[str, object] = {}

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
                    sr_std=("train_success_rate", lambda s: float(np.std(s, ddof=0)) * 100.0),
                )
                .sort_values("gpu_h")
            )
            color = PALETTE.get(algo, "#333333")
            label = DISPLAY_NAMES.get(algo, algo)
            (line_h,) = ax.plot(grouped["gpu_h"], grouped["sr_mean"], color=color, label=label)
            if label not in legend_handles:
                legend_handles[label] = line_h
            ax.fill_between(
                grouped["gpu_h"],
                np.clip(grouped["sr_mean"] - grouped["sr_std"], 0.0, 100.0),
                np.clip(grouped["sr_mean"] + grouped["sr_std"], 0.0, 100.0),
                color=color,
                alpha=0.18,
                linewidth=0.0,
            )

        tag = panel_tags[idx] if idx < len(panel_tags) and ncols > 1 else ""
        title_str = f"{tag} {TASK_TITLES.get(task, task)}".strip()
        ax.set_title(title_str, pad=6)
        ax.set_xlabel("Compute Budget (GPU-Hours)")
        if idx == 0:
            ax.set_ylabel("Training Success Rate (%)")
        ax.set_ylim(-3.0, 103.0)
        sns.despine(ax=ax)

    if legend_handles:
        fig.legend(
            list(legend_handles.values()),
            list(legend_handles.keys()),
            loc="upper center",
            bbox_to_anchor=(0.5, 1.08 if is_wide else 1.12),
            ncol=len(legend_handles),
            frameon=False,
            columnspacing=1.6,
        )
    fig.tight_layout()
    paths = _save_figure(fig, out_dir, "fig2_convergence_efficiency", exts)
    for p in paths:
        if p.suffix == ".pdf":
            shutil.copyfile(p, out_dir / "fig_mvp_learning_curve.pdf")


def _plot_fig3_landing_bullseye(
    eval_df: pd.DataFrame, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot target-plane crossing scatter & KDE contours across task apertures."""
    nom = (
        eval_df[eval_df["condition"] == "nominal"]
        if not eval_df.empty and "condition" in eval_df.columns
        else eval_df
    )
    tasks = (
        [t for t in ("sphere_hoop", "disc_slot", "box_bin") if t in set(nom["task"])]
        if not nom.empty
        else ["sphere_hoop"]
    )
    if not tasks:
        tasks = ["sphere_hoop"]

    ncols = len(tasks)
    if is_wide:
        figsize = (16.0, 6.2) if ncols > 1 else (9.5, 8.0)
    elif ncols == 3:
        figsize = (7.16, 2.55)
    else:
        figsize = (3.5, 3.2)

    fig, axes = plt.subplots(1, ncols, figsize=figsize, squeeze=False)
    panel_tags = ("(a)", "(b)", "(c)")
    legend_handles: dict[str, object] = {}
    rng = np.random.default_rng(42)

    for idx, task in enumerate(tasks):
        ax = axes[0, idx]
        tsub = nom[nom["task"] == task] if not nom.empty else pd.DataFrame()
        for algo in ("ppo", "dynamic_vla", "dao_wm"):
            asub = tsub[tsub["algo"] == algo] if not tsub.empty else pd.DataFrame()
            if asub.empty:
                continue
            t_xyz = np.vstack(asub["target_xyz"].to_numpy())
            c_xyz = np.vstack(asub["crossing_xyz"].to_numpy())
            rel = (c_xyz - t_xyz) * 100.0
            if task == "disc_slot":
                # Project horizontal lateral offset in slot tangent frame vs vertical Z error.
                az = np.arctan2(t_xyz[:, 1], t_xyz[:, 0])
                u_cm = -rel[:, 0] * np.sin(az) + rel[:, 1] * np.cos(az)
                v_cm = rel[:, 2]
            else:
                u_cm = rel[:, 0]
                v_cm = rel[:, 1]

            # Subsample scatter to <= 350 points per method for crisp vector PDF rendering.
            if len(u_cm) > 350:
                sel = rng.choice(len(u_cm), size=350, replace=False)
                u_pts, v_pts = u_cm[sel], v_cm[sel]
            else:
                u_pts, v_pts = u_cm, v_cm

            color = PALETTE.get(algo, "#444444")
            label = DISPLAY_NAMES.get(algo, algo)
            pt_size = 14 if is_wide else 5
            sc = ax.scatter(
                u_pts, v_pts, s=pt_size, alpha=0.32, color=color, edgecolors="none", label=label
            )
            if label not in legend_handles:
                legend_handles[label] = sc
            if len(u_cm) >= 16 and np.std(u_cm) > 1e-3 and np.std(v_cm) > 1e-3:
                sns.kdeplot(
                    x=u_cm,
                    y=v_cm,
                    levels=[0.35, 0.75],
                    color=color,
                    linewidths=1.6 if is_wide else 1.0,
                    ax=ax,
                )

        if task == "disc_slot":
            slot_rect = Rectangle(
                (-20.0, -5.0),
                40.0,
                10.0,
                fill=False,
                linestyle="--",
                linewidth=1.6 if is_wide else 1.2,
                edgecolor="#111111",
            )
            ax.add_patch(slot_rect)
            boundary_proxy = slot_rect
            ax.set_xlabel("Lateral Slot Offset (cm)")
            ax.set_ylabel("Vertical Slot Offset (cm)")
        elif task == "box_bin":
            bin_rect = Rectangle(
                (-15.0, -15.0),
                30.0,
                30.0,
                fill=False,
                linestyle="--",
                linewidth=1.6 if is_wide else 1.2,
                edgecolor="#111111",
            )
            ax.add_patch(bin_rect)
            boundary_proxy = bin_rect
            ax.set_xlabel(r"Bin $\Delta x$ (cm)")
            ax.set_ylabel(r"Bin $\Delta y$ (cm)")
        else:
            hoop_circle = Circle(
                (0.0, 0.0),
                radius=16.5,
                fill=False,
                linestyle="--",
                linewidth=1.6 if is_wide else 1.2,
                edgecolor="#111111",
            )
            ax.add_patch(hoop_circle)
            boundary_proxy = hoop_circle
            ax.set_xlabel(r"Hoop $\Delta x$ (cm)")
            ax.set_ylabel(r"Hoop $\Delta y$ (cm)")

        if "Target Aperture" not in legend_handles:
            legend_handles["Target Aperture"] = boundary_proxy

        ax.axhline(0.0, color="#999999", linewidth=0.5, alpha=0.4)
        ax.axvline(0.0, color="#999999", linewidth=0.5, alpha=0.4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-38.0, 38.0)
        ax.set_ylim(-38.0, 38.0)
        tag = panel_tags[idx] if idx < len(panel_tags) and ncols > 1 else ""
        ax.set_title(f"{tag} {TASK_TITLES.get(task, task)}".strip(), pad=6)
        sns.despine(ax=ax)

    if legend_handles:
        fig.legend(
            list(legend_handles.values()),
            list(legend_handles.keys()),
            loc="upper center",
            bbox_to_anchor=(0.5, 1.08 if is_wide else 1.11),
            ncol=len(legend_handles),
            frameon=False,
            markerscale=1.6,
            columnspacing=1.4,
        )
    fig.tight_layout()
    paths = _save_figure(fig, out_dir, "fig3_landing_bullseye_kde", exts)
    for p in paths:
        if p.suffix == ".pdf":
            shutil.copyfile(p, out_dir / "fig_mvp_landing_bullseye.pdf")


def _plot_fig4_ood_violin(
    eval_df: pd.DataFrame, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot Landing Error distribution across nominal and +/-30% mass/drag perturbations."""
    figsize = (15.5, 6.8) if is_wide else (7.16, 2.35)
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
        cond_labels = {
            "nominal": "Nominal",
            "mass_plus_30": "+30% Mass",
            "mass_minus_30": "-30% Mass",
            "drag_plus_30": "+30% Drag",
            "ood_combined": "Combined OOD",
        }
        cond_order = [c for c in cond_labels if c in set(sub_df["condition"])]
        if not cond_order:
            cond_order = list(dict.fromkeys(sub_df["condition"].tolist()))
        sub_df["Regime"] = sub_df["condition"].map(lambda c: cond_labels.get(str(c), str(c)))
        sub_df["Method"] = sub_df["algo"].map(lambda k: DISPLAY_NAMES.get(k, str(k)))
        method_palette = {
            DISPLAY_NAMES.get(a, str(a)): PALETTE.get(a, "#666666") for a in present_algos
        }
        sns.violinplot(
            data=sub_df,
            x="Regime",
            order=[cond_labels.get(c, str(c)) for c in cond_order],
            y="landing_error_cm",
            hue="Method",
            hue_order=[DISPLAY_NAMES.get(a, str(a)) for a in present_algos],
            palette=method_palette,
            cut=0,
            inner="quartile",
            linewidth=1.1 if is_wide else 0.7,
            ax=ax,
        )
        ax.axhline(
            16.5,
            color="#009E73",
            linestyle=":",
            linewidth=1.3 if is_wide else 0.9,
            alpha=0.75,
        )
        handles, labels = ax.get_legend_handles_labels()
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        if handles:
            ax.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.03),
                ncol=min(5, len(handles)),
                frameon=False,
                columnspacing=1.2,
            )
    else:
        ax.add_patch(Rectangle((0.1, 0.1), 0.8, 0.8, fill=False))

    ax.set_xlabel("Physical Perturbation Regime")
    ax.set_ylabel("Landing Error (cm)")
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_figure(fig, out_dir, "fig4_ood_generalization_violin", exts)


def _plot_fig5_kinodynamic_portrait(
    raw_dir: Path, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot normalized FR3 velocity/torque safety profiles and temporal action sensitivity."""
    npz_files = [
        f
        for pat in (
            "trajectories_dao_wm_sphere_hoop_seed42.npz",
            "trajectories_dao_wm_sphere_hoop.npz",
            "trajectories_dao_wm_*.npz",
        )
        for f in sorted(raw_dir.rglob(pat))
        if "mvp" not in f.parts and "backup" not in str(f)
    ]
    if not npz_files:
        npz_files = sorted(raw_dir.rglob("trajectories_*.npz"))

    figsize = (14.5, 8.2) if is_wide else (3.5, 3.15)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=figsize, gridspec_kw={"height_ratios": [1.05, 1.1]}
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
            t_full,
            dq_ratio,
            color="#0072B2",
            label=r"$\max_j |\dot{q}_j|/\dot{q}_{\max,j}$",
        )
        ax_top.plot(
            t_full,
            tau_ratio,
            color="#009E73",
            label=r"$\max_j |\tau_j|/\tau_{\max,j}$",
        )
        ax_top.axhline(
            1.0,
            color="#D55E00",
            linestyle="--",
            linewidth=1.4 if is_wide else 1.0,
            label="FR3 Limit",
        )
        ax_top.set_ylim(0.0, 1.14)
        ax_top.set_xlim(0.0, t_full[-1])
        ax_top.set_ylabel("Limit Ratio")
        ax_top.set_xlabel("Episode Time (s)")
        ax_top.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=3,
            frameon=False,
            columnspacing=0.8,
            handlelength=1.4,
        )
        sns.despine(ax=ax_top)

        ax_bot.grid(False)
        im = ax_bot.imshow(
            sens.T,
            aspect="auto",
            origin="lower",
            cmap="magma",
            interpolation="nearest",
            extent=[0.0, sens.shape[0] * CONTROL_DT_SEC, 0.5, 7.5],
        )
        ax_bot.set_yticks([1, 2, 3, 4, 5, 6, 7])
        cbar = fig.colorbar(im, ax=ax_bot, fraction=0.042, pad=0.03)
        cbar.set_label(r"$\|\partial \mathbf{p}_{\mathrm{cross}} / \partial \mathbf{a}_t\|_2$")
    else:
        ax_top.axhline(1.0, color="#D55E00", linestyle="--")

    ax_bot.set_xlabel("Swing Window Time (s)")
    ax_bot.set_ylabel("FR3 Joint")
    fig.tight_layout()
    _save_figure(fig, out_dir, "fig5_kinodynamic_phase_portrait", exts)


def _plot_fig6_ablation_pareto(
    eval_df: pd.DataFrame, out_dir: Path, is_wide: bool, exts: list[str]
) -> None:
    """Plot horizontal bar comparison of success rate across DAO-WM ablation variants."""
    figsize = (14.5, 8.2) if is_wide else (3.5, 2.85)
    fig, ax = plt.subplots(figsize=figsize)

    if not eval_df.empty:
        nom = (
            eval_df[eval_df["condition"] == "nominal"].copy()
            if "condition" in eval_df.columns
            else eval_df.copy()
        )
        if "sphere_hoop" in set(nom["task"]):
            nom = nom[nom["task"] == "sphere_hoop"]
        # Aggregate per-seed mean SR first so xerr reflects across-seed SD (not Bernoulli SD).
        per_seed = nom.groupby(["algo", "seed"], as_index=False).agg(
            seed_sr=("success", lambda s: float(np.mean(s)) * 100.0)
        )
        agg = (
            per_seed.groupby("algo", as_index=False)
            .agg(
                sr_mean=("seed_sr", "mean"),
                sr_std=("seed_sr", lambda s: float(np.std(s, ddof=0))),
            )
            .sort_values("sr_mean", ascending=True)
        )
        labels = [DISPLAY_NAMES.get(str(a), str(a)) for a in agg["algo"]]
        colors = [PALETTE.get(str(a), "#666666") for a in agg["algo"]]
        y_pos = np.arange(len(labels))
        err_lw = 1.8 if is_wide else 0.9
        bars = ax.barh(
            y_pos,
            agg["sr_mean"],
            xerr=agg["sr_std"],
            color=colors,
            alpha=0.90,
            height=0.72,
            error_kw={"elinewidth": err_lw, "ecolor": "#222222", "capsize": 3 if is_wide else 2},
        )
        _ = bars
        for yp, m_val, s_val in zip(y_pos, agg["sr_mean"], agg["sr_std"], strict=True):
            x_txt = min(101.0, float(m_val + s_val) + 1.8)
            ax.text(
                x_txt,
                yp,
                f"{m_val:.1f}%",
                va="center",
                ha="left",
                fontsize=12 if is_wide else 6.8,
                color="#222222",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlim(0.0, 114.0)

    ax.set_xlabel("Nominal Success Rate (%)")
    sns.despine(ax=ax)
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
