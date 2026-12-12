"""Automated IEEE booktabs LaTeX table generator from raw Parquet evaluation archives."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_LABELS: dict[str, str] = {
    "ppo": "Model-Free PPO",
    "dynamic_vla": "AC-BC",
    "dao_wm": "DAO-WM (Ours)",
    "muon_unscaled": "w/o Muon RMS scale",
    "no_muon": "w/o Muon (AdamW)",
    "no_context": "w/o context ($\\boldsymbol{\\xi}=\\mathbf{0}$)",
    "no_heft": "w/o mass context ($\\tilde{m}=0$)",
    "no_clip": "w/o cotangent clip",
    "no_semi_implicit": "w/o structured integration",
    "horizon_8": "Horizon $H=8$",
    "horizon_16": "Horizon $H=16$",
    "horizon_32": "Horizon $H=32$",
    "horizon_64": "Horizon $H=64$",
}


def _load_parquets(raw_dir: Path, prefix: str) -> pd.DataFrame:
    files = sorted(f for f in raw_dir.rglob(f"{prefix}*.parquet") if "backup" not in str(f))
    non_mvp = [f for f in files if "mvp" not in f.parts]
    files = non_mvp or files
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _format_ranked_cells(
    means: list[float],
    stds: list[float],
    higher_is_better: bool = True,
    decimals: int = 1,
) -> list[str]:
    """Format `mean \\pm std` cells, bolding best and underlining second-best."""
    r_means = [round(float(m), decimals) if np.isfinite(m) else float("nan") for m in means]
    finite_indices = [i for i, m in enumerate(r_means) if np.isfinite(m)]
    ordered = sorted(
        finite_indices,
        key=lambda i: r_means[i],
        reverse=higher_is_better,
    )
    best_val = r_means[ordered[0]] if len(ordered) >= 1 else float("nan")
    worst_val = r_means[ordered[-1]] if len(ordered) >= 1 else float("nan")
    second_val = r_means[ordered[1]] if len(ordered) >= 2 else float("nan")
    distinct_best = len(ordered) >= 1 and (len(ordered) == 1 or abs(best_val - worst_val) > 1e-6)
    distinct_second = (
        len(ordered) >= 3
        and abs(second_val - worst_val) > 1e-6
        and abs(second_val - best_val) > 1e-6
    )

    formatted: list[str] = []
    for i, (m, s) in enumerate(zip(means, stds, strict=True)):
        if not np.isfinite(m):
            formatted.append("--")
            continue
        core = f"{m:.{decimals}f} \\pm {s:.{decimals}f}"
        if distinct_best and abs(r_means[i] - best_val) <= 1e-9:
            formatted.append(f"$\\mathbf{{{core}}}$")
        elif distinct_second and abs(r_means[i] - second_val) <= 1e-9:
            formatted.append(f"$\\underline{{{core}}}$")
        else:
            formatted.append(f"${core}$")
    return formatted


def _seed_stats(df: pd.DataFrame, col: str, scale: float = 1.0) -> tuple[float, float]:
    """Compute across-seed mean and standard deviation for a scalar column."""
    if df.empty:
        return float("nan"), float("nan")
    per_seed = df.groupby("seed")[col].mean().to_numpy(dtype=np.float64) * scale
    return float(np.mean(per_seed)), float(np.std(per_seed))


def _write_tab1_main_benchmark(
    eval_df: pd.DataFrame, train_df: pd.DataFrame, out_dir: Path
) -> Path:
    """Write double-column IEEE main benchmark comparison table across Tasks 1-3."""
    algos = [
        a
        for a in ("ppo", "dynamic_vla", "dao_wm")
        if not eval_df.empty and a in set(eval_df["algo"])
    ]
    if not algos:
        algos = ["ppo", "dao_wm"]

    tasks = ("sphere_hoop", "disc_slot", "box_bin")
    nom_df = (
        eval_df[eval_df["condition"] == "nominal"]
        if not eval_df.empty and "condition" in eval_df.columns
        else eval_df
    )

    col_data: dict[tuple[str, str], list[str]] = {}
    for task in tasks:
        sr_m, sr_s, err_m, err_s, gh_m, gh_s = [], [], [], [], [], []
        for algo in algos:
            sub = (
                nom_df[(nom_df["task"] == task) & (nom_df["algo"] == algo)]
                if not nom_df.empty
                else pd.DataFrame()
            )
            m1, s1 = _seed_stats(sub, "success", scale=100.0)
            m2, s2 = _seed_stats(sub, "landing_error_cm", scale=1.0)
            sr_m.append(m1)
            sr_s.append(s1)
            err_m.append(m2)
            err_s.append(s2)

            tsub = (
                train_df[(train_df["task"] == task) & (train_df["algo"] == algo)]
                if not train_df.empty
                else pd.DataFrame()
            )
            if not tsub.empty:
                conv = tsub[tsub["train_success_rate"] >= 0.85]
                src = (
                    conv.groupby("seed")["gpu_hours"].min()
                    if not conv.empty
                    else tsub.groupby("seed")["gpu_hours"].max()
                )
                gh_m.append(float(src.mean()))
                gh_s.append(float(src.std()) if len(src) > 1 else 0.0)
            else:
                gh_m.append(float("nan"))
                gh_s.append(float("nan"))

        col_data[(task, "sr")] = _format_ranked_cells(sr_m, sr_s, higher_is_better=True, decimals=1)
        col_data[(task, "err")] = _format_ranked_cells(
            err_m, err_s, higher_is_better=False, decimals=2
        )
        col_data[(task, "gh")] = _format_ranked_cells(
            gh_m, gh_s, higher_is_better=False, decimals=2
        )

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Main Ballistic Manipulation Benchmark Across Three Physical Regimes "
            "(Mean $\\pm$ SD Across Seeds).}"
        ),
        "\\label{tab:main_benchmark}",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        (
            " & \\multicolumn{3}{c}{Sphere-Hoop}"
            " & \\multicolumn{3}{c}{Disc-Slot}"
            " & \\multicolumn{3}{c}{Box-Bin} \\\\"
        ),
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}",
        (
            "Method & SR (\\%)$\\uparrow$ & Err (cm)$\\downarrow$ & GPU-h$\\downarrow$"
            " & SR (\\%)$\\uparrow$ & Err (cm)$\\downarrow$ & GPU-h$\\downarrow$"
            " & SR (\\%)$\\uparrow$ & Err (cm)$\\downarrow$ & GPU-h$\\downarrow$ \\\\"
        ),
        "\\midrule",
    ]
    for row_idx, algo in enumerate(algos):
        if algo == "dao_wm" and row_idx > 0:
            lines.append("\\midrule")
        cells = [METHOD_LABELS.get(algo, algo)]
        for task in tasks:
            cells.append(col_data[(task, "sr")][row_idx])
            cells.append(col_data[(task, "err")][row_idx])
            cells.append(col_data[(task, "gh")][row_idx])
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    path = out_dir / "tab1_main_benchmark.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_tab2_ood_perturbation(eval_df: pd.DataFrame, out_dir: Path) -> Path:
    """Write zero-shot +/-30% mass and aerodynamic drag generalization LaTeX table."""
    conditions = ("nominal", "mass_plus_30", "mass_minus_30", "drag_plus_30", "ood_combined")
    work_df = eval_df.copy()
    if not work_df.empty and "task" in work_df.columns and "sphere_hoop" in set(work_df["task"]):
        work_df = work_df[work_df["task"] == "sphere_hoop"]
    preferred_order = ("ppo", "dynamic_vla", "no_context", "no_heft", "dao_wm")
    if not work_df.empty:
        present = set(work_df["algo"])
        algos = [a for a in preferred_order if a in present]
        if not algos:
            algos = sorted(present)
    else:
        algos = ["ppo", "dao_wm"]

    col_cells: dict[str, list[str]] = {}
    for cond in conditions:
        means, stds = [], []
        for algo in algos:
            sub = (
                work_df[(work_df["algo"] == algo) & (work_df["condition"] == cond)]
                if not work_df.empty and "condition" in work_df.columns
                else pd.DataFrame()
            )
            m, s = _seed_stats(sub, "success", scale=100.0)
            means.append(m)
            stds.append(s)
        col_cells[cond] = _format_ranked_cells(means, stds, higher_is_better=True, decimals=1)

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        (
            "\\caption{Success Rate (\\%) Across Physical Stress Regimes "
            "($\\pm 30\\%$ Mass and $+30\\%$ Drag Offsets; Mean $\\pm$ SD, $n=3$ Seeds).}"
        ),
        "\\label{tab:ood_perturbation}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Nominal & $+30\\%$ Mass & $-30\\%$ Mass & $+30\\%$ Drag & Combined \\\\",
        "\\midrule",
    ]
    for r_idx, algo in enumerate(algos):
        if algo == "dao_wm" and r_idx > 0:
            lines.append("\\midrule")
        row = [METHOD_LABELS.get(str(algo), str(algo))] + [col_cells[c][r_idx] for c in conditions]
        lines.append(" & ".join(row) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    path = out_dir / "tab2_ood_perturbation.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_tab3_ablations_and_timing(
    eval_df: pd.DataFrame, train_df: pd.DataFrame, out_dir: Path
) -> Path:
    """Write component ablation and iteration-throughput breakdown LaTeX table."""
    nom_all = (
        eval_df[eval_df["condition"] == "nominal"].copy()
        if not eval_df.empty and "condition" in eval_df.columns
        else eval_df.copy()
    )
    has_both = (
        not nom_all.empty
        and "task" in nom_all.columns
        and {"sphere_hoop", "disc_slot"}.issubset(set(nom_all["task"]))
        and len(set(nom_all[nom_all["task"] == "disc_slot"]["algo"])) >= 4
    )
    ablation_order = (
        "ppo",
        "dynamic_vla",
        "no_semi_implicit",
        "no_clip",
        "no_context",
        "no_heft",
        "no_muon",
        "muon_unscaled",
        "horizon_8",
        "horizon_16",
        "horizon_64",
        "dao_wm",
    )
    if not nom_all.empty:
        sub_check = (
            nom_all[nom_all["task"].isin(["sphere_hoop", "disc_slot"])]
            if "task" in nom_all.columns
            else nom_all
        )
        present_a = set(sub_check["algo"])
        algos = [a for a in ablation_order if a in present_a] + sorted(
            present_a - set(ablation_order) - {"horizon_32"}
        )
    else:
        algos = ["dao_wm"]

    if has_both:
        sh_sr_m, sh_sr_s, sh_er_m, sh_er_s = [], [], [], []
        ds_sr_m, ds_sr_s, ds_er_m, ds_er_s = [], [], [], []
        ms_m, ms_s = [], []
        for algo in algos:
            sub_sh = nom_all[(nom_all["algo"] == algo) & (nom_all["task"] == "sphere_hoop")]
            sub_ds = nom_all[(nom_all["algo"] == algo) & (nom_all["task"] == "disc_slot")]
            m1, s1 = _seed_stats(sub_sh, "success", scale=100.0)
            m2, s2 = _seed_stats(sub_sh, "landing_error_cm", scale=1.0)
            m3, s3 = _seed_stats(sub_ds, "success", scale=100.0)
            m4, s4 = _seed_stats(sub_ds, "landing_error_cm", scale=1.0)
            sh_sr_m.append(m1)
            sh_sr_s.append(s1)
            sh_er_m.append(m2)
            sh_er_s.append(s2)
            ds_sr_m.append(m3)
            ds_sr_s.append(s3)
            ds_er_m.append(m4)
            ds_er_s.append(s4)

            if algo in ("ppo", "dynamic_vla"):
                m5, s5 = float("nan"), float("nan")
            else:
                tsub = train_df[train_df["algo"] == algo] if not train_df.empty else pd.DataFrame()
                if not tsub.empty and "env_steps" in tsub.columns:
                    # Restrict ms/iter to 4,096-world cluster runs for uniform throughput parity.
                    big_runs = []
                    for _, g_df in tsub.groupby(["task", "seed"]):
                        diffs = g_df.sort_values("iteration")["env_steps"].diff().dropna()
                        if len(diffs) > 0 and float(np.median(diffs)) >= 300000.0:
                            big_runs.append(g_df)
                    if big_runs:
                        tsub = pd.concat(big_runs, ignore_index=True)
                m5, s5 = _seed_stats(tsub, "ms_per_iter", scale=1.0)
            ms_m.append(m5)
            ms_s.append(s5)

        sh_sr_fmt = _format_ranked_cells(sh_sr_m, sh_sr_s, higher_is_better=True, decimals=1)
        sh_er_fmt = _format_ranked_cells(sh_er_m, sh_er_s, higher_is_better=False, decimals=2)
        ds_sr_fmt = _format_ranked_cells(ds_sr_m, ds_sr_s, higher_is_better=True, decimals=1)
        ds_er_fmt = _format_ranked_cells(ds_er_m, ds_er_s, higher_is_better=False, decimals=2)
        ms_fmt = _format_ranked_cells(ms_m, ms_s, higher_is_better=False, decimals=1)

        lines = [
            "\\begin{table*}[t]",
            "\\centering",
            (
                "\\caption{Architectural and Horizon Ablations Across Sphere-Hoop "
                "and Disc-Slot (Mean $\\pm$ SD, $n=3$ Seeds).}"
            ),
            "\\label{tab:ablations_timing}",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            (" & \\multicolumn{2}{c}{Sphere-Hoop} & \\multicolumn{2}{c}{Disc-Slot} & \\\\"),
            "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
            (
                "Variant & SR (\\%)$\\uparrow$ & Err (cm)$\\downarrow$"
                " & SR (\\%)$\\uparrow$ & Err (cm)$\\downarrow$"
                " & Latency (ms/iter)$\\downarrow$ \\\\"
            ),
            "\\midrule",
        ]
        for i, algo in enumerate(algos):
            if algo in ("no_semi_implicit", "dao_wm") and i > 0:
                lines.append("\\midrule")
            label = METHOD_LABELS.get(str(algo), str(algo))
            lines.append(
                f"{label} & {sh_sr_fmt[i]} & {sh_er_fmt[i]}"
                f" & {ds_sr_fmt[i]} & {ds_er_fmt[i]} & {ms_fmt[i]} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
        path = out_dir / "tab3_ablations_and_timing.tex"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    nom_df = nom_all
    if not nom_df.empty and "task" in nom_df.columns and "sphere_hoop" in set(nom_df["task"]):
        nom_df = nom_df[nom_df["task"] == "sphere_hoop"]

    sr_m, sr_s, err_m, err_s, ms_m, ms_s = [], [], [], [], [], []
    for algo in algos:
        sub = nom_df[nom_df["algo"] == algo] if not nom_df.empty else pd.DataFrame()
        m1, s1 = _seed_stats(sub, "success", scale=100.0)
        m2, s2 = _seed_stats(sub, "landing_error_cm", scale=1.0)
        sr_m.append(m1)
        sr_s.append(s1)
        err_m.append(m2)
        err_s.append(s2)

        tsub = train_df[train_df["algo"] == algo] if not train_df.empty else pd.DataFrame()
        m3, s3 = _seed_stats(tsub, "ms_per_iter", scale=1.0)
        ms_m.append(m3)
        ms_s.append(s3)

    sr_fmt = _format_ranked_cells(sr_m, sr_s, higher_is_better=True, decimals=1)
    err_fmt = _format_ranked_cells(err_m, err_s, higher_is_better=False, decimals=2)
    ms_fmt = _format_ranked_cells(ms_m, ms_s, higher_is_better=False, decimals=1)

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{DAO-WM Architectural Ablations and Iteration Latency Breakdown.}",
        "\\label{tab:ablations_timing}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        (
            "Variant & SR (\\%)$\\uparrow$ & Landing Err (cm)$\\downarrow$"
            " & Latency (ms/iter)$\\downarrow$ \\\\"
        ),
        "\\midrule",
    ]
    for i, algo in enumerate(algos):
        if algo in ("no_semi_implicit", "dao_wm") and i > 0:
            lines.append("\\midrule")
        label = METHOD_LABELS.get(str(algo), str(algo))
        lines.append(f"{label} & {sr_fmt[i]} & {err_fmt[i]} & {ms_fmt[i]} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    path = out_dir / "tab3_ablations_and_timing.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_tab4_comprehensive_eval(
    eval_df: pd.DataFrame, train_df: pd.DataFrame, out_dir: Path
) -> Path:
    """Write detailed evaluation & kinodynamic safety benchmark table (bolding winners)."""
    algos = [
        a
        for a in ("ppo", "dynamic_vla", "dao_wm")
        if not eval_df.empty and a in set(eval_df["algo"])
    ]
    if not algos:
        algos = ["ppo", "dynamic_vla", "dao_wm"]

    nom_df = (
        eval_df[eval_df["condition"] == "nominal"].copy()
        if not eval_df.empty and "condition" in eval_df.columns
        else eval_df.copy()
    )
    ood_df = (
        eval_df[eval_df["condition"] != "nominal"].copy()
        if not eval_df.empty and "condition" in eval_df.columns
        else pd.DataFrame()
    )

    sr_m, sr_s = [], []
    ood_m, ood_s = [], []
    err_m, err_s = [], []
    spd_m, spd_s = [], []
    tau_m, tau_s = [], []
    lat_m, lat_s = [], []

    for algo in algos:
        sub = nom_df[nom_df["algo"] == algo] if not nom_df.empty else pd.DataFrame()
        osub = ood_df[ood_df["algo"] == algo] if not ood_df.empty else sub

        m1, s1 = _seed_stats(sub, "success", scale=100.0)
        m2, s2 = _seed_stats(osub, "success", scale=100.0)
        m3, s3 = _seed_stats(sub, "landing_error_cm", scale=1.0)
        m4, s4 = _seed_stats(sub, "release_speed_ms", scale=1.0)
        m5, s5 = _seed_stats(sub, "peak_torque_ratio", scale=1.0)
        m6, s6 = _seed_stats(sub, "inference_latency_ms", scale=1.0)

        sr_m.append(m1)
        sr_s.append(s1)
        ood_m.append(m2)
        ood_s.append(s2)
        err_m.append(m3)
        err_s.append(s3)
        spd_m.append(m4)
        spd_s.append(s4)
        tau_m.append(m5)
        tau_s.append(s5)
        lat_m.append(m6)
        lat_s.append(s6)

    c_sr = _format_ranked_cells(sr_m, sr_s, higher_is_better=True, decimals=1)
    c_ood = _format_ranked_cells(ood_m, ood_s, higher_is_better=True, decimals=1)
    c_err = _format_ranked_cells(err_m, err_s, higher_is_better=False, decimals=2)
    c_spd = [
        f"${m:.2f} \\pm {s:.2f}$" if np.isfinite(m) else "--"
        for m, s in zip(spd_m, spd_s, strict=True)
    ]
    c_tau = [
        f"${m:.2f} \\pm {s:.2f}$" if np.isfinite(m) else "--"
        for m, s in zip(tau_m, tau_s, strict=True)
    ]
    c_lat = _format_ranked_cells(lat_m, lat_s, higher_is_better=False, decimals=2)

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Multi-Task Accuracy, Stress-Regime Robustness, Kinodynamic Compliance, "
            "and Step Latency (Mean $\\pm$ SD, $n=3$ Seeds; Best in \\textbf{Bold}).}"
        ),
        "\\label{tab:comprehensive_eval}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        (
            "Method & Nominal SR (\\%)$\\uparrow$ & Stress SR (\\%)$\\uparrow$"
            " & Landing Err (cm)$\\downarrow$ & Release Speed (m/s)"
            " & Peak $|\\tau|/\\tau_{\\mathrm{max}}$ & Step Latency (ms)$\\downarrow$ \\\\"
        ),
        "\\midrule",
    ]
    for i, algo in enumerate(algos):
        if algo == "dao_wm" and i > 0:
            lines.append("\\midrule")
        row = [
            METHOD_LABELS.get(algo, algo),
            c_sr[i],
            c_ood[i],
            c_err[i],
            c_spd[i],
            c_tau[i],
            c_lat[i],
        ]
        lines.append(" & ".join(row) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    path = out_dir / "tab4_comprehensive_eval.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_tab5_accuracy_matrix(eval_df: pd.DataFrame, out_dir: Path) -> Path:
    """Write Model x Task accuracy matrix (`99.0 \\pm 1.0\\%`, bolded #1 winner per task)."""
    nom_df = (
        eval_df[eval_df["condition"] == "nominal"].copy()
        if not eval_df.empty and "condition" in eval_df.columns
        else eval_df.copy()
    )
    ood_df = (
        eval_df[eval_df["condition"] == "ood_combined"].copy()
        if not eval_df.empty and "condition" in eval_df.columns
        else pd.DataFrame()
    )
    row_order = (
        "dao_wm",
        "no_muon",
        "muon_unscaled",
        "no_clip",
        "no_heft",
        "no_context",
        "horizon_64",
        "horizon_16",
        "no_semi_implicit",
        "horizon_8",
        "dynamic_vla",
        "ppo",
    )
    present = set(nom_df["algo"]) if not nom_df.empty else {"dao_wm", "ppo"}
    algos = [a for a in row_order if a in present]
    tasks = ("sphere_hoop", "disc_slot", "box_bin")

    def _fmt_pct_col(means: list[float], stds: list[float]) -> list[str]:
        r_m = [round(float(m), 1) if np.isfinite(m) else float("nan") for m in means]
        fin = [i for i, v in enumerate(r_m) if np.isfinite(v)]
        ord_i = sorted(fin, key=lambda i: r_m[i], reverse=True)
        best_v = r_m[ord_i[0]] if len(ord_i) >= 1 else float("nan")
        worst_v = r_m[ord_i[-1]] if len(ord_i) >= 1 else float("nan")
        sec_v = r_m[ord_i[1]] if len(ord_i) >= 2 else float("nan")
        dist_best = len(ord_i) >= 1 and (len(ord_i) == 1 or abs(best_v - worst_v) > 1e-6)
        dist_sec = len(ord_i) >= 3 and abs(sec_v - worst_v) > 1e-6 and abs(sec_v - best_v) > 1e-6
        cells: list[str] = []
        for idx, (m, s) in enumerate(zip(means, stds, strict=True)):
            if not np.isfinite(m):
                cells.append("--")
                continue
            core = f"{m:.1f} \\pm {s:.1f}\\%"
            if dist_best and abs(r_m[idx] - best_v) <= 1e-9:
                cells.append(f"$\\mathbf{{{core}}}$")
            elif dist_sec and abs(r_m[idx] - sec_v) <= 1e-9:
                cells.append(f"$\\underline{{{core}}}$")
            else:
                cells.append(f"${core}$")
        return cells

    col_formatted: dict[str, list[str]] = {}
    for t_key in tasks:
        m_list, s_list = [], []
        for a_key in algos:
            sub = (
                nom_df[(nom_df["algo"] == a_key) & (nom_df["task"] == t_key)]
                if not nom_df.empty and "task" in nom_df.columns
                else pd.DataFrame()
            )
            m, s = _seed_stats(sub, "success", scale=100.0)
            m_list.append(m)
            s_list.append(s)
        col_formatted[t_key] = _fmt_pct_col(m_list, s_list)

    ood_m, ood_s = [], []
    for a_key in algos:
        osub = ood_df[ood_df["algo"] == a_key] if not ood_df.empty else pd.DataFrame()
        m, s = _seed_stats(osub, "success", scale=100.0)
        ood_m.append(m)
        ood_s.append(s)
    col_formatted["ood_combined"] = _fmt_pct_col(ood_m, ood_s)

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Task-by-Task Ballistic Accuracy Benchmark (Mean $\\pm$ SD Success Rate "
            "Across Seeds; Best in \\textbf{Bold}, Runner-Up \\underline{Underlined}).}"
        ),
        "\\label{tab:accuracy_matrix}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        ("Model / Variant & Sphere-Hoop & Disc-Slot & Box-Bin & Combined \\\\"),
        "\\midrule",
    ]
    for i, a_key in enumerate(algos):
        if a_key in ("no_muon", "dynamic_vla") and i > 0:
            lines.append("\\midrule")
        lbl = METHOD_LABELS.get(str(a_key), str(a_key))
        if a_key == "dao_wm":
            lbl = f"\\textbf{{{lbl}}}"
        row = [
            lbl,
            col_formatted["sphere_hoop"][i],
            col_formatted["disc_slot"][i],
            col_formatted["box_bin"][i],
            col_formatted["ood_combined"][i],
        ]
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    path = out_dir / "tab5_accuracy_matrix.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def generate_all_tables(raw_dir: Path, out_dir: Path) -> list[Path]:
    """Generate all IEEE booktabs LaTeX tables into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_df = _load_parquets(raw_dir, "eval_")
    train_df = _load_parquets(raw_dir, "train_")

    return [
        _write_tab1_main_benchmark(eval_df, train_df, out_dir),
        _write_tab2_ood_perturbation(eval_df, out_dir),
        _write_tab3_ablations_and_timing(eval_df, train_df, out_dir),
        _write_tab4_comprehensive_eval(eval_df, train_df, out_dir),
        _write_tab5_accuracy_matrix(eval_df, out_dir),
    ]


def main() -> None:
    """CLI entry point for IEEE LaTeX table generation."""
    parser = argparse.ArgumentParser(description="Generate IEEE booktabs LaTeX tables.")
    parser.add_argument("--raw-dir", type=str, default="raw_data")
    parser.add_argument("--out-dir", type=str, default="tables")
    args = parser.parse_args()
    generate_all_tables(Path(args.raw_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
