"""Automated IEEE booktabs LaTeX table generator from raw Parquet evaluation archives."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_LABELS: dict[str, str] = {
    "ppo": "Model-Free PPO",
    "dynamic_vla": "DynamicVLA",
    "dao_wm": "DAO-WM (Ours)",
    "no_muon": "DAO-WM ($-$ Muon)",
    "no_context": "DAO-WM ($-$ Context $\\hat{\\xi}$)",
    "no_heft": "DAO-WM ($-$ Heft History)",
    "no_clip": "DAO-WM ($-$ Cotangent Clip)",
    "no_semi_implicit": "DAO-WM ($-$ Semi-Implicit)",
    "horizon_8": "DAO-WM ($H=8$)",
    "horizon_16": "DAO-WM ($H=16$)",
    "horizon_32": "DAO-WM ($H=32$)",
    "horizon_64": "DAO-WM ($H=64$)",
}


def _load_parquets(raw_dir: Path, prefix: str) -> pd.DataFrame:
    files = sorted(raw_dir.rglob(f"{prefix}*.parquet"))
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
    finite_indices = [i for i, m in enumerate(means) if np.isfinite(m)]
    ordered = sorted(
        finite_indices,
        key=lambda i: means[i],
        reverse=higher_is_better,
    )
    best_idx = ordered[0] if len(ordered) >= 1 else -1
    second_idx = ordered[1] if len(ordered) >= 2 else -1

    formatted: list[str] = []
    for i, (m, s) in enumerate(zip(means, stds, strict=True)):
        if not np.isfinite(m):
            formatted.append("--")
            continue
        core = f"{m:.{decimals}f} \\pm {s:.{decimals}f}"
        if i == best_idx:
            formatted.append(f"$\\mathbf{{{core}}}$")
        elif i == second_idx:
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
            " & \\multicolumn{3}{c}{Sphere Hoop Tossing}"
            " & \\multicolumn{3}{c}{Aerodynamic Disc Slot}"
            " & \\multicolumn{3}{c}{Compliant Box Bin} \\\\"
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
    if not work_df.empty and "task" in work_df.columns:
        ablation_tags = set(work_df["algo"]) - {"dao_wm", "ppo", "dynamic_vla"}
        if ablation_tags:
            shared_tasks = set(work_df[work_df["algo"].isin(ablation_tags)]["task"])
            if shared_tasks:
                work_df = work_df[work_df["task"].isin(shared_tasks)]
    preferred_order = ("ppo", "dynamic_vla", "no_context", "no_heft", "dao_wm")
    if not work_df.empty:
        present = set(work_df["algo"])
        algos = [a for a in preferred_order if a in present] + sorted(
            present - set(preferred_order)
        )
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
            "\\caption{Zero-Shot Physical Generalization Success Rate (\\%) "
            "Under $\\pm 30\\%$ Perturbations.}"
        ),
        "\\label{tab:ood_perturbation}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Nominal & $+30\\%$ Mass & $-30\\%$ Mass & $+30\\%$ Drag & Combined \\\\",
        "\\midrule",
    ]
    for r_idx, algo in enumerate(algos):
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
    nom_df = (
        eval_df[eval_df["condition"] == "nominal"].copy()
        if not eval_df.empty and "condition" in eval_df.columns
        else eval_df.copy()
    )
    if not nom_df.empty and "task" in nom_df.columns:
        ablation_tags = set(nom_df["algo"]) - {"dao_wm", "ppo", "dynamic_vla"}
        if ablation_tags:
            shared_tasks = set(nom_df[nom_df["algo"].isin(ablation_tags)]["task"])
            if shared_tasks:
                nom_df = nom_df[nom_df["task"].isin(shared_tasks)]
    algos = list(dict.fromkeys(nom_df["algo"].tolist())) if not nom_df.empty else ["dao_wm"]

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
        label = METHOD_LABELS.get(str(algo), str(algo))
        lines.append(f"{label} & {sr_fmt[i]} & {err_fmt[i]} & {ms_fmt[i]} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    path = out_dir / "tab3_ablations_and_timing.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def generate_all_tables(raw_dir: Path, out_dir: Path) -> list[Path]:
    """Generate all three IEEE booktabs LaTeX tables into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_df = _load_parquets(raw_dir, "eval_")
    train_df = _load_parquets(raw_dir, "train_")

    return [
        _write_tab1_main_benchmark(eval_df, train_df, out_dir),
        _write_tab2_ood_perturbation(eval_df, out_dir),
        _write_tab3_ablations_and_timing(eval_df, train_df, out_dir),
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
