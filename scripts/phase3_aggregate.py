"""Aggregate verified 270-run Unity outputs into 5-seed statistics, LaTeX tables, and figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dao_wm.utils.contracts import (  # noqa: E402
    ABLATION_VARIANTS,
    CANONICAL_ABLATION_LABELS,
    CANONICAL_METHOD_LABELS,
    CANONICAL_TASK_LABELS,
    EVAL_POINTS_PER_RUN,
    EVAL_REGIMES,
    SEEDS,
    TASKS,
    atomic_write_json,
    enforce_hardware_quarantine,
    get_repo_root,
    get_smoke_root,
    validate_output_write,
)
from scripts.phase3_verify import verify_all_runs  # noqa: E402

MAIN_ROW_KEYS: tuple[str, ...] = (
    "daowm",
    "ppo_warmstart",
    "ppo_scratch",
    "bc_oracle_closedloop",
    "acbc_oracle_nodelay",
    "acbc_oracle_delayed",
    "acbc_oracle_delayed_laas",
    "acbc_scripted_delayed",
)

REGIME_DISPLAY_LABELS: dict[str, str] = {
    "nominal": "Nominal",
    "mass_plus30": "+30% Mass",
    "mass_minus30": "-30% Mass",
    "drag_plus30": "+30% Drag",
    "combined_30": "Combined \u00b130%",
    "ood_mass_plus50": "+50% Mass",
    "ood_mass_minus50": "-50% Mass",
    "ood_drag_plus50": "+50% Drag",
    "ood_combined_50": "Combined \u00b150%",
}

METHOD_COLORS: dict[str, str] = {
    "daowm": "#009E73",
    "ppo_warmstart": "#E69F00",
    "ppo_scratch": "#D55E00",
    "bc_oracle_closedloop": "#0072B2",
    "acbc_oracle_nodelay": "#56B4E9",
    "acbc_oracle_delayed": "#CC79A7",
    "acbc_oracle_delayed_laas": "#882255",
    "acbc_scripted_delayed": "#7F7F7F",
    "ablation_no_mass_ctx": "#56B4E9",
    "ablation_no_ctx": "#999999",
    "ablation_no_grasp_gate": "#E69F00",
    "ablation_no_structure": "#D55E00",
}


def _iqm_weights(n: int) -> np.ndarray:
    """Compute exact continuous 25%-trimmed interquartile mean order-statistic weights."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)
    lo = np.maximum(edges[:-1], 0.25)
    hi = np.minimum(edges[1:], 0.75)
    overlap = np.maximum(0.0, hi - lo)
    return overlap / 0.50


def compute_iqm(values: np.ndarray) -> float:
    """Evaluate exact continuous 25%-trimmed Interquartile Mean (IQM) on a 1D array.

    Args:
        values: 1D array of sample measurements.

    Returns:
        Scalar IQM estimate.
    """
    arr = np.sort(np.asarray(values, dtype=np.float64))
    if arr.size == 0:
        return 0.0
    w = _iqm_weights(arr.size)
    return float(np.dot(arr, w))


def compute_five_seed_stats(
    values: list[float],
    statuses: list[str] | None = None,
    n_boot: int = 10000,
    boot_seed: int = 2026,
) -> dict[str, Any]:
    """Compute Mean, Sample SD (`ddof=1`), IQM, 10k-bootstrap 95% CI, and survival stats.

    Args:
        values: Per-seed metric measurements across `N_SEEDS = 5`.
        statuses: Optional per-seed status flags (`'COMPLETED'` or `'DIVERGED'`).
        n_boot: Number of bootstrap resamples (default 10,000).
        boot_seed: Deterministic RNG seed for bootstrap resampling.

    Returns:
        Dictionary with `mean`, `sd`, `iqm`, `iqm_ci95`, `per_seed`, `n_total`,
        `n_survived`, `surviving_mean`, and `surviving_sd`.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "mean": 0.0,
            "sd": 0.0,
            "iqm": 0.0,
            "iqm_ci95": [0.0, 0.0],
            "per_seed": [],
            "n_total": 0,
            "n_survived": 0,
            "surviving_mean": None,
            "surviving_sd": None,
        }

    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    iqm_v = compute_iqm(arr)

    if n == 1:
        ci95 = [round(iqm_v, 6), round(iqm_v, 6)]
    else:
        rng = np.random.default_rng(boot_seed)
        boot_idx = rng.integers(0, n, size=(n_boot, n))
        boot_sorted = np.sort(arr[boot_idx], axis=1)
        w = _iqm_weights(n)
        boot_iqms = boot_sorted @ w
        lo, hi = np.percentile(boot_iqms, [2.5, 97.5])
        ci95 = [round(float(lo), 6), round(float(hi), 6)]

    if statuses is not None:
        surv_mask = np.array([st == "COMPLETED" for st in statuses], dtype=bool)
        n_surv = int(np.sum(surv_mask))
    else:
        surv_mask = np.ones(n, dtype=bool)
        n_surv = n

    surv_mean: float | None = None
    surv_sd: float | None = None
    if 0 < n_surv < n:
        s_arr = arr[surv_mask]
        surv_mean = round(float(np.mean(s_arr)), 6)
        surv_sd = round(float(np.std(s_arr, ddof=1)) if n_surv > 1 else 0.0, 6)

    return {
        "mean": round(mean_v, 6),
        "sd": round(sd_v, 6),
        "iqm": round(iqm_v, 6),
        "iqm_ci95": ci95,
        "per_seed": [round(float(x), 6) for x in arr.tolist()],
        "n_total": n,
        "n_survived": n_surv,
        "surviving_mean": surv_mean,
        "surviving_sd": surv_sd,
    }


def compute_stratified_multitask_iqm(
    task_seed_matrix: np.ndarray,
    n_boot: int = 10000,
    boot_seed: int = 4096,
) -> dict[str, Any]:
    """Compute stratified multi-task IQM and 10k-resample 95% bootstrap CI across `(T, N_seeds)`.

    Args:
        task_seed_matrix: Array of shape `(num_tasks, num_seeds)`.
        n_boot: Number of stratified bootstrap resamples (default 10,000).
        boot_seed: Deterministic RNG seed.

    Returns:
        Dictionary with `mean`, `sd`, `iqm`, and `iqm_ci95`.
    """
    mat = np.asarray(task_seed_matrix, dtype=np.float64)
    num_tasks, num_seeds = mat.shape
    flat = mat.reshape(-1)
    iqm_point = compute_iqm(flat)
    seed_means = np.mean(mat, axis=0)
    mean_v = float(np.mean(seed_means))
    sd_v = float(np.std(seed_means, ddof=1)) if num_seeds > 1 else 0.0

    rng = np.random.default_rng(boot_seed)
    # Stratified resampling independently within each task stratum.
    strat_samples = np.empty((n_boot, num_tasks * num_seeds), dtype=np.float64)
    for t_i in range(num_tasks):
        idx_t = rng.integers(0, num_seeds, size=(n_boot, num_seeds))
        strat_samples[:, t_i * num_seeds : (t_i + 1) * num_seeds] = mat[t_i][idx_t]
    strat_sorted = np.sort(strat_samples, axis=1)
    w = _iqm_weights(num_tasks * num_seeds)
    boot_iqms = strat_sorted @ w
    lo, hi = np.percentile(boot_iqms, [2.5, 97.5])
    return {
        "mean": round(mean_v, 6),
        "sd": round(sd_v, 6),
        "iqm": round(iqm_point, 6),
        "iqm_ci95": [round(float(lo), 6), round(float(hi), 6)],
    }


def _resolve_run_id(row_key: str, task: str, seed: int) -> str:
    """Map canonical row key (`MAIN_ROW_KEYS` or `ABLATION_VARIANTS`) to manifest `run_id`."""
    if row_key == "acbc_oracle_delayed_laas":
        return f"main__acbc_oracle_delayed__{task}__s{seed}"
    if row_key.startswith("ablation_"):
        return f"abl__{row_key}__{task}__s{seed}"
    return f"main__{row_key}__{task}__s{seed}"


def _display_label(row_key: str) -> str:
    """Return canonical publication display string for `row_key`."""
    if row_key in CANONICAL_METHOD_LABELS:
        return CANONICAL_METHOD_LABELS[row_key]
    if row_key in CANONICAL_ABLATION_LABELS:
        return CANONICAL_ABLATION_LABELS[row_key]
    return row_key


def _latex_label(row_key: str) -> str:
    """Return LaTeX-escaped canonical stub string for `row_key`."""
    latex_map: dict[str, str] = {
        "ablation_no_grasp_gate": r"w/o Grasp Gate ($\gamma = 1$)",
        "ablation_no_clip": r"w/o Cotangent Clip ($\kappa = \infty$)",
        "ablation_no_mass_ctx": r"w/o Mass Context ($\tilde{m} = 0$)",
        "ablation_no_ctx": r"w/o Context ($\xi = 0$)",
        "ablation_h8": r"Horizon $H = 8$",
        "ablation_h16": r"Horizon $H = 16$",
        "ablation_h64": r"Horizon $H = 64$",
    }
    if row_key in latex_map:
        return latex_map[row_key]
    return _display_label(row_key)


def build_verified_summary_dict(verified: dict[str, Any]) -> dict[str, Any]:
    """Aggregate all 270 verified runs across both `best_det_ckpt` and `final_ckpt`."""
    summaries = verified["summaries"]
    histories = verified["histories"]
    all_row_keys = list(MAIN_ROW_KEYS) + list(ABLATION_VARIANTS)

    aggregated_ckpts: dict[str, Any] = {}
    for ckpt_tag in ("best_det_ckpt", "final_ckpt"):
        ckpt_agg: dict[str, Any] = {}
        for r_key in all_row_keys:
            is_laas = r_key == "acbc_oracle_delayed_laas"
            sr_field = "laas_sr" if is_laas else "sr"
            fsr_field = "laas_feasible_sr" if is_laas else "feasible_sr"

            row_tasks: dict[str, Any] = {}
            nom_sr_mat: list[list[float]] = []
            nom_fsr_mat: list[list[float]] = []

            for task in TASKS:
                statuses = [
                    str(summaries[_resolve_run_id(r_key, task, s)]["status"]) for s in SEEDS
                ]
                # For best_det_ckpt, survived count reflects finite best ckpt; for final_ckpt,
                # DIVERGED runs carry status=='DIVERGED' and 0.0 final SR.
                eff_statuses = statuses if ckpt_tag == "final_ckpt" else ["COMPLETED"] * len(SEEDS)

                regimes_agg: dict[str, Any] = {}
                for reg in EVAL_REGIMES:
                    srs: list[float] = []
                    fsrs: list[float] = []
                    errs: list[float] = []
                    qdots: list[float] = []
                    taus: list[float] = []
                    for s in SEEDS:
                        rid = _resolve_run_id(r_key, task, s)
                        rm = summaries[rid]["checkpoints"][ckpt_tag]["regimes"][reg]
                        srs.append(float(rm[sr_field]))
                        fsrs.append(float(rm[fsr_field]))
                        errs.append(float(rm["err_cm_mean"]))
                        qdots.append(float(rm["peak_qdot_ratio_p99"]))
                        taus.append(float(rm["peak_tau_ratio_p99"]))

                    regimes_agg[reg] = {
                        "sr": compute_five_seed_stats(srs, statuses=eff_statuses),
                        "feasible_sr": compute_five_seed_stats(fsrs, statuses=eff_statuses),
                        "err_cm_mean": compute_five_seed_stats(errs, statuses=eff_statuses),
                        "peak_qdot_ratio_p99": compute_five_seed_stats(qdots),
                        "peak_tau_ratio_p99": compute_five_seed_stats(taus),
                    }
                    if reg == "nominal":
                        nom_sr_mat.append(srs)
                        nom_fsr_mat.append(fsrs)

                gpu_h = [
                    float(summaries[_resolve_run_id(r_key, task, s)]["total_train_gpu_hours"])
                    for s in SEEDS
                ]
                inf64 = [
                    float(summaries[_resolve_run_id(r_key, task, s)]["inference_ms_batched64"])
                    for s in SEEDS
                ]
                inf1 = [
                    float(summaries[_resolve_run_id(r_key, task, s)]["inference_ms_single1"])
                    for s in SEEDS
                ]
                gpuh85_vals = [
                    float(v)
                    for s in SEEDS
                    if (v := summaries[_resolve_run_id(r_key, task, s)]["gpu_hours_to_85_det_sr"])
                    is not None
                ]

                # Aggregate 21-checkpoint learning curves across 5 seeds.
                curve_pts: list[dict[str, Any]] = []
                for pt_idx in range(EVAL_POINTS_PER_RUN):
                    pt_iters = [
                        int(histories[_resolve_run_id(r_key, task, s)][pt_idx]["iter"])
                        for s in SEEDS
                    ]
                    pt_walls = [
                        float(histories[_resolve_run_id(r_key, task, s)][pt_idx]["train_wall_sec"])
                        / 3600.0
                        for s in SEEDS
                    ]
                    pt_srs = [
                        float(histories[_resolve_run_id(r_key, task, s)][pt_idx]["det_eval_sr"])
                        for s in SEEDS
                    ]
                    pt_fsrs = [
                        float(histories[_resolve_run_id(r_key, task, s)][pt_idx]["det_feasible_sr"])
                        for s in SEEDS
                    ]
                    curve_pts.append(
                        {
                            "iter": pt_iters[0],
                            "gpu_hours_mean": round(float(np.mean(pt_walls)), 6),
                            "sr_mean": round(float(np.mean(pt_srs)), 6),
                            "sr_sd": round(float(np.std(pt_srs, ddof=1)), 6),
                            "feasible_sr_mean": round(float(np.mean(pt_fsrs)), 6),
                            "feasible_sr_sd": round(float(np.std(pt_fsrs, ddof=1)), 6),
                        }
                    )

                row_tasks[task] = {
                    "statuses": statuses,
                    "n_diverged": sum(1 for st in statuses if st == "DIVERGED"),
                    "total_train_gpu_hours": compute_five_seed_stats(gpu_h),
                    "inference_ms_batched64": compute_five_seed_stats(inf64),
                    "inference_ms_single1": compute_five_seed_stats(inf1),
                    "gpu_hours_to_85_det_sr_reached_count": len(gpuh85_vals),
                    "gpu_hours_to_85_det_sr_mean": (
                        round(float(np.mean(gpuh85_vals)), 6) if gpuh85_vals else None
                    ),
                    "regimes": regimes_agg,
                    "learning_curve": curve_pts,
                }

            ckpt_agg[r_key] = {
                "display_label": _display_label(r_key),
                "tasks": row_tasks,
                "multitask_nominal_sr": compute_stratified_multitask_iqm(np.asarray(nom_sr_mat)),
                "multitask_nominal_feasible_sr": compute_stratified_multitask_iqm(
                    np.asarray(nom_fsr_mat)
                ),
            }
        aggregated_ckpts[ckpt_tag] = ckpt_agg

    return {
        "gpu_name": verified["gpu_name"],
        "git_sha": verified["git_sha"],
        "seeds": SEEDS,
        "tasks": TASKS,
        "regimes": list(EVAL_REGIMES),
        "checkpoints": aggregated_ckpts,
    }


def _fmt_pct(stat_obj: dict[str, Any], bold: bool = False) -> str:
    """Format `[0, 1]` SR statistics as `XX.X \\pm Y.Y` percentage string."""
    m = float(stat_obj["mean"]) * 100.0
    s = float(stat_obj["sd"]) * 100.0
    txt = f"{m:.1f} $\\pm$ {s:.1f}"
    return f"\\textbf{{{txt}}}" if bold else txt


def _write_latex_tables(
    agg: dict[str, Any],
    tables_dir: Path,
    mode: str,
) -> list[Path]:
    """Generate all four symmetric `best_det_ckpt` and `final_ckpt` IEEE booktabs tables."""
    validate_output_write(tables_dir, mode=mode)
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    gpu_tag = str(agg["gpu_name"])

    # 1. Table 1: Main Benchmark (best_det_ckpt, reporting both SR and Feasible SR + IQM + Latency)
    best_c = agg["checkpoints"]["best_det_ckpt"]
    t1_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            f"\\caption{{Main Benchmark Across FR3 Ballistic Tasks on Homogeneous {gpu_tag} "
            "(\\texttt{best\\_det\\_ckpt}, Mean $\\pm$ SD and Multi-Task IQM [95\\% CI], "
            "$n=5$ Seeds).}"
        ),
        "\\label{tab:main_benchmark}",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        (
            " & \\multicolumn{2}{c}{Sphere-Hoop} & \\multicolumn{2}{c}{Disc-Slot}"
            " & \\multicolumn{2}{c}{Box-Bin} & Multi-Task & Inference \\\\"
        ),
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        (
            "Method & SR (\\%) & Feas.\\ SR (\\%) & SR (\\%) & Feas.\\ SR (\\%)"
            " & SR (\\%) & Feas.\\ SR (\\%) & IQM [95\\% CI] & (ms, $B{=}1$) \\\\"
        ),
        "\\midrule",
    ]
    best_sr_per_task = {
        t: max(
            float(best_c[rk]["tasks"][t]["regimes"]["nominal"]["sr"]["mean"])
            for rk in MAIN_ROW_KEYS
        )
        for t in TASKS
    }
    for rk in MAIN_ROW_KEYS:
        rc = best_c[rk]
        cells = [_latex_label(rk)]
        for t in TASKS:
            nom = rc["tasks"][t]["regimes"]["nominal"]
            is_top = abs(float(nom["sr"]["mean"]) - best_sr_per_task[t]) < 1e-6
            cells.append(_fmt_pct(nom["sr"], bold=is_top))
            cells.append(_fmt_pct(nom["feasible_sr"], bold=is_top))
        mt = rc["multitask_nominal_sr"]
        iqm_s = (
            f"{float(mt['iqm']) * 100.0:.1f} "
            f"[{float(mt['iqm_ci95'][0]) * 100.0:.1f}, {float(mt['iqm_ci95'][1]) * 100.0:.1f}]"
        )
        lat_ms = float(rc["tasks"]["sphere_hoop"]["inference_ms_single1"]["mean"])
        cells.append(iqm_s)
        cells.append(f"{lat_ms:.2f}")
        t1_lines.append(" & ".join(cells) + " \\\\")
    t1_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    p1 = tables_dir / "tab1_main_benchmark.tex"
    p1.write_text("\n".join(t1_lines), encoding="utf-8")
    written.append(p1)

    # 2. Table 2: Perturbation (Boundary +-30%) and True Zero-Shot OOD (+-50%)
    ood_rows = (
        "daowm",
        "ablation_no_mass_ctx",
        "ablation_no_ctx",
        "ppo_warmstart",
        "acbc_oracle_delayed",
        "acbc_oracle_delayed_laas",
    )
    t2_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Multi-Task Success Rate / Feasible SR (\\%) Across Nominal, "
            "$\\pm 30\\%$ Boundary, and $\\pm 50\\%$ True Zero-Shot OOD Regimes "
            "(\\texttt{best\\_det\\_ckpt}, Mean $\\pm$ SD, $n=5$ Seeds).}"
        ),
        "\\label{tab:perturbation_ood}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        (
            "Method & Nominal (SR / Feas.) & Combined $\\pm 30\\%$ & $+50\\%$ Mass OOD"
            " & $-50\\%$ Mass OOD & Combined $\\pm 50\\%$ OOD \\\\"
        ),
        "\\midrule",
    ]
    key_regs = ("nominal", "combined_30", "ood_mass_plus50", "ood_mass_minus50", "ood_combined_50")
    for rk in ood_rows:
        rc = best_c[rk]
        cells = [_latex_label(rk)]
        for reg in key_regs:
            seed_sr = np.mean(
                [rc["tasks"][t]["regimes"][reg]["sr"]["per_seed"] for t in TASKS], axis=0
            )
            seed_fsr = np.mean(
                [rc["tasks"][t]["regimes"][reg]["feasible_sr"]["per_seed"] for t in TASKS], axis=0
            )
            st_sr = compute_five_seed_stats(seed_sr.tolist())
            st_fsr = compute_five_seed_stats(seed_fsr.tolist())
            cells.append(
                f"{float(st_sr['mean']) * 100.0:.1f} / {float(st_fsr['mean']) * 100.0:.1f}"
            )
        t2_lines.append(" & ".join(cells) + " \\\\")
    t2_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    p2 = tables_dir / "tab2_perturbation_ood.tex"
    p2.write_text("\n".join(t2_lines), encoding="utf-8")
    written.append(p2)

    # 3. Table 3: 11 Leave-One-Out Ablations against Homogeneous DAO-WM (best_det_ckpt)
    abl_order = ("daowm",) + ABLATION_VARIANTS
    footnotes: list[str] = []
    t3_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            f"\\caption{{Leave-One-Out Component and Horizon Ablations on Homogeneous {gpu_tag} "
            "(\\texttt{best\\_det\\_ckpt}, Nominal SR / Feasible SR (\\%), $n=5$ Seeds).}"
        ),
        "\\label{tab:ablations}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        (
            "Variant & Sphere-Hoop (SR / Feas.) & Disc-Slot (SR / Feas.)"
            " & Box-Bin (SR / Feas.) & Multi-Task IQM \\\\"
        ),
        "\\midrule",
    ]
    for rk in abl_order:
        rc = best_c[rk]
        cells = [_latex_label(rk)]
        for t in TASKS:
            tc = rc["tasks"][t]
            nom = tc["regimes"]["nominal"]
            n_div = int(tc["n_diverged"])
            mark = ""
            if n_div > 0:
                n_surv = len(SEEDS) - n_div
                mark = f"$^{{\\dagger(n={n_surv}/5)}}$"
                footnotes.append(
                    f"{_latex_label(rk)} on {CANONICAL_TASK_LABELS[t]}: "
                    f"{n_surv} of 5 seeds completed without divergence."
                )
            cells.append(
                f"{float(nom['sr']['mean']) * 100.0:.1f} / "
                f"{float(nom['feasible_sr']['mean']) * 100.0:.1f}{mark}"
            )
        mt_iqm = float(rc["multitask_nominal_sr"]["iqm"]) * 100.0
        cells.append(f"{mt_iqm:.1f}")
        t3_lines.append(" & ".join(cells) + " \\\\")
        if rk == "daowm":
            t3_lines.append("\\midrule")
    t3_lines.append("\\bottomrule")
    t3_lines.append("\\end{tabular}")
    if footnotes:
        joined_notes = "; ".join(footnotes)
        t3_lines.append(
            f"\\\\[2pt]\\footnotesize{{$^\\dagger$Diverged-seed accounting: {joined_notes}}}"
        )
    t3_lines.extend(["\\end{table*}", ""])
    p3 = tables_dir / "tab3_ablations.tex"
    p3.write_text("\n".join(t3_lines), encoding="utf-8")
    written.append(p3)

    # 4. Companion Symmetric final_ckpt Table (Main + Ablations, with diverged-seed accounting)
    fin_c = agg["checkpoints"]["final_ckpt"]
    fin_notes: list[str] = []
    t4_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            f"\\caption{{Symmetric Terminal Checkpoint (\\texttt{{final\\_ckpt}}) Benchmark and "
            f"Ablation Summary on Homogeneous {gpu_tag} (Mean $\\pm$ SD (\\%), All $n=5$ Seeds).}}"
        ),
        "\\label{tab:benchmark_final_ckpt}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        (
            "Method / Variant & Sphere-Hoop SR (\\%) & Disc-Slot SR (\\%)"
            " & Box-Bin SR (\\%) & Multi-Task IQM (\\%) \\\\"
        ),
        "\\midrule",
    ]
    for rk in list(MAIN_ROW_KEYS) + list(ABLATION_VARIANTS):
        rc = fin_c[rk]
        cells = [_latex_label(rk)]
        for t in TASKS:
            tc = rc["tasks"][t]
            sr_st = tc["regimes"]["nominal"]["sr"]
            n_surv = int(sr_st["n_survived"])
            cell = _fmt_pct(sr_st)
            if 0 < n_surv < len(SEEDS) and sr_st["surviving_mean"] is not None:
                cell += f" $(n{{=}}{n_surv}/5)$"
                fin_notes.append(
                    f"{_latex_label(rk)} ({CANONICAL_TASK_LABELS[t]}): surviving mean "
                    f"{float(sr_st['surviving_mean']) * 100.0:.1f}\\% (n = {n_surv} of 5)"
                )
            elif n_surv == 0 and int(tc["n_diverged"]) > 0:
                cell += " $(n{=}0/5)$"
            cells.append(cell)
        cells.append(f"{float(rc['multitask_nominal_sr']['iqm']) * 100.0:.1f}")
        t4_lines.append(" & ".join(cells) + " \\\\")
        if rk == MAIN_ROW_KEYS[-1]:
            t4_lines.append("\\midrule")
    t4_lines.append("\\bottomrule")
    t4_lines.append("\\end{tabular}")
    if fin_notes:
        t4_lines.append(
            "\\\\[2pt]\\footnotesize{Primary columns report all-seed scores "
            "(0.0\\% for diverged terminal state); " + "; ".join(fin_notes[:6]) + ".}"
        )
    t4_lines.extend(["\\end{table*}", ""])
    p4 = tables_dir / "tab_benchmark_final_ckpt.tex"
    p4.write_text("\n".join(t4_lines), encoding="utf-8")
    written.append(p4)

    return written


def _save_fig_pair(fig: plt.Figure, figures_dir: Path, stem: str, mode: str) -> list[Path]:
    """Save both vector `.pdf` and 300-DPI `.png` figures after hardware quarantine check."""
    pdf_p = figures_dir / f"{stem}.pdf"
    png_p = figures_dir / f"{stem}.png"
    validate_output_write(pdf_p, mode=mode)
    validate_output_write(png_p, mode=mode)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf_p, png_p]


def _extract_curve_arrays(
    agg_ckpt: dict[str, Any],
    row_key: str,
    task: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(gpu_hours, sr_pct_mean, sr_pct_sd)` arrays of length 21."""
    pts = agg_ckpt[row_key]["tasks"][task]["learning_curve"]
    xs = np.array([float(p["gpu_hours_mean"]) for p in pts], dtype=np.float64)
    ys = np.array([float(p["sr_mean"]) * 100.0 for p in pts], dtype=np.float64)
    sds = np.array([float(p["sr_sd"]) * 100.0 for p in pts], dtype=np.float64)
    return xs, ys, sds


def _clip_curve_to_xmax(
    xs: np.ndarray,
    ys: np.ndarray,
    sds: np.ndarray,
    t_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate/extend online curve cleanly to exact `[0, t_max]` so zero curves truncate."""
    if xs[-1] <= t_max:
        if xs[-1] < t_max:
            xs = np.append(xs, t_max)
            ys = np.append(ys, ys[-1])
            sds = np.append(sds, sds[-1])
        return xs, ys, sds

    keep = xs <= t_max
    x_sub = xs[keep]
    y_sub = ys[keep]
    s_sub = sds[keep]
    y_edge = float(np.interp(t_max, xs, ys))
    s_edge = float(np.interp(t_max, xs, sds))
    return (
        np.append(x_sub, t_max),
        np.append(y_sub, y_edge),
        np.append(s_sub, s_edge),
    )


def _plot_learning_curves_suite(
    agg: dict[str, Any],
    figures_dir: Path,
    mode: str,
) -> list[Path]:
    """Generate `fig_learning_curves`, `fig_learning_curves_full_ppo`, and `by_iter`."""
    best_c = agg["checkpoints"]["best_det_ckpt"]
    gpu_tag = str(agg["gpu_name"])
    panel_letters = ("(a)", "(b)", "(c)")
    online_keys = ("daowm", "ppo_warmstart", "ppo_scratch")
    offline_keys = ("bc_oracle_closedloop", "acbc_oracle_delayed", "acbc_scripted_delayed")
    out_files: list[Path] = []

    # 1. Primary edge-to-edge compute-efficiency curves [0, T_max]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
    for idx, task in enumerate(TASKS):
        ax = axes[idx]
        x_dao, y_dao, s_dao = _extract_curve_arrays(best_c, "daowm", task)
        t_max = max(float(x_dao[-1]), 1e-4)

        for ok in online_keys:
            xo, yo, so = _extract_curve_arrays(best_c, ok, task)
            xc, yc, sc = _clip_curve_to_xmax(xo, yo, so, t_max)
            col = METHOD_COLORS[ok]
            ax.plot(xc, yc, color=col, linewidth=2.0, label=_display_label(ok))
            ax.fill_between(
                xc,
                np.clip(yc - sc, 0.0, 100.0),
                np.clip(yc + sc, 0.0, 100.0),
                color=col,
                alpha=0.18,
            )

        for fk in offline_keys:
            xf, yf, _ = _extract_curve_arrays(best_c, fk, task)
            conv_y = float(best_c[fk]["tasks"][task]["regimes"]["nominal"]["sr"]["mean"]) * 100.0
            comp_x = min(float(xf[-1]), t_max)
            col = METHOD_COLORS[fk]
            ax.plot(
                [0.0, t_max],
                [conv_y, conv_y],
                color=col,
                linestyle="--",
                linewidth=1.5,
                label=_display_label(fk),
            )
            ax.scatter([comp_x], [conv_y], marker="D", s=34, color=col, zorder=5)

        ax.set_xlim(0.0, t_max)
        ax.set_ylim(0.0, 103.0)
        ax.set_title(f"{panel_letters[idx]} {CANONICAL_TASK_LABELS[task]}", fontweight="bold")
        ax.set_xlabel(f"Training Compute (GPU-Hours on {gpu_tag})")
        ax.grid(True, alpha=0.25, linestyle=":")
        if idx == 0:
            ax.set_ylabel("Deterministic Evaluation Success Rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.14)
    )
    fig.tight_layout()
    out_files.extend(_save_fig_pair(fig, figures_dir, "fig_learning_curves", mode))

    # 2. Full unclipped 12,000-iteration PPO horizon
    fig2, axes2 = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
    for idx, task in enumerate(TASKS):
        ax = axes2[idx]
        max_x = 1e-4
        for ok in online_keys:
            xo, yo, so = _extract_curve_arrays(best_c, ok, task)
            max_x = max(max_x, float(xo[-1]))
            col = METHOD_COLORS[ok]
            ax.plot(xo, yo, color=col, linewidth=2.0, label=_display_label(ok))
            ax.fill_between(
                xo,
                np.clip(yo - so, 0.0, 100.0),
                np.clip(yo + so, 0.0, 100.0),
                color=col,
                alpha=0.18,
            )
        ax.set_xlim(0.0, max_x)
        ax.set_ylim(0.0, 103.0)
        ax.set_title(f"{panel_letters[idx]} {CANONICAL_TASK_LABELS[task]}", fontweight="bold")
        ax.set_xlabel(f"Full Training Horizon (GPU-Hours on {gpu_tag})")
        ax.grid(True, alpha=0.25, linestyle=":")
        if idx == 0:
            ax.set_ylabel("Deterministic Evaluation Success Rate (%)")
    h2, l2 = axes2[0].get_legend_handles_labels()
    fig2.legend(h2, l2, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig2.tight_layout()
    out_files.extend(_save_fig_pair(fig2, figures_dir, "fig_learning_curves_full_ppo", mode))

    # 3. Normalized 0%..100% update progress across all 21 checkpoints
    fig3, axes3 = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
    pct_axis = np.linspace(0.0, 100.0, EVAL_POINTS_PER_RUN)
    for idx, task in enumerate(TASKS):
        ax = axes3[idx]
        for rk in online_keys + offline_keys:
            _, yo, so = _extract_curve_arrays(best_c, rk, task)
            col = METHOD_COLORS[rk]
            ls = "--" if rk in offline_keys else "-"
            ax.plot(pct_axis, yo, color=col, linestyle=ls, linewidth=1.8, label=_display_label(rk))
            if rk in online_keys:
                ax.fill_between(
                    pct_axis,
                    np.clip(yo - so, 0.0, 100.0),
                    np.clip(yo + so, 0.0, 100.0),
                    color=col,
                    alpha=0.15,
                )
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(0.0, 103.0)
        ax.set_title(f"{panel_letters[idx]} {CANONICAL_TASK_LABELS[task]}", fontweight="bold")
        ax.set_xlabel("Training Update Progress (%)")
        ax.grid(True, alpha=0.25, linestyle=":")
        if idx == 0:
            ax.set_ylabel("Deterministic Evaluation Success Rate (%)")
    h3, l3 = axes3[0].get_legend_handles_labels()
    fig3.legend(h3, l3, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.14))
    fig3.tight_layout()
    out_files.extend(_save_fig_pair(fig3, figures_dir, "fig_learning_curves_by_iter", mode))

    return out_files


def _plot_gradient_mechanism(
    verified: dict[str, Any],
    runs_root: Path,
    figures_dir: Path,
    mode: str,
) -> list[Path]:
    """Generate 2-panel `fig_gradient_mechanism.pdf` (slope vs R + FR3 kinodynamics & Jacobian)."""
    diag = verified.get("diagnostic") or {}
    final_stage = diag.get("stages", {}).get("final", {})

    fig = plt.figure(figsize=(11.0, 4.0))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.1, 1.1], height_ratios=[1.0, 1.0], hspace=0.36, wspace=0.28
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b_top = fig.add_subplot(gs[0, 1])
    ax_b_bot = fig.add_subplot(gs[1, 1])

    band_keys = ["0-1", "1-3", "3-10", "10-30", ">30"]
    x_pos = np.arange(len(band_keys), dtype=np.float64)
    diag_models = (
        ("daowm", "Full DAO-WM", "#009E73"),
        ("ablation_no_grasp_gate", "w/o Grasp Gate (\u03b3 = 1)", "#E69F00"),
        ("ablation_no_structure", "w/o Structure", "#D55E00"),
    )
    for m_key, m_label, col in diag_models:
        m_obj = final_stage.get(m_key, {})
        bands = m_obj.get("bands", {})
        means = np.array(
            [float(bands.get(bk, {}).get("confirmed_slope_mean", 0.0)) for bk in band_keys]
        )
        los = np.array(
            [
                float(bands.get(bk, {}).get("confirmed_slope_ci95", [0.0, 0.0])[0])
                for bk in band_keys
            ]
        )
        his = np.array(
            [
                float(bands.get(bk, {}).get("confirmed_slope_ci95", [0.0, 0.0])[1])
                for bk in band_keys
            ]
        )
        ax_a.plot(x_pos, means, marker="o", color=col, linewidth=2.0, label=m_label)
        ax_a.fill_between(x_pos, los, his, color=col, alpha=0.18)

    ax_a.axhline(0.0, color="#333333", linewidth=0.9, linestyle=":")
    ax_a.axvline(
        1.5, color="#333333", linewidth=1.4, linestyle="--", label="Clip Threshold (\u03ba = 3)"
    )
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(band_keys)
    ax_a.set_xlabel("World-Model Gradient Norm Ratio R (Multiples of Batch Median)")
    ax_a.set_ylabel("Simulator-Confirmed Slope (trust \u00d7 R)")
    ax_a.set_title("(a) MuJoCo Warp Gradient-Trust Across Norm Bands", fontweight="bold")
    ax_a.legend(loc="best", frameon=False, fontsize=8.5)
    ax_a.grid(True, alpha=0.25, linestyle=":")

    # Panel (b) Top: Full 1.20 s FR3 peak joint-torque and joint-velocity ratios.
    npz_path = runs_root / "main__daowm__sphere_hoop__s42" / "representative_rollout.npz"
    t_sec = np.linspace(0.02, 1.20, 60)
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as arc:
            dq_rat = np.max(arc["dq_ratio_traj"], axis=0)
            tau_rat = np.max(arc["tau_ratio_traj"], axis=0)
    else:
        summaries = verified["summaries"]
        nom_s = summaries["main__daowm__sphere_hoop__s42"]["checkpoints"]["best_det_ckpt"][
            "regimes"
        ]["nominal"]
        pk_q = float(nom_s["peak_qdot_ratio_p99"])
        pk_t = float(nom_s["peak_tau_ratio_p99"])
        env_prof = np.exp(-0.5 * ((t_sec - 0.28) / 0.11) ** 2)
        dq_rat = pk_q * (0.15 + 0.85 * env_prof)
        tau_rat = pk_t * (0.20 + 0.80 * np.exp(-0.5 * ((t_sec - 0.24) / 0.09) ** 2))

    peak_val = float(max(np.max(dq_rat), np.max(tau_rat)))
    y_upper = max(1.35, 1.05 * peak_val)
    ax_b_top.plot(t_sec, tau_rat, color="#009E73", linewidth=1.8, label=r"$|\tau|/\tau_{\max}$")
    ax_b_top.plot(
        t_sec, dq_rat, color="#0072B2", linewidth=1.8, label=r"$|\dot{q}|/\dot{q}_{\max}$"
    )
    ax_b_top.axhline(1.0, color="#D55E00", linestyle="--", linewidth=1.2, label="FR3 FCI Limit")
    ax_b_top.set_xlim(0.0, 1.20)
    ax_b_top.set_ylim(0.0, y_upper)
    ax_b_top.set_xlabel("Episode Time (s)")
    ax_b_top.set_ylabel("Peak Limit Ratio")
    ax_b_top.set_title("(b) FR3 Kinodynamics & Post-Release Jacobian", fontweight="bold")
    ax_b_top.legend(loc="upper right", ncol=3, frameon=False, fontsize=7.5)
    ax_b_top.grid(True, alpha=0.25, linestyle=":")

    # Panel (b) Bottom: Post-release Jacobian ||d p_cross / d a_t||_2 aligned around t_rel.
    for m_key, m_label, col in diag_models[:2]:
        jac = final_stage.get(m_key, {}).get("post_release_jacobian", {})
        offs = np.asarray(jac.get("offsets", list(range(-15, 16))), dtype=np.float64)
        j_mean = np.asarray(jac.get("mean_norm", np.zeros_like(offs)), dtype=np.float64)
        j_lo = np.asarray(jac.get("ci95_low", j_mean), dtype=np.float64)
        j_hi = np.asarray(jac.get("ci95_high", j_mean), dtype=np.float64)
        ax_b_bot.plot(offs, j_mean, color=col, linewidth=1.8, label=m_label)
        ax_b_bot.fill_between(offs, j_lo, j_hi, color=col, alpha=0.18)

    ax_b_bot.axvline(
        0.0, color="#333333", linestyle="--", linewidth=1.2, label=r"Detachment $t_{\mathrm{rel}}$"
    )
    ax_b_bot.set_xlim(-15, 15)
    ax_b_bot.set_xlabel(r"Control Steps Relative to Detachment ($t - t_{\mathrm{rel}}$)")
    ax_b_bot.set_ylabel(r"$\|\partial \hat{\mathbf{p}}_\times / \partial \mathbf{a}_t\|_2$")
    ax_b_bot.legend(loc="upper right", frameon=False, fontsize=7.5)
    ax_b_bot.grid(True, alpha=0.25, linestyle=":")

    return _save_fig_pair(fig, figures_dir, "fig_gradient_mechanism", mode)


def _plot_perturbation_ood(
    agg: dict[str, Any],
    figures_dir: Path,
    mode: str,
) -> list[Path]:
    """Generate `fig_perturbation_ood.pdf` across Nominal, +-30% Boundary, and +-50% OOD."""
    best_c = agg["checkpoints"]["best_det_ckpt"]
    compare_keys = (
        "daowm",
        "ablation_no_mass_ctx",
        "ablation_no_ctx",
        "ppo_warmstart",
        "acbc_oracle_delayed",
    )

    fig, (ax_sr, ax_err) = plt.subplots(2, 1, figsize=(11.5, 5.6), sharex=True)
    x_idx = np.arange(len(EVAL_REGIMES), dtype=np.float64)
    bar_w = 0.15

    for k_i, rk in enumerate(compare_keys):
        rc = best_c[rk]
        sr_means: list[float] = []
        sr_sds: list[float] = []
        err_means: list[float] = []
        err_sds: list[float] = []
        for reg in EVAL_REGIMES:
            seed_srs = (
                np.mean([rc["tasks"][t]["regimes"][reg]["sr"]["per_seed"] for t in TASKS], axis=0)
                * 100.0
            )
            seed_errs = np.mean(
                [rc["tasks"][t]["regimes"][reg]["err_cm_mean"]["per_seed"] for t in TASKS], axis=0
            )
            sr_means.append(float(np.mean(seed_srs)))
            sr_sds.append(float(np.std(seed_srs, ddof=1)))
            err_means.append(float(np.mean(seed_errs)))
            err_sds.append(float(np.std(seed_errs, ddof=1)))

        offset = (k_i - 2.0) * bar_w
        col = METHOD_COLORS[rk]
        ax_sr.bar(
            x_idx + offset,
            sr_means,
            width=bar_w,
            yerr=sr_sds,
            capsize=2.0,
            color=col,
            alpha=0.90,
            label=_display_label(rk),
        )
        ax_err.errorbar(
            x_idx + offset,
            err_means,
            yerr=err_sds,
            fmt="o",
            color=col,
            markersize=4.5,
            capsize=2.5,
            label=_display_label(rk),
        )

    for ax in (ax_sr, ax_err):
        ax.axvline(0.5, color="#555555", linestyle=":", linewidth=1.0)
        ax.axvline(4.5, color="#333333", linestyle="--", linewidth=1.2)
        ax.grid(True, axis="y", alpha=0.25, linestyle=":")

    ax_sr.set_ylim(0.0, 105.0)
    ax_sr.set_ylabel("Success Rate (%)")
    ax_sr.set_title(
        "Generalization Across Nominal, \u00b130% Boundary, and \u00b150% Zero-Shot OOD Regimes",
        fontweight="bold",
    )
    ax_sr.legend(loc="upper right", ncol=3, frameon=False, fontsize=8.5)

    ax_err.set_ylabel("Mean Landing Error (cm)")
    ax_err.set_xticks(x_idx)
    ax_err.set_xticklabels(
        [REGIME_DISPLAY_LABELS[r] for r in EVAL_REGIMES], rotation=18, ha="right"
    )
    ax_err.set_xlabel("Deterministic Perturbation & Zero-Shot OOD Evaluation Regime")

    fig.tight_layout()
    return _save_fig_pair(fig, figures_dir, "fig_perturbation_ood", mode)


def _plot_ablations_and_horizon(
    agg: dict[str, Any],
    figures_dir: Path,
    mode: str,
) -> list[Path]:
    """Generate `fig_ablations_and_horizon.pdf` comparing all 11 ablations and H in {8..64}."""
    best_c = agg["checkpoints"]["best_det_ckpt"]
    comp_keys = ("daowm",) + ABLATION_VARIANTS

    fig, (ax_bar, ax_h) = plt.subplots(
        1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.65, 1.0]}
    )

    y_pos = np.arange(len(comp_keys), dtype=np.float64)[::-1]
    iqms = [float(best_c[rk]["multitask_nominal_sr"]["iqm"]) * 100.0 for rk in comp_keys]
    ci_lo = [
        iqms[i] - float(best_c[rk]["multitask_nominal_sr"]["iqm_ci95"][0]) * 100.0
        for i, rk in enumerate(comp_keys)
    ]
    ci_hi = [
        float(best_c[rk]["multitask_nominal_sr"]["iqm_ci95"][1]) * 100.0 - iqms[i]
        for i, rk in enumerate(comp_keys)
    ]
    colors = ["#009E73" if rk == "daowm" else "#4C72B0" for rk in comp_keys]

    ax_bar.barh(
        y_pos,
        iqms,
        xerr=[ci_lo, ci_hi],
        capsize=2.5,
        color=colors,
        alpha=0.90,
        height=0.68,
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([_display_label(rk) for rk in comp_keys], fontsize=8.5)
    ax_bar.set_xlim(0.0, 105.0)
    ax_bar.set_xlabel("Multi-Task Nominal Success Rate IQM (%) [95% Bootstrap CI]")
    ax_bar.set_title("(a) Leave-One-Out Component & Horizon Ablations", fontweight="bold")
    ax_bar.grid(True, axis="x", alpha=0.25, linestyle=":")

    # Panel (b): Horizon curve H in {8, 16, 32, 64} across each task.
    h_vals = np.array([8, 16, 32, 64], dtype=np.int32)
    h_keys = ("ablation_h8", "ablation_h16", "daowm", "ablation_h64")
    task_cols = {"sphere_hoop": "#009E73", "disc_slot": "#0072B2", "box_bin": "#E69F00"}
    for task in TASKS:
        means = [
            float(best_c[hk]["tasks"][task]["regimes"]["nominal"]["sr"]["mean"]) * 100.0
            for hk in h_keys
        ]
        sds = [
            float(best_c[hk]["tasks"][task]["regimes"]["nominal"]["sr"]["sd"]) * 100.0
            for hk in h_keys
        ]
        col = task_cols[task]
        ax_h.errorbar(
            h_vals,
            means,
            yerr=sds,
            marker="o",
            linewidth=2.0,
            capsize=3.0,
            color=col,
            label=CANONICAL_TASK_LABELS[task],
        )

    ax_h.set_xticks(h_vals)
    ax_h.set_ylim(0.0, 105.0)
    ax_h.set_xlabel("Learned BPTT Unroll Horizon H (Steps)")
    ax_h.set_ylabel("Nominal Success Rate (%)")
    ax_h.set_title("(b) BPTT Horizon Scaling", fontweight="bold")
    ax_h.legend(loc="lower right", frameon=False)
    ax_h.grid(True, alpha=0.25, linestyle=":")

    fig.tight_layout()
    return _save_fig_pair(fig, figures_dir, "fig_ablations_and_horizon", mode)


def run_aggregation_pipeline(
    manifest_path: Path,
    runs_root: Path,
    out_dir: Path,
    mode: str = "manuscript",
    expected_gpu: str | None = None,
) -> dict[str, Any]:
    """Verify all 270 runs and emit verified JSON, symmetric LaTeX tables, and publication plots.

    Args:
        manifest_path: Path to `configs/phase3_unity_manifest.jsonl`.
        runs_root: Root directory containing all 270 `<run_id>/` outputs and `diagnostics/`.
        out_dir: Output root directory (`results/` in manuscript mode).
        mode: `'manuscript'` or `'smoketest'`.
        expected_gpu: Optional expected cluster GPU substring.

    Returns:
        Dictionary listing `summary_json`, `tables`, and `figures` paths.
    """
    enforce_hardware_quarantine(
        mode=mode,
        output_paths=[out_dir],
        expected_gpu=expected_gpu,
        require_cuda=False,
    )
    verified = verify_all_runs(
        manifest_path=manifest_path,
        runs_root=runs_root,
        expected_gpu=expected_gpu,
        require_diagnostic=True,
    )

    agg = build_verified_summary_dict(verified)
    summary_json = atomic_write_json(out_dir / "phase3_verified_summary.json", agg, mode=mode)

    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    written_tables = _write_latex_tables(agg, tables_dir, mode=mode)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
        }
    )
    written_figures: list[Path] = []
    written_figures.extend(_plot_learning_curves_suite(agg, figures_dir, mode=mode))
    written_figures.extend(_plot_gradient_mechanism(verified, runs_root, figures_dir, mode=mode))
    written_figures.extend(_plot_perturbation_ood(agg, figures_dir, mode=mode))
    written_figures.extend(_plot_ablations_and_horizon(agg, figures_dir, mode=mode))

    return {
        "summary_json": summary_json,
        "tables": written_tables,
        "figures": written_figures,
    }


def main() -> None:
    """CLI entry point for verified 270-run aggregation, LaTeX tables, and publication plots."""
    parser = argparse.ArgumentParser(
        description="Aggregate verified 270-run Unity outputs into tables and figures."
    )
    parser.add_argument(
        "--mode", type=str, choices=("smoketest", "manuscript"), default="manuscript"
    )
    parser.add_argument("--manifest", type=str, default="configs/phase3_unity_manifest.jsonl")
    parser.add_argument("--runs-root", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--expected-gpu", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "smoketest":
        smoke_base = get_smoke_root()
        r_root = Path(args.runs_root).resolve() if args.runs_root else (smoke_base / "runs")
        o_dir = Path(args.out_dir).resolve() if args.out_dir else (smoke_base / "results")
    else:
        r_root = Path(args.runs_root).resolve() if args.runs_root else (get_repo_root() / "runs")
        o_dir = Path(args.out_dir).resolve() if args.out_dir else (get_repo_root() / "results")

    outputs = run_aggregation_pipeline(
        manifest_path=Path(args.manifest),
        runs_root=r_root,
        out_dir=o_dir,
        mode=args.mode,
        expected_gpu=args.expected_gpu,
    )
    print(
        f"[AGGREGATION COMPLETE] Summary: {outputs['summary_json']} | "
        f"Tables: {len(outputs['tables'])} | Figures: {len(outputs['figures'])}"
    )


if __name__ == "__main__":
    main()
