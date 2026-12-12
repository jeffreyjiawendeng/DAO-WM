"""Execution contracts, hardware quarantine enforcement, global constants, and JSON validators."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

HARDWARE_QUARANTINE_MSG: str = (
    "Hardware Quarantine Violation: RTX 5090 cannot produce manuscript data."
)

PINNED_UNITY_GPU: str = "NVIDIA L40S"
SEEDS: list[int] = [42, 1024, 2026, 4096, 8192]
N_SEEDS: int = len(SEEDS)
TASKS: list[str] = ["sphere_hoop", "disc_slot", "box_bin"]
N_WORLDS: int = 4096

ONLINE_ITERS_DAOWM: int = 4000
ONLINE_ITERS_PPO: int = 12000
OFFLINE_ITERS_BC: int = 4000
EVAL_POINTS_PER_RUN: int = 21

CURVE_EVAL_EPISODES: int = 256
CURVE_EVAL_SEED_BASE: int = 10000

FINAL_EVAL_EPISODES: int = 1000
FINAL_EVAL_SEED_BASE: int = 20000

MANIFEST_TOTAL_JOBS: int = 270
ACTIVE_CONTEXT_DIM: int = 2

EVAL_REGIMES: tuple[str, ...] = (
    "nominal",
    "mass_plus30",
    "mass_minus30",
    "drag_plus30",
    "combined_30",
    "ood_mass_plus50",
    "ood_mass_minus50",
    "ood_drag_plus50",
    "ood_combined_50",
)

CANONICAL_TASK_LABELS: dict[str, str] = {
    "sphere_hoop": "Sphere-Hoop",
    "disc_slot": "Disc-Slot",
    "box_bin": "Box-Bin",
}

CANONICAL_METHOD_LABELS: dict[str, str] = {
    "daowm": "DAO-WM",
    "ppo_warmstart": "PPO + BC Warm-Start",
    "ppo_scratch": "PPO",
    "bc_oracle_closedloop": "BC (Oracle, 0 ms)",
    "acbc_oracle_nodelay": "AC-BC (Oracle, 0 ms)",
    "acbc_oracle_delayed": "AC-BC (Oracle, 80 ms)",
    "acbc_oracle_delayed_laas": "AC-BC (Oracle, 80 ms, LAAS)",
    "acbc_scripted_delayed": "AC-BC (Scripted, 80 ms)",
}

CANONICAL_ABLATION_LABELS: dict[str, str] = {
    "ablation_no_structure": "w/o Structure",
    "ablation_no_grasp_gate": "w/o Grasp Gate (\u03b3 = 1)",
    "ablation_alt_continuation": "Alt. Continuation",
    "ablation_no_continuation": "w/o Continuation",
    "ablation_no_clip": "w/o Cotangent Clip (\u03ba = \u221e)",
    "ablation_no_muon": "w/o Muon (AdamW)",
    "ablation_no_mass_ctx": "w/o Mass Context (m\u0303 = 0)",
    "ablation_no_ctx": "w/o Context (\u03be = 0)",
    "ablation_h8": "Horizon H = 8",
    "ablation_h16": "Horizon H = 16",
    "ablation_h64": "Horizon H = 64",
}

ALL_VARIANT_LABELS: dict[str, str] = {
    "full": "DAO-WM",
    **CANONICAL_METHOD_LABELS,
    **CANONICAL_ABLATION_LABELS,
}

ABLATION_VARIANTS: tuple[str, ...] = tuple(CANONICAL_ABLATION_LABELS.keys())


def get_repo_root() -> Path:
    """Resolve the root directory of the repository.

    Returns:
        Absolute Path pointing to the repository root.
    """
    env_root = os.environ.get("DAO_WM_ROOT")
    if env_root:
        candidate = Path(env_root).resolve()
        if candidate.exists():
            return candidate
    return Path(__file__).resolve().parents[3]


def get_smoke_root() -> Path:
    """Return the external temporary directory reserved for local smoke verification.

    Returns:
        Absolute Path `<TEMPDIR>/daowm_phase3_smoke` outside the repository tree.
    """
    return (Path(tempfile.gettempdir()) / "daowm_phase3_smoke").resolve()


def get_work_root(default_subdir: str | None = None) -> Path:
    """Resolve the cluster scratch workspace root from environment variables or repository root.

    Args:
        default_subdir: Optional subdirectory appended to the resolved work root.

    Returns:
        Resolved Path for data, checkpoints, or run outputs.
    """
    raw = os.environ.get("DAO_WM_WORK_ROOT")
    base = Path(raw).resolve() if raw else get_repo_root()
    return (base / default_subdir).resolve() if default_subdir else base


def get_current_gpu_name() -> str:
    """Query the active CUDA device 0 model name or return `'CPU'` if CUDA is unavailable.

    Returns:
        Device model string.
    """
    if torch.cuda.is_available():
        return str(torch.cuda.get_device_name(0))
    return "CPU"


def get_git_sha(repo_root: Path | None = None) -> str:
    """Query the short Git commit SHA of the active repository checkout.

    Args:
        repo_root: Optional repository root override.

    Returns:
        Short hexadecimal Git commit identifier, or `'unknown'` if unavailable.
    """
    cwd = str(repo_root or get_repo_root())
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
        sha = proc.stdout.strip()
        return sha if sha else "unknown"
    except Exception:
        return "unknown"


def _is_subpath(path: Path, parent: Path) -> bool:
    """Return True if `path` equals `parent` or resides inside `parent`."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def enforce_hardware_quarantine(
    mode: str,
    output_paths: Sequence[Path | str] | Path | str | None = None,
    expected_gpu: str | None = None,
    gpu_name_override: str | None = None,
    require_cuda: bool = True,
) -> str:
    """Enforce workstation GPU quarantine and cluster GPU homogeneity invariants.

    Raises `RuntimeError` with `HARDWARE_QUARANTINE_MSG` whenever an RTX 5090 device
    attempts `--mode manuscript` execution or attempts to write under `runs/` or `results/`
    (or anywhere outside the system temporary directory).

    Args:
        mode: Execution mode (`'smoketest'` or `'manuscript'`).
        output_paths: Optional target output file or directory path(s) to validate.
        expected_gpu: Optional case-insensitive GPU model substring required in manuscript mode.
        gpu_name_override: Optional synthetic GPU name used strictly for unit testing.
        require_cuda: Whether an active CUDA GPU must be bound on the current host (True for
            simulation/training workers; False for CPU login-node aggregation after provenance
            verification of recorded GPU metadata).

    Returns:
        Verified active GPU device name string.
    """
    if mode not in ("smoketest", "manuscript"):
        raise ValueError(f"Invalid execution mode {mode!r}; expected 'smoketest' or 'manuscript'.")

    gpu_name = gpu_name_override if gpu_name_override is not None else get_current_gpu_name()
    on_5090 = "5090" in gpu_name

    paths_list: list[Path] = []
    raw_paths: list[Path] = []
    if output_paths is not None:
        if isinstance(output_paths, (str, Path)):
            raw_paths = [Path(output_paths)]
        else:
            raw_paths = [Path(p) for p in output_paths]
        paths_list = [p.resolve() for p in raw_paths]

    if on_5090:
        if mode == "manuscript":
            raise RuntimeError(HARDWARE_QUARANTINE_MSG)

        repo_root = get_repo_root().resolve()
        temp_root = Path(tempfile.gettempdir()).resolve()
        for raw_p, res_p in zip(raw_paths, paths_list, strict=True):
            raw_parts = raw_p.parts
            if raw_parts and raw_parts[0] in ("runs", "results"):
                raise RuntimeError(HARDWARE_QUARANTINE_MSG)
            if _is_subpath(res_p, repo_root / "runs") or _is_subpath(res_p, repo_root / "results"):
                raise RuntimeError(HARDWARE_QUARANTINE_MSG)
            if _is_subpath(res_p, repo_root):
                raise RuntimeError(HARDWARE_QUARANTINE_MSG)
            if not _is_subpath(res_p, temp_root):
                raise RuntimeError(HARDWARE_QUARANTINE_MSG)

    if mode == "manuscript" and require_cuda:
        if gpu_name_override is None and not torch.cuda.is_available():
            raise RuntimeError("Manuscript execution requires a CUDA-capable cluster GPU.")
        if expected_gpu and expected_gpu.lower() not in gpu_name.lower():
            raise RuntimeError(
                f"GPU Homogeneity Violation: expected {expected_gpu!r}, bound GPU is {gpu_name!r}."
            )

    return gpu_name


def validate_output_write(
    target_path: Path | str,
    mode: str = "manuscript",
    gpu_name_override: str | None = None,
) -> Path:
    """Validate that writing to `target_path` obeys the hardware quarantine before I/O.

    Args:
        target_path: Destination file or directory path.
        mode: Active execution mode (`'smoketest'` or `'manuscript'`).
        gpu_name_override: Optional synthetic GPU name for unit testing.

    Returns:
        Resolved destination Path.
    """
    p = Path(target_path)
    gpu_name = gpu_name_override if gpu_name_override is not None else get_current_gpu_name()
    if "5090" in gpu_name:
        enforce_hardware_quarantine(
            mode=mode,
            output_paths=[p],
            gpu_name_override=gpu_name,
        )
    return p.resolve()


def atomic_write_json(
    target_path: Path | str,
    payload: dict[str, Any],
    mode: str = "manuscript",
    gpu_name_override: str | None = None,
) -> Path:
    """Atomically serialize a dictionary to UTF-8 JSON after hardware quarantine verification.

    Args:
        target_path: Destination `.json` file path.
        payload: JSON-serializable dictionary.
        mode: Active execution mode (`'smoketest'` or `'manuscript'`).
        gpu_name_override: Optional synthetic GPU name for unit testing.

    Returns:
        Resolved path to the written JSON file.
    """
    out_path = validate_output_write(target_path, mode=mode, gpu_name_override=gpu_name_override)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def _require_finite_number(obj: MappingLike, key: str, context: str) -> float:
    """Assert `obj[key]` is a finite int or float (excluding bool) and return float."""
    if key not in obj:
        raise ValueError(f"{context}: missing required numeric key {key!r}.")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{context}: key {key!r} must be numeric, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{context}: key {key!r} must be finite, got {val!r}.")
    return fval


def _require_int(obj: MappingLike, key: str, context: str) -> int:
    """Assert `obj[key]` is a non-boolean integer and return int."""
    if key not in obj:
        raise ValueError(f"{context}: missing required integer key {key!r}.")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{context}: key {key!r} must be int, got {type(val).__name__}.")
    return int(val)


def _require_nonempty_str(obj: MappingLike, key: str, context: str) -> str:
    """Assert `obj[key]` is a non-empty string and return str."""
    if key not in obj:
        raise ValueError(f"{context}: missing required string key {key!r}.")
    val = obj[key]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{context}: key {key!r} must be a non-empty string.")
    return val


MappingLike = dict[str, Any]


def validate_manifest_entry(
    entry: dict[str, Any],
    expected_idx: int | None = None,
) -> None:
    """Validate a single job record against Contract A (`phase3_unity_manifest.jsonl`).

    Args:
        entry: Parsed JSON dictionary for one manifest line.
        expected_idx: Optional expected zero-based `manifest_idx`.
    """
    ctx = f"ContractA(idx={entry.get('manifest_idx', '?')})"
    required_keys = {
        "manifest_idx",
        "run_id",
        "suite",
        "method",
        "variant",
        "task",
        "seed",
        "total_iters",
        "eval_every",
        "config_overrides",
    }
    missing = required_keys - set(entry.keys())
    if missing:
        raise ValueError(f"{ctx}: missing keys {sorted(missing)}.")

    idx = _require_int(entry, "manifest_idx", ctx)
    if expected_idx is not None and idx != expected_idx:
        raise ValueError(f"{ctx}: expected manifest_idx={expected_idx}, got {idx}.")

    _require_nonempty_str(entry, "run_id", ctx)
    suite = _require_nonempty_str(entry, "suite", ctx)
    if suite not in ("main_benchmark", "ablation"):
        raise ValueError(f"{ctx}: invalid suite {suite!r}.")

    _require_nonempty_str(entry, "method", ctx)
    _require_nonempty_str(entry, "variant", ctx)
    task = _require_nonempty_str(entry, "task", ctx)
    if task not in TASKS:
        raise ValueError(f"{ctx}: unknown task {task!r}; expected one of {TASKS}.")

    seed = _require_int(entry, "seed", ctx)
    if seed not in SEEDS:
        raise ValueError(f"{ctx}: seed {seed} not in frozen SEEDS {SEEDS}.")

    total_iters = _require_int(entry, "total_iters", ctx)
    eval_every = _require_int(entry, "eval_every", ctx)
    if total_iters <= 0 or eval_every <= 0 or total_iters % eval_every != 0:
        raise ValueError(f"{ctx}: invalid total_iters={total_iters}, eval_every={eval_every}.")
    if (total_iters // eval_every) + 1 != EVAL_POINTS_PER_RUN:
        raise ValueError(
            f"{ctx}: expected {EVAL_POINTS_PER_RUN} eval points, got "
            f"{(total_iters // eval_every) + 1}."
        )
    if not isinstance(entry["config_overrides"], dict):
        raise ValueError(f"{ctx}: config_overrides must be a JSON object.")


def load_and_validate_manifest(
    manifest_path: Path | str,
    require_full_270: bool = True,
) -> list[dict[str, Any]]:
    """Load and validate every line of a Contract A JSONL execution manifest.

    Args:
        manifest_path: Path to `phase3_unity_manifest.jsonl`.
        require_full_270: If True, assert the manifest contains exactly 270 unique jobs `0..269`.

    Returns:
        Ordered list of validated manifest dictionaries.
    """
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if require_full_270 and len(lines) != MANIFEST_TOTAL_JOBS:
        raise ValueError(f"ContractA: expected {MANIFEST_TOTAL_JOBS} lines, found {len(lines)}.")

    entries: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()
    for i, raw in enumerate(lines):
        rec = json.loads(raw)
        validate_manifest_entry(rec, expected_idx=i if require_full_270 else None)
        rid = str(rec["run_id"])
        if rid in seen_run_ids:
            raise ValueError(f"ContractA: duplicate run_id {rid!r} at line {i}.")
        seen_run_ids.add(rid)
        entries.append(rec)
    return entries


def validate_metrics_history_row(
    row: dict[str, Any],
    forbid_5090: bool = False,
) -> None:
    """Validate a single checkpoint record against Contract B (`metrics_history.jsonl`).

    Args:
        row: Parsed JSON dictionary for one curve checkpoint.
        forbid_5090: If True, raise ValueError if `'5090'` appears in `gpu_name`.
    """
    ctx = f"ContractB(run={row.get('run_id', '?')}, iter={row.get('iter', '?')})"
    required_keys = {
        "run_id",
        "git_sha",
        "gpu_name",
        "iter",
        "env_steps",
        "train_wall_sec",
        "compile_wall_sec",
        "ms_per_iter_window",
        "det_eval_sr",
        "det_feasible_sr",
        "det_landing_err_cm",
        "rolling_noisy_train_sr",
    }
    missing = required_keys - set(row.keys())
    if missing:
        raise ValueError(f"{ctx}: missing keys {sorted(missing)}.")

    _require_nonempty_str(row, "run_id", ctx)
    _require_nonempty_str(row, "git_sha", ctx)
    gpu_name = _require_nonempty_str(row, "gpu_name", ctx)
    if forbid_5090 and "5090" in gpu_name:
        raise ValueError(f"{ctx}: forbidden RTX 5090 provenance detected in {gpu_name!r}.")

    it = _require_int(row, "iter", ctx)
    steps = _require_int(row, "env_steps", ctx)
    if it < 0 or steps < 0:
        raise ValueError(f"{ctx}: iter and env_steps must be non-negative.")

    wall = _require_finite_number(row, "train_wall_sec", ctx)
    comp = _require_finite_number(row, "compile_wall_sec", ctx)
    ms_win = _require_finite_number(row, "ms_per_iter_window", ctx)
    sr = _require_finite_number(row, "det_eval_sr", ctx)
    fsr = _require_finite_number(row, "det_feasible_sr", ctx)
    err = _require_finite_number(row, "det_landing_err_cm", ctx)
    noisy_sr = _require_finite_number(row, "rolling_noisy_train_sr", ctx)

    if wall < 0.0 or comp < 0.0 or ms_win < 0.0 or err < 0.0:
        raise ValueError(f"{ctx}: timing and error metrics must be non-negative.")
    if not (0.0 <= sr <= 1.0) or not (0.0 <= fsr <= 1.0) or not (0.0 <= noisy_sr <= 1.0):
        raise ValueError(f"{ctx}: success rates must lie in [0.0, 1.0].")
    if fsr > sr + 1e-6:
        raise ValueError(f"{ctx}: det_feasible_sr ({fsr}) cannot exceed det_eval_sr ({sr}).")


def load_and_validate_metrics_history(
    history_path: Path | str,
    expected_run_id: str | None = None,
    expected_total_iters: int | None = None,
    expected_points: int = EVAL_POINTS_PER_RUN,
    forbid_5090: bool = False,
) -> list[dict[str, Any]]:
    """Load and validate an ordered Contract B `metrics_history.jsonl` file.

    Args:
        history_path: Path to `metrics_history.jsonl`.
        expected_run_id: Optional `run_id` string expected across all rows.
        expected_total_iters: Optional terminal iteration expected on the final row.
        expected_points: Expected number of checkpoint rows (default 21).
        forbid_5090: If True, reject any record whose `gpu_name` contains `'5090'`.

    Returns:
        Ordered list of validated checkpoint dictionaries.
    """
    path = Path(history_path)
    if not path.exists():
        raise FileNotFoundError(f"Metrics history file not found: {path}")

    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != expected_points:
        raise ValueError(f"ContractB({path}): expected {expected_points} rows, found {len(lines)}.")

    rows: list[dict[str, Any]] = []
    prev_iter = -1
    prev_wall = -1e-9
    for raw in lines:
        row = json.loads(raw)
        validate_metrics_history_row(row, forbid_5090=forbid_5090)
        if expected_run_id is not None and row["run_id"] != expected_run_id:
            raise ValueError(
                f"ContractB({path}): expected run_id={expected_run_id!r}, got {row['run_id']!r}."
            )
        cur_iter = int(row["iter"])
        cur_wall = float(row["train_wall_sec"])
        if cur_iter <= prev_iter:
            raise ValueError(f"ContractB({path}): non-monotonic iter {cur_iter} after {prev_iter}.")
        if cur_wall + 1e-6 < prev_wall:
            raise ValueError(
                f"ContractB({path}): decreasing train_wall_sec {cur_wall} after {prev_wall}."
            )
        prev_iter = cur_iter
        prev_wall = cur_wall
        rows.append(row)

    if int(rows[0]["iter"]) != 0:
        raise ValueError(f"ContractB({path}): first row must have iter=0, got {rows[0]['iter']}.")
    if expected_total_iters is not None and int(rows[-1]["iter"]) != expected_total_iters:
        raise ValueError(
            f"ContractB({path}): final row iter={rows[-1]['iter']} != {expected_total_iters}."
        )
    return rows


def _validate_regime_metrics(
    reg_data: dict[str, Any],
    context: str,
    require_laas: bool = False,
) -> None:
    """Validate per-regime metrics dictionary inside Contract C."""
    req = {
        "sr",
        "feasible_sr",
        "err_cm_mean",
        "err_cm_iqr",
        "peak_qdot_ratio_p99",
        "peak_tau_ratio_p99",
    }
    if require_laas:
        req = req | {"laas_sr", "laas_feasible_sr"}
    missing = req - set(reg_data.keys())
    if missing:
        raise ValueError(f"{context}: missing regime metric keys {sorted(missing)}.")

    sr = _require_finite_number(reg_data, "sr", context)
    fsr = _require_finite_number(reg_data, "feasible_sr", context)
    err_mean = _require_finite_number(reg_data, "err_cm_mean", context)
    qdot_p99 = _require_finite_number(reg_data, "peak_qdot_ratio_p99", context)
    tau_p99 = _require_finite_number(reg_data, "peak_tau_ratio_p99", context)

    if not (0.0 <= sr <= 1.0) or not (0.0 <= fsr <= 1.0):
        raise ValueError(f"{context}: sr and feasible_sr must lie in [0.0, 1.0].")
    if fsr > sr + 1e-6:
        raise ValueError(f"{context}: feasible_sr ({fsr}) exceeds sr ({sr}).")
    if err_mean < 0.0 or qdot_p99 < 0.0 or tau_p99 < 0.0:
        raise ValueError(f"{context}: error and kinodynamic ratio metrics must be non-negative.")

    iqr = reg_data["err_cm_iqr"]
    if not isinstance(iqr, list) or len(iqr) != 2:
        raise ValueError(f"{context}: err_cm_iqr must be a 2-element list [q25, q75].")
    q25 = float(iqr[0])
    q75 = float(iqr[1])
    if not (math.isfinite(q25) and math.isfinite(q75)) or q25 < 0.0 or q75 + 1e-6 < q25:
        raise ValueError(f"{context}: invalid err_cm_iqr {iqr!r}.")

    if require_laas:
        lsr = _require_finite_number(reg_data, "laas_sr", context)
        lfsr = _require_finite_number(reg_data, "laas_feasible_sr", context)
        if not (0.0 <= lsr <= 1.0) or not (0.0 <= lfsr <= 1.0) or lfsr > lsr + 1e-6:
            raise ValueError(
                f"{context}: invalid LAAS metrics laas_sr={lsr}, laas_feasible_sr={lfsr}."
            )


def validate_eval_summary(
    summary: dict[str, Any],
    expected_run_id: str | None = None,
    expected_manifest_idx: int | None = None,
    expected_total_iters: int | None = None,
    require_laas: bool = False,
    forbid_5090: bool = False,
) -> None:
    """Validate a Contract C `eval_summary.json` dictionary.

    Args:
        summary: Parsed `eval_summary.json` dictionary.
        expected_run_id: Optional expected `run_id`.
        expected_manifest_idx: Optional expected `manifest_idx`.
        expected_total_iters: Optional expected `completed_iters`.
        require_laas: If True, assert `laas_sr` and `laas_feasible_sr` exist in all regimes.
        forbid_5090: If True, reject any summary whose `gpu_name` contains `'5090'`.
    """
    ctx = f"ContractC(run={summary.get('run_id', '?')})"
    required_keys = {
        "run_id",
        "manifest_idx",
        "status",
        "diverged_at_iter",
        "git_sha",
        "gpu_name",
        "completed_iters",
        "total_train_gpu_hours",
        "gpu_hours_to_85_det_sr",
        "iters_to_85_det_sr",
        "inference_ms_batched64",
        "inference_ms_single1",
        "checkpoints",
    }
    missing = required_keys - set(summary.keys())
    if missing:
        raise ValueError(f"{ctx}: missing top-level keys {sorted(missing)}.")

    run_id = _require_nonempty_str(summary, "run_id", ctx)
    if expected_run_id is not None and run_id != expected_run_id:
        raise ValueError(f"{ctx}: expected run_id={expected_run_id!r}, got {run_id!r}.")

    m_idx = _require_int(summary, "manifest_idx", ctx)
    if expected_manifest_idx is not None and m_idx != expected_manifest_idx:
        raise ValueError(f"{ctx}: expected manifest_idx={expected_manifest_idx}, got {m_idx}.")

    status = _require_nonempty_str(summary, "status", ctx)
    if status not in ("COMPLETED", "DIVERGED"):
        raise ValueError(f"{ctx}: status must be 'COMPLETED' or 'DIVERGED', got {status!r}.")

    div_iter = summary["diverged_at_iter"]
    if status == "COMPLETED" and div_iter is not None:
        raise ValueError(f"{ctx}: COMPLETED run must have diverged_at_iter=None.")
    if status == "DIVERGED" and (isinstance(div_iter, bool) or not isinstance(div_iter, int)):
        raise ValueError(f"{ctx}: DIVERGED run must record integer diverged_at_iter.")

    _require_nonempty_str(summary, "git_sha", ctx)
    gpu_name = _require_nonempty_str(summary, "gpu_name", ctx)
    if forbid_5090 and "5090" in gpu_name:
        raise ValueError(f"{ctx}: forbidden RTX 5090 provenance detected in {gpu_name!r}.")

    comp_iters = _require_int(summary, "completed_iters", ctx)
    if expected_total_iters is not None and comp_iters != expected_total_iters:
        raise ValueError(f"{ctx}: completed_iters={comp_iters} != expected {expected_total_iters}.")

    gpu_h = _require_finite_number(summary, "total_train_gpu_hours", ctx)
    inf64 = _require_finite_number(summary, "inference_ms_batched64", ctx)
    inf1 = _require_finite_number(summary, "inference_ms_single1", ctx)
    if gpu_h < 0.0 or inf64 <= 0.0 or inf1 <= 0.0:
        raise ValueError(
            f"{ctx}: invalid GPU hours ({gpu_h}) or inference latency ({inf64}, {inf1})."
        )

    for opt_key in ("gpu_hours_to_85_det_sr", "iters_to_85_det_sr"):
        v = summary[opt_key]
        if v is not None:
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
            ):
                raise ValueError(f"{ctx}: {opt_key} must be finite numeric or null, got {v!r}.")

    ckpts = summary["checkpoints"]
    if not isinstance(ckpts, dict) or set(ckpts.keys()) != {"best_det_ckpt", "final_ckpt"}:
        raise ValueError(
            f"{ctx}: checkpoints must contain exactly 'best_det_ckpt' and 'final_ckpt'."
        )

    needs_laas = require_laas or ("acbc_oracle_delayed" in run_id)
    for ckpt_name in ("best_det_ckpt", "final_ckpt"):
        cdict = ckpts[ckpt_name]
        if not isinstance(cdict, dict):
            raise ValueError(f"{ctx}.{ckpt_name}: must be a JSON object.")
        _require_int(cdict, "selected_at_iter", f"{ctx}.{ckpt_name}")
        regimes = cdict.get("regimes")
        if not isinstance(regimes, dict):
            raise ValueError(f"{ctx}.{ckpt_name}: missing 'regimes' object.")
        missing_regs = set(EVAL_REGIMES) - set(regimes.keys())
        if missing_regs:
            raise ValueError(
                f"{ctx}.{ckpt_name}: missing evaluation regimes {sorted(missing_regs)}."
            )
        for reg_name in EVAL_REGIMES:
            reg_obj = regimes[reg_name]
            if not isinstance(reg_obj, dict):
                raise ValueError(f"{ctx}.{ckpt_name}.{reg_name}: must be a JSON object.")
            _validate_regime_metrics(
                reg_obj,
                context=f"{ctx}.{ckpt_name}.{reg_name}",
                require_laas=needs_laas,
            )
