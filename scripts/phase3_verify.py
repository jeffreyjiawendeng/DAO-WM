"""Hard provenance, completeness, and single-GPU homogeneity verifier for 270-run outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from dao_wm.utils.contracts import (
    EVAL_POINTS_PER_RUN,
    MANIFEST_TOTAL_JOBS,
    get_work_root,
    load_and_validate_manifest,
    load_and_validate_metrics_history,
    validate_eval_summary,
)


def verify_all_runs(
    manifest_path: Path | str = "configs/phase3_unity_manifest.jsonl",
    runs_root: Path | str | None = None,
    expected_gpu: str | None = None,
    require_diagnostic: bool = True,
) -> dict[str, Any]:
    """Validate 270/270 run completion, 21-row curves, zero 5090 records, and single-GPU/SHA parity.

    Args:
        manifest_path: Path to `configs/phase3_unity_manifest.jsonl`.
        runs_root: Root directory containing `<run_id>/` outputs and `diagnostics/`.
        expected_gpu: Optional expected GPU substring (e.g. `'L40S'`).
        require_diagnostic: If True, also validate `diagnostics/gradient_trust_unity.json`.

    Returns:
        Dictionary containing validated `manifest_entries`, `histories`, `summaries`,
        `diagnostic`, `gpu_name`, and `git_sha`.

    Raises:
        RuntimeError: With missing or mismatched `manifest_idx` diagnostics if any check fails.
    """
    r_root = Path(runs_root).resolve() if runs_root is not None else get_work_root("runs")
    entries = load_and_validate_manifest(manifest_path, require_full_270=True)
    if len(entries) != MANIFEST_TOTAL_JOBS:
        raise RuntimeError(
            f"Manifest completeness error: expected {MANIFEST_TOTAL_JOBS} rows, got {len(entries)}."
        )

    missing_indices: list[int] = []
    malformed_errors: list[str] = []
    quarantine_violations: list[str] = []

    gpu_by_idx: dict[int, str] = {}
    sha_by_idx: dict[int, str] = {}
    histories_by_run: dict[str, list[dict[str, Any]]] = {}
    summaries_by_run: dict[str, dict[str, Any]] = {}

    for entry in entries:
        idx = int(entry["manifest_idx"])
        run_id = str(entry["run_id"])
        tot_iters = int(entry["total_iters"])
        method = str(entry["method"])

        run_dir = r_root / run_id
        summary_path = run_dir / "eval_summary.json"
        history_path = run_dir / "metrics_history.jsonl"

        if not summary_path.exists() or not history_path.exists():
            missing_indices.append(idx)
            continue

        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if "5090" in str(summary.get("gpu_name", "")):
                quarantine_violations.append(
                    f"idx={idx} ({run_id}): forbidden 5090 gpu_name={summary.get('gpu_name')!r}"
                )
            validate_eval_summary(
                summary,
                expected_run_id=run_id,
                expected_manifest_idx=idx,
                expected_total_iters=tot_iters,
                require_laas=(method == "acbc_oracle_delayed"),
                forbid_5090=True,
            )

            rows = load_and_validate_metrics_history(
                history_path,
                expected_run_id=run_id,
                expected_total_iters=tot_iters,
                expected_points=EVAL_POINTS_PER_RUN,
                forbid_5090=True,
            )
        except Exception as exc:
            if "5090" in str(exc):
                quarantine_violations.append(f"idx={idx} ({run_id}): {exc}")
            else:
                malformed_errors.append(f"idx={idx} ({run_id}): {exc}")
            continue

        run_gpus = {str(summary["gpu_name"])} | {str(r["gpu_name"]) for r in rows}
        run_shas = {str(summary["git_sha"])} | {str(r["git_sha"]) for r in rows}

        npz_path = run_dir / "representative_rollout.npz"
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as archive:
                if "gpu_name" in archive:
                    npz_gpu = str(archive["gpu_name"].item())
                    if "5090" in npz_gpu:
                        quarantine_violations.append(
                            f"idx={idx} ({run_id}) rollout.npz: forbidden 5090 gpu_name={npz_gpu!r}"
                        )
                    run_gpus.add(npz_gpu)
                if "git_sha" in archive:
                    run_shas.add(str(archive["git_sha"].item()))

        if len(run_gpus) != 1:
            malformed_errors.append(
                f"idx={idx} ({run_id}): inconsistent intra-run gpu_name values {sorted(run_gpus)}"
            )
            continue
        if len(run_shas) != 1:
            malformed_errors.append(
                f"idx={idx} ({run_id}): inconsistent intra-run git_sha values {sorted(run_shas)}"
            )
            continue

        gpu_by_idx[idx] = next(iter(run_gpus))
        sha_by_idx[idx] = next(iter(run_shas))
        histories_by_run[run_id] = rows
        summaries_by_run[run_id] = summary

    diag_data: dict[str, Any] | None = None
    diag_path = r_root / "diagnostics" / "gradient_trust_unity.json"
    if require_diagnostic:
        if not diag_path.exists():
            malformed_errors.append(f"Missing diagnostic file: {diag_path}")
        else:
            try:
                diag_data = json.loads(diag_path.read_text(encoding="utf-8"))
                d_gpu = str(diag_data.get("gpu_name", ""))
                d_sha = str(diag_data.get("git_sha", ""))
                if not d_gpu or not d_sha:
                    malformed_errors.append("Diagnostic JSON missing gpu_name or git_sha.")
                elif "5090" in d_gpu:
                    quarantine_violations.append(
                        f"diagnostic ({diag_path}): forbidden 5090 gpu_name={d_gpu!r}"
                    )
                if "stages" not in diag_data or not isinstance(diag_data["stages"], dict):
                    malformed_errors.append("Diagnostic JSON missing 'stages' dictionary.")
            except Exception as exc:
                malformed_errors.append(f"Diagnostic JSON parse failure: {exc}")

    errors: list[str] = []
    if quarantine_violations:
        errors.append(
            "HARDWARE QUARANTINE VIOLATION (RTX 5090 detected in runs/):\n  "
            + "\n  ".join(quarantine_violations)
        )
    if missing_indices:
        errors.append(
            f"INCOMPLETE MANIFEST ({len(missing_indices)} of {MANIFEST_TOTAL_JOBS} missing): "
            f"indices={missing_indices}"
        )
    if malformed_errors:
        errors.append("SCHEMA / COMPLETENESS ERRORS:\n  " + "\n  ".join(malformed_errors))

    all_gpus = set(gpu_by_idx.values())
    all_shas = set(sha_by_idx.values())
    if diag_data is not None:
        if diag_data.get("gpu_name"):
            all_gpus.add(str(diag_data["gpu_name"]))
        if diag_data.get("git_sha"):
            all_shas.add(str(diag_data["git_sha"]))

    if len(all_gpus) > 1:
        by_gpu: dict[str, list[int]] = {}
        for idx, g in gpu_by_idx.items():
            by_gpu.setdefault(g, []).append(idx)
        breakdown = ", ".join(f"{g!r}: {len(ix)} runs (e.g. {ix[:5]})" for g, ix in by_gpu.items())
        errors.append(
            f"GPU HOMOGENEITY VIOLATION: found {len(all_gpus)} distinct GPUs [{breakdown}]"
        )
    elif len(all_gpus) == 1 and expected_gpu:
        sole_gpu = next(iter(all_gpus))
        if expected_gpu.lower() not in sole_gpu.lower():
            errors.append(
                f"EXPECTED GPU MISMATCH: expected substring {expected_gpu!r}, found {sole_gpu!r}."
            )

    if len(all_shas) > 1:
        by_sha: dict[str, list[int]] = {}
        for idx, s in sha_by_idx.items():
            by_sha.setdefault(s, []).append(idx)
        breakdown = ", ".join(f"{s!r}: {len(ix)} runs (e.g. {ix[:5]})" for s, ix in by_sha.items())
        errors.append(
            f"GIT SHA HOMOGENEITY VIOLATION: found {len(all_shas)} distinct commits [{breakdown}]"
        )

    if errors:
        raise RuntimeError("\n".join(errors))

    pinned_gpu = next(iter(all_gpus))
    pinned_sha = next(iter(all_shas))
    return {
        "manifest_entries": entries,
        "histories": histories_by_run,
        "summaries": summaries_by_run,
        "diagnostic": diag_data,
        "gpu_name": pinned_gpu,
        "git_sha": pinned_sha,
    }


def main() -> None:
    """CLI entry point for the 270-run provenance and homogeneity gate."""
    parser = argparse.ArgumentParser(
        description="Verify 270/270 run completion, single-GPU homogeneity, and single-SHA parity."
    )
    parser.add_argument("--manifest", type=str, default="configs/phase3_unity_manifest.jsonl")
    parser.add_argument("--runs-root", type=str, default=None)
    parser.add_argument("--expected-gpu", type=str, default=None)
    parser.add_argument("--skip-diagnostic", action="store_true")
    args = parser.parse_args()

    try:
        verified = verify_all_runs(
            manifest_path=Path(args.manifest),
            runs_root=Path(args.runs_root) if args.runs_root else None,
            expected_gpu=args.expected_gpu,
            require_diagnostic=(not args.skip_diagnostic),
        )
    except Exception as exc:
        print(f"[VERIFICATION FAILED]\n{exc}", file=sys.stderr)
        sys.exit(1)

    n_runs = len(verified["summaries"])
    n_div = sum(1 for s in verified["summaries"].values() if str(s.get("status")) == "DIVERGED")
    print(
        f"[VERIFICATION PASSED] {n_runs}/{MANIFEST_TOTAL_JOBS} runs verified | "
        f"GPU: {verified['gpu_name']} | Git SHA: {verified['git_sha']} | "
        f"Diverged seeds: {n_div}"
    )


if __name__ == "__main__":
    main()
