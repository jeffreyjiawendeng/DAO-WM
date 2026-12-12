"""Deterministic generator for the 270-job Unity execution manifest (Contract A)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from dao_wm.utils.contracts import (
    MANIFEST_TOTAL_JOBS,
    OFFLINE_ITERS_BC,
    ONLINE_ITERS_DAOWM,
    ONLINE_ITERS_PPO,
    SEEDS,
    TASKS,
    get_repo_root,
    get_smoke_root,
    load_and_validate_manifest,
    validate_manifest_entry,
)


def resolve_continuation_modes(repo_root: Path) -> tuple[str, str]:
    """Read locked default and alternate continuation modes from smoke stamp or algo config.

    Args:
        repo_root: Repository root directory.

    Returns:
        Tuple of `(default_continuation_mode, alt_continuation_mode)`.
    """
    smoke_root = get_smoke_root()
    for fname in ("SMOKE_PASS.json", "continuation_lock.json"):
        stamp = smoke_root / fname
        if stamp.exists():
            data = json.loads(stamp.read_text(encoding="utf-8"))
            def_m = data.get("default_continuation_mode")
            alt_m = data.get("alt_continuation_mode")
            if def_m in ("learned_free_flight", "analytic_ode") and alt_m in (
                "learned_free_flight",
                "analytic_ode",
            ):
                return str(def_m), str(alt_m)

    algo_path = repo_root / "configs" / "algo" / "dao_wm.yaml"
    algo_cfg = yaml.safe_load(algo_path.read_text(encoding="utf-8"))
    def_mode = str(algo_cfg.get("policy", {}).get("continuation_mode", "learned_free_flight"))
    if def_mode not in ("learned_free_flight", "analytic_ode"):
        def_mode = "learned_free_flight"
    alt_mode = "analytic_ode" if def_mode == "learned_free_flight" else "learned_free_flight"
    return def_mode, alt_mode


def build_manifest_entries(
    default_continuation: str,
    alt_continuation: str,
) -> list[dict[str, Any]]:
    """Construct the ordered 270-entry execution manifest (`manifest_idx` 0..269).

    Index partition:
      - `0..14`   (15): `daowm` (`full`)
      - `15..29`  (15): `ppo_scratch`
      - `30..44`  (15): `ppo_warmstart`
      - `45..59`  (15): `acbc_scripted_delayed`
      - `60..74`  (15): `bc_oracle_closedloop`
      - `75..89`  (15): `acbc_oracle_nodelay`
      - `90..104` (15): `acbc_oracle_delayed`
      - `105..269` (165): 11 leave-one-out ablations x 3 tasks x 5 seeds

    Args:
        default_continuation: Locked default flight continuation mode for `daowm`.
        alt_continuation: Alternate flight continuation mode for `ablation_alt_continuation`.

    Returns:
        List of 270 validated Contract A dictionaries.
    """
    entries: list[dict[str, Any]] = []

    def _append(
        suite: str,
        method: str,
        variant: str,
        task: str,
        seed: int,
        total_iters: int,
        eval_every: int,
        overrides: dict[str, Any],
    ) -> None:
        idx = len(entries)
        prefix = "main" if suite == "main_benchmark" else "abl"
        name_tok = method if suite == "main_benchmark" else variant
        rec: dict[str, Any] = {
            "manifest_idx": idx,
            "run_id": f"{prefix}__{name_tok}__{task}__s{seed}",
            "suite": suite,
            "method": method,
            "variant": variant,
            "task": task,
            "seed": seed,
            "total_iters": total_iters,
            "eval_every": eval_every,
            "config_overrides": overrides,
        }
        validate_manifest_entry(rec, expected_idx=idx)
        entries.append(rec)

    # 0..14: DAO-WM (full)
    for task in TASKS:
        for seed in SEEDS:
            _append(
                suite="main_benchmark",
                method="daowm",
                variant="full",
                task=task,
                seed=seed,
                total_iters=ONLINE_ITERS_DAOWM,
                eval_every=ONLINE_ITERS_DAOWM // 20,
                overrides={"continuation_mode": default_continuation},
            )

    # 15..29: PPO from scratch
    for task in TASKS:
        for seed in SEEDS:
            _append(
                suite="main_benchmark",
                method="ppo_scratch",
                variant="ppo_scratch",
                task=task,
                seed=seed,
                total_iters=ONLINE_ITERS_PPO,
                eval_every=ONLINE_ITERS_PPO // 20,
                overrides={"warmstart_bc": False, "freeze_actor_iters": 0},
            )

    # 30..44: PPO + 40-iteration scripted-elite BC warm-start + 40-iteration critic calibration
    for task in TASKS:
        for seed in SEEDS:
            _append(
                suite="main_benchmark",
                method="ppo_warmstart",
                variant="ppo_warmstart",
                task=task,
                seed=seed,
                total_iters=ONLINE_ITERS_PPO,
                eval_every=ONLINE_ITERS_PPO // 20,
                overrides={"warmstart_bc": True, "freeze_actor_iters": 40},
            )

    # 45..104: Four controlled offline imitation arms (BC / AC-BC)
    bc_arms: tuple[tuple[str, dict[str, Any]], ...] = (
        (
            "acbc_scripted_delayed",
            {
                "dataset_kind": "scripted_elite",
                "chunk_horizon": 16,
                "inference_delay_steps": 4,
                "eval_laas": False,
            },
        ),
        (
            "bc_oracle_closedloop",
            {
                "dataset_kind": "oracle_expert",
                "chunk_horizon": 1,
                "inference_delay_steps": 0,
                "eval_laas": False,
            },
        ),
        (
            "acbc_oracle_nodelay",
            {
                "dataset_kind": "oracle_expert",
                "chunk_horizon": 16,
                "inference_delay_steps": 0,
                "eval_laas": False,
            },
        ),
        (
            "acbc_oracle_delayed",
            {
                "dataset_kind": "oracle_expert",
                "chunk_horizon": 16,
                "inference_delay_steps": 4,
                "eval_laas": True,
            },
        ),
    )
    for arm_name, arm_overrides in bc_arms:
        for task in TASKS:
            for seed in SEEDS:
                _append(
                    suite="main_benchmark",
                    method=arm_name,
                    variant=arm_name,
                    task=task,
                    seed=seed,
                    total_iters=OFFLINE_ITERS_BC,
                    eval_every=OFFLINE_ITERS_BC // 20,
                    overrides=dict(arm_overrides),
                )

    # 105..269: Eleven leave-one-out ablations
    ablation_specs: tuple[tuple[str, dict[str, Any]], ...] = (
        ("ablation_no_structure", {"semi_implicit": False}),
        ("ablation_no_grasp_gate", {"use_grasp_gate": False}),
        ("ablation_alt_continuation", {"continuation_mode": alt_continuation}),
        ("ablation_no_continuation", {"continuation_mode": "none"}),
        ("ablation_no_clip", {"cotangent_clip_kappa": "inf"}),
        ("ablation_no_muon", {"use_muon": False}),
        ("ablation_no_mass_ctx", {"use_heft_history": False}),
        ("ablation_no_ctx", {"use_context": False}),
        ("ablation_h8", {"imagination_horizon": 8}),
        ("ablation_h16", {"imagination_horizon": 16}),
        ("ablation_h64", {"imagination_horizon": 64}),
    )
    for variant_name, abl_overrides in ablation_specs:
        merged = {"continuation_mode": default_continuation, **abl_overrides}
        for task in TASKS:
            for seed in SEEDS:
                _append(
                    suite="ablation",
                    method="daowm",
                    variant=variant_name,
                    task=task,
                    seed=seed,
                    total_iters=ONLINE_ITERS_DAOWM,
                    eval_every=ONLINE_ITERS_DAOWM // 20,
                    overrides=merged,
                )

    if len(entries) != MANIFEST_TOTAL_JOBS:
        raise RuntimeError(f"Expected {MANIFEST_TOTAL_JOBS} entries, generated {len(entries)}.")
    return entries


def generate_manifest_file(
    out_path: Path | None = None,
    default_continuation: str | None = None,
    alt_continuation: str | None = None,
) -> Path:
    """Generate and validate `configs/phase3_unity_manifest.jsonl`.

    Args:
        out_path: Optional override path for the output JSONL manifest.
        default_continuation: Optional explicit default continuation mode.
        alt_continuation: Optional explicit alternate continuation mode.

    Returns:
        Resolved path to the written and validated manifest file.
    """
    repo_root = get_repo_root()
    target = (
        Path(out_path).resolve()
        if out_path is not None
        else (repo_root / "configs" / "phase3_unity_manifest.jsonl")
    )
    if default_continuation is None or alt_continuation is None:
        def_c, alt_c = resolve_continuation_modes(repo_root)
    else:
        def_c, alt_c = default_continuation, alt_continuation

    entries = build_manifest_entries(def_c, alt_c)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(item, separators=(",", ": ")) for item in entries) + "\n"
    target.write_text(text, encoding="utf-8")
    load_and_validate_manifest(target, require_full_270=True)
    return target


def main() -> None:
    """CLI entry point for generating `configs/phase3_unity_manifest.jsonl`."""
    parser = argparse.ArgumentParser(description="Generate 270-job Unity JSONL manifest.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Destination manifest JSONL path (defaults to configs/phase3_unity_manifest.jsonl).",
    )
    parser.add_argument("--default-continuation", type=str, default=None)
    parser.add_argument("--alt-continuation", type=str, default=None)
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else None
    written = generate_manifest_file(
        out_path=out_path,
        default_continuation=args.default_continuation,
        alt_continuation=args.alt_continuation,
    )
    print(f"Generated and validated {MANIFEST_TOTAL_JOBS}-job manifest: {written}")


if __name__ == "__main__":
    main()
