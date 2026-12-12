"""Unit tests for the 270-job manifest, provenance gate, LAAS streaming, and aggregator."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from dao_wm.baselines.bc_chunk_trainer import ResidualMLPChunkPolicy  # noqa: E402
from dao_wm.models.actor_critic import (  # noqa: E402
    GaussianPPOActorCritic,
    ResidualBallisticActor,
)
from dao_wm.utils.contracts import (  # noqa: E402
    EVAL_POINTS_PER_RUN,
    EVAL_REGIMES,
    MANIFEST_TOTAL_JOBS,
    load_and_validate_manifest,
)
from scripts.phase3_aggregate import (  # noqa: E402
    compute_five_seed_stats,
    compute_iqm,
    run_aggregation_pipeline,
)
from scripts.phase3_manifest import generate_manifest_file  # noqa: E402
from scripts.phase3_verify import verify_all_runs  # noqa: E402


def _populate_synthetic_270_runs(
    manifest_entries: list[dict[str, Any]],
    runs_root: Path,
    gpu_name: str = "NVIDIA L40S",
    git_sha: str = "a1b2c3d",
) -> None:
    """Create a complete synthetic 270-run + diagnostic directory tree matching Contracts B & C."""
    rng = np.random.default_rng(1234)
    for entry in manifest_entries:
        idx = int(entry["manifest_idx"])
        run_id = str(entry["run_id"])
        method = str(entry["method"])
        variant = str(entry["variant"])
        total_iters = int(entry["total_iters"])
        eval_every = int(entry["eval_every"])
        is_laas = method == "acbc_oracle_delayed"

        # Inject one realistic diverged seed on ablation_no_clip to test diverged-seed accounting.
        is_diverged = variant == "ablation_no_clip" and int(entry["seed"]) == 8192

        run_dir = runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        base_target_sr = 0.92 if method == "daowm" and variant == "full" else 0.55
        rows: list[str] = []
        for k in range(EVAL_POINTS_PER_RUN):
            it = k * eval_every
            frac = float(k) / float(EVAL_POINTS_PER_RUN - 1)
            if is_diverged and k >= 12:
                sr = 0.0
                fsr = 0.0
                err = 100.0
            else:
                sr = round(min(0.99, float(base_target_sr * frac + 0.03 * rng.random())), 4)
                fsr = round(max(0.0, sr - 0.01), 4)
                err = round(float(35.0 - 25.0 * sr), 3)
            row = {
                "run_id": run_id,
                "git_sha": git_sha,
                "gpu_name": gpu_name,
                "iter": it,
                "env_steps": it * 16384,
                "train_wall_sec": round(float(k) * 75.0, 2),
                "compile_wall_sec": 6.5,
                "ms_per_iter_window": 0.0 if k == 0 else 375.0,
                "det_eval_sr": sr,
                "det_feasible_sr": fsr,
                "det_landing_err_cm": err,
                "rolling_noisy_train_sr": round(sr * 0.9, 4),
            }
            rows.append(json.dumps(row))
        (run_dir / "metrics_history.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

        best_regs: dict[str, Any] = {}
        final_regs: dict[str, Any] = {}
        for r_i, reg in enumerate(EVAL_REGIMES):
            decay = 1.0 - 0.03 * float(r_i)
            b_sr = round(max(0.05, min(0.99, base_target_sr * decay)), 4)
            b_fsr = round(max(0.0, b_sr - 0.012), 4)
            reg_obj: dict[str, Any] = {
                "sr": b_sr,
                "feasible_sr": b_fsr,
                "err_cm_mean": round(28.0 * (1.0 - 0.7 * b_sr), 3),
                "err_cm_iqr": [4.2, 9.8],
                "peak_qdot_ratio_p99": 0.94,
                "peak_tau_ratio_p99": 0.99,
            }
            if is_laas:
                reg_obj["laas_sr"] = round(min(0.99, b_sr + 0.14), 4)
                reg_obj["laas_feasible_sr"] = round(min(reg_obj["laas_sr"], b_fsr + 0.13), 4)
            best_regs[reg] = reg_obj

            if is_diverged:
                f_obj: dict[str, Any] = {
                    "sr": 0.0,
                    "feasible_sr": 0.0,
                    "err_cm_mean": 100.0,
                    "err_cm_iqr": [100.0, 100.0],
                    "peak_qdot_ratio_p99": 0.0,
                    "peak_tau_ratio_p99": 0.0,
                }
                if is_laas:
                    f_obj["laas_sr"] = 0.0
                    f_obj["laas_feasible_sr"] = 0.0
                final_regs[reg] = f_obj
            else:
                final_regs[reg] = dict(reg_obj)

        summary = {
            "run_id": run_id,
            "manifest_idx": idx,
            "status": "DIVERGED" if is_diverged else "COMPLETED",
            "diverged_at_iter": 12 * eval_every if is_diverged else None,
            "git_sha": git_sha,
            "gpu_name": gpu_name,
            "completed_iters": total_iters,
            "total_train_gpu_hours": 0.42,
            "gpu_hours_to_85_det_sr": 0.18 if base_target_sr >= 0.85 else None,
            "iters_to_85_det_sr": 1400 if base_target_sr >= 0.85 else None,
            "inference_ms_batched64": 0.39,
            "inference_ms_single1": 0.27,
            "checkpoints": {
                "best_det_ckpt": {
                    "selected_at_iter": 11 * eval_every if is_diverged else total_iters,
                    "regimes": best_regs,
                },
                "final_ckpt": {
                    "selected_at_iter": total_iters,
                    "regimes": final_regs,
                },
            },
        }
        (run_dir / "eval_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    # Write synthetic gradient-trust diagnostic JSON.
    diag_dir = runs_root / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    bands_stub = {
        bk: {
            "count": 400,
            "fraction": 0.2,
            "trust_median": 0.72,
            "trust_mean": 0.68,
            "trust_ci95": [0.61, 0.75],
            "confirmed_slope_median": 0.85,
            "confirmed_slope_mean": 0.80,
            "confirmed_slope_ci95": [0.70, 0.90],
            "sign_agreement": 0.88,
        }
        for bk in ("0-1", "1-3", "3-10", "10-30", ">30")
    }
    offs = list(range(-15, 16))
    diag_payload = {
        "task": "sphere_hoop",
        "seed": 42,
        "git_sha": git_sha,
        "gpu_name": gpu_name,
        "fd_epsilon": 0.01,
        "num_states_per_stage": 2048,
        "stages": {
            "iter_1000": {"daowm": {"bands": bands_stub}},
            "final": {
                "daowm": {
                    "bands": bands_stub,
                    "post_release_jacobian": {
                        "offsets": offs,
                        "mean_norm": [0.45 if x <= 0 else 0.0 for x in offs],
                        "ci95_low": [0.38 if x <= 0 else 0.0 for x in offs],
                        "ci95_high": [0.52 if x <= 0 else 0.0 for x in offs],
                    },
                },
                "ablation_no_grasp_gate": {
                    "bands": bands_stub,
                    "post_release_jacobian": {
                        "offsets": offs,
                        "mean_norm": [0.44 if x <= 0 else 0.19 for x in offs],
                        "ci95_low": [0.36 if x <= 0 else 0.14 for x in offs],
                        "ci95_high": [0.51 if x <= 0 else 0.24 for x in offs],
                    },
                },
                "ablation_no_structure": {"bands": bands_stub},
            },
        },
    }
    (diag_dir / "gradient_trust_unity.json").write_text(
        json.dumps(diag_payload, indent=2) + "\n", encoding="utf-8"
    )


def test_manifest_270_provenance_verifier_and_full_aggregator(tmp_path: Path) -> None:
    """Verify 270-job manifest, provenance failure gates, 5-seed IQM/CI stats, tables, and plots."""
    manifest_file = tmp_path / "phase3_unity_manifest.jsonl"
    generate_manifest_file(
        out_path=manifest_file,
        default_continuation="learned_free_flight",
        alt_continuation="analytic_ode",
    )
    entries = load_and_validate_manifest(manifest_file, require_full_270=True)
    assert len(entries) == MANIFEST_TOTAL_JOBS == 270
    assert entries[0]["method"] == "daowm" and entries[0]["variant"] == "full"
    assert entries[15]["method"] == "ppo_scratch"
    assert entries[30]["method"] == "ppo_warmstart"
    assert entries[45]["method"] == "acbc_scripted_delayed"
    assert entries[60]["method"] == "bc_oracle_closedloop"
    assert entries[75]["method"] == "acbc_oracle_nodelay"
    assert entries[90]["method"] == "acbc_oracle_delayed"
    assert entries[105]["variant"] == "ablation_no_structure"
    assert entries[269]["variant"] == "ablation_h64"

    runs_root = tmp_path / "runs"
    out_results = tmp_path / "results"
    _populate_synthetic_270_runs(entries, runs_root, gpu_name="NVIDIA L40S", git_sha="abc1234")

    # 1. Valid 270-run homogeneous L40S verification & aggregation must succeed completely.
    verified = verify_all_runs(manifest_file, runs_root, expected_gpu="L40S")
    assert verified["gpu_name"] == "NVIDIA L40S"
    assert verified["git_sha"] == "abc1234"

    outputs = run_aggregation_pipeline(
        manifest_path=manifest_file,
        runs_root=runs_root,
        out_dir=out_results,
        mode="smoketest",
        expected_gpu="L40S",
    )
    assert outputs["summary_json"].exists()
    agg_data = json.loads(outputs["summary_json"].read_text(encoding="utf-8"))
    assert agg_data["gpu_name"] == "NVIDIA L40S"
    assert "acbc_oracle_delayed_laas" in agg_data["checkpoints"]["best_det_ckpt"]

    # Check diverged-seed accounting on ablation_no_clip final_ckpt.
    noclip_fin = agg_data["checkpoints"]["final_ckpt"]["ablation_no_clip"]["tasks"]["sphere_hoop"]
    assert noclip_fin["n_diverged"] == 1
    assert noclip_fin["regimes"]["nominal"]["sr"]["n_survived"] == 4
    assert noclip_fin["regimes"]["nominal"]["sr"]["surviving_mean"] is not None

    for t_name in (
        "tab1_main_benchmark.tex",
        "tab2_perturbation_ood.tex",
        "tab3_ablations.tex",
        "tab_benchmark_final_ckpt.tex",
    ):
        tp = out_results / "tables" / t_name
        assert tp.exists() and tp.stat().st_size > 200

    for f_stem in (
        "fig_learning_curves",
        "fig_learning_curves_full_ppo",
        "fig_learning_curves_by_iter",
        "fig_gradient_mechanism",
        "fig_perturbation_ood",
        "fig_ablations_and_horizon",
    ):
        assert (out_results / "figures" / f"{f_stem}.pdf").exists()
        assert (out_results / "figures" / f"{f_stem}.png").exists()

    # 2. Injecting RTX 5090 provenance into one run must abort verify_all_runs immediately.
    s0_path = runs_root / str(entries[0]["run_id"]) / "eval_summary.json"
    s0_orig = json.loads(s0_path.read_text(encoding="utf-8"))
    s0_bad = {**s0_orig, "gpu_name": "NVIDIA GeForce RTX 5090"}
    s0_path.write_text(json.dumps(s0_bad), encoding="utf-8")
    with pytest.raises(RuntimeError, match="5090"):
        verify_all_runs(manifest_file, runs_root)

    # 3. Injecting mixed cluster GPUs (L40S + A100) must fail GPU homogeneity gate.
    s0_mixed = {**s0_orig, "gpu_name": "NVIDIA A100-SXM4-80GB"}
    s0_path.write_text(json.dumps(s0_mixed), encoding="utf-8")
    with pytest.raises(RuntimeError):
        verify_all_runs(manifest_file, runs_root)
    s0_path.write_text(json.dumps(s0_orig), encoding="utf-8")

    # 4. Deleting one run's eval_summary.json must report exact missing manifest_idx.
    s17_path = runs_root / str(entries[17]["run_id"]) / "eval_summary.json"
    s17_path.unlink()
    with pytest.raises(RuntimeError, match="17"):
        verify_all_runs(manifest_file, runs_root)


def test_iqm_stats_laas_chunk_alignment_and_ppo_warmstart_obs_norm_invariance() -> None:
    """Verify exact 5-seed IQM weights, LAAS prefix skipping, and PPO obs-norm invariance."""
    vals = [0.10, 0.50, 0.60, 0.70, 0.95]
    # Exact continuous 25%-trimmed weights for n=5 are [0, 0.3, 0.4, 0.3, 0].
    expected_iqm = 0.3 * 0.50 + 0.4 * 0.60 + 0.3 * 0.70
    assert abs(compute_iqm(np.array(vals)) - expected_iqm) < 1e-9
    st = compute_five_seed_stats(vals)
    assert abs(st["sd"] - float(np.std(vals, ddof=1))) < 1e-6

    # Verify LAAS skips the 4-step stale prefix (a_{0:4}) and executes a_{4:16} when chunk arrives.
    pol = ResidualMLPChunkPolicy(chunk_horizon=16, inference_delay_steps=4)
    ramp = torch.linspace(-0.8, 0.7, 16).view(1, 16, 1).expand(2, 16, 8).clone()
    pol.forward_chunk = lambda *_args, **_kwargs: ramp.clone()  # type: ignore[method-assign]

    s = torch.zeros((2, 29))
    s[:, 19] = 1.0
    g = torch.zeros((2, 3))
    c = torch.zeros((2, 2))
    pa = torch.zeros((2, 8))

    pol.reset_chunk_buffer(2, device="cpu")
    std_acts = [pol.act_step(s, g, c, pa, laas=False) for _ in range(8)]
    pol.reset_chunk_buffer(2, device="cpu")
    laas_acts = [pol.act_step(s, g, c, pa, laas=True) for _ in range(8)]

    # At step t=4 (after 4-step inference delay), standard reads idx 0 while LAAS reads idx 4.
    assert torch.allclose(std_acts[4], ramp[:, 0, :], atol=1e-6)
    assert torch.allclose(laas_acts[4], ramp[:, 4, :], atol=1e-6)

    # Verify PPO warm-start actor reparameterization preserves actions identically (< 1e-5).
    torch.manual_seed(42)
    warm_bc = ResidualBallisticActor(goal_dim=3, context_dim=2, hidden_dims=(64, 32))
    ppo = GaussianPPOActorCritic(
        goal_dim=3, context_dim=2, actor_dims=(64, 32), critic_dims=(64, 32), use_obs_norm=True
    )
    ppo.load_warmstart_actor(warm_bc.state_dict())

    s_batch = torch.randn((32, 29)) * 0.2
    s_batch[:, 19:23] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    g_batch = torch.randn((32, 3)) * 0.2 + 1.5
    c_batch = torch.randn((32, 2)) * 0.2
    pa_batch = torch.randn((32, 8)) * 0.2

    for _ in range(5):
        ppo.update_obs_norm(s_batch, g_batch, c_batch, pa_batch)

    before_act = ppo.act_deterministic(s_batch, g_batch, c_batch, pa_batch).clone()
    ppo.enable_actor_obs_norm_preserving_outputs()
    after_act = ppo.act_deterministic(s_batch, g_batch, c_batch, pa_batch)
    assert torch.allclose(before_act, after_act, atol=1e-5)
