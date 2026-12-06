# DAO-WM: Ballistic Manipulation via Differentiable Arm-Object World Models

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Simulator: MuJoCo Warp](https://img.shields.io/badge/Physics-MuJoCo%20Warp-009E73.svg)](https://github.com/google-deepmind/mujoco_warp)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Jeffrey Deng** · **Shrabin Bajracharya**  
*University of Massachusetts Amherst*

<p align="center">
  <img src="assets/docs/hero_multitask_rollout.gif" alt="DAO-WM Multi-Task Ballistic Rollouts on Franka Research 3" width="100%"/>
</p>

Official PyTorch and MuJoCo Warp implementation of **DAO-WM** (*Differentiable Arm-Object World Model*), a model-based policy optimization framework for high-speed 7-DoF dynamic ballistic manipulation on the **Franka Research 3 (FR3)** robot arm.

Dynamic throwing through narrow 3D apertures exposes a fundamental gap between model-free reinforcement learning and open-loop imitation: contact release discontinuities break simulator gradients, zero-order policy gradients require prohibitive sample budgets to discover sparse target manifolds, and vision-language-action (VLA) chunk predictors act too slowly to correct sub-`20 ms` release timing errors. **DAO-WM** bridges this gap by learning a **symplectic semi-implicit residual world model** jointly over manipulator kinodynamics and 6-DoF projectile flight, enabling direct **$H=32$-step analytic Backpropagation Through Time (BPTT)** with **Hybrid Muon + AdamW** optimization at `50 Hz` closed-loop control rates.

---

## Key Contributions

- **Symplectic Semi-Implicit Arm-Object World Model ($f_\omega$):** Predicts generalized arm-projectile velocity increments in a residual `LayerNorm` + `SiLU` architecture and integrates positions and $\mathbb{S}^3$ unit quaternions via symplectic semi-implicit Euler, preventing multi-step ballistic energy drift across $K=10$-step rollouts.
- **Differentiable Soft-Crossing BPTT with Batch-Median Cotangent Clipping:** Replaces non-differentiable discrete plane-crossing checks with a temperature-sharpened soft-attention crossing estimator ($\beta = 45.0$) and clips per-sample backward cotangents to $\kappa = 3.0\times$ the batch median norm, suppressing stiff gripper-release contact Jacobian outliers while preserving smooth flight gradients.
- **Hybrid Muon + AdamW Policy Optimization:** Applies quintic Newton-Schulz orthogonalized momentum (**Muon**) with dimension-invariant RMS scaling ($0.12\sqrt{\max(M, N)}$) to hidden 2D policy matrices (`[1024, 512, 256]`)—equalizing ill-conditioned multi-step Jacobian singular values between coarse arm swing and fine wrist release attitude—paired with decoupled AdamW on 1D and projection head parameters.
- **Zero-Shot Physical Generalization via Proprioceptive Hefting:** Conditions both $f_\omega$ and $\pi_\theta$ on spatial goal embeddings and online physical context $\hat{\boldsymbol{\xi}}$ inferred from pre-throw joint torque/velocity heft histories, maintaining accuracy under zero-shot $\pm 30\%$ payload mass and aerodynamic drag shifts.

---

## Method Overview

```mermaid
flowchart LR
    subgraph Grounding["Pre-Throw Physical Grounding"]
        H["Proprioceptive Heft History + Target Pose"] --> XI["Goal g & Physical Context ξ̂"]
    end

    subgraph Control["50 Hz Closed-Loop Execution (FR3)"]
        S["Arm-Object State s_t (29D)"] --> PI["Residual Actor π_θ"]
        XI --> PI
        PI --> A["Residual Action a_t (8D)"]
        A --> PD["200 Hz Torque-Clamped PD Impedance"]
    end

    subgraph Training["H=32 Differentiable Imagination (BPTT)"]
        PI -. "Unroll H=32 Steps" .-> WM["Semi-Implicit World Model f_ω"]
        WM -. "Soft Target-Plane Crossing Loss" .-> CLIP["Batch-Median Cotangent Clip (κ=3)"]
        CLIP -. "Hybrid Muon + AdamW" .-> PI
    end
```

---

## Benchmark Suite & Quantitative Results

DAO-WM is evaluated across three contact-to-flight physical regimes on a torque- and velocity-limited 7-DoF **Franka Research 3** (`200 Hz` physics integration at $\Delta t_{\text{sim}} = 5\text{ ms}$, `50 Hz` policy control at $\Delta t = 20\text{ ms}$, stochastic $[0, 2]$-substep gripper-release jitter, $|\boldsymbol{\tau}| \le [87, 87, 87, 87, 12, 12, 12]^\top\text{ N}\cdot\text{m}$):

| **Sphere Hoop Tossing (`99.5%`)** | **Aerodynamic Disc Slot (`47.6%`)** | **Compliant Box Bin (`88.8%`)** |
| :---: | :---: | :---: |
| <img src="assets/docs/render_sphere_hoop.png" alt="Sphere Hoop Tossing" width="100%"/> | <img src="assets/docs/render_disc_slot.png" alt="Aerodynamic Disc Slot" width="100%"/> | <img src="assets/docs/render_box_bin.png" alt="Compliant Box Bin" width="100%"/> |
| Rigid sphere ($R = 3.5\text{ cm}$) into horizontal hoop ($R = 20\text{ cm}$) at $\rho \in [1.20, 2.20]\text{ m}$. | Cambered disc ($R = 11\text{ cm}$) with lift & dihedral trim into $40 \times 10\text{ cm}$ slot ($\le 12^\circ$ tilt). | Articulated shell with 3-axis internal spring-mass payload into $30 \times 30 \times 15\text{ cm}$ bin. |

<p align="center">
  <img src="assets/docs/fig7_multitask_filmstrip.png" alt="Multi-Task Rollout Progression" width="100%"/>
</p>

### Success Rate Comparison (Mean $\pm$ SD Across 3 Seeds; $1{,}000$ Evaluation Episodes / Condition)

| Method / Variant | `sphere_hoop` | `disc_slot` | `box_bin` | Zero-Shot Combined OOD ($\pm 30\%$) |
| :--- | :---: | :---: | :---: | :---: |
| **DAO-WM (Ours, w/ Muon)** | **99.5 ± 0.2%** | **47.6 ± 21.6%** | **88.8 ± 6.2%** | **78.8 ± 5.3%** |
| DAO-WM w/o Muon (AdamW) | 97.2 ± 1.6% | 35.7 ± 10.8% | -- | 65.6 ± 4.6% |
| DAO-WM w/o Cotangent Clip | 67.5 ± 45.6% | 42.3 ± 17.8% | -- | 51.9 ± 20.9% |
| DAO-WM w/o Heft History | 60.9 ± 19.8% | 16.3 ± 11.2% | -- | 23.6 ± 7.8% |
| DAO-WM w/o Context $\hat{\xi}$ | 57.1 ± 18.1% | 8.0 ± 1.9% | -- | 20.6 ± 5.1% |
| DAO-WM w/o Semi-Implicit | 22.1 ± 30.8% | 0.9 ± 1.2% | -- | 11.5 ± 16.0% |
| DynamicVLA (Action-Chunk BC) | 0.0 ± 0.0% | 0.3 ± 0.2% | 10.3 ± 1.1% | 3.9 ± 0.3% |
| Model-Free PPO | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% |

<p align="center">
  <img src="assets/docs/fig6_ablation_pareto.png" alt="DAO-WM Architectural and Horizon Ablation" width="100%"/>
</p>

Across all tasks, **DAO-WM** maintains strict actuator torque compliance ($\max_j |\tau_j|/\tau_{\max,j} \le 1.00$) with `0.31 ms` per-step policy inference latency on a single GPU.

---

## Repository Structure

```text
DAO-WM/
├── assets/
│   ├── docs/                   # README rollout renders, filmstrips & benchmark visuals
│   └── franka_fr3/             # FR3 MJCF physics scenes + 240k-triangle HD visual CAD meshes
├── configs/                    # Hydra hierarchical configs (env/, algo/, cluster/)
├── src/dao_wm/
│   ├── envs/                   # FR3 kinodynamics, batched MuJoCo Warp & Isaac Lab wrappers
│   ├── models/                 # Semi-implicit residual world model, actor-critic & VLA grounding
│   ├── optim/                  # Hybrid Muon + AdamW optimizer, H-step BPTT & cotangent clipping
│   ├── baselines/              # Compute-matched Model-Free PPO & DynamicVLA trainers
│   └── utils/                  # GPU ring replay buffer, deterministic seeding & Parquet/NPZ loggers
├── scripts/                    # Unified CLIs for training, OOD evaluation, plots, tables & HD videos
├── slurm/                      # Multi-seed SLURM job arrays for cluster-scale reproduction
└── tests/                      # Unit & integration tests for FR3 bounds, gradients, BPTT & plots
```

---

## Installation

Requires **Python 3.11+** and a CUDA-capable GPU for batched `mujoco-warp` simulation (CPU MuJoCo fallback is supported automatically for lightweight testing and rendering).

```bash
git clone https://github.com/jeffreyjiawendeng/DAO-WM.git
cd DAO-WM

uv venv .venv --python 3.11
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev,gpu]"
```

Verify the installation via the test suite:

```bash
pytest -q
```

---

## Quickstart & Reproducing Experiments

### 1. Training Policies & Ablations

All experiments are configured via [Hydra](https://hydra.cc/) (`configs/config.yaml`):

```bash
# Train DAO-WM (Semi-Implicit World Model + H=32 BPTT + Hybrid Muon/AdamW)
python scripts/train.py env=sphere_hoop algo=dao_wm seed=42

# Train on Aerodynamic Disc Slot or Compliant Box Bin
python scripts/train.py env=disc_slot algo=dao_wm seed=42
python scripts/train.py env=box_bin algo=dao_wm seed=42

# Train External Baselines (Model-Free PPO / DynamicVLA)
python scripts/train.py env=sphere_hoop algo=ppo seed=42
python scripts/train.py env=sphere_hoop algo=dynamic_vla seed=42

# Run Single-Factor Architectural or Horizon Ablations
python scripts/train.py env=disc_slot algo=dao_wm algo.tag=no_muon algo.optim.use_muon=false seed=42
python scripts/train.py env=disc_slot algo=dao_wm algo.tag=no_semi_implicit algo.world_model.semi_implicit=false seed=42
python scripts/train.py env=disc_slot algo=dao_wm algo.tag=horizon_16 algo.policy.imagination_horizon=16 seed=42
```

For large-scale multi-seed reproduction on SLURM clusters, batch arrays are provided in `slurm/` (`phase1_full_suite.sbatch`, `phase1_ablations.sbatch`, `render_and_eval.sbatch`).

### 2. Nominal & Zero-Shot OOD Perturbation Evaluation

Evaluates a trained checkpoint across `nominal`, `mass_plus_30`, `mass_minus_30`, `drag_plus_30`, and `ood_combined` regimes, exporting episode-level `.parquet` logs and dense `.npz` trajectory/Jacobian-sensitivity archives:

```bash
python scripts/evaluate.py \
    checkpoint_dir=checkpoints/full_suite/dao_wm_sphere_hoop_seed42 \
    eval_episodes=1000 \
    perturbation_suite=true \
    raw_out=raw_data/full_suite/eval_dao_wm_sphere_hoop_seed42.parquet
```

### 3. Generating Publication Figures, LaTeX Tables, and 1080p 60-FPS Videos

All figures and tables regenerate deterministically from `raw_data/` without re-running simulation:

```bash
# Two-column IEEE vector PDFs + PNGs (fig1..fig7)
python scripts/generate_plots.py --raw-dir raw_data --out-dir figures_ieee --style ieee_paper

# 16:9 widescreen presentation figures (PNG + SVG + PDF)
python scripts/generate_plots.py --raw-dir raw_data --out-dir figures_slides --style slide_16x9

# Ready-to-\input{} booktabs LaTeX benchmark & ablation tables (tab1..tab5)
python scripts/generate_tables.py --raw-dir raw_data --out-dir tables

# Offscreen 1080p 60-FPS rollout videos using high-definition FR3 CAD visual meshes
python scripts/render_videos.py \
    --checkpoint-dir checkpoints/full_suite/dao_wm_sphere_hoop_seed42 \
    --ppo-checkpoint-dir checkpoints/full_suite/ppo_sphere_hoop_seed42 \
    --out-dir media
```

---

## Citation

If you find DAO-WM useful in your research, please consider citing:

```bibtex
@article{deng2026daowm,
  title   = {Ballistic Manipulation via Differentiable Arm-Object World Models},
  author  = {Deng, Jeffrey and Bajracharya, Shrabin},
  year    = {2026},
  url     = {https://github.com/jeffreyjiawendeng/DAO-WM}
}
```

---

## License & Acknowledgements

This codebase is released under the [MIT License](LICENSE) (`Copyright (c) 2026 Jeffrey Deng and Shrabin Bajracharya`). High-definition Franka Research 3 visual meshes in `assets/franka_fr3/meshes/` are adapted from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) under their respective Apache-2.0 / BSD licenses (see [`assets/franka_fr3/meshes/LICENSE`](assets/franka_fr3/meshes/LICENSE)).
