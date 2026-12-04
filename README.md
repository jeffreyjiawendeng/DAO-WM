# DAO-WM: Ballistic Manipulation via Differentiable Arm-Object World Models

**DAO-WM** (*Differentiable Arm-Object World Model*) solves high-speed 7-DoF robotic projectile manipulation without custom analytical ballistics solvers or millions of model-free trial-and-error episodes. A multimodal Vision-Language-Action grounding module runs once pre-swing ($t=0$) to infer 6D spatial target geometry and an 8D physical context latent $\hat{\boldsymbol{\xi}}$ from dual-view RGB and a $100\text{ ms}$ proprioceptive lift micro-history, while a semi-implicit residual MLP learns a smooth, jointly differentiable surrogate of arm kinodynamics and free-flight aerodynamics—enabling direct pathwise Backpropagation Through Time (BPTT) at $50\text{ Hz}$ on a Franka Research 3 (FR3) manipulator.

```text
  Dual-View RGB + Language + 100ms Heft (q, dq, tau)
                         |
            [ VLA Grounding (queried at t=0) ]
                         |
          Spatial Goal g_hat (6D) & Context xi_hat (8D)
                         |
                         v
  State s_t (29D) ---> [ Residual Actor pi_theta (50 Hz) ] ---> Action a_t (8D)
                         ^                                         |
                         |   Analytic Pathwise Gradients (H=32)    v
                         +--- [ Cotangent Median Clip (kappa=3) ]--+
                         |                                         |
                 Smooth Crossing Loss <--- [ Semi-Implicit Residual World Model ]
```

---

## Benchmark Tasks & Physical Regimes

| Task | MJCF Scene | Physical Dynamics | Target Criterion |
| :--- | :--- | :--- | :--- |
| **`sphere_hoop`** | `assets/franka_fr3/scene_sphere_hoop.xml` | Rigid sphere ($m \in [0.10, 0.20]\text{ kg}$), stochastic finger-release latency ($\pm 10\text{ ms}$) | Downward clearance through $R = 0.20\text{ m}$ horizontal hoop at $\rho \in [1.2, 2.2]\text{ m}$ |
| **`disc_slot`** | `assets/franka_fr3/scene_disc_slot.xml` | Planar disc ($R = 0.11\text{ m}$), ellipsoid aerodynamic lift & quadratic drag ($\pm 30\%$) | Entry into $0.10 \times 0.40\text{ m}$ vertical slot with roll tilt $|\phi| < 12^\circ$ |
| **`box_bin`** | `assets/franka_fr3/scene_box_bin.xml` | Articulated compliant parcel with 3-axis internal spring-damper payload core ($m \in [0.15, 0.35]\text{ kg}$) | Inelastic rest inside $0.30 \times 0.30 \times 0.15\text{ m}$ walled bin without rebound |

---

## Installation

### Local Workstation (`uv` / Python 3.11+)
```bash
uv venv .venv --python 3.11
source .venv/bin/activate  # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev,gpu,vla]"
```

### UMass Unity HPC (`slurm/setup_unity_env.sh`)
Allocates scratch storage via `ws_allocate`, builds the CUDA 12.4 Conda/uv environment outside `/home/$USER`, and symlinks `logs/` automatically:
```bash
bash slurm/setup_unity_env.sh
```

---

## Reproducing Experiments

### 1. Fast Pre-Submission Verification & Unit Tests
```bash
pytest -q
python scripts/train.py cluster=local_5090 env=sphere_hoop algo=dao_wm max_iterations=20
```

### 2. Training DAO-WM, Baselines, and Ablations
Single-node GPU training via Hydra:
```bash
# DAO-WM (Semi-Implicit World Model + Imagined BPTT + Muon Optimizer)
python scripts/train.py cluster=unity_a100 env=sphere_hoop algo=dao_wm seed=42

# Compute-Matched Model-Free Clipped PPO Baseline
python scripts/train.py cluster=unity_a100 env=sphere_hoop algo=ppo seed=42

# Compute-Matched DynamicVLA Action-Chunk Baseline (m=4 async step delay)
python scripts/train.py cluster=unity_a100 env=disc_slot algo=dynamic_vla seed=42
```

Full multi-seed SLURM job arrays on Unity HPC:
```bash
sbatch slurm/phase0_mvp_train.sbatch      # 3 seeds x {DAO-WM, PPO} on sphere_hoop
sbatch slurm/phase1_full_suite.sbatch     # 3 tasks x 3 seeds x {DAO-WM, PPO, DynamicVLA}
sbatch slurm/phase1_ablations.sbatch      # Component ablations & imagination horizon sweep
sbatch slurm/phase1_isaac_parity.sbatch   # NVIDIA Isaac Lab PhysX 5.4 cross-simulator parity
```

### 3. Nominal & Zero-Shot $\pm 30\%$ OOD Generalization Evaluation
Evaluates nominal, $+30\%$ mass, $-30\%$ mass, $+30\%$ aerodynamic drag, and combined OOD perturbations, writing structured `.parquet` episode records and 20-episode `.npz` trajectory/gradient-attribution archives:
```bash
python scripts/evaluate.py \
    checkpoint_dir=outputs/dao_wm_sphere_hoop_seed42 \
    eval_episodes=1000 \
    perturbation_suite=true \
    raw_out=raw_data/eval_dao_wm_sphere_hoop_seed42.parquet
```

### 4. Regenerating Figures, IEEE LaTeX Tables, and 1080p 60 FPS Videos
All visual artifacts are decoupled from simulation and regenerate in seconds from `raw_data/`:
```bash
# Vector PDF figures formatted for two-column IEEE manuscripts
python scripts/generate_plots.py --raw-dir raw_data --out-dir figures --style ieee_paper

# High-contrast 16:9 widescreen figures (1920x1080 PNG + SVG)
python scripts/generate_plots.py --raw-dir raw_data --out-dir figures_slides --style slide_16x9

# Ready-to-\input{} IEEE booktabs LaTeX tables (tab1, tab2, tab3)
python scripts/generate_tables.py --raw-dir raw_data --out-dir tables

# Offscreen 1080p 60 FPS rollout videos with imagined trajectory overlays & wrist PIP
python scripts/render_videos.py \
    --checkpoint-dir outputs/dao_wm_sphere_hoop_seed42 \
    --ppo-checkpoint-dir outputs/ppo_sphere_hoop_seed42 \
    --out-dir media
```

---

## License

Released under the [MIT License](LICENSE).
